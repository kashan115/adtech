import json

import pytest

from adtech_lab.auction import Ad, RankedAd
from adtech_lab.cli import main
from adtech_lab.common import write_json


def test_core_end_to_end_demo(tmp_path, capsys):
    main(["demo", "--output", str(tmp_path)])
    result = json.loads(capsys.readouterr().out)
    assert result["retrieved_candidates"] == result["ranked_candidates"] == 100
    assert result["auction"]["winner"] is not None
    assert result["online_features"]["impressions"] == 25
    assert (tmp_path / "demo.json").is_file()
    assert (tmp_path / "ranking.json").is_file()
    assert (tmp_path / "auction.json").is_file()


def test_rank_then_auction_cli(tmp_path, capsys):
    ranking = tmp_path / "ranking.json"
    main(["rank", "--output", str(ranking)])
    capsys.readouterr()
    main(["auction", "--candidates", str(ranking), "--output", str(tmp_path / "auction.json")])
    result = json.loads(capsys.readouterr().out)
    assert result["winner"] is not None
    assert result["clearing_cpm_usd"] <= result["winner_unadjusted_cpm_usd"]


@pytest.mark.parametrize("rule, expected_price", [("first-price", 10), ("second-price", 8)])
def test_auction_cli_applies_configuration_without_mutating_input(
    tmp_path, capsys, rule, expected_price
):
    candidates = [
        RankedAd(Ad("a", 10, "cpm", 0.8, ("GB",)), 0.1, 0.2, 10, 1),
        RankedAd(Ad("b", 12, "cpm", 0.5, ("GB",)), 0.1, 0.2, 12, 1),
        RankedAd(Ad("wrong-country", 50, "cpm"), 0.1, 0.2, 50, 1),
    ]
    ranking = tmp_path / "ranking.json"
    output = tmp_path / "auction.json"
    write_json(ranking, {"candidates": [item.to_dict() for item in candidates]})
    original = ranking.read_bytes()
    main(
        [
            "auction",
            "--candidates",
            str(ranking),
            "--country",
            "GB",
            "--rule",
            rule,
            "--floor-cpm",
            "1",
            "--quality-exponent",
            "1",
            "--score-increment",
            "0.4",
            "--output",
            str(output),
        ]
    )
    result = json.loads(capsys.readouterr().out)
    assert result["winner"] == "a" and result["eligible_count"] == 2
    assert result["country"] == "GB" and result["quality_exponent"] == 1
    assert result["clearing_cpm_usd"] == pytest.approx(expected_price)
    assert result["rejected"] == {"wrong-country": ["country"]}
    assert json.loads(output.read_text()) == {
        key: value for key, value in result.items() if key != "report"
    }
    assert ranking.read_bytes() == original


def test_empty_auction_cli_preserves_null_no_fill(tmp_path, capsys):
    ranking = tmp_path / "empty.json"
    output = tmp_path / "auction.json"
    write_json(ranking, {"candidates": []})
    main(["auction", "--candidates", str(ranking), "--output", str(output)])
    result = json.loads(capsys.readouterr().out)
    assert result["eligible_count"] == 0
    assert result["winner"] is None and result["clearing_cpm_usd"] is None
    assert "price_per_impression_usd" not in result
    assert json.loads(output.read_text())["winner"] is None


def test_invalid_request_exits_nonzero(capsys):
    with pytest.raises(SystemExit) as exit_info:
        main(["retrieve", "--ads", "2", "--k", "100"])
    assert exit_info.value.code == 2
    assert "Error:" in capsys.readouterr().err


def test_capacity_cli_persists_complete_report(tmp_path, capsys):
    output = tmp_path / "capacity.json"
    main([
        "capacity", "--target-qps", "10000", "--qps-per-gpu", "2000",
        "--headroom", "0.7", "--failures", "1", "--gpu-hourly-cost", "3",
        "--other-hourly-cost", "5", "--successful-qps", "10000", "--output", str(output),
    ])
    result = json.loads(capsys.readouterr().out)
    assert result["report"] == str(output)
    assert result["active_gpus_needed"] == 8 and result["provisioned_gpus"] == 9
    assert result["hourly_total_usd"] == 32
    assert result["usd_per_million_successful_requests"] == pytest.approx(32 / 36)
    assert json.loads(output.read_text()) == {
        key: value for key, value in result.items() if key != "report"
    }


@pytest.mark.parametrize(
    "option, value, error",
    [
        ("--qps-per-gpu", "0", "qps_per_gpu must be finite and positive"),
        ("--successful-qps", "0", "successful_qps must be finite and positive"),
        ("--headroom", "1.1", "headroom must be in (0,1]"),
        ("--failures", "-1", "failures must be non-negative"),
        ("--gpu-hourly-cost", "nan", "gpu_hourly_cost must be finite"),
        ("--failures", "1.5", "invalid int value"),
    ],
)
def test_capacity_cli_invalid_input_does_not_create_report(tmp_path, capsys, option, value, error):
    output = tmp_path / "invalid.json"
    with pytest.raises(SystemExit) as exit_info:
        main([
            "capacity", "--target-qps", "10000", "--qps-per-gpu", "2000",
            "--gpu-hourly-cost", "3", "--successful-qps", "10000",
            "--output", str(output), option, value,
        ])
    assert exit_info.value.code == 2
    streams = capsys.readouterr()
    assert error in streams.err
    assert not streams.out and not output.exists()


def test_feedback_cli_separates_publish_consume_and_show(tmp_path, capsys):
    output = tmp_path / "report.json"
    common = [
        "--database", str(tmp_path / "feedback.sqlite"),
        "--output", str(output),
        "--user-id", "synthetic-user",
        "--ad-id", "synthetic-ad",
    ]

    def run(operation, *options):
        main(["feedback", operation, *common, *options])
        result = json.loads(capsys.readouterr().out)
        assert json.loads(output.read_text()) == {
            key: value for key, value in result.items() if key != "report"
        }
        return result

    published = run("publish", "--impressions", "12", "--seed", "42")
    assert published["producer"]["published"] >= 12
    cold = run("show")["features"]
    assert cold["found"] is False and cold["smoothed_ctr"] == 0.1
    partial = run("consume", "--max-events", "1")
    assert partial["consumer"] == {
        "read": 1, "applied": 1, "offset": 1,
        "backlog": published["producer"]["published"] - 1,
    }
    assert partial["features"]["impressions"] == 1
    drained = run("consume", "--max-events", "10000")
    assert drained["consumer"]["backlog"] == 0
    assert drained["features"]["impressions"] == 12
    shown = run("show")["features"]
    assert shown["smoothed_ctr"] == (shown["clicks"] + 1) / 22
    assert shown["materialized_at"] == drained["features"]["materialized_at"]
    assert run("consume")["consumer"]["read"] == 0
