import math
from dataclasses import replace

import numpy as np
import pytest

from adtech_lab.auction import Ad, RankedAd, run_auction
from adtech_lab.ranking import rank_candidates, ranking_demo


def candidate(ad_id, cpm, quality=1.0, **kwargs):
    return RankedAd(Ad(ad_id, cpm, "cpm", quality, **kwargs), 0.1, 0.2, cpm, 1.0)


def test_bid_unit_conversions():
    ads = [Ad("cpc", 2, "cpc"), Ad("cpa", 20, "cpa"), Ad("cpm", 8, "cpm")]
    ranked = rank_candidates(ads, np.array([0.1] * 3), np.array([0.2] * 3))
    values = {item.ad.ad_id: item.expected_cpm_usd for item in ranked}
    assert values == pytest.approx({"cpc": 200, "cpa": 400, "cpm": 8})
    assert ranked[0].advertiser_value_per_impression_usd == pytest.approx(1)


def test_cpc_objective_uses_ctr_and_bid_but_not_conditional_cvr():
    ads = [Ad("high-ctr", 1), Ad("high-value", 2)]
    ctr = np.array([0.15, 0.1])
    cvr = np.array([0.1, 0.3])
    ranked = rank_candidates(ads, ctr, cvr)
    assert [row.ad.ad_id for row in ranked] == ["high-value", "high-ctr"]
    assert [row.expected_cpm_usd for row in ranked] == pytest.approx([200, 150])
    assert [row.advertiser_value_per_impression_usd for row in ranked] == pytest.approx([1.5, 0.75])
    changed = rank_candidates(ads, ctr, np.array([0.8, 0.01]))
    assert [row.ad.ad_id for row in changed] == [row.ad.ad_id for row in ranked]
    assert [row.expected_cpm_usd for row in changed] == [row.expected_cpm_usd for row in ranked]
    assert (
        changed[1].advertiser_value_per_impression_usd
        > changed[0].advertiser_value_per_impression_usd
    )


def test_quality_adjusted_second_price_and_first_price():
    ads = [candidate("high-raw", 10, 0.5), candidate("high-quality", 8)]
    second = run_auction(ads, floor_cpm_usd=1)
    assert second["winner"] == "high-quality"
    assert second["clearing_cpm_usd"] == 5
    first = run_auction(ads, rule="first-price")
    assert first["clearing_cpm_usd"] == 8
    no_quality = run_auction(ads, quality_exponent=0)
    assert no_quality["winner"] == "high-raw"
    assert no_quality["clearing_cpm_usd"] == 8


def test_divide_by_winner_quality_not_runner_quality():
    result = run_auction([candidate("a", 10, 0.8), candidate("b", 12, 0.5)])
    assert result["winner"] == "a"
    assert result["clearing_cpm_usd"] == pytest.approx(7.5)


def test_floor_tie_single_bidder_and_no_fill():
    result = run_auction([candidate("z", 3), candidate("a", 3)], score_increment=10)
    assert result["winner"] == "a"
    assert result["clearing_cpm_usd"] == 3
    assert run_auction([candidate("a", 3)], floor_cpm_usd=2)["clearing_cpm_usd"] == 2
    assert run_auction([candidate("a", 1)], floor_cpm_usd=2)["winner"] is None
    assert run_auction([])["clearing_cpm_usd"] is None


def test_eligibility_reasons_and_snapshot_budget():
    blocked = candidate(
        "blocked",
        100,
        active=False,
        countries=("GB",),
        remaining_budget_usd=0,
        frequency_cap=2,
        user_impressions=2,
    )
    result = run_auction([blocked, candidate("valid", 2)])
    assert result["winner"] == "valid"
    assert set(result["rejected"]["blocked"]) == {
        "inactive",
        "country",
        "budget_exhausted",
        "frequency_cap",
    }


def test_floor_uses_unadjusted_cpm_not_quality_score():
    result = run_auction(
        [candidate("below", 4, 10), candidate("eligible", 6, 0.2)],
        floor_cpm_usd=5,
    )
    assert result["winner"] == "eligible"
    assert result["winner_score"] == pytest.approx(1.2)
    assert result["clearing_cpm_usd"] == 5
    assert result["rejected"] == {"below": ["below_floor"]}


def test_higher_floor_can_remove_competition_and_reduce_second_price():
    ads = [candidate("a", 20, 0.5), candidate("b", 9), candidate("c", 12, 0.6)]
    low = run_auction(ads, floor_cpm_usd=1)
    high = run_auction(ads, floor_cpm_usd=10)
    assert low["winner"] == high["winner"] == "a"
    assert (low["eligible_count"], high["eligible_count"]) == (3, 2)
    assert low["clearing_cpm_usd"] == 18
    assert high["clearing_cpm_usd"] == pytest.approx(14.4)
    assert high["rejected"] == {"b": ["below_floor"]}


def test_zero_price_fill_is_distinct_from_no_fill():
    ads = [candidate("zero", 0)]
    zero = run_auction(ads, floor_cpm_usd=0)
    assert zero["winner"] == "zero"
    assert zero["clearing_cpm_usd"] == zero["price_per_impression_usd"] == 0
    blocked = run_auction(ads, floor_cpm_usd=1)
    assert blocked["winner"] is None and blocked["clearing_cpm_usd"] is None
    assert blocked["rejected"] == {"zero": ["below_floor"]}


def test_single_bidder_positive_increment_is_quality_normalized():
    result = run_auction([candidate("solo", 10, 0.5)], floor_cpm_usd=1, score_increment=2)
    assert result["winner"] == "solo"
    assert result["clearing_cpm_usd"] == 4


def test_repeated_auctions_do_not_reserve_budget_or_increment_frequency():
    ads = [
        candidate("almost-empty", 10, remaining_budget_usd=0.0001),
        candidate("other", 5),
    ]
    before = [item.to_dict() for item in ads]
    first = run_auction(ads)
    assert first["winner"] == "almost-empty"
    assert first["price_per_impression_usd"] > ads[0].ad.remaining_budget_usd
    assert run_auction(ads) == first
    assert [item.to_dict() for item in ads] == before


def test_equal_quality_scores_use_ad_id_not_input_order():
    ads = [candidate("z", 10, 0.8), candidate("a", 8)]
    for order in (ads, list(reversed(ads))):
        result = run_auction(order)
        assert result["winner"] == "a"
        assert result["clearing_cpm_usd"] == 8


@pytest.mark.parametrize("field", ["floor_cpm_usd", "quality_exponent", "score_increment"])
@pytest.mark.parametrize("value", [-1, math.nan, math.inf])
def test_auction_configuration_requires_finite_nonnegative_values(field, value):
    with pytest.raises(ValueError, match="finite and non-negative"):
        run_auction([candidate("a", 10)], **{field: value})


def test_reject_invalid_values_duplicate_ids_and_probability_shapes():
    with pytest.raises(ValueError):
        candidate("nan", math.nan)
    with pytest.raises(ValueError):
        candidate("quality", 10, 0)
    with pytest.raises(ValueError, match="Duplicate"):
        run_auction([candidate("a", 10), candidate("a", 20)])
    with pytest.raises(ValueError, match="Auction rule"):
        run_auction([candidate("a", 10)], rule="gsp")
    with pytest.raises(ValueError, match="probability"):
        rank_candidates([Ad("a", 1)], np.array([[0.1]]), np.array([0.2]))
    with pytest.raises(ValueError):
        replace(candidate("a", 1), p_ctr=1.2)


def test_ranking_json_round_trip_and_explicit_demo():
    report = ranking_demo()
    assert report["candidate_count"] == 100
    assert report["prediction_source"]["kind"] == "analytical_synthetic_demo_not_trained"
    restored = RankedAd.from_dict(report["candidates"][0])
    assert restored.to_dict() == report["candidates"][0]
    with pytest.raises(ValueError, match="both"):
        ranking_demo(ctr_checkpoint="not-used.pt")
