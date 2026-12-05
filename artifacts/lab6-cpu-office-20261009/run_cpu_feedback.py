from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import subprocess
import sys
from collections import Counter
from contextlib import closing
from dataclasses import asdict, replace
from datetime import UTC, datetime, timedelta
from itertools import permutations
from pathlib import Path

from adtech_lab.common import environment, read_json, write_json
from adtech_lab.feedback import Event, FeedbackStore

ROOT = Path(__file__).resolve().parents[2]
USER = "user-0"
TABLES = (
    "event_log",
    "consumer_offsets",
    "processed_events",
    "impression_state",
    "online_features",
)
CRASH_PROGRAM = """
import os
import sys
from adtech_lab.feedback import FeedbackStore

with FeedbackStore(sys.argv[1]) as store:
    original = store._apply
    def interrupted(event):
        if event.event_type == "click":
            print("INTENTIONAL_EXIT_73_BEFORE_CLICK_AND_COMMIT", flush=True)
            os._exit(73)
        applied = original(event)
        print("IMPRESSION_WRITTEN_BUT_NOT_COMMITTED", flush=True)
        return applied
    store._apply = interrupted
    store.consume()
raise RuntimeError("Crash failpoint was not reached")
"""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def counts(features: dict) -> tuple[int, int, int]:
    return tuple(features[key] for key in ("impressions", "clicks", "conversions"))


def snapshot(store: FeedbackStore, user: str, ad: str) -> dict:
    return {
        "features": store.features(user, ad),
        "rows": {
            table: store.connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            for table in TABLES
        },
        "offsets": {
            row["name"]: row["last_seq"]
            for row in store.connection.execute("SELECT * FROM consumer_offsets ORDER BY name")
        },
    }


def rejected(action, message: str) -> str:
    try:
        action()
    except ValueError as error:
        require(message in str(error), f"Unexpected rejection: {error}")
        return str(error)
    raise ValueError(f"Expected a rejection containing {message!r}")


def cli(output: Path, ad: str, operation: str, name: str, *options: str) -> dict:
    command = [
        sys.executable,
        "-m",
        "adtech_lab",
        "feedback",
        operation,
        "--database",
        str(output / "feedback.sqlite"),
        "--transport",
        "sqlite",
        "--user-id",
        USER,
        "--ad-id",
        ad,
        "--output",
        str(output / f"{name}.json"),
        *options,
    ]
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=True)
    report = read_json(output / f"{name}.json")
    require(json.loads(result.stdout)["features"] == report["features"], "CLI output differs")
    require(not result.stderr, f"Unexpected CLI stderr: {result.stderr}")
    with FeedbackStore(output / "feedback.sqlite") as store:
        state = snapshot(store, USER, ad)
    return {"stage": name, "command": command, "report": report, "state": state}


def baseline(output: Path, ad: str) -> dict:
    stages = [
        cli(output, ad, "publish", "01-published", "--impressions", "100", "--seed", "42"),
        cli(output, ad, "show", "02-before-consume"),
        cli(output, ad, "consume", "03-partial", "--max-events", "25"),
        cli(output, ad, "show", "04-after-partial"),
        cli(output, ad, "consume", "05-drained", "--max-events", "10000"),
        cli(output, ad, "show", "06-after-consume"),
        cli(output, ad, "consume", "07-idle", "--max-events", "10000"),
    ]
    with FeedbackStore(output / "feedback.sqlite") as store:
        events = [
            Event.from_payload(row["payload"])
            for row in store.connection.execute("SELECT payload FROM event_log ORDER BY seq")
        ]
        event_counts = Counter(event.event_type for event in events)
        expected = tuple(event_counts[key] for key in ("impression", "click", "conversion"))
        require(expected[0] == 100, "Producer did not create 100 impressions")
        require(not stages[1]["report"]["features"]["found"], "Publish materialized features")
        require(stages[2]["report"]["consumer"]["read"] == 25, "Partial limit not respected")
        require(counts(store.features(USER, ad)) == expected, "Materialized totals differ")
        require(stages[-1]["report"]["consumer"]["read"] == 0, "Drained log was not idle")
        inserted = store.append(events)
        repeat = store.consume()
        require(inserted == 0 and repeat["read"] == 0, "Exact append replay was not idempotent")
        audit = store.consume(len(events), consumer="replay-audit")
        require(audit["read"] == len(events) and audit["applied"] == 0, "Replay applied twice")
        require(counts(store.features(USER, ad)) == expected, "Replay changed counters")
        final = snapshot(store, USER, ad)
        tables = {
            table: [dict(row) for row in store.connection.execute(f"SELECT * FROM {table}")]
            for table in TABLES
        }
    write_json(output / "events.json", {"events": [asdict(event) for event in events]})
    write_json(output / "database-tables.json", tables)
    with FeedbackStore(output / "rebuild.sqlite") as store:
        require(store.append(events) == len(events), "Fresh rebuild did not append every event")
        rebuilt = store.consume(len(events))
        require(rebuilt["applied"] == len(events), "Fresh rebuild skipped events")
        require(counts(store.features(USER, ad)) == expected, "Fresh rebuild changed totals")
        rebuilt_state = snapshot(store, USER, ad)
    return {
        "event_counts": dict(event_counts),
        "event_total": len(events),
        "stages": stages,
        "replay": {"inserted": inserted, "consumer": repeat, "new_cursor": audit},
        "final": final,
        "rebuild": {"consumer": rebuilt, "state": rebuilt_state},
    }


def lifecycle(output: Path, ad: str, base_time: datetime) -> dict:
    results = []
    kinds = ("impression", "click", "conversion")
    with FeedbackStore(output / "ordering.sqlite") as store:
        for order in permutations(kinds):
            name = "".join({"impression": "i", "click": "c", "conversion": "v"}[k] for k in order)
            user = f"order-{name}"
            events = {
                kind: Event(
                    f"{name}-{kind}",
                    f"{name}-impression-1",
                    kind,
                    user,
                    ad,
                    (base_time + timedelta(seconds=index)).isoformat(),
                )
                for index, kind in enumerate(kinds)
            }
            trace, flags = [], dict.fromkeys(kinds, 0)
            for kind in order:
                store.append([events[kind]])
                consumed = store.consume(1)
                flags[kind] = 1
                expected = (
                    flags["impression"],
                    flags["impression"] * flags["click"],
                    flags["impression"] * flags["click"] * flags["conversion"],
                )
                features = store.features(user, ad)
                require(counts(features) == expected, f"Invalid lifecycle for {name}/{kind}")
                trace.append(
                    {
                        "input": asdict(events[kind]),
                        "consumer": consumed,
                        "seen_flags": flags.copy(),
                        "features": features,
                    }
                )
            require(counts(trace[-1]["features"]) == (1, 1, 1), "Incomplete lifecycle")
            results.append({"order": list(order), "name": name, "steps": trace})
        original = [Event(**step["input"]) for step in results[0]["steps"]]
        before = store.features("order-icv", ad)
        repeated_stages = [
            replace(event, event_id=f"new-id-{event.event_id}") for event in original
        ]
        inserted = store.append(repeated_stages)
        consumed = store.consume()
        after = store.features("order-icv", ad)
        require(inserted == consumed["applied"] == 3, "Distinct IDs were not processed")
        require(counts(before) == counts(after) == (1, 1, 1), "Stage duplicate changed totals")
    result = {
        "orders": results,
        "new_ids_same_stages": {
            "events": [asdict(event) for event in repeated_stages],
            "inserted": inserted,
            "consumer": consumed,
            "before": before,
            "after": after,
        },
    }
    write_json(output / "ordering.json", result)
    return result


def failures(output: Path, ad: str, base_time: datetime) -> dict:
    impression = Event("safe-impression", "safe-1", "impression", USER, ad, base_time.isoformat())
    click = replace(impression, event_id="safe-click", event_type="click")
    with FeedbackStore(output / "conflicts.sqlite") as store:
        store.append([impression])
        store.consume()
        before = snapshot(store, USER, ad)
        fresh = replace(impression, event_id="would-be-new", impression_id="would-be-new")
        conflict = replace(impression, ad_id="different-ad")
        append_error = rejected(lambda: store.append([fresh, conflict]), "Conflicting payload")
        apply_error = rejected(lambda: store.apply(conflict), "Conflicting replay")
        after = snapshot(store, USER, ad)
        require(before["rows"] == after["rows"], "Failed append partially committed")
        require(before["offsets"] == after["offsets"], "Conflicting replay moved the offset")
        require(counts(after["features"]) == (1, 0, 0), "Conflict changed aggregate")
    poison = replace(click, event_id="poison-identity", event_type="conversion", user_id="other")
    with FeedbackStore(output / "poison.sqlite") as store:
        store.append([impression, click, poison])
        store.consume(1)
        poison_before = snapshot(store, USER, ad)
        errors = [rejected(lambda: store.consume(), "identity") for _ in range(2)]
        poison_after = snapshot(store, USER, ad)
        require(poison_before["rows"] == poison_after["rows"], "Poison batch partially committed")
        require(poison_before["offsets"] == poison_after["offsets"], "Poison offset advanced")
        require(counts(poison_after["features"]) == (1, 0, 0), "Poison batch counted the click")
    crash_database = output / "crash.sqlite"
    with FeedbackStore(crash_database) as store:
        store.append([impression, click])
        crash_before = snapshot(store, USER, ad)
    worker = subprocess.run(
        [sys.executable, "-c", CRASH_PROGRAM, str(crash_database)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )
    (output / "crash-worker.log").write_text(worker.stdout + worker.stderr, encoding="utf-8")
    require(worker.returncode == 73, f"Unexpected worker exit: {worker.returncode}")
    require("IMPRESSION_WRITTEN_BUT_NOT_COMMITTED" in worker.stdout, "Failpoint not exercised")
    with FeedbackStore(crash_database) as store:
        crash_after = snapshot(store, USER, ad)
        require(crash_before["rows"] == crash_after["rows"], "Uncommitted state survived exit")
        require(crash_after["offsets"] == {}, "Uncommitted offset survived exit")
        require(not crash_after["features"]["found"], "Uncommitted features survived exit")
        recovered = store.consume()
        recovery = snapshot(store, USER, ad)
        require(
            recovered == {"read": 2, "applied": 2, "offset": 2, "backlog": 0}, "Recovery failed"
        )
        require(counts(recovery["features"]) == (1, 1, 0), "Recovered counts differ")
    invalid = {}
    for name, changes, match in (
        ("empty-id", {"event_id": ""}, "empty"),
        ("unsupported-type", {"event_type": "view"}, "schema/type"),
        ("schema-version-2", {"schema_version": 2}, "schema/type"),
        ("timezone-missing", {"event_time": "2026-10-09T12:00:00"}, "timezone"),
    ):
        invalid[name] = rejected(lambda changes=changes: replace(impression, **changes), match)
    result = {
        "append_conflict": {
            "inputs": [asdict(fresh), asdict(conflict)],
            "error": append_error,
            "processed_replay_error": apply_error,
            "before": before,
            "after": after,
        },
        "poison_identity": {
            "events": [asdict(event) for event in (impression, click, poison)],
            "errors_on_two_attempts": errors,
            "before": poison_before,
            "after": poison_after,
            "backlog": 2,
            "status": "INTENTIONALLY BLOCKED in this isolated database; not silently skipped",
        },
        "abrupt_exit": {
            "exit_code": worker.returncode,
            "failpoint": (
                "os._exit(73) after uncommitted impression, before click and offset commit"
            ),
            "before": crash_before,
            "after_exit": crash_after,
            "recovery_consumer": recovered,
            "after_recovery": recovery,
        },
        "invalid_inputs": invalid,
    }
    write_json(output / "failure-cases.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Recorded Lab 6 SQLite feedback experiment")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    require(
        all(path.resolve() == Path(__file__).resolve() for path in output.iterdir()),
        "Use an empty output directory; recorded results are never overwritten",
    )
    prior_auction = ROOT / "artifacts" / "lab4-cpu-office-20261009" / "second-price.json"
    prior_model = ROOT / "artifacts" / "lab5-cpu-office-20261009" / "checkpoint" / "ctr_mlp_cpu.pt"
    protected = {path: digest(path) for path in (prior_auction, prior_model)}
    ad = read_json(prior_auction)["winner"]
    require(isinstance(ad, str) and bool(ad), "Require the recorded Lab 4 winner ID")
    started = datetime.now(UTC)
    print("Publishing, partially consuming, and replaying 100 synthetic impressions.", flush=True)
    baseline_report = baseline(output, ad)
    print("Exercising all six arrival orders and distinct-ID lifecycle duplicates.", flush=True)
    ordering = lifecycle(output, ad, started - timedelta(minutes=5))
    print("Checking conflicts, poison-event blocking, and an intentional child exit.", flush=True)
    failure_report = failures(output, ad, started - timedelta(minutes=5))
    database_checks = {}
    for database in sorted(output.glob("*.sqlite")):
        with closing(sqlite3.connect(database)) as connection:
            result = connection.execute("PRAGMA quick_check").fetchall()
        require(result == [("ok",)], f"SQLite integrity check failed: {database}")
        database_checks[database.name] = "ok"
    for path, original in protected.items():
        require(digest(path) == original, f"An earlier lab artifact changed: {path}")
    sources = [
        Path(__file__).resolve(),
        ROOT / "src" / "adtech_lab" / "feedback.py",
        ROOT / "src" / "adtech_lab" / "cli.py",
        ROOT / "src" / "adtech_lab" / "kafka.py",
        ROOT / "src" / "adtech_lab" / "common.py",
        *protected,
        *sorted(output.glob("*.sqlite")),
    ]
    report = {
        "started_at_utc": started.isoformat(),
        "completed_at_utc": datetime.now(UTC).isoformat(),
        "environment": {**environment(), "sqlite_version": sqlite3.sqlite_version},
        "transport": "SQLite WAL, synchronous=FULL; single-machine durable log",
        "kafka_status": "NOT RUN; no broker or Kafka consumer group was started",
        "user_id": USER,
        "ad_id": ad,
        "event_provenance": "Synthetic events; Lab 4 winner ID is only an illustrative identifier",
        "baseline": baseline_report,
        "ordering": ordering,
        "failure_cases": failure_report,
        "database_integrity": database_checks,
        "prior_model_unchanged": True,
        "prior_auction_unchanged": True,
        "sha256": {str(path): digest(path) for path in sources},
    }
    write_json(output / "analysis.json", report)
    print(
        json.dumps(
            {
                "report": str(output / "analysis.json"),
                "events": baseline_report["event_counts"],
                "features": baseline_report["final"]["features"],
                "replay": baseline_report["replay"],
                "arrival_orders_checked": len(ordering["orders"]),
                "crash_exit_code": failure_report["abrupt_exit"]["exit_code"],
                "crash_recovery": failure_report["abrupt_exit"]["recovery_consumer"],
                "poison_database": failure_report["poison_identity"]["status"],
                "kafka": report["kafka_status"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
