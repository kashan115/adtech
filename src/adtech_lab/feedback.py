from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS event_log (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id TEXT NOT NULL UNIQUE,
    payload TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS consumer_offsets (
    name TEXT PRIMARY KEY,
    last_seq INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS processed_events (
    event_id TEXT PRIMARY KEY,
    payload TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS impression_state (
    impression_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    ad_id TEXT NOT NULL,
    impression INTEGER NOT NULL DEFAULT 0,
    click INTEGER NOT NULL DEFAULT 0,
    conversion INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS online_features (
    user_id TEXT NOT NULL,
    ad_id TEXT NOT NULL,
    impressions INTEGER NOT NULL DEFAULT 0,
    clicks INTEGER NOT NULL DEFAULT 0,
    conversions INTEGER NOT NULL DEFAULT 0,
    latest_event_time TEXT NOT NULL,
    materialized_at TEXT NOT NULL,
    PRIMARY KEY (user_id, ad_id)
);
"""


@dataclass(frozen=True)
class Event:
    event_id: str
    impression_id: str
    event_type: str
    user_id: str
    ad_id: str
    event_time: str
    schema_version: int = 1

    def __post_init__(self) -> None:
        if self.schema_version != 1 or self.event_type not in {"impression", "click", "conversion"}:
            raise ValueError("Unsupported event schema/type")
        if not all((self.event_id, self.impression_id, self.user_id, self.ad_id)):
            raise ValueError("Event, impression, user and ad IDs cannot be empty")
        timestamp = datetime.fromisoformat(self.event_time)
        if timestamp.tzinfo is None:
            raise ValueError("Event timestamps require an explicit timezone")
        object.__setattr__(self, "event_time", timestamp.astimezone(UTC).isoformat())

    def payload(self) -> str:
        return json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))

    @classmethod
    def from_payload(cls, payload: str | bytes) -> Event:
        return cls(**json.loads(payload))


class FeedbackStore:
    """Single-machine durable stream and idempotent online feature materializer."""

    def __init__(self, database: str | Path) -> None:
        path = Path(database)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(path, timeout=10)
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.execute("PRAGMA synchronous=FULL")
        self.connection.executescript(SCHEMA)

    def __enter__(self) -> FeedbackStore:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.connection.close()

    def append(self, events: list[Event]) -> int:
        inserted = 0
        with self.connection:
            self.connection.execute("BEGIN IMMEDIATE")
            for event in events:
                payload = event.payload()
                existing = self.connection.execute(
                    "SELECT payload FROM event_log WHERE event_id = ?", (event.event_id,)
                ).fetchone()
                if existing is not None:
                    if existing["payload"] != payload:
                        raise ValueError(f"Conflicting payload for event ID {event.event_id}")
                    continue
                self.connection.execute(
                    "INSERT INTO event_log (event_id, payload) VALUES (?, ?)",
                    (event.event_id, payload),
                )
                inserted += 1
        return inserted

    def _apply(self, event: Event) -> bool:
        previous = self.connection.execute(
            "SELECT payload FROM processed_events WHERE event_id = ?", (event.event_id,)
        ).fetchone()
        if previous is not None:
            if previous["payload"] != event.payload():
                raise ValueError(f"Conflicting replay for event ID {event.event_id}")
            return False
        state = self.connection.execute(
            "SELECT * FROM impression_state WHERE impression_id = ?", (event.impression_id,)
        ).fetchone()
        if state is not None and (state["user_id"], state["ad_id"]) != (event.user_id, event.ad_id):
            raise ValueError(f"Impression identity changed: {event.impression_id}")
        old = [
            state[kind] if state is not None else 0
            for kind in ("impression", "click", "conversion")
        ]
        new = old.copy()
        new[("impression", "click", "conversion").index(event.event_type)] = 1
        old_counts = (old[0], old[0] * old[1], old[0] * old[1] * old[2])
        new_counts = (new[0], new[0] * new[1], new[0] * new[1] * new[2])
        deltas = [after - before for after, before in zip(new_counts, old_counts, strict=True)]
        self.connection.execute(
            """INSERT INTO impression_state VALUES (?, ?, ?, ?, ?, ?)
               ON CONFLICT(impression_id) DO UPDATE SET
               impression=excluded.impression, click=excluded.click,
               conversion=excluded.conversion""",
            (event.impression_id, event.user_id, event.ad_id, *new),
        )
        self.connection.execute(
            """INSERT INTO online_features VALUES (?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(user_id, ad_id) DO UPDATE SET
               impressions=impressions + excluded.impressions,
               clicks=clicks + excluded.clicks,
               conversions=conversions + excluded.conversions,
               latest_event_time=MAX(latest_event_time, excluded.latest_event_time),
               materialized_at=excluded.materialized_at""",
            (event.user_id, event.ad_id, *deltas, event.event_time, datetime.now(UTC).isoformat()),
        )
        self.connection.execute(
            "INSERT INTO processed_events VALUES (?, ?)", (event.event_id, event.payload())
        )
        return True

    def apply(self, event: Event) -> bool:
        with self.connection:
            self.connection.execute("BEGIN IMMEDIATE")
            return self._apply(event)

    def consume(self, limit: int = 1000, consumer: str = "online-features-v1") -> dict:
        if limit < 1:
            raise ValueError("Consumer limit must be positive")
        with self.connection:
            self.connection.execute("BEGIN IMMEDIATE")
            row = self.connection.execute(
                "SELECT last_seq FROM consumer_offsets WHERE name=?", (consumer,)
            ).fetchone()
            offset = row["last_seq"] if row is not None else 0
            events = self.connection.execute(
                "SELECT seq, payload FROM event_log WHERE seq > ? ORDER BY seq LIMIT ?",
                (offset, limit),
            ).fetchall()
            applied = 0
            for stored in events:
                applied += self._apply(Event.from_payload(stored["payload"]))
                offset = stored["seq"]
            self.connection.execute(
                "INSERT INTO consumer_offsets VALUES (?, ?) "
                "ON CONFLICT(name) DO UPDATE SET last_seq=excluded.last_seq",
                (consumer, offset),
            )
            backlog = self.connection.execute(
                "SELECT COUNT(*) FROM event_log WHERE seq > ?", (offset,)
            ).fetchone()[0]
        return {"read": len(events), "applied": applied, "offset": offset, "backlog": backlog}

    def features(self, user_id: str, ad_id: str) -> dict:
        row = self.connection.execute(
            "SELECT * FROM online_features WHERE user_id=? AND ad_id=?", (user_id, ad_id)
        ).fetchone()
        if row is None:
            return {
                "found": False,
                "user_id": user_id,
                "ad_id": ad_id,
                "impressions": 0,
                "clicks": 0,
                "conversions": 0,
                "smoothed_ctr": 0.1,
                "prior": "Beta(1,9), explicit cold-start prior",
                "event_age_seconds": None,
            }
        result = dict(row)
        result.update(
            found=True,
            smoothed_ctr=(row["clicks"] + 1) / (row["impressions"] + 10),
            event_age_seconds=(
                datetime.now(UTC) - datetime.fromisoformat(row["latest_event_time"])
            ).total_seconds(),
        )
        return result


def demo_events(
    impressions: int,
    *,
    user_id: str = "user-0",
    ad_id: str = "ad-000000",
    seed: int = 42,
    run_id: str | None = None,
) -> list[Event]:
    if impressions < 1:
        raise ValueError("Impression count must be positive")
    rng = np.random.default_rng(seed)
    namespace = run_id if run_id is not None else str(uuid.uuid4())
    timestamp = datetime.now(UTC).isoformat()
    events = []
    for index in range(impressions):
        impression_id = f"{namespace}:{index}"
        kinds = ["impression"]
        if rng.random() < 0.2:
            kinds.append("click")
            if rng.random() < 0.1:
                kinds.append("conversion")
        for kind in kinds:
            events.append(
                Event(
                    str(uuid.uuid5(uuid.NAMESPACE_URL, f"{impression_id}:{kind}")),
                    impression_id,
                    kind,
                    user_id,
                    ad_id,
                    timestamp,
                )
            )
    return events
