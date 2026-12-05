from dataclasses import replace
from itertools import permutations

import pytest

from adtech_lab.feedback import Event, FeedbackStore


def event(kind, event_id=None):
    return Event(
        event_id or kind, "impression-1", kind, "user-1", "ad-1", "2026-01-01T00:00:00+00:00"
    )


def test_replay_offsets_and_out_of_order_lifecycle(tmp_path):
    database = tmp_path / "events.sqlite"
    with FeedbackStore(database) as store:
        assert store.append([event("click"), event("conversion")]) == 2
        assert store.consume()["applied"] == 2
        features = store.features("user-1", "ad-1")
        assert (features["impressions"], features["clicks"], features["conversions"]) == (0, 0, 0)
        store.append([event("impression")])
        assert store.consume()["offset"] == 3
        features = store.features("user-1", "ad-1")
        assert (features["impressions"], features["clicks"], features["conversions"]) == (1, 1, 1)
        assert store.append([event("impression")]) == 0
        assert store.consume()["read"] == 0
        assert store.apply(event("click", "another-event-id"))
        assert store.features("user-1", "ad-1")["clicks"] == 1
        assert not store.apply(event("click"))
    with FeedbackStore(database) as reopened:
        assert reopened.features("user-1", "ad-1")["conversions"] == 1
        assert reopened.consume()["backlog"] == 0


def test_conflicting_replay_and_impression_identity(tmp_path):
    with FeedbackStore(tmp_path / "events.sqlite") as store:
        store.append([event("impression")])
        with pytest.raises(ValueError, match="Conflicting"):
            store.append([replace(event("impression"), ad_id="other")])
        store.consume()
        with pytest.raises(ValueError, match="identity"):
            store.apply(replace(event("click"), user_id="other"))
        with pytest.raises(ValueError, match="Conflicting"):
            store.apply(replace(event("impression"), ad_id="other"))


def test_materialization_and_offset_rollback_together(tmp_path, monkeypatch):
    with FeedbackStore(tmp_path / "events.sqlite") as store:
        store.append([event("impression"), event("click")])
        original = store._apply

        def fail_on_click(value):
            if value.event_type == "click":
                raise RuntimeError("simulated process failure before offset commit")
            return original(value)

        monkeypatch.setattr(store, "_apply", fail_on_click)
        with pytest.raises(RuntimeError):
            store.consume()
        assert not store.features("user-1", "ad-1")["found"]
        assert store.connection.execute("SELECT COUNT(*) FROM processed_events").fetchone()[0] == 0
        monkeypatch.setattr(store, "_apply", original)
        assert store.consume()["read"] == 2
        assert store.features("user-1", "ad-1")["clicks"] == 1


def test_cold_start_and_invalid_events(tmp_path):
    with FeedbackStore(tmp_path / "events.sqlite") as store:
        cold = store.features("new", "ad")
        assert cold["found"] is False
        assert cold["smoothed_ctr"] == 0.1
        assert cold["event_age_seconds"] is None
    with pytest.raises(ValueError, match="timezone"):
        replace(event("click"), event_time="2026-01-01T00:00:00")
    with pytest.raises(ValueError, match="type"):
        replace(event("click"), event_type="unknown")
    with pytest.raises(ValueError, match="positive"):
        with FeedbackStore(tmp_path / "events.sqlite") as store:
            store.consume(0)


@pytest.mark.parametrize("order", list(permutations(("impression", "click", "conversion"))))
def test_every_arrival_order_obeys_lifecycle_and_event_time(tmp_path, order):
    events = {
        kind: replace(event(kind), event_time=f"2026-01-01T00:00:0{index}+00:00")
        for index, kind in enumerate(("impression", "click", "conversion"))
    }
    seen = set()
    with FeedbackStore(tmp_path / "events.sqlite") as store:
        for kind in order:
            store.append([events[kind]])
            assert store.consume(1)["applied"] == 1
            seen.add(kind)
            features = store.features("user-1", "ad-1")
            assert features["found"] is True
            assert features["impressions"] == int("impression" in seen)
            assert features["clicks"] == int({"impression", "click"} <= seen)
            assert features["conversions"] == int(len(seen) == 3)
            assert features["latest_event_time"] == max(events[k].event_time for k in seen)


def test_partial_restart_and_new_cursor_share_deduplication(tmp_path):
    database = tmp_path / "events.sqlite"
    events = [event("impression"), event("click"), event("conversion")]
    with FeedbackStore(database) as store:
        store.append(events)
        assert store.consume(1) == {"read": 1, "applied": 1, "offset": 1, "backlog": 2}
    with FeedbackStore(database) as store:
        assert store.consume() == {"read": 2, "applied": 2, "offset": 3, "backlog": 0}
        before = dict(store.connection.execute("SELECT * FROM online_features").fetchone())
        assert store.consume(consumer="replay-audit") == {
            "read": 3, "applied": 0, "offset": 3, "backlog": 0,
        }
        assert dict(store.connection.execute("SELECT * FROM online_features").fetchone()) == before
        assert store.features("user-1", "ad-1")["conversions"] == 1
    with FeedbackStore(tmp_path / "rebuild.sqlite") as store:
        store.append(events)
        assert store.consume()["applied"] == 3
        assert store.features("user-1", "ad-1")["conversions"] == 1


def test_append_conflict_rolls_back_the_valid_prefix(tmp_path):
    original = event("impression")
    fresh = replace(original, event_id="new-event", impression_id="new-impression")
    with FeedbackStore(tmp_path / "events.sqlite") as store:
        store.append([original])
        with pytest.raises(ValueError, match="Conflicting payload"):
            store.append([fresh, replace(original, ad_id="other")])
        assert store.connection.execute("SELECT COUNT(*) FROM event_log").fetchone()[0] == 1
        assert store.consume() == {"read": 1, "applied": 1, "offset": 1, "backlog": 0}
        assert store.features("user-1", "ad-1")["impressions"] == 1


def test_poison_identity_keeps_batch_pending_without_partial_feature_effects(tmp_path):
    with FeedbackStore(tmp_path / "events.sqlite") as store:
        poison = replace(event("conversion"), user_id="other")
        store.append([event("impression"), event("click"), poison])
        store.consume(1)
        before = dict(store.connection.execute("SELECT * FROM online_features").fetchone())
        for _ in range(2):
            with pytest.raises(ValueError, match="Impression identity changed"):
                store.consume()
            assert store.connection.execute("SELECT last_seq FROM consumer_offsets").fetchone()[0] == 1
            assert store.connection.execute("SELECT COUNT(*) FROM processed_events").fetchone()[0] == 1
            assert dict(store.connection.execute("SELECT * FROM online_features").fetchone()) == before
            assert store.connection.execute("SELECT COUNT(*) FROM event_log").fetchone()[0] == 3
        assert store.features("other", "ad-1")["found"] is False


def test_equivalent_timezone_is_the_same_normalized_payload(tmp_path):
    original = event("impression")
    normalized = replace(original, event_time="2026-01-01T02:00:00+02:00")
    assert original.payload() == normalized.payload()
    with FeedbackStore(tmp_path / "events.sqlite") as store:
        assert store.append([original, normalized]) == 1
        assert store.consume()["applied"] == 1
