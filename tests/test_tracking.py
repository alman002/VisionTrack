"""Tiny hand-authored observations exercise association without renderer dependencies."""

import pytest

from visiontrack.tracking import Tracker
from visiontrack.types import Detection, Event


def part(x: int, y: int = 20, label: str = "Bolt") -> Detection:
    return Detection((x - 10, y - 6, 20, 12), label)


def pass_line(positions: list[int], **kwargs) -> list[Event]:
    tracker = Tracker(100, 20, **kwargs)
    events = []
    for index, x in enumerate(positions):
        _, new = tracker.update(index, [part(x)])
        events.extend(new)
    return events


@pytest.mark.parametrize("baseline", [False, True])
def test_jitter_and_repeated_crossings_count_once(baseline):
    jitter = [78, 93, 101, 99, 104, 97, 100]
    assert not pass_line(jitter, baseline=baseline)
    events = pass_line(jitter + [107, 109, 97, 88, 109], baseline=baseline)
    assert events == [Event(6, 6 / 20, 1, "Bolt", "right")]


def test_direction_and_birth_inside_the_band():
    xs = [122, 112, 102, 92]
    assert not pass_line(xs)
    assert not pass_line([99, 100, 110])
    (event,) = pass_line(xs, direction="left")
    assert event.direction == "left"
    assert event.frame == 2
    assert event.time_s == pytest.approx(2.2 / 20)


def test_no_event_until_confirmed_and_labels_use_majority():
    tracker = Tracker(100, 20)
    for frame, x in enumerate([90, 110, 130]):
        views, events = tracker.update(frame, [part(x, label="Washer" if frame == 1 else "Bolt")])
        assert views[0].confirmed == (frame == 2)
        if frame < 2:
            assert not events
    assert events == [Event(0, 0.5 / 20, 1, "Bolt", "right")]


@pytest.mark.parametrize("baseline", [False, True])
def test_simultaneous_crossings_keep_identity_when_input_order_reverses(baseline):
    tracker = Tracker(100, 20, baseline=baseline)
    tracker.update(0, [part(80), part(80, 50)])
    tracker.update(1, [part(90), part(90, 50)])
    views, events = tracker.update(2, [part(110, 50), part(110)])
    assert [v.id for v in views] == [2, 1]
    assert {e.track_id for e in events} == {1, 2}


def test_prediction_spans_a_gap_without_drawing_or_counting_hidden_tracks():
    tracker = Tracker(100, 20, gate=25)
    for frame, x in enumerate([40, 50, 60, 70]):
        tracker.update(frame, [part(x)])
    for frame in range(4, 10):
        assert tracker.update(frame, []) == ([], [])
    views, events = tracker.update(10, [part(140)])
    assert views[0].id == 1
    assert events == [Event(6, 0.3, 1, "Bolt", "right")]


def test_matching_motion_disambiguates_close_trajectories():
    tracker = Tracker(100, 20)
    for frame in range(4):
        views, _ = tracker.update(frame, [part(80 + frame * 12), part(116 - frame * 12)])
        assert [v.id for v in views] == [1, 2]


def test_expiry_and_gate_create_fresh_ids_without_false_crossings():
    tracker = Tracker(100, 20, gate=20, max_missed=1)
    tracker.update(0, [part(85)])
    views, _ = tracker.update(1, [part(120)])
    assert views[0].id == 2
    views, events = tracker.update(4, [part(119)])
    assert views[0].id == 3
    assert not events
    with pytest.raises(ValueError, match="increase"):
        tracker.update(4, [])


def test_global_assignment_avoids_stealing_another_tracks_only_match():
    # A greedy match from 30 to 21 leaves 10 without an in-gate detection.
    tracker = Tracker(100, 20, gate=15)
    tracker.update(0, [part(10), part(30)])
    views, _ = tracker.update(1, [part(21), part(41)])
    assert [v.id for v in views] == [1, 2]


def test_partial_clipping_before_dropout_does_not_erase_velocity():
    tracker = Tracker(200, 24)
    events = []
    for frame in range(36):
        x = 60 + 8 * frame
        # A 72 px wide object travels behind a 60 px wide opaque guard.
        left, right = x - 36, x + 36
        if x < 200:
            right = min(right, 170)
        else:
            left = max(left, 230)
        visible = right - left >= 10
        detections = [Detection((left, 10, right - left, 20), "Bolt")] if visible else []
        views, new = tracker.update(frame, detections)
        if visible:
            assert views[0].id == 1
        events.extend(new)
    assert len(events) == 1
    assert events[0].time_s == pytest.approx(17.5 / 24, abs=1 / 24)
