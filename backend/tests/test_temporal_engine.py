"""Unit tests for dt-based TemporalEventEngine (30 FPS and 12 FPS)."""

from __future__ import annotations

import numpy as np

from app.temporal_engine import (
    LEFT_ANKLE,
    LEFT_ELBOW,
    LEFT_HIP,
    LEFT_SHOULDER,
    LEFT_WRIST,
    NOSE,
    RIGHT_ANKLE,
    RIGHT_ELBOW,
    RIGHT_HIP,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
    PoseDetection,
    TemporalEventEngine,
)


def _make_pose(
    cx: float,
    shoulder_y: float,
    hip_y: float,
    ankle_y: float,
    wrist_offset_x: float = 0.06,
    wrist_y: float | None = None,
    lower_conf: float = 0.9,
    bbox_w: float = 0.14,
    bbox_h: float = 0.55,
    hip_x_offset: float = 0.0,
) -> PoseDetection:
    kps = np.zeros((17, 2), dtype=np.float32)
    confs = np.full(17, 0.9, dtype=np.float32)

    kps[NOSE] = [cx, max(0.02, shoulder_y - 0.06)]
    kps[LEFT_SHOULDER] = [cx - 0.04, shoulder_y]
    kps[RIGHT_SHOULDER] = [cx + 0.04, shoulder_y]
    kps[LEFT_ELBOW] = [cx - 0.05, (shoulder_y + hip_y) * 0.5]
    kps[RIGHT_ELBOW] = [cx + 0.05, (shoulder_y + hip_y) * 0.5]

    wy = wrist_y if wrist_y is not None else hip_y
    kps[LEFT_WRIST] = [cx - wrist_offset_x, wy]
    kps[RIGHT_WRIST] = [cx + wrist_offset_x, wy]

    kps[LEFT_HIP] = [cx + hip_x_offset - 0.03, hip_y]
    kps[RIGHT_HIP] = [cx + hip_x_offset + 0.03, hip_y]
    kps[13] = [cx + hip_x_offset - 0.03, (hip_y + ankle_y) * 0.5]
    kps[14] = [cx + hip_x_offset + 0.03, (hip_y + ankle_y) * 0.5]
    kps[LEFT_ANKLE] = [cx + hip_x_offset - 0.03, ankle_y]
    kps[RIGHT_ANKLE] = [cx + hip_x_offset + 0.03, ankle_y]

    for idx in (LEFT_HIP, RIGHT_HIP, 13, 14, LEFT_ANKLE, RIGHT_ANKLE):
        confs[idx] = lower_conf

    x1 = max(0.0, cx - bbox_w * 0.5)
    x2 = min(1.0, cx + bbox_w * 0.5)
    y1 = max(0.0, shoulder_y - 0.08)
    y2 = min(1.0, y1 + bbox_h)
    return PoseDetection(
        bbox_xyxy=np.array([x1, y1, x2, y2], dtype=np.float32),
        confidence=0.92,
        keypoints_xy=kps,
        keypoint_conf=confs,
    )


def test_confirmed_fall_at_12fps_and_30fps() -> None:
    """A rapid vertical drop followed by sustained horizontal posture triggers FALL."""
    for fps in (30, 12):
        engine = TemporalEventEngine(confirmation_window_s=0.8, event_cooldown_s=5.0)
        dt = 1.0 / fps
        t = 100.0
        confirmed_all = []

        # Upright standing for 0.3s
        for fid in range(1, int(0.3 * fps) + 1):
            t += dt
            pose = _make_pose(cx=0.5, shoulder_y=0.25, hip_y=0.50, ankle_y=0.80)
            _, evs = engine.process_frame("cam-0", fid, t, [pose])
            confirmed_all.extend(evs)

        # Rapid drop + horizontal posture sustained for 1.1s
        for step in range(1, int(1.1 * fps) + 1):
            t += dt
            fid = 100 + step
            pose = _make_pose(
                cx=0.5,
                shoulder_y=0.72,
                hip_y=0.75,
                ankle_y=0.78,
                hip_x_offset=0.22,
                bbox_w=0.45,
                bbox_h=0.18,
            )
            _, evs = engine.process_frame("cam-0", fid, t, [pose])
            confirmed_all.extend(evs)

        assert any(e.event_type == "FALL" for e in confirmed_all), f"Expected FALL at {fps} FPS"


def test_sitting_or_brief_bend_not_flagged_as_fall() -> None:
    """Sitting upright or briefly bending down must not trigger a FALL false positive."""
    engine = TemporalEventEngine(confirmation_window_s=0.8)
    dt = 1.0 / 15.0
    t = 200.0
    confirmed_all = []

    # Standing
    for fid in range(1, 6):
        t += dt
        pose = _make_pose(cx=0.5, shoulder_y=0.25, hip_y=0.50, ankle_y=0.80)
        _, evs = engine.process_frame("cam-0", fid, t, [pose])
        confirmed_all.extend(evs)

    # Sitting upright in a chair even with wide bbox (arms out / knees forward)
    for fid in range(6, 30):
        t += dt
        pose = _make_pose(
            cx=0.5,
            shoulder_y=0.48,
            hip_y=0.70,
            ankle_y=0.85,
            bbox_w=0.38,
            bbox_h=0.28,
        )
        _, evs = engine.process_frame("cam-0", fid, t, [pose])
        confirmed_all.extend(evs)

    assert confirmed_all == []


def test_aggression_vs_slow_hug() -> None:
    """High-acceleration close-contact struggle triggers AGGRESSION; slow hug does not."""
    # Case 1: Slow hug (close contact, low limb acceleration)
    engine_hug = TemporalEventEngine(confirmation_window_s=0.8)
    dt = 1.0 / 15.0
    t = 300.0
    hug_events = []
    for fid in range(1, 25):
        t += dt
        p1 = _make_pose(cx=0.46, shoulder_y=0.30, hip_y=0.55, ankle_y=0.85, wrist_offset_x=0.05)
        p2 = _make_pose(cx=0.54, shoulder_y=0.30, hip_y=0.55, ankle_y=0.85, wrist_offset_x=0.05)
        _, evs = engine_hug.process_frame("cam-0", fid, t, [p1, p2])
        hug_events.extend(evs)
    assert hug_events == []

    # Case 2: Struggle with rapid wrist acceleration in close proximity
    engine_fight = TemporalEventEngine(confirmation_window_s=0.8)
    t = 400.0
    fight_events = []
    for fid in range(1, 25):
        t += dt
        # Oscillating rapid strikes
        swing = 0.25 if fid % 2 == 0 else 0.02
        wy = 0.25 if fid % 2 == 0 else 0.55
        p1 = _make_pose(
            cx=0.47,
            shoulder_y=0.30,
            hip_y=0.55,
            ankle_y=0.85,
            wrist_offset_x=swing,
            wrist_y=wy,
        )
        p2 = _make_pose(cx=0.53, shoulder_y=0.30, hip_y=0.55, ankle_y=0.85, wrist_offset_x=0.05)
        _, evs = engine_fight.process_frame("cam-0", fid, t, [p1, p2])
        fight_events.extend(evs)

    assert any(e.event_type == "AGGRESSION" for e in fight_events)


def test_single_person_never_triggers_aggression() -> None:
    """Fast arm movements by a single person must never trigger AGGRESSION."""
    engine = TemporalEventEngine(confirmation_window_s=0.6)
    dt = 1.0 / 15.0
    t = 500.0
    events = []
    for fid in range(1, 30):
        t += dt
        swing = 0.28 if fid % 2 == 0 else 0.02
        wy = 0.22 if fid % 2 == 0 else 0.58
        p1 = _make_pose(
            cx=0.50,
            shoulder_y=0.30,
            hip_y=0.55,
            ankle_y=0.85,
            wrist_offset_x=swing,
            wrist_y=wy,
        )
        _, evs = engine.process_frame("cam-0", fid, t, [p1])
        events.extend(evs)

    assert not any(e.event_type == "AGGRESSION" for e in events)
