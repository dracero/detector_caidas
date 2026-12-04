"""Unit tests for dt-based TemporalEventEngine (30 FPS and 12 FPS), PoseEngine helpers, & config."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from app.config import Settings
from app.pose_engine import PoseEngine, _nms_detections, _resolve_model_resolution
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


def test_short_impulse_shove_with_recoil_and_brief_occlusion() -> None:
    """Brief ~0.4s two-handed shove + victim recoil survives 1-2 frame occlusion and triggers."""
    engine = TemporalEventEngine(confirmation_window_s=0.8)
    dt = 1.0 / 25.0
    t = 600.0
    events = []

    # Stand facing each other calmly for 0.4s
    for fid in range(1, 11):
        t += dt
        p1 = _make_pose(cx=0.42, shoulder_y=0.22, hip_y=0.48, ankle_y=0.76, wrist_offset_x=0.05)
        p2 = _make_pose(cx=0.58, shoulder_y=0.22, hip_y=0.48, ankle_y=0.76, wrist_offset_x=0.05)
        _, evs = engine.process_frame("cam-0", fid, t, [p1, p2])
        events.extend(evs)
    assert events == []

    # Rapid two-handed shove forward (6 frames = 0.24s) with wrist driving into victim's chest
    for step in range(1, 7):
        t += dt
        fid = 10 + step
        p1 = _make_pose(cx=0.43, shoulder_y=0.22, hip_y=0.48, ankle_y=0.76, wrist_offset_x=0.05)
        # Drive both wrists rapidly toward victim's upper chest (~2.4 body_heights/s)
        reach_x = 0.46 + step * 0.042
        reach_y = 0.48 - step * 0.035
        p1.keypoints_xy[RIGHT_WRIST] = [reach_x, reach_y]
        p1.keypoints_xy[LEFT_WRIST] = [reach_x - 0.02, reach_y + 0.02]
        p2_cx = 0.58 + step * 0.022
        p2 = _make_pose(cx=p2_cx, shoulder_y=0.22, hip_y=0.48, ankle_y=0.76, wrist_offset_x=0.05)
        # Simulate 1-frame occlusion drop of victim right mid-shove (step == 4)
        dets = [p1] if step == 4 else [p1, p2]
        _, evs = engine.process_frame("cam-0", fid, t, dets)
        events.extend(evs)

    # Victim recoils sharply backward over next 6 frames (0.24s)
    for step in range(1, 7):
        t += dt
        fid = 20 + step
        p1 = _make_pose(cx=0.42, shoulder_y=0.22, hip_y=0.48, ankle_y=0.76, wrist_offset_x=0.08)
        p2 = _make_pose(
            cx=0.68 + step * 0.035,
            shoulder_y=0.24,
            hip_y=0.50,
            ankle_y=0.76,
            wrist_offset_x=0.08,
        )
        _, evs = engine.process_frame("cam-0", fid, t, [p1, p2])
        events.extend(evs)

    assert any(e.event_type == "AGGRESSION" for e in events)
    assert engine.has_active_aggression_hint("cam-0", now_ts=t)


def test_duplicate_boxes_jitter_and_walking_crowd_no_false_positive() -> None:
    """Duplicate boxes, 25fps micro-jitter, L/R swaps, and walking crowds must not false-trigger."""
    engine = TemporalEventEngine(confirmation_window_s=0.8)
    dt = 1.0 / 25.0
    t = 700.0
    rng = np.random.default_rng(42)
    events = []

    for fid in range(1, 60):
        t += dt
        # Two pedestrians walking past each other slowly with realistic micro-jitter + L/R flip
        p1 = _make_pose(
            cx=0.30 + fid * 0.005,
            shoulder_y=0.28,
            hip_y=0.52,
            ankle_y=0.78,
            bbox_w=0.12,
            bbox_h=0.48,
        )
        p2 = _make_pose(
            cx=0.65 - fid * 0.005,
            shoulder_y=0.28,
            hip_y=0.52,
            ankle_y=0.78,
            bbox_w=0.12,
            bbox_h=0.48,
        )
        # Add realistic keypoint jitter + walking ankle swing
        p1.keypoints_xy += rng.normal(0.0, 0.004, size=p1.keypoints_xy.shape).astype(np.float32)
        p2.keypoints_xy += rng.normal(0.0, 0.004, size=p2.keypoints_xy.shape).astype(np.float32)
        p1.keypoints_xy[LEFT_ANKLE, 0] += 0.025 * np.sin(fid * 0.6)
        p1.keypoints_xy[RIGHT_ANKLE, 0] -= 0.025 * np.sin(fid * 0.6)
        # Periodic left/right wrist chirality flip on p2
        if fid % 5 == 0:
            lw = p2.keypoints_xy[LEFT_WRIST].copy()
            p2.keypoints_xy[LEFT_WRIST] = p2.keypoints_xy[RIGHT_WRIST]
            p2.keypoints_xy[RIGHT_WRIST] = lw

        # Also inject a nested duplicate upper-body box of p1 with lower confidence
        p1_dup = PoseDetection(
            bbox_xyxy=np.array(
                [p1.bbox_xyxy[0], p1.bbox_xyxy[1], p1.bbox_xyxy[2], p1.bbox_xyxy[1] + 0.28],
                dtype=np.float32,
            ),
            confidence=0.35,
            keypoints_xy=p1.keypoints_xy.copy(),
            keypoint_conf=p1.keypoint_conf.copy(),
        )

        _, evs = engine.process_frame("cam-0", fid, t, [p1, p1_dup, p2])
        events.extend(evs)

    assert events == []


def test_cropped_upright_portrait_not_flagged_as_fall() -> None:
    """An upright person whose legs are occluded (e.g. behind TV banner/desk) is NOT a fall."""
    engine = TemporalEventEngine(confirmation_window_s=0.8)
    dt = 1.0 / 25.0
    t = 800.0
    events = []

    for fid in range(1, 40):
        t += dt
        pose = _make_pose(
            cx=0.45,
            shoulder_y=0.67,
            hip_y=0.85,
            ankle_y=0.95,
            lower_conf=0.0,
            bbox_w=0.35,
            bbox_h=0.46,
        )
        # Close-up portrait bbox starts high (y1=0.29) with head visible near y=0.38
        pose.bbox_xyxy = np.array([0.28, 0.29, 0.63, 0.75], dtype=np.float32)
        pose.keypoints_xy[NOSE] = [0.45, 0.38]
        # Slight camera bob produces dy_dt > 0.25 on one frame
        if fid == 5:
            pose.keypoints_xy[LEFT_SHOULDER, 1] += 0.03
            pose.keypoints_xy[RIGHT_SHOULDER, 1] += 0.03
        _, evs = engine.process_frame("cam-0", fid, t, [pose])
        events.extend(evs)

    assert not any(e.event_type == "FALL" for e in events)


def test_pose_engine_nms_real_confidences_and_nan_safety() -> None:
    """PoseEngine extracts real KeyPoints confidences, filters background, and applies NMS."""
    assert _resolve_model_resolution(672, "cpu") == 672
    assert _resolve_model_resolution(680, "cpu") % 24 == 0
    assert _resolve_model_resolution(0, "cpu") == 576

    p_main = _make_pose(cx=0.50, shoulder_y=0.25, hip_y=0.50, ankle_y=0.80)
    p_main.confidence = 0.82
    p_dup_iou = _make_pose(cx=0.505, shoulder_y=0.25, hip_y=0.50, ankle_y=0.80)
    p_dup_iou.confidence = 0.45
    p_dup_nested = PoseDetection(
        bbox_xyxy=np.array(
            [p_main.bbox_xyxy[0], p_main.bbox_xyxy[1], p_main.bbox_xyxy[2], 0.50],
            dtype=np.float32,
        ),
        confidence=0.40,
        keypoints_xy=p_main.keypoints_xy.copy(),
        keypoint_conf=p_main.keypoint_conf.copy(),
    )
    p_other = _make_pose(cx=0.62, shoulder_y=0.28, hip_y=0.53, ankle_y=0.82)
    p_other.confidence = 0.68

    kept = _nms_detections([p_dup_iou, p_main, p_dup_nested, p_other], iou_threshold=0.65)
    assert len(kept) == 2
    assert kept[0].confidence == 0.82
    assert kept[1].confidence == 0.68

    # Verify PoseEngine.infer reads real keypoint/detection confidence & drops __background__
    fake_engine = object.__new__(PoseEngine)
    fake_engine.inference_size = 1280
    fake_engine.confidence_threshold = 0.25
    fake_engine.nms_iou_threshold = 0.65

    xy = np.full((2, 17, 2), 100.0, dtype=np.float32)
    kp_conf = np.full((2, 17), 0.77, dtype=np.float32)
    kp_conf[0, 0] = np.nan  # ensure NaN is sanitized to 0.0
    fake_out = SimpleNamespace(
        xy=xy,
        keypoint_confidence=kp_conf,
        detection_confidence=np.array([0.81, 0.90], dtype=np.float32),
        class_id=np.array([1, 0], dtype=int),  # legacy [0, 17]: 1=person, 0=__background__
        data={
            "xyxy": np.array([[50, 40, 200, 320], [50, 40, 200, 320]], dtype=np.float32),
            "class_name": np.array(["person", "__background__"], dtype=object),
        },
        __len__=lambda self=None: 2,
    )

    class _FakeKps:
        def __init__(self, ns: SimpleNamespace) -> None:
            self.__dict__.update(ns.__dict__)

        def __len__(self) -> int:
            return 2

    class _FakePredictor:
        def predict(self, _rgb, threshold=0.25, include_source_image=False):
            assert threshold == 0.25
            assert include_source_image is False
            return _FakeKps(fake_out)

    fake_engine._predictor = _FakePredictor()
    dets = fake_engine.infer(np.zeros((720, 1280, 3), dtype=np.uint8))
    assert len(dets) == 1
    assert np.isclose(dets[0].confidence, 0.81)
    assert np.all(np.isfinite(dets[0].keypoint_conf))
    assert dets[0].keypoint_conf[0] == 0.0
    assert np.isclose(dets[0].keypoint_conf[5], 0.77)


def test_config_rtx3060_defaults_and_anchored_env_file() -> None:
    """Verify RTX 3060 defaults and anchored backend/.env lookup."""
    cfg = Settings(typesafe_api_key="")
    assert cfg.inference_size == 1280
    assert cfg.model_resolution == 0
    assert cfg.use_fp16 is True
    assert cfg.nms_iou_threshold == 0.65
    assert cfg.confidence_threshold == 0.25
    assert cfg.jev_aggression_threshold == 0.72
    assert cfg.jev_high_conf_aggression_threshold == 0.85
    assert cfg.local_vision_enabled is True
    assert cfg.local_vision_model == ""

    env_files = Settings.model_config["env_file"]
    expected_abs = str(Path(__file__).resolve().parent.parent / ".env")
    assert expected_abs in env_files


def test_chyron_occluded_standing_and_distant_pedestrians_no_false_positives() -> None:
    """Lower-third banner occlusion & distant background walkers must not false-trigger."""
    engine = TemporalEventEngine(confirmation_window_s=0.8)
    dt = 1.0 / 25.0
    t = 900.0
    events = []

    for fid in range(1, 50):
        t += dt
        # Standing person occluded below y=0.75 by TV chyron (narrow vertical box)
        chyron_person = _make_pose(
            cx=0.20,
            shoulder_y=0.66,
            hip_y=0.84,
            ankle_y=0.95,
            lower_conf=0.0,
            bbox_w=0.11,
            bbox_h=0.23,
        )
        chyron_person.bbox_xyxy = np.array([0.14, 0.52, 0.25, 0.75], dtype=np.float32)
        chyron_person.keypoints_xy[NOSE] = [0.20, 0.56]
        if fid == 4:
            chyron_person.keypoints_xy[LEFT_SHOULDER, 1] += 0.02
            chyron_person.keypoints_xy[RIGHT_SHOULDER, 1] += 0.02

        # Two distant background pedestrians (body_scale < 0.20) passing each other
        bg1 = _make_pose(
            cx=0.50 + fid * 0.002,
            shoulder_y=0.31,
            hip_y=0.38,
            ankle_y=0.45,
            wrist_offset_x=0.04 if fid % 2 == 0 else 0.01,
            bbox_w=0.05,
            bbox_h=0.16,
        )
        bg2 = _make_pose(
            cx=0.56 - fid * 0.002,
            shoulder_y=0.31,
            hip_y=0.38,
            ankle_y=0.45,
            wrist_offset_x=0.04 if fid % 2 == 1 else 0.01,
            bbox_w=0.05,
            bbox_h=0.16,
        )

        _, evs = engine.process_frame("cam-0", fid, t, [chyron_person, bg1, bg2])
        events.extend(evs)

    assert events == []
