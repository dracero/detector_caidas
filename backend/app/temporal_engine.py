"""Multi-person tracking and dt-based temporal fall/aggression detection."""

from __future__ import annotations

import math
import uuid
from collections import deque
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from app.storage import EventType

# COCO 17-keypoint indices
NOSE = 0
LEFT_EYE = 1
RIGHT_EYE = 2
LEFT_SHOULDER = 5
RIGHT_SHOULDER = 6
LEFT_ELBOW = 7
RIGHT_ELBOW = 8
LEFT_WRIST = 9
RIGHT_WRIST = 10
LEFT_HIP = 11
RIGHT_HIP = 12
LEFT_ANKLE = 15
RIGHT_ANKLE = 16

HEAD_INDICES = (NOSE, LEFT_EYE, RIGHT_EYE)
SHOULDER_INDICES = (LEFT_SHOULDER, RIGHT_SHOULDER)
HIP_INDICES = (LEFT_HIP, RIGHT_HIP)
UPPER_LIMB_INDICES = (LEFT_ELBOW, RIGHT_ELBOW, LEFT_WRIST, RIGHT_WRIST)
LOWER_LIMB_INDICES = (LEFT_ANKLE, RIGHT_ANKLE)
LIMB_INDICES = (LEFT_ELBOW, RIGHT_ELBOW, LEFT_WRIST, RIGHT_WRIST, LEFT_ANKLE, RIGHT_ANKLE)
LOWER_BODY_INDICES = (LEFT_HIP, RIGHT_HIP, 13, 14, LEFT_ANKLE, RIGHT_ANKLE)

_DEDUPE_IOU_THRESHOLD = 0.65
_CANDIDATE_GRACE_S = 0.65
_TRACK_OCCLUSION_GRACE_S = 0.45


@dataclass(slots=True)
class PoseDetection:
    """Single-person pose output in normalized [0, 1] image coordinates."""

    bbox_xyxy: np.ndarray  # shape (4,) normalized [x1, y1, x2, y2]
    confidence: float
    keypoints_xy: np.ndarray  # shape (17, 2) normalized
    keypoint_conf: np.ndarray  # shape (17,) in [0, 1]


@dataclass(slots=True)
class TrackSample:
    """Kinematics snapshot for a tracked person at a specific timestamp."""

    frame_id: int
    timestamp: float
    bbox_xyxy: np.ndarray
    keypoints_xy: np.ndarray
    keypoint_conf: np.ndarray
    shoulder_mid: np.ndarray | None
    hip_mid: np.ndarray | None
    head_pos: np.ndarray | None
    torso_angle_deg: float | None
    aspect_ratio: float
    shoulder_width: float
    confidence: float = 1.0
    visible_kps: int = 17
    body_scale: float = 0.3
    center_xy: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=np.float32))
    center_vel: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=np.float32))
    center_step: float = 0.0
    dy_dt: float = 0.0
    limb_speed: float = 0.0
    limb_accel: float = 0.0
    prev_keypoints_xy: np.ndarray | None = None
    joint_inst_speed: dict[int, float] = field(default_factory=dict)
    joint_ema_speed: dict[int, float] = field(default_factory=dict)
    joint_ema_vel: dict[int, np.ndarray] = field(default_factory=dict)


@dataclass(slots=True)
class CandidateWindow:
    """Tracks an unconfirmed event candidate across the confirmation window."""

    start_ts: float
    peak_frame_id: int
    peak_ts: float
    max_confidence: float
    active_hits: int = 1
    last_seen_ts: float = 0.0
    last_hit_ts: float = 0.0
    directed_hits: int = 0
    peak_strike_speed: float = 0.0
    recoil_observed: bool = False


@dataclass(slots=True)
class ConfirmedEvent:
    """Confirmed event ready for persistence and WebSocket broadcast."""

    event_id: str
    camera_id: str
    event_type: EventType
    timestamp: float
    peak_frame_id: int
    confidence: float


@dataclass
class _TrackEntry:
    track_id: int
    bbox_xyxy: np.ndarray
    last_ts: float
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=np.float32))
    anchor: np.ndarray | None = None


def _bbox_center(box: np.ndarray) -> np.ndarray:
    return np.array(
        [(float(box[0]) + float(box[2])) * 0.5, (float(box[1]) + float(box[3])) * 0.5],
        dtype=np.float32,
    )


def _bbox_iou(a: np.ndarray, b: np.ndarray) -> float:
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    area_a = max(1e-6, float((a[2] - a[0]) * (a[3] - a[1])))
    area_b = max(1e-6, float((b[2] - b[0]) * (b[3] - b[1])))
    return inter / (area_a + area_b - inter)


def _bbox_iom(a: np.ndarray, b: np.ndarray) -> float:
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    area_a = max(1e-6, float((a[2] - a[0]) * (a[3] - a[1])))
    area_b = max(1e-6, float((b[2] - b[0]) * (b[3] - b[1])))
    return inter / min(area_a, area_b)


def _bbox_edge_gap(a: np.ndarray, b: np.ndarray) -> float:
    gx = max(0.0, max(float(a[0]) - float(b[2]), float(b[0]) - float(a[2])))
    gy = max(0.0, max(float(a[1]) - float(b[3]), float(b[1]) - float(a[3])))
    return math.hypot(gx, gy)


def _point_to_box_dist(pt: np.ndarray, box: np.ndarray) -> float:
    px, py = float(pt[0]), float(pt[1])
    dx = max(float(box[0]) - px, 0.0, px - float(box[2]))
    dy = max(float(box[1]) - py, 0.0, py - float(box[3]))
    return math.hypot(dx, dy)


def _is_nested_duplicate(cand: PoseDetection, kept: PoseDetection) -> bool:
    if _bbox_iom(cand.bbox_xyxy, kept.bbox_xyxy) < 0.80:
        return False
    if int(np.sum(cand.keypoint_conf >= 0.30)) < 3:
        return True
    dists: list[float] = []
    for idx in (0, 1, 2, 3, 4, 5, 6):
        if cand.keypoint_conf[idx] >= 0.30 and kept.keypoint_conf[idx] >= 0.30:
            dists.append(float(np.linalg.norm(cand.keypoints_xy[idx] - kept.keypoints_xy[idx])))
    if not dists:
        return False
    ref_h = max(
        float(kept.bbox_xyxy[3] - kept.bbox_xyxy[1]),
        float(cand.bbox_xyxy[3] - cand.bbox_xyxy[1]),
        0.08,
    )
    return float(np.mean(dists)) <= 0.09 * ref_h


def _dedupe_detections(
    detections: list[PoseDetection],
    iou_threshold: float = _DEDUPE_IOU_THRESHOLD,
) -> list[PoseDetection]:
    """Defensive deduplication suppressing IoU duplicates and nested sub-box fragments."""
    if len(detections) <= 1:
        return detections
    ordered = sorted(
        detections,
        key=lambda d: (d.confidence, float(np.mean(d.keypoint_conf))),
        reverse=True,
    )
    kept: list[PoseDetection] = []
    for det in ordered:
        if all(
            _bbox_iou(det.bbox_xyxy, prev.bbox_xyxy) < iou_threshold
            and not _is_nested_duplicate(det, prev)
            for prev in kept
        ):
            kept.append(det)
    return kept


class _IoUTracker:
    """Two-stage Hungarian IoU + velocity-predicted centroid + anchor multi-person tracker."""

    def __init__(self, max_age_s: float = 1.5, min_iou_or_dist_score: float = 0.22) -> None:
        self._max_age_s = max_age_s
        self._min_score = min_iou_or_dist_score
        self._next_id = 1
        self._active: list[_TrackEntry] = []

    @staticmethod
    def _predict_box(trk: _TrackEntry, timestamp: float) -> np.ndarray:
        dt = max(0.0, min(0.30, timestamp - trk.last_ts))
        shift = trk.velocity * dt
        pred = trk.bbox_xyxy.copy()
        pred[0] += shift[0]
        pred[2] += shift[0]
        pred[1] += shift[1]
        pred[3] += shift[1]
        return np.clip(pred, 0.0, 1.0)

    def _match_stage(
        self,
        trk_indices: list[int],
        det_indices: list[int],
        boxes: np.ndarray,
        anchors: list[np.ndarray | None],
        timestamp: float,
        min_score: float,
    ) -> dict[int, int]:
        if not trk_indices or not det_indices:
            return {}

        cost = np.ones((len(trk_indices), len(det_indices)), dtype=np.float32)
        for ri, ti in enumerate(trk_indices):
            trk = self._active[ti]
            pred_box = self._predict_box(trk, timestamp)
            tc = _bbox_center(pred_box)
            trk_scale = max(0.08, float(pred_box[3] - pred_box[1]))
            for ci, di in enumerate(det_indices):
                box = boxes[di]
                iou = _bbox_iou(pred_box, box)
                dc = _bbox_center(box)
                det_scale = max(0.08, float(box[3] - box[1]))
                ref_scale = max(trk_scale, det_scale)
                dist_norm = float(np.linalg.norm(tc - dc)) / max(ref_scale, 0.22)
                dist_sim = max(0.0, 1.0 - dist_norm * 0.85)

                anc_sim = dist_sim
                det_anc = anchors[di]
                if trk.anchor is not None and det_anc is not None:
                    dt_clamped = max(0.0, min(0.30, timestamp - trk.last_ts))
                    pred_anc = trk.anchor + trk.velocity * dt_clamped
                    anc_dist = float(np.linalg.norm(pred_anc - det_anc)) / max(ref_scale, 0.22)
                    anc_sim = max(0.0, 1.0 - anc_dist * 0.90)

                sim = 0.50 * iou + 0.35 * dist_sim + 0.15 * anc_sim
                cost[ri, ci] = 1.0 - sim

        row_ind, col_ind = linear_sum_assignment(cost)
        matched: dict[int, int] = {}
        for r, c in zip(row_ind, col_ind, strict=True):
            sim = 1.0 - float(cost[r, c])
            if sim >= min_score:
                matched[det_indices[c]] = trk_indices[r]
        return matched

    def update(
        self,
        boxes: np.ndarray,
        timestamp: float,
        confidences: list[float] | None = None,
        anchors: list[np.ndarray | None] | None = None,
    ) -> list[int]:
        self._active = [t for t in self._active if (timestamp - t.last_ts) <= self._max_age_s]
        n_det = len(boxes)
        if n_det == 0:
            return []

        if anchors is None:
            anchors = [None] * n_det
        if confidences is None:
            confidences = [1.0] * n_det

        if not self._active:
            assigned = []
            for di, box in enumerate(boxes):
                tid = self._next_id
                self._next_id += 1
                self._active.append(
                    _TrackEntry(tid, box.copy(), timestamp, anchor=anchors[di])
                )
                assigned.append(tid)
            return assigned

        # Stage 1: high-confidence detections against all active tracks
        high_dets = [i for i in range(n_det) if confidences[i] >= 0.35]
        low_dets = [i for i in range(n_det) if confidences[i] < 0.35]
        if not high_dets:
            high_dets, low_dets = low_dets, []

        all_trks = list(range(len(self._active)))
        matched_det_to_trk = self._match_stage(
            all_trks, high_dets, boxes, anchors, timestamp, self._min_score
        )

        # Stage 2: low-confidence detections against recently-seen unmatched tracks
        matched_trks = set(matched_det_to_trk.values())
        if low_dets:
            unmatched_recent_trks = [
                ti
                for ti in all_trks
                if ti not in matched_trks and (timestamp - self._active[ti].last_ts) <= 0.65
            ]
            stage2 = self._match_stage(
                unmatched_recent_trks, low_dets, boxes, anchors, timestamp, min_score=0.18
            )
            matched_det_to_trk.update(stage2)

        det_to_tid: dict[int, int] = {}
        for di, ti in matched_det_to_trk.items():
            trk = self._active[ti]
            old_c = _bbox_center(trk.bbox_xyxy)
            new_c = _bbox_center(boxes[di])
            dt = max(1e-3, timestamp - trk.last_ts)
            if dt <= 0.45:
                inst_vel = np.clip((new_c - old_c) / dt, -2.5, 2.5)
                trk.velocity = 0.55 * inst_vel + 0.45 * trk.velocity
            else:
                trk.velocity = np.zeros(2, dtype=np.float32)
            trk.bbox_xyxy = boxes[di].copy()
            trk.last_ts = timestamp
            if anchors[di] is not None:
                trk.anchor = anchors[di]
            det_to_tid[di] = trk.track_id

        assigned_ids: list[int] = []
        for di in range(n_det):
            if di in det_to_tid:
                assigned_ids.append(det_to_tid[di])
            else:
                tid = self._next_id
                self._next_id += 1
                self._active.append(
                    _TrackEntry(tid, boxes[di].copy(), timestamp, anchor=anchors[di])
                )
                assigned_ids.append(tid)
        return assigned_ids


@dataclass
class _CameraState:
    tracker: _IoUTracker = field(default_factory=_IoUTracker)
    tracks: dict[int, deque[TrackSample]] = field(default_factory=dict)
    fall_candidates: dict[int, CandidateWindow] = field(default_factory=dict)
    aggression_candidates: dict[tuple[int, int], CandidateWindow] = field(default_factory=dict)
    last_event_ts: dict[str, float] = field(default_factory=dict)
    last_aggression_hint_ts: float = 0.0
    aggression_activity: float = 0.0


def _visible_mean(
    keypoints_xy: np.ndarray,
    keypoint_conf: np.ndarray,
    indices: tuple[int, ...],
    min_conf: float = 0.3,
) -> np.ndarray | None:
    pts = [keypoints_xy[i] for i in indices if keypoint_conf[i] >= min_conf]
    if not pts:
        return None
    return np.mean(pts, axis=0)


def _torso_angle_from_vertical(
    shoulder_mid: np.ndarray | None,
    hip_mid: np.ndarray | None,
) -> float | None:
    if shoulder_mid is None or hip_mid is None:
        return None
    dx = float(shoulder_mid[0] - hip_mid[0])
    dy = float(hip_mid[1] - shoulder_mid[1])  # positive when upright (hip below shoulder)
    norm = math.hypot(dx, dy)
    if norm < 1e-5:
        return None
    cos_val = max(-1.0, min(1.0, dy / norm))
    return math.degrees(math.acos(cos_val))


class TemporalEventEngine:
    """Per-camera tracker and dt-based fall/aggression confirmation engine."""

    def __init__(
        self,
        confirmation_window_s: float = 0.8,
        fall_dy_dt_threshold: float = 0.25,
        fall_torso_angle_deg: float = 58.0,
        aggression_proximity_ratio: float = 2.0,
        aggression_limb_accel_threshold: float = 1.8,
        event_cooldown_s: float = 4.0,
        history_window_s: float = 4.0,
    ) -> None:
        self.confirmation_window_s = confirmation_window_s
        self.fall_dy_dt_threshold = fall_dy_dt_threshold
        self.fall_torso_angle_deg = fall_torso_angle_deg
        self.aggression_proximity_ratio = aggression_proximity_ratio
        self.aggression_limb_accel_threshold = aggression_limb_accel_threshold
        self.event_cooldown_s = event_cooldown_s
        self.history_window_s = history_window_s
        self._cameras: dict[str, _CameraState] = {}

    def reset_camera(self, camera_id: str) -> None:
        """Clear tracking and candidate state when switching video sources."""
        self._cameras.pop(camera_id, None)

    def has_active_aggression_hint(
        self,
        camera_id: str,
        now_ts: float | None = None,
        window_s: float = 1.5,
    ) -> bool:
        """Return True if kinematic aggression activity was recently observed on camera_id."""
        state = self._cameras.get(camera_id)
        if state is None:
            return False
        if state.aggression_candidates:
            return True
        if now_ts is None:
            return state.aggression_activity >= 0.5
        return (now_ts - state.last_aggression_hint_ts) <= window_s

    def get_aggression_activity(self, camera_id: str) -> float:
        """Return latest normalized [0, 1] kinematic aggression activity score."""
        state = self._cameras.get(camera_id)
        return float(state.aggression_activity) if state is not None else 0.0

    def process_frame(
        self,
        camera_id: str,
        frame_id: int,
        timestamp: float,
        detections: list[PoseDetection],
    ) -> tuple[list[tuple[int, PoseDetection]], list[ConfirmedEvent]]:
        """Update tracks for camera_id and return (tracked_poses, confirmed_events)."""
        state = self._cameras.setdefault(camera_id, _CameraState())
        if not detections:
            state.aggression_activity *= 0.85
            self._expire_aggression_candidates(state, timestamp)
            self._prune_stale(state, timestamp)
            return [], []

        clean_dets = _dedupe_detections(detections)
        xyxy = np.array([d.bbox_xyxy for d in clean_dets], dtype=np.float32)
        confs = [float(d.confidence) for d in clean_dets]
        anchors: list[np.ndarray | None] = []
        for d in clean_dets:
            sh = _visible_mean(d.keypoints_xy, d.keypoint_conf, SHOULDER_INDICES)
            head = _visible_mean(d.keypoints_xy, d.keypoint_conf, HEAD_INDICES)
            anchors.append(sh if sh is not None else head)
        track_ids = state.tracker.update(xyxy, timestamp, confidences=confs, anchors=anchors)

        tracked_poses: list[tuple[int, PoseDetection]] = []
        active_ids: set[int] = set()

        for tid, det in zip(track_ids, clean_dets, strict=True):
            tracked_poses.append((tid, det))
            active_ids.add(tid)
            self._append_sample(state, tid, frame_id, timestamp, det)

        # Detect camera cuts / whip pans where multiple active tracks jump simultaneously
        scene_cut = False
        if len(active_ids) >= 2:
            big_jumps = sum(
                1
                for tid in active_ids
                if state.tracks[tid][-1].center_step >= 0.14
            )
            scene_cut = big_jumps >= max(2, int(len(active_ids) * 0.6))

        confirmed: list[ConfirmedEvent] = []
        confirmed.extend(self._evaluate_falls(camera_id, state, active_ids, timestamp))

        # Include tracks seen within short occlusion grace so 1-frame drops keep candidates alive
        recent_ids = {
            tid
            for tid, hist in state.tracks.items()
            if hist and (timestamp - hist[-1].timestamp) <= _TRACK_OCCLUSION_GRACE_S
        }
        eval_ids = active_ids | recent_ids

        if len(eval_ids) >= 2 and len(clean_dets) >= 1 and not scene_cut:
            confirmed.extend(
                self._evaluate_aggression(camera_id, state, active_ids, eval_ids, timestamp)
            )
        else:
            state.aggression_activity *= 0.85
            if scene_cut:
                state.aggression_candidates.clear()
            else:
                self._expire_aggression_candidates(state, timestamp)

        self._prune_stale(state, timestamp)
        return tracked_poses, confirmed

    @staticmethod
    def _match_detection(target_box: np.ndarray, boxes: np.ndarray) -> int:
        tc = (target_box[:2] + target_box[2:]) * 0.5
        bc = (boxes[:, :2] + boxes[:, 2:]) * 0.5
        dists = np.linalg.norm(bc - tc, axis=1)
        return int(np.argmin(dists))

    def _append_sample(
        self,
        state: _CameraState,
        tid: int,
        frame_id: int,
        timestamp: float,
        det: PoseDetection,
    ) -> None:
        hist = state.tracks.setdefault(tid, deque())
        shoulder_mid = _visible_mean(det.keypoints_xy, det.keypoint_conf, SHOULDER_INDICES)
        hip_mid = _visible_mean(det.keypoints_xy, det.keypoint_conf, HIP_INDICES)
        head_pos = _visible_mean(det.keypoints_xy, det.keypoint_conf, HEAD_INDICES)
        torso_angle = _torso_angle_from_vertical(shoulder_mid, hip_mid)

        w = max(1e-4, float(det.bbox_xyxy[2] - det.bbox_xyxy[0]))
        h = max(1e-4, float(det.bbox_xyxy[3] - det.bbox_xyxy[1]))
        aspect_ratio = w / h
        center_xy = _bbox_center(det.bbox_xyxy)
        body_scale = max(h, w * 1.1, 0.08)
        visible_kps = int(np.sum(det.keypoint_conf >= 0.30))

        if (
            det.keypoint_conf[LEFT_SHOULDER] >= 0.3
            and det.keypoint_conf[RIGHT_SHOULDER] >= 0.3
        ):
            sw = float(
                np.linalg.norm(
                    det.keypoints_xy[LEFT_SHOULDER] - det.keypoints_xy[RIGHT_SHOULDER]
                )
            )
            shoulder_width = max(sw, 0.04)
        else:
            shoulder_width = max(w * 0.55, 0.04)

        dy_dt = 0.0
        limb_speed = 0.0
        limb_accel = 0.0
        center_step = 0.0
        center_vel = np.zeros(2, dtype=np.float32)
        joint_inst_speed: dict[int, float] = {}
        joint_ema_speed: dict[int, float] = {}
        joint_ema_vel: dict[int, np.ndarray] = {}

        if hist:
            prev = hist[-1]
            dt = max(1e-3, timestamp - prev.timestamp)
            center_step = float(np.linalg.norm(center_xy - prev.center_xy))

            curr_anchor = shoulder_mid if shoulder_mid is not None else head_pos
            prev_anchor = prev.shoulder_mid if prev.shoulder_mid is not None else prev.head_pos
            if curr_anchor is not None and prev_anchor is not None:
                dy_dt = float(curr_anchor[1] - prev_anchor[1]) / dt

            # Body-center EMA velocity (used for relative pair recoil/separation)
            if dt <= 0.45:
                raw_cvel = np.clip((center_xy - prev.center_xy) / dt, -2.5, 2.5)
                c_alpha = min(1.0, dt / 0.12)
                center_vel = (c_alpha * raw_cvel + (1.0 - c_alpha) * prev.center_vel).astype(
                    np.float32
                )

            # Anchor delta cancels handheld camera shake & whole-body walking translation
            if curr_anchor is not None and prev_anchor is not None:
                anchor_delta = curr_anchor - prev_anchor
            else:
                anchor_delta = center_xy - prev.center_xy

            ref_scale = max(body_scale, prev.body_scale, 0.08)
            v_alpha = min(1.0, dt / 0.08)
            accels: list[float] = []

            # Reject implausible single-frame keypoint teleports/flips at high FPS (>=20fps)
            max_plausible_step = 0.42 if dt <= 0.055 else 1.2

            # Detect left/right keypoint chirality swaps (common when people turn in profile/back)
            swapped_joints: set[int] = set()
            for j_left, j_right in (
                (LEFT_ELBOW, RIGHT_ELBOW),
                (LEFT_WRIST, RIGHT_WRIST),
                (LEFT_ANKLE, RIGHT_ANKLE),
            ):
                if (
                    det.keypoint_conf[j_left] >= 0.30
                    and det.keypoint_conf[j_right] >= 0.30
                    and prev.keypoint_conf[j_left] >= 0.30
                    and prev.keypoint_conf[j_right] >= 0.30
                ):
                    d_direct = float(
                        np.linalg.norm(det.keypoints_xy[j_left] - prev.keypoints_xy[j_left])
                        + np.linalg.norm(det.keypoints_xy[j_right] - prev.keypoints_xy[j_right])
                    )
                    d_cross = float(
                        np.linalg.norm(det.keypoints_xy[j_left] - prev.keypoints_xy[j_right])
                        + np.linalg.norm(det.keypoints_xy[j_right] - prev.keypoints_xy[j_left])
                    )
                    if d_direct > 0.06 * ref_scale and d_cross < 0.78 * d_direct:
                        swapped_joints.add(j_left)
                        swapped_joints.add(j_right)

            for idx in LIMB_INDICES:
                prev_ema_s = prev.joint_ema_speed.get(idx, 0.0)
                prev_ema_v = prev.joint_ema_vel.get(idx, np.zeros(2, dtype=np.float32))
                if (
                    idx not in swapped_joints
                    and dt <= 0.35
                    and det.keypoint_conf[idx] >= 0.32
                    and prev.keypoint_conf[idx] >= 0.32
                ):
                    raw_disp = det.keypoints_xy[idx] - prev.keypoints_xy[idx]
                    rel_disp = raw_disp - anchor_delta
                    rel_norm = float(np.linalg.norm(rel_disp)) / ref_scale
                    # Deadzone filters 25-30 FPS keypoint jitter; upper cap drops single-frame jumps
                    if rel_norm < 0.035 or rel_norm > max_plausible_step:
                        inst_speed = 0.0
                        inst_vel = np.zeros(2, dtype=np.float32)
                    else:
                        inst_speed = min(14.0, rel_norm / dt)
                        inst_vel = np.clip((rel_disp / ref_scale) / dt, -14.0, 14.0).astype(
                            np.float32
                        )
                    ema_s = v_alpha * inst_speed + (1.0 - v_alpha) * prev_ema_s
                    ema_v = (v_alpha * inst_vel + (1.0 - v_alpha) * prev_ema_v).astype(np.float32)
                    joint_inst_speed[idx] = inst_speed
                    joint_ema_speed[idx] = ema_s
                    joint_ema_vel[idx] = ema_v
                    if inst_speed > 0.0:
                        accels.append(abs(ema_s - prev_ema_s) / max(dt, 0.08))
                else:
                    joint_inst_speed[idx] = 0.0
                    joint_ema_speed[idx] = prev_ema_s * 0.5
                    joint_ema_vel[idx] = (prev_ema_v * 0.5).astype(np.float32)

            if joint_ema_speed:
                limb_speed = max(joint_ema_speed.values())
            if accels:
                limb_accel = max(accels)

        sample = TrackSample(
            frame_id=frame_id,
            timestamp=timestamp,
            bbox_xyxy=det.bbox_xyxy,
            keypoints_xy=det.keypoints_xy,
            keypoint_conf=det.keypoint_conf,
            shoulder_mid=shoulder_mid,
            hip_mid=hip_mid,
            head_pos=head_pos,
            torso_angle_deg=torso_angle,
            aspect_ratio=aspect_ratio,
            shoulder_width=shoulder_width,
            confidence=float(det.confidence),
            visible_kps=visible_kps,
            body_scale=body_scale,
            center_xy=center_xy,
            center_vel=center_vel,
            center_step=center_step,
            dy_dt=dy_dt,
            limb_speed=limb_speed,
            limb_accel=limb_accel,
            prev_keypoints_xy=hist[-1].keypoints_xy if hist else None,
            joint_inst_speed=joint_inst_speed,
            joint_ema_speed=joint_ema_speed,
            joint_ema_vel=joint_ema_vel,
        )
        hist.append(sample)
        while hist and (timestamp - hist[0].timestamp) > self.history_window_s:
            hist.popleft()

    def _evaluate_falls(
        self,
        camera_id: str,
        state: _CameraState,
        active_ids: set[int],
        timestamp: float,
    ) -> list[ConfirmedEvent]:
        events: list[ConfirmedEvent] = []
        cooldown_ts = state.last_event_ts.get("FALL", 0.0)
        if (timestamp - cooldown_ts) < self.event_cooldown_s:
            return events

        for tid in active_ids:
            hist = state.tracks.get(tid)
            if not hist or len(hist) < 2:
                continue
            curr = hist[-1]

            # If torso is clearly upright (< 48 deg), sitting/crouching must NOT trigger a fall
            upright_torso = curr.torso_angle_deg is not None and curr.torso_angle_deg < 48.0
            is_torso_horizontal = (
                curr.torso_angle_deg is not None
                and curr.torso_angle_deg >= self.fall_torso_angle_deg
            )
            # Only use aspect_ratio when torso angle is unavailable AND body isn't a close-up
            # cropped upper body standing in the upper half of the frame
            is_low_enough = (
                (curr.shoulder_mid is not None and curr.shoulder_mid[1] >= 0.45)
                or float(curr.bbox_xyxy[1]) >= 0.35
            )
            is_horizontal = is_torso_horizontal or (
                curr.torso_angle_deg is None and curr.aspect_ratio >= 1.25 and is_low_enough
            )
            lower_conf = float(np.mean([curr.keypoint_conf[i] for i in LOWER_BODY_INDICES]))
            # Require head & bbox top to also be low so cropped upright portraits (e.g. TV banners)
            # do not trigger occluded-floor falls
            head_low = curr.head_pos is None or curr.head_pos[1] >= 0.52
            anchor_ys = [
                float(s.shoulder_mid[1]) if s.shoulder_mid is not None else float(s.head_pos[1])
                for s in hist
                if s.shoulder_mid is not None or s.head_pos is not None
            ]
            drop_hits = sum(1 for s in hist if s.dy_dt >= self.fall_dy_dt_threshold)
            net_drop = (anchor_ys[-1] - min(anchor_ys)) if len(anchor_ys) >= 2 else 0.0
            recent_rapid_drop = drop_hits >= 2 or (drop_hits >= 1 and net_drop >= 0.08)
            is_occluded_low = (
                not upright_torso
                and lower_conf < 0.35
                and curr.shoulder_mid is not None
                and curr.shoulder_mid[1] >= 0.65
                and head_low
                and float(curr.bbox_xyxy[1]) >= 0.42
                and (curr.aspect_ratio >= 0.85 or float(curr.bbox_xyxy[3]) >= 0.82)
            )
            low_floor_lying = (
                is_torso_horizontal
                and curr.torso_angle_deg is not None
                and curr.torso_angle_deg >= 65.0
                and curr.shoulder_mid is not None
                and curr.shoulder_mid[1] >= 0.58
            )

            fall_posture = (not upright_torso) and (is_horizontal or is_occluded_low)
            cand = state.fall_candidates.get(tid)

            if cand is None:
                if (recent_rapid_drop and fall_posture) or low_floor_lying:
                    state.fall_candidates[tid] = CandidateWindow(
                        start_ts=timestamp,
                        peak_frame_id=curr.frame_id,
                        peak_ts=timestamp,
                        max_confidence=0.82 if is_torso_horizontal else 0.72,
                        last_seen_ts=timestamp,
                        last_hit_ts=timestamp,
                    )
            else:
                if fall_posture:
                    cand.active_hits += 1
                    cand.last_seen_ts = timestamp
                    if (timestamp - cand.start_ts) >= self.confirmation_window_s:
                        state.fall_candidates.pop(tid, None)
                        state.last_event_ts["FALL"] = timestamp
                        events.append(
                            ConfirmedEvent(
                                event_id=str(uuid.uuid4()),
                                camera_id=camera_id,
                                event_type="FALL",
                                timestamp=timestamp,
                                peak_frame_id=cand.peak_frame_id,
                                confidence=cand.max_confidence,
                            )
                        )
                        break
                else:
                    # Person stood back up / sat upright -> discard false positive
                    state.fall_candidates.pop(tid, None)

        return events

    def _expire_aggression_candidates(self, state: _CameraState, timestamp: float) -> None:
        expired = [
            pair
            for pair, cand in state.aggression_candidates.items()
            if (timestamp - cand.last_seen_ts) > _CANDIDATE_GRACE_S
        ]
        for pair in expired:
            state.aggression_candidates.pop(pair, None)

    @staticmethod
    def _is_valid_person_sample(sample: TrackSample) -> bool:
        """Filter tiny background blobs / partial fragments from aggression pairing."""
        if sample.body_scale < 0.20:
            return False
        if sample.visible_kps < 5:
            return False
        return sample.confidence >= 0.35 or sample.visible_kps >= 6

    def _evaluate_aggression(
        self,
        camera_id: str,
        state: _CameraState,
        active_ids: set[int],
        eval_ids: set[int],
        timestamp: float,
    ) -> list[ConfirmedEvent]:
        events: list[ConfirmedEvent] = []
        cooldown_ts = state.last_event_ts.get("AGGRESSION", 0.0)
        in_cooldown = (timestamp - cooldown_ts) < self.event_cooldown_s

        sorted_ids = sorted(eval_ids)
        frame_peak_activity = 0.0

        for idx_a in range(len(sorted_ids)):
            for idx_b in range(idx_a + 1, len(sorted_ids)):
                id_a, id_b = sorted_ids[idx_a], sorted_ids[idx_b]
                hist_a = state.tracks.get(id_a)
                hist_b = state.tracks.get(id_b)
                if not hist_a or not hist_b:
                    continue

                sa, sb = hist_a[-1], hist_b[-1]
                if not (self._is_valid_person_sample(sa) and self._is_valid_person_sample(sb)):
                    continue

                a_fresh = id_a in active_ids
                b_fresh = id_b in active_ids
                if not (a_fresh or b_fresh):
                    continue

                pair = (id_a, id_b)
                cand = state.aggression_candidates.get(pair)

                ref_height = max(sa.body_scale, sb.body_scale, 0.08)
                # Reject distant background pairs and vastly mismatched depths
                min_height = min(sa.body_scale, sb.body_scale)
                if min_height < 0.20 or ref_height < 0.22 or min_height < 0.42 * ref_height:
                    continue

                ref_width = max(sa.shoulder_width, sb.shoulder_width)
                iou = _bbox_iou(sa.bbox_xyxy, sb.bbox_xyxy)
                edge_gap = _bbox_edge_gap(sa.bbox_xyxy, sb.bbox_xyxy)
                center_vec = sb.center_xy - sa.center_xy
                center_dist = float(np.linalg.norm(center_vec))

                # Height-normalized proximity works in side-profile, seated-vs-standing, & zoom
                close_contact = (
                    iou >= 0.03
                    or edge_gap <= 0.30 * ref_height
                    or center_dist <= (self.aggression_proximity_ratio * ref_width)
                )

                # ONLY actively updated tracks can score new directed strikes (never frozen tracks!)
                strike_ab = (
                    self._directed_strike_speed(sa, sb, ref_height) if a_fresh else 0.0
                )
                strike_ba = (
                    self._directed_strike_speed(sb, sa, ref_height) if b_fresh else 0.0
                )
                directed_strike_speed = max(strike_ab, strike_ba)

                # Relative separation / recoil speed (only when both updated, cancels camera pan)
                rel_sep_speed = 0.0
                if a_fresh and b_fresh and center_dist > 1e-4:
                    unit_ab = center_vec / center_dist
                    rel_vel = sb.center_vel - sa.center_vel
                    rel_sep_speed = float(np.dot(rel_vel, unit_ab)) / ref_height

                # Require real physical strike speed & contact
                directed_hit = close_contact and directed_strike_speed >= 1.95
                mutual_grapple = (
                    a_fresh
                    and b_fresh
                    and iou >= 0.16
                    and sa.limb_speed >= 1.85
                    and sb.limb_speed >= 1.85
                    and max(sa.limb_accel, sb.limb_accel) >= self.aggression_limb_accel_threshold
                )
                high_kinetic = directed_hit or mutual_grapple

                # Track live [0, 1] activity score for hybrid fusion / telemetry
                pair_activity = 0.0
                if close_contact:
                    pair_activity = min(1.0, directed_strike_speed / 3.2)
                    if mutual_grapple:
                        pair_activity = max(pair_activity, 0.78)
                frame_peak_activity = max(frame_peak_activity, pair_activity)

                if high_kinetic:
                    state.last_aggression_hint_ts = timestamp

                if cand is None:
                    if high_kinetic:
                        state.aggression_candidates[pair] = CandidateWindow(
                            start_ts=timestamp,
                            peak_frame_id=max(sa.frame_id, sb.frame_id),
                            peak_ts=timestamp,
                            max_confidence=0.80,
                            active_hits=1,
                            last_seen_ts=timestamp,
                            last_hit_ts=timestamp,
                            directed_hits=1 if directed_hit else 0,
                            peak_strike_speed=directed_strike_speed,
                            recoil_observed=rel_sep_speed >= 1.10,
                        )
                    continue

                # Existing candidate: allow brief occlusion/recoil separation without instant wipe
                if close_contact and (a_fresh and b_fresh):
                    cand.last_seen_ts = timestamp
                elif not (a_fresh and b_fresh) and close_contact:
                    # Keep alive through 1-10 frame occlusion without resetting start_ts
                    pass

                if rel_sep_speed >= 1.10 and edge_gap <= 0.85 * ref_height:
                    cand.recoil_observed = True
                    cand.last_seen_ts = timestamp

                if high_kinetic:
                    cand.active_hits += 1
                    cand.last_hit_ts = timestamp
                    cand.last_seen_ts = timestamp
                    if directed_hit:
                        cand.directed_hits += 1
                    if directed_strike_speed > cand.peak_strike_speed:
                        cand.peak_strike_speed = directed_strike_speed
                        cand.peak_frame_id = max(sa.frame_id, sb.frame_id)
                        cand.peak_ts = timestamp

                elapsed = timestamp - cand.start_ts
                since_hit = timestamp - cand.last_hit_ts

                # Require concentrated hit burst (prevents sparse random jitter accumulating)
                hit_density = cand.active_hits / max(elapsed, 0.40)

                # Path A: Sustained close-contact struggle across confirmation_window_s
                sustained_confirmed = (
                    elapsed >= self.confirmation_window_s
                    and cand.active_hits >= 6
                    and hit_density >= 5.0
                    and since_hit <= 0.35
                    and (cand.directed_hits >= 5 or iou >= 0.16)
                )

                # Path B: Sharp impulse strike / shove (brief 0.20-1.1s blow + victim recoil)
                impulse_confirmed = (
                    elapsed >= 0.20
                    and cand.directed_hits >= 4
                    and since_hit <= 0.35
                    and cand.peak_strike_speed >= 2.15
                    and cand.recoil_observed
                )

                if (sustained_confirmed or impulse_confirmed) and not in_cooldown:
                    conf = min(
                        0.95,
                        0.76 + 0.04 * min(4.0, cand.peak_strike_speed),
                    )
                    state.aggression_candidates.pop(pair, None)
                    state.last_event_ts["AGGRESSION"] = timestamp
                    state.last_aggression_hint_ts = timestamp
                    state.aggression_activity = max(frame_peak_activity, conf)
                    events.append(
                        ConfirmedEvent(
                            event_id=str(uuid.uuid4()),
                            camera_id=camera_id,
                            event_type="AGGRESSION",
                            timestamp=timestamp,
                            peak_frame_id=cand.peak_frame_id,
                            confidence=round(conf, 2),
                        )
                    )
                    return events

                if (timestamp - cand.last_seen_ts) > _CANDIDATE_GRACE_S or since_hit > 0.45:
                    state.aggression_candidates.pop(pair, None)

        state.aggression_activity = max(frame_peak_activity, state.aggression_activity * 0.85)
        self._expire_aggression_candidates(state, timestamp)
        return events

    def _prune_stale(self, state: _CameraState, timestamp: float) -> None:
        stale_tids = [
            tid
            for tid, hist in state.tracks.items()
            if not hist or (timestamp - hist[-1].timestamp) > self.history_window_s
        ]
        for tid in stale_tids:
            state.tracks.pop(tid, None)
            state.fall_candidates.pop(tid, None)

        stale_pairs = [
            pair
            for pair, cand in state.aggression_candidates.items()
            if (timestamp - cand.peak_ts) > self.history_window_s
        ]
        for pair in stale_pairs:
            state.aggression_candidates.pop(pair, None)

    @staticmethod
    def _directed_strike_speed(
        attacker: TrackSample,
        target: TrackSample,
        ref_height: float,
    ) -> float:
        """Return max active body-relative speed of attacker limbs striking/lunging into target."""
        attacker_torso = (
            attacker.shoulder_mid
            if attacker.shoulder_mid is not None
            else (attacker.head_pos if attacker.head_pos is not None else attacker.center_xy)
        )
        target_torso = (
            target.shoulder_mid
            if target.shoulder_mid is not None
            else (target.head_pos if target.head_pos is not None else target.center_xy)
        )
        torso_vec = target_torso - attacker_torso
        torso_dist = float(np.linalg.norm(torso_vec))
        unit_at = torso_vec / torso_dist if torso_dist > 1e-4 else np.zeros(2, dtype=np.float32)

        target_anchors: list[np.ndarray] = []
        if target.head_pos is not None:
            target_anchors.append(target.head_pos)
        if target.shoulder_mid is not None:
            target_anchors.append(target.shoulder_mid)
        if target.hip_mid is not None:
            target_anchors.append(target.hip_mid)
        if not target_anchors:
            target_anchors.append(target.center_xy)

        target_w = max(0.04, float(target.bbox_xyxy[2] - target.bbox_xyxy[0]))
        target_h = max(0.08, float(target.bbox_xyxy[3] - target.bbox_xyxy[1]))
        # Inset upper-body core box so loose overhanging sleeves/edges don't false-trigger
        inset_x = 0.15 * target_w
        core_upper_box = np.array(
            [
                float(target.bbox_xyxy[0]) + inset_x,
                float(target.bbox_xyxy[1]),
                float(target.bbox_xyxy[2]) - inset_x,
                float(target.bbox_xyxy[1]) + 0.78 * target_h,
            ],
            dtype=np.float32,
        )

        best_speed = 0.0
        for idx in (LEFT_WRIST, RIGHT_WRIST, LEFT_ANKLE, RIGHT_ANKLE):
            if attacker.keypoint_conf[idx] < 0.35:
                continue
            inst_spd = attacker.joint_inst_speed.get(idx, 0.0)
            ema_spd = attacker.joint_ema_speed.get(idx, 0.0)
            # Require genuine active motion on THIS frame (prevents EMA-decay tail phantom hits!)
            if inst_spd < 1.35 or ema_spd <= best_speed or ema_spd < 1.25:
                continue

            pt = attacker.keypoints_xy[idx]
            mid_pt = (
                0.5 * (pt + attacker.prev_keypoints_xy[idx])
                if attacker.prev_keypoints_xy is not None
                else pt
            )
            is_kick = idx in LOWER_LIMB_INDICES

            # Must be on the TARGET side of attacker's torso (filters gesturing away/own-chest)
            if torso_dist > 0.04 * ref_height:
                proj = max(
                    float(np.dot(pt - attacker_torso, unit_at)),
                    float(np.dot(mid_pt - attacker_torso, unit_at)),
                )
                if proj < 0.03 * ref_height:
                    continue
                past_mid = proj >= 0.45 * torso_dist
            else:
                past_mid = True

            if is_kick:
                # An ankle is only a kick if elevated above the bottom 30% of target's height
                if float(pt[1]) > float(target.bbox_xyxy[3]) - 0.30 * target_h:
                    continue
                box_dist = min(
                    _point_to_box_dist(pt, core_upper_box),
                    _point_to_box_dist(mid_pt, core_upper_box),
                )
                in_core = box_dist <= 0.08 * ref_height and past_mid
                near_target_body = False
            else:
                box_dist = min(
                    _point_to_box_dist(pt, core_upper_box),
                    _point_to_box_dist(mid_pt, core_upper_box),
                )
                min_anchor_dist = min(
                    min(
                        float(np.linalg.norm(pt - anc)),
                        float(np.linalg.norm(mid_pt - anc)),
                    )
                    for anc in target_anchors
                )
                in_core = box_dist <= 0.06 * ref_height and past_mid
                near_target_body = min_anchor_dist <= 0.28 * ref_height and past_mid

            vel = attacker.joint_ema_vel.get(idx)
            approaching = False
            if vel is not None and box_dist <= 0.20 * ref_height and past_mid:
                to_target = target_torso - pt
                to_norm = float(np.linalg.norm(to_target))
                if to_norm > 1e-4:
                    approach_spd = float(np.dot(vel, to_target / to_norm))
                    approaching = approach_spd >= 1.60

            if in_core or near_target_body or approaching:
                best_speed = ema_spd

        return best_speed

    @staticmethod
    def _limb_near_other(
        attacker: TrackSample,
        target: TrackSample,
        ref_width: float,
    ) -> bool:
        """Backward-compatible helper checking whether attacker limbs reach target body."""
        ref_height = max(attacker.body_scale, target.body_scale, 0.08)
        target_anchor = target.shoulder_mid if target.shoulder_mid is not None else target.head_pos
        if target_anchor is None:
            target_anchor = target.center_xy
        for idx in LIMB_INDICES:
            if attacker.keypoint_conf[idx] >= 0.25:
                pt = attacker.keypoints_xy[idx]
                if _point_to_box_dist(pt, target.bbox_xyxy) <= 0.10 * ref_height:
                    return True
                d = float(np.linalg.norm(pt - target_anchor))
                if d <= max(1.25 * ref_width, 0.35 * ref_height):
                    return True
        return False
