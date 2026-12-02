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
LIMB_INDICES = (LEFT_ELBOW, RIGHT_ELBOW, LEFT_WRIST, RIGHT_WRIST, LEFT_ANKLE, RIGHT_ANKLE)
LOWER_BODY_INDICES = (LEFT_HIP, RIGHT_HIP, 13, 14, LEFT_ANKLE, RIGHT_ANKLE)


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
    dy_dt: float = 0.0
    limb_speed: float = 0.0
    limb_accel: float = 0.0


@dataclass(slots=True)
class CandidateWindow:
    """Tracks an unconfirmed event candidate across the confirmation window."""

    start_ts: float
    peak_frame_id: int
    peak_ts: float
    max_confidence: float
    active_hits: int = 1


@dataclass(slots=True)
class ConfirmedEvent:
    """Confirmed event ready for 4K screenshot extraction and WebSocket broadcast."""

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


class _IoUTracker:
    """Lightweight Hungarian IoU + centroid multi-person tracker."""

    def __init__(self, max_age_s: float = 1.5, min_iou_or_dist_score: float = 0.15) -> None:
        self._max_age_s = max_age_s
        self._min_score = min_iou_or_dist_score
        self._next_id = 1
        self._active: list[_TrackEntry] = []

    def update(self, boxes: np.ndarray, timestamp: float) -> list[int]:
        self._active = [t for t in self._active if (timestamp - t.last_ts) <= self._max_age_s]
        n_det = len(boxes)
        if n_det == 0:
            return []
        if not self._active:
            assigned = []
            for box in boxes:
                tid = self._next_id
                self._next_id += 1
                self._active.append(_TrackEntry(tid, box.copy(), timestamp))
                assigned.append(tid)
            return assigned

        n_trk = len(self._active)
        cost = np.zeros((n_trk, n_det), dtype=np.float32)
        for ti, trk in enumerate(self._active):
            tc = (trk.bbox_xyxy[:2] + trk.bbox_xyxy[2:]) * 0.5
            for di, box in enumerate(boxes):
                iou = _bbox_iou(trk.bbox_xyxy, box)
                dc = (box[:2] + box[2:]) * 0.5
                dist = float(np.linalg.norm(tc - dc))
                # High similarity = high IoU + close center (tolerant to fast posture shifts)
                sim = 0.55 * iou + 0.45 * max(0.0, 1.0 - dist * 1.2)
                cost[ti, di] = 1.0 - sim

        row_ind, col_ind = linear_sum_assignment(cost)
        det_to_tid: dict[int, int] = {}
        for r, c in zip(row_ind, col_ind, strict=True):
            sim = 1.0 - cost[r, c]
            if sim >= self._min_score:
                trk = self._active[r]
                trk.bbox_xyxy = boxes[c].copy()
                trk.last_ts = timestamp
                det_to_tid[c] = trk.track_id

        assigned_ids: list[int] = []
        for di in range(n_det):
            if di in det_to_tid:
                assigned_ids.append(det_to_tid[di])
            else:
                tid = self._next_id
                self._next_id += 1
                self._active.append(_TrackEntry(tid, boxes[di].copy(), timestamp))
                assigned_ids.append(tid)
        return assigned_ids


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


@dataclass
class _CameraState:
    tracker: _IoUTracker = field(default_factory=_IoUTracker)
    tracks: dict[int, deque[TrackSample]] = field(default_factory=dict)
    fall_candidates: dict[int, CandidateWindow] = field(default_factory=dict)
    aggression_candidates: dict[tuple[int, int], CandidateWindow] = field(default_factory=dict)
    last_event_ts: dict[str, float] = field(default_factory=dict)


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
            self._prune_stale(state, timestamp)
            return [], []

        xyxy = np.array([d.bbox_xyxy for d in detections], dtype=np.float32)
        track_ids = state.tracker.update(xyxy, timestamp)

        tracked_poses: list[tuple[int, PoseDetection]] = []
        active_ids: set[int] = set()

        for tid, det in zip(track_ids, detections, strict=True):
            tracked_poses.append((tid, det))
            active_ids.add(tid)
            self._append_sample(state, tid, frame_id, timestamp, det)

        confirmed: list[ConfirmedEvent] = []
        confirmed.extend(self._evaluate_falls(camera_id, state, active_ids, timestamp))
        if len(detections) >= 2 and len(active_ids) >= 2:
            confirmed.extend(self._evaluate_aggression(camera_id, state, active_ids, timestamp))
        else:
            state.aggression_candidates.clear()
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

        if hist:
            prev = hist[-1]
            dt = max(1e-3, timestamp - prev.timestamp)
            curr_anchor = shoulder_mid if shoulder_mid is not None else head_pos
            prev_anchor = prev.shoulder_mid if prev.shoulder_mid is not None else prev.head_pos
            if curr_anchor is not None and prev_anchor is not None:
                dy_dt = float(curr_anchor[1] - prev_anchor[1]) / dt

            speeds: list[float] = []
            for idx in LIMB_INDICES:
                if det.keypoint_conf[idx] >= 0.25 and prev.keypoint_conf[idx] >= 0.25:
                    dist = float(np.linalg.norm(det.keypoints_xy[idx] - prev.keypoints_xy[idx]))
                    speeds.append(dist / dt)
            if speeds:
                limb_speed = max(speeds)
                limb_accel = abs(limb_speed - prev.limb_speed) / dt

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
            dy_dt=dy_dt,
            limb_speed=limb_speed,
            limb_accel=limb_accel,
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
            # Only use aspect_ratio when torso angle is unavailable (occluded hips)
            is_horizontal = is_torso_horizontal or (
                curr.torso_angle_deg is None and curr.aspect_ratio >= 1.25
            )
            lower_conf = float(np.mean([curr.keypoint_conf[i] for i in LOWER_BODY_INDICES]))
            is_occluded_low = (
                not upright_torso
                and lower_conf < 0.35
                and curr.shoulder_mid is not None
                and curr.shoulder_mid[1] >= 0.65
            )
            recent_rapid_drop = any(s.dy_dt >= self.fall_dy_dt_threshold for s in hist)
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
                    )
            else:
                if fall_posture:
                    cand.active_hits += 1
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

    def _evaluate_aggression(
        self,
        camera_id: str,
        state: _CameraState,
        active_ids: set[int],
        timestamp: float,
    ) -> list[ConfirmedEvent]:
        events: list[ConfirmedEvent] = []
        cooldown_ts = state.last_event_ts.get("AGGRESSION", 0.0)
        if (timestamp - cooldown_ts) < self.event_cooldown_s:
            return events

        sorted_ids = sorted(active_ids)
        for idx_a in range(len(sorted_ids)):
            for idx_b in range(idx_a + 1, len(sorted_ids)):
                id_a, id_b = sorted_ids[idx_a], sorted_ids[idx_b]
                hist_a = state.tracks.get(id_a)
                hist_b = state.tracks.get(id_b)
                if not hist_a or not hist_b:
                    continue

                sa, sb = hist_a[-1], hist_b[-1]
                center_a = (sa.bbox_xyxy[:2] + sa.bbox_xyxy[2:]) * 0.5
                center_b = (sb.bbox_xyxy[:2] + sb.bbox_xyxy[2:]) * 0.5
                dist = float(np.linalg.norm(center_a - center_b))
                ref_width = max(sa.shoulder_width, sb.shoulder_width)
                iou = _bbox_iou(sa.bbox_xyxy, sb.bbox_xyxy)

                close_contact = (
                    dist <= (self.aggression_proximity_ratio * ref_width) or iou >= 0.05
                )
                directed_reach = self._limb_near_other(sa, sb, ref_width) or self._limb_near_other(
                    sb, sa, ref_width
                )
                high_kinetic = (
                    sa.limb_accel >= self.aggression_limb_accel_threshold
                    or sb.limb_accel >= self.aggression_limb_accel_threshold
                    or (max(sa.limb_speed, sb.limb_speed) >= 0.70 and (directed_reach or iou > 0.1))
                )

                pair = (id_a, id_b)
                cand = state.aggression_candidates.get(pair)
                if cand is None:
                    if close_contact and high_kinetic:
                        state.aggression_candidates[pair] = CandidateWindow(
                            start_ts=timestamp,
                            peak_frame_id=sa.frame_id,
                            peak_ts=timestamp,
                            max_confidence=0.80,
                        )
                elif close_contact:
                    if high_kinetic:
                        cand.active_hits += 1
                    if (
                        (timestamp - cand.start_ts) >= self.confirmation_window_s
                        and cand.active_hits >= 2
                    ):
                        state.aggression_candidates.pop(pair, None)
                        state.last_event_ts["AGGRESSION"] = timestamp
                        events.append(
                            ConfirmedEvent(
                                event_id=str(uuid.uuid4()),
                                camera_id=camera_id,
                                event_type="AGGRESSION",
                                timestamp=timestamp,
                                peak_frame_id=cand.peak_frame_id,
                                confidence=cand.max_confidence,
                            )
                        )
                        return events
                else:
                    state.aggression_candidates.pop(pair, None)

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
    def _limb_near_other(
        attacker: TrackSample,
        target: TrackSample,
        ref_width: float,
    ) -> bool:
        target_anchor = target.shoulder_mid if target.shoulder_mid is not None else target.head_pos
        if target_anchor is None:
            target_anchor = (target.bbox_xyxy[:2] + target.bbox_xyxy[2:]) * 0.5
        for idx in (LEFT_WRIST, RIGHT_WRIST, LEFT_ELBOW, RIGHT_ELBOW):
            if attacker.keypoint_conf[idx] >= 0.25:
                d = float(np.linalg.norm(attacker.keypoints_xy[idx] - target_anchor))
                if d <= 1.25 * ref_width:
                    return True
        return False
