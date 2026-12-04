"""RF-DETR Keypoint GPU inference wrapper."""

from __future__ import annotations

import logging

import cv2
import numpy as np
import torch
from rfdetr import RFDETRKeypointPreview

from app.temporal_engine import PoseDetection

logger = logging.getLogger("pose_estimator.pose")

# RFDETRKeypointPreview architectural divisor: patch_size (12) * num_windows (2)
_MODEL_BLOCK_SIZE = 24
_MIN_MODEL_RESOLUTION = 384
_HIGH_VRAM_BYTES = 8 * 1024**3


def _resolve_model_resolution(requested: int, device: str) -> int:
    """Resolve square RF-DETR resolution (auto: 672 on >=8 GB CUDA GPU, else 576)."""
    if requested > 0:
        snapped = max(
            _MIN_MODEL_RESOLUTION,
            int(round(requested / _MODEL_BLOCK_SIZE)) * _MODEL_BLOCK_SIZE,
        )
        return snapped

    if device.startswith("cuda") and torch.cuda.is_available():
        try:
            dev_idx = torch.device(device).index
            if dev_idx is None:
                dev_idx = torch.cuda.current_device()
            total_mem = torch.cuda.get_device_properties(dev_idx).total_memory
            if total_mem >= _HIGH_VRAM_BYTES:
                return 672
        except Exception:
            pass
    return 576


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
    """Intersection over minimum box area (detects nested sub-box duplicates)."""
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


def _is_nested_duplicate(cand: PoseDetection, kept: PoseDetection) -> bool:
    """True when cand is a duplicate upper-body/fragment query of the same person as kept."""
    if _bbox_iom(cand.bbox_xyxy, kept.bbox_xyxy) < 0.80:
        return False

    # Headless/low-keypoint fragment nested inside a stronger person box
    vis_cand = int(np.sum(cand.keypoint_conf >= 0.30))
    if vis_cand < 3:
        return True

    # Compare mutually visible upper-body keypoints (nose, eyes, ears, shoulders)
    upper_indices = (0, 1, 2, 3, 4, 5, 6)
    dists: list[float] = []
    for idx in upper_indices:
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


def _nms_detections(
    detections: list[PoseDetection],
    iou_threshold: float,
) -> list[PoseDetection]:
    """Class-agnostic greedy IoU + nested-duplicate NMS sorted by detection confidence."""
    if len(detections) <= 1 or iou_threshold <= 0.0 or iou_threshold >= 1.0:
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


class PoseEngine:
    """Runs RF-DETR Keypoint on GPU (FP16 when supported) and returns normalized PoseDetections."""

    def __init__(
        self,
        inference_size: int = 1280,
        confidence_threshold: float = 0.25,
        device: str = "auto",
        model_resolution: int = 0,
        use_fp16: bool = True,
        nms_iou_threshold: float = 0.65,
    ) -> None:
        self.inference_size = inference_size
        self.confidence_threshold = confidence_threshold
        self.use_fp16 = use_fp16
        self.nms_iou_threshold = nms_iou_threshold
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self.model_resolution = _resolve_model_resolution(model_resolution, self.device)
        self.fp16_active = False

        base_model = RFDETRKeypointPreview(device=self.device, resolution=self.model_resolution)
        self._predictor = self._build_predictor(base_model)
        if self._predictor is not base_model:
            del base_model
            if self.device.startswith("cuda") and torch.cuda.is_available():
                torch.cuda.empty_cache()

        logger.info(
            "PoseEngine ready (device=%s, resolution=%d, fp16=%s, pre_cap=%d, conf=%.2f, nms=%.2f)",
            self.device,
            self.model_resolution,
            self.fp16_active,
            self.inference_size,
            self.confidence_threshold,
            self.nms_iou_threshold,
        )

    def _build_predictor(self, base_model: RFDETRKeypointPreview):
        if self.device.startswith("cuda") and self.use_fp16:
            try:
                predictor = base_model.inference(dtype=torch.float16)
                self.fp16_active = True
                return predictor
            except Exception as exc:
                logger.warning("FP16 RF-DETR predictor failed (%s); falling back to FP32", exc)
        try:
            return base_model.inference()
        except Exception as exc:
            logger.warning("Compiled RF-DETR predictor failed (%s); using eager model", exc)
            return base_model

    def infer(self, frame_bgr: np.ndarray) -> list[PoseDetection]:
        """Optionally cap huge frames, run RF-DETR Keypoint, apply IoU NMS, and normalize."""
        src_h, src_w = frame_bgr.shape[:2]
        if src_h == 0 or src_w == 0:
            return []

        if self.inference_size > 0 and max(src_w, src_h) > self.inference_size:
            scale = self.inference_size / float(max(src_w, src_h))
            inf_w = max(32, int(round(src_w * scale)))
            inf_h = max(32, int(round(src_h * scale)))
            resized_bgr = cv2.resize(frame_bgr, (inf_w, inf_h), interpolation=cv2.INTER_LINEAR)
        else:
            inf_w, inf_h = src_w, src_h
            resized_bgr = frame_bgr

        rgb = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2RGB)
        kps_out = self._predictor.predict(
            rgb,
            threshold=self.confidence_threshold,
            include_source_image=False,
        )

        if kps_out is None or len(kps_out) == 0:
            return []

        xy_all = np.asarray(kps_out.xy, dtype=np.float32)  # (N, 17, 2)
        if xy_all.ndim != 3 or xy_all.shape[0] == 0:
            return []

        n_dets, n_joints, _ = xy_all.shape
        data_dict = getattr(kps_out, "data", {}) or {}
        class_names = data_dict.get("class_name")

        # Prefer true per-keypoint confidence exposed by supervision KeyPoints (rfdetr >= 1.12)
        raw_kp_conf = getattr(kps_out, "keypoint_confidence", None)
        if raw_kp_conf is None:
            raw_kp_conf = getattr(kps_out, "confidence", None)
        cov = data_dict.get("covariance")

        if raw_kp_conf is not None:
            kp_conf_all = np.asarray(raw_kp_conf, dtype=np.float32)
            if kp_conf_all.ndim == 1:
                kp_conf_all = np.repeat(kp_conf_all[:, None], n_joints, axis=1)
        elif cov is not None:
            # Aspect-invariant normalized pixel covariance fallback (never leak NaN)
            cov_arr = np.asarray(cov, dtype=np.float32)
            var_x = cov_arr[..., 0, 0] / float(max(1, inf_w * inf_w))
            var_y = cov_arr[..., 1, 1] / float(max(1, inf_h * inf_h))
            norm_var = np.nan_to_num(var_x + var_y, nan=1e6, posinf=1e6, neginf=0.0)
            norm_var = np.clip(norm_var, 0.0, 1e6)
            kp_conf_all = np.exp(-norm_var * 200.0).astype(np.float32)
        else:
            kp_conf_all = np.ones((n_dets, n_joints), dtype=np.float32)

        kp_conf_all = np.clip(
            np.nan_to_num(kp_conf_all, nan=0.0, posinf=1.0, neginf=0.0),
            0.0,
            1.0,
        )

        boxes_px = data_dict.get("xyxy")
        det_scores = getattr(kps_out, "detection_confidence", None)
        if det_scores is None:
            det_scores = data_dict.get("confidence")

        detections: list[PoseDetection] = []
        for i in range(n_dets):
            # Exclude background sentinel for both active-first and legacy schemas
            if (
                class_names is not None
                and i < len(class_names)
                and str(class_names[i]) == "__background__"
            ):
                continue

            kps_norm = np.nan_to_num(xy_all[i].copy(), nan=0.0, posinf=0.0, neginf=0.0)
            kps_norm[:, 0] = np.clip(kps_norm[:, 0] / float(inf_w), 0.0, 1.0)
            kps_norm[:, 1] = np.clip(kps_norm[:, 1] / float(inf_h), 0.0, 1.0)
            kp_conf = kp_conf_all[i]

            if boxes_px is not None and i < len(boxes_px):
                bx = np.nan_to_num(np.asarray(boxes_px[i], dtype=np.float32), nan=0.0)
                bbox_norm = np.array(
                    [
                        np.clip(bx[0] / float(inf_w), 0.0, 1.0),
                        np.clip(bx[1] / float(inf_h), 0.0, 1.0),
                        np.clip(bx[2] / float(inf_w), 0.0, 1.0),
                        np.clip(bx[3] / float(inf_h), 0.0, 1.0),
                    ],
                    dtype=np.float32,
                )
            else:
                valid = kps_norm[kp_conf >= 0.2]
                if len(valid) == 0:
                    valid = kps_norm
                x1, y1 = np.min(valid, axis=0)
                x2, y2 = np.max(valid, axis=0)
                bbox_norm = np.clip(
                    np.array([x1 - 0.02, y1 - 0.02, x2 + 0.02, y2 + 0.02], dtype=np.float32),
                    0.0,
                    1.0,
                )

            if bbox_norm[2] <= bbox_norm[0] + 1e-4 or bbox_norm[3] <= bbox_norm[1] + 1e-4:
                continue

            raw_score = (
                float(det_scores[i])
                if det_scores is not None and i < len(det_scores)
                else float(np.mean(kp_conf))
            )
            score = float(np.clip(raw_score, 0.0, 1.0)) if np.isfinite(raw_score) else 0.0

            detections.append(
                PoseDetection(
                    bbox_xyxy=bbox_norm,
                    confidence=score,
                    keypoints_xy=kps_norm,
                    keypoint_conf=kp_conf,
                )
            )

        return _nms_detections(detections, self.nms_iou_threshold)
