"""RF-DETR Keypoint GPU inference wrapper."""

from __future__ import annotations

import cv2
import numpy as np
import torch
from rfdetr import RFDETRKeypointPreview

from app.temporal_engine import PoseDetection


class PoseEngine:
    """Runs RF-DETR Keypoint on downscaled RGB frames and returns normalized PoseDetections."""

    def __init__(
        self,
        inference_size: int = 448,
        confidence_threshold: float = 0.35,
        device: str = "auto",
    ) -> None:
        self.inference_size = inference_size
        self.confidence_threshold = confidence_threshold
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self._model = RFDETRKeypointPreview(device=self.device)
        try:
            self._predictor = self._model.inference()
        except Exception:
            self._predictor = self._model

    def infer(self, frame_bgr: np.ndarray) -> list[PoseDetection]:
        """Resize BGR frame, convert to RGB, run RF-DETR Keypoint, and normalize outputs."""
        src_h, src_w = frame_bgr.shape[:2]
        if src_h == 0 or src_w == 0:
            return []

        scale = self.inference_size / max(src_w, src_h)
        if scale < 1.0:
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
        raw_conf = getattr(kps_out, "confidence", None)
        cov = data_dict.get("covariance")

        if raw_conf is not None:
            kp_conf_all = np.asarray(raw_conf, dtype=np.float32)
            if kp_conf_all.ndim == 1:
                kp_conf_all = np.repeat(kp_conf_all[:, None], n_joints, axis=1)
        elif cov is not None:
            # Convert 2x2 covariance trace in pixel^2 to [0, 1] confidence
            cov_arr = np.asarray(cov, dtype=np.float32)
            trace = np.clip(cov_arr[..., 0, 0] + cov_arr[..., 1, 1], 0.0, 1e6)
            norm_var = trace / float(max(1, inf_w * inf_h))
            kp_conf_all = np.exp(-norm_var * 400.0).astype(np.float32)
        else:
            kp_conf_all = np.ones((n_dets, n_joints), dtype=np.float32)

        boxes_px = data_dict.get("xyxy")
        det_scores = data_dict.get("confidence")

        detections: list[PoseDetection] = []
        for i in range(n_dets):
            kps_norm = xy_all[i].copy()
            kps_norm[:, 0] = np.clip(kps_norm[:, 0] / float(inf_w), 0.0, 1.0)
            kps_norm[:, 1] = np.clip(kps_norm[:, 1] / float(inf_h), 0.0, 1.0)
            kp_conf = np.clip(kp_conf_all[i], 0.0, 1.0)

            if boxes_px is not None and i < len(boxes_px):
                bx = np.asarray(boxes_px[i], dtype=np.float32)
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

            score = (
                float(det_scores[i])
                if det_scores is not None and i < len(det_scores)
                else float(np.mean(kp_conf))
            )
            detections.append(
                PoseDetection(
                    bbox_xyxy=bbox_norm,
                    confidence=score,
                    keypoints_xy=kps_norm,
                    keypoint_conf=kp_conf,
                )
            )

        return detections
