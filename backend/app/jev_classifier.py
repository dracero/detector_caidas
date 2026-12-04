"""TypeSafe Jev vision-language classifier for fall and aggression events."""

from __future__ import annotations

import base64
import logging
from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import httpx
import numpy as np

logger = logging.getLogger("pose_estimator.jev")


@dataclass(slots=True)
class JevClassification:
    """Noul probability scores [0, 1] returned by TypeSafe Jev."""

    fall_score: float
    aggression_score: float


def _compute_roi_crop(
    frame_shape: tuple[int, ...],
    focus_boxes: Sequence[tuple[float, float, float, float]] | None,
) -> tuple[int, int, int, int] | None:
    """Return a padded pixel ROI ``(x1, y1, x2, y2)`` when subjects occupy <40% of the frame."""
    if not focus_boxes or len(frame_shape) < 2:
        return None
    h, w = int(frame_shape[0]), int(frame_shape[1])
    if h < 32 or w < 32:
        return None

    valid_boxes: list[tuple[float, float, float, float]] = []
    for box in focus_boxes:
        if len(box) < 4:
            continue
        x1 = max(0.0, min(1.0, float(box[0])))
        y1 = max(0.0, min(1.0, float(box[1])))
        x2 = max(0.0, min(1.0, float(box[2])))
        y2 = max(0.0, min(1.0, float(box[3])))
        if x2 > x1 and y2 > y1:
            valid_boxes.append((x1, y1, x2, y2))

    if not valid_boxes:
        return None

    ux1 = min(b[0] for b in valid_boxes)
    uy1 = min(b[1] for b in valid_boxes)
    ux2 = max(b[2] for b in valid_boxes)
    uy2 = max(b[3] for b in valid_boxes)
    union_w = ux2 - ux1
    union_h = uy2 - uy1
    union_area = union_w * union_h
    if union_area <= 0.002 or union_area >= 0.40:
        return None

    pad_x = max(0.08, union_w * 0.35)
    pad_y = max(0.08, union_h * 0.35)
    rx1 = max(0.0, ux1 - pad_x)
    ry1 = max(0.0, uy1 - pad_y)
    rx2 = min(1.0, ux2 + pad_x)
    ry2 = min(1.0, uy2 + pad_y)

    # Keep at least 35% of each dimension so arm swings and floor context remain visible
    min_span = 0.35
    if (rx2 - rx1) < min_span:
        cx = 0.5 * (rx1 + rx2)
        rx1 = max(0.0, min(1.0 - min_span, cx - 0.5 * min_span))
        rx2 = min(1.0, rx1 + min_span)
    if (ry2 - ry1) < min_span:
        cy = 0.5 * (ry1 + ry2)
        ry1 = max(0.0, min(1.0 - min_span, cy - 0.5 * min_span))
        ry2 = min(1.0, ry1 + min_span)

    if (rx2 - rx1) * (ry2 - ry1) >= 0.85:
        return None

    px1 = max(0, min(w - 1, int(round(rx1 * w))))
    py1 = max(0, min(h - 1, int(round(ry1 * h))))
    px2 = max(px1 + 1, min(w, int(round(rx2 * w))))
    py2 = max(py1 + 1, min(h, int(round(ry2 * h))))
    if (px2 - px1) < 32 or (py2 - py1) < 32:
        return None
    return (px1, py1, px2, py2)


def _letterbox_tile(
    frame_bgr: np.ndarray,
    target_size: tuple[int, int] = (640, 360),
) -> np.ndarray:
    """Resize preserving aspect ratio and pad with black bars to target_size (w, h)."""
    tw, th = target_size
    h, w = frame_bgr.shape[:2]
    if h <= 0 or w <= 0:
        return np.zeros((th, tw, 3), dtype=np.uint8)

    scale = min(tw / float(w), th / float(h))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(frame_bgr, (new_w, new_h), interpolation=interp)

    if new_w == tw and new_h == th:
        return resized

    canvas = np.zeros((th, tw, 3), dtype=np.uint8)
    pad_x = (tw - new_w) // 2
    pad_y = (th - new_h) // 2
    canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized
    return canvas


def build_storyboard(
    frames_bgr: Sequence[np.ndarray] | np.ndarray,
    focus_boxes: Sequence[tuple[float, float, float, float]] | None = None,
    tile_size: tuple[int, int] = (640, 360),
) -> np.ndarray:
    """Build a 2x2 temporal storyboard (1280x720) with letterboxing and optional ROI crop."""
    if isinstance(frames_bgr, np.ndarray):
        seq = [frames_bgr]
    else:
        seq = list(frames_bgr)

    while len(seq) < 4:
        seq.insert(0, seq[0])
    seq = seq[-4:]

    roi = _compute_roi_crop(seq[-1].shape, focus_boxes)
    tiles: list[np.ndarray] = []
    for idx, frame in enumerate(seq, start=1):
        tile_src = frame
        if roi is not None:
            fh, fw = frame.shape[:2]
            x1 = max(0, min(fw - 1, roi[0]))
            y1 = max(0, min(fh - 1, roi[1]))
            x2 = max(x1 + 1, min(fw, roi[2]))
            y2 = max(y1 + 1, min(fh, roi[3]))
            if (x2 - x1) >= 32 and (y2 - y1) >= 32:
                tile_src = frame[y1:y2, x1:x2]
        tile = _letterbox_tile(tile_src, target_size=tile_size)
        cv2.putText(
            tile,
            f"T{idx}",
            (12, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
        tiles.append(tile)

    top_row = np.hstack([tiles[0], tiles[1]])
    bot_row = np.hstack([tiles[2], tiles[3]])
    return np.vstack([top_row, bot_row])


class JevClassifier:
    """Async client for TypeSafe AI /v1/systemone image classification."""

    API_URL = "https://api.typesafe.ai/v1/systemone"

    def __init__(self, api_key: str, model: str = "jev-latest") -> None:
        self.api_key = api_key
        self.model = model
        self.auth_failed: bool = False
        self.last_error: str | None = None
        self._client = httpx.AsyncClient(timeout=15.0)

    async def close(self) -> None:
        await self._client.aclose()

    async def classify(
        self,
        frames_bgr: list[np.ndarray] | np.ndarray,
        person_count: int,
        allow_fall_without_pose: bool = False,
        allow_aggression_occlusion: bool = False,
        focus_boxes: list[tuple[float, float, float, float]] | None = None,
    ) -> JevClassification | None:
        """Build a 1280x720 2x2 temporal storyboard (up to 4 frames) and classify via Jev."""
        if not self.api_key or self.auth_failed:
            return None
        if person_count < 1 and not allow_fall_without_pose:
            return None

        if isinstance(frames_bgr, np.ndarray):
            seq = [frames_bgr]
        else:
            seq = list(frames_bgr)
        if not seq:
            return None

        grid = build_storyboard(seq, focus_boxes=focus_boxes)

        ok, buf = cv2.imencode(".jpg", grid, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok:
            return None

        b64 = base64.b64encode(buf).decode("ascii")
        questions: dict[str, dict[str, str]] = {
            "fall": {
                "type": "noul",
                "instructions": (
                    "This 2x2 grid shows 4 sequential frames in time (T1 top-left, T2 top-right, "
                    "T3 bottom-left, T4 bottom-right). Is a person falling down from T1 to T4, "
                    "stumbling hard, or collapsed/lying on the floor? Answer false if they are "
                    "standing upright, walking, or sitting normally on a chair or sofa."
                ),
            }
        }
        check_aggression = person_count >= 2 or allow_aggression_occlusion
        if check_aggression:
            questions["aggression"] = {
                "type": "noul",
                "instructions": (
                    "This 2x2 grid shows 4 sequential frames in time (T1 top-left, T2 top-right, "
                    "T3 bottom-left, T4 bottom-right). Is there an ACTUAL physical fight, violent "
                    "assault, or one-sided physical abuse occurring between people — including "
                    "forcefully shoving or pushing someone, grabbing or yanking a person, "
                    "punching, slapping, kicking, striking, grappling, or throwing someone — "
                    "even in a brief burst across any of T1 to T4? Answer false if people are "
                    "merely standing in a crowd, walking close together, talking, gesturing "
                    "normally, sharing a gentle hug, or giving calm physical assistance."
                ),
            }

        payload = {
            "model": self.model,
            "state": {"frame": "cam-frame"},
            "assets": {"cam-frame": {"data_base64": b64, "format": "jpeg"}},
            "questions": questions,
        }

        try:
            resp = await self._client.post(
                self.API_URL,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                    "TypeSafe-Danger-Zone-Images": "true",
                },
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()
        except httpx.HTTPStatusError as exc:
            status_code = exc.response.status_code
            if status_code in (401, 403):
                if not self.auth_failed:
                    logger.warning(
                        "TypeSafe API key rejected (HTTP %d); disabling JevClassifier",
                        status_code,
                    )
                self.auth_failed = True
                self.last_error = f"TypeSafe API key rejected (HTTP {status_code})"
            else:
                self.last_error = str(exc)
                logger.warning("Jev classification HTTP %d failed: %s", status_code, exc)
            return None
        except Exception as exc:
            self.last_error = str(exc)
            logger.warning("Jev classification request failed: %s", exc)
            return None

        self.last_error = None
        answers = data.get("answers", {})
        fall_score = float(answers.get("fall", {}).get("noul", 0.0))
        agg_score = (
            float(answers.get("aggression", {}).get("noul", 0.0)) if check_aggression else 0.0
        )
        return JevClassification(fall_score=fall_score, aggression_score=agg_score)
