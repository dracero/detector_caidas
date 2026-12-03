"""TypeSafe Jev vision-language classifier for fall and aggression events."""

from __future__ import annotations

import base64
import logging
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


class JevClassifier:
    """Async client for TypeSafe AI /v1/systemone image classification."""

    API_URL = "https://api.typesafe.ai/v1/systemone"

    def __init__(self, api_key: str, model: str = "jev-latest") -> None:
        self.api_key = api_key
        self.model = model
        self._client = httpx.AsyncClient(timeout=15.0)

    async def close(self) -> None:
        await self._client.aclose()

    async def classify(
        self,
        frames_bgr: list[np.ndarray] | np.ndarray,
        person_count: int,
        allow_fall_without_pose: bool = False,
        allow_aggression_occlusion: bool = False,
    ) -> JevClassification | None:
        """Build a 1280x720 2x2 temporal storyboard (up to 4 frames) and classify via Jev."""
        if not self.api_key:
            return None
        if person_count < 1 and not allow_fall_without_pose:
            return None

        if isinstance(frames_bgr, np.ndarray):
            seq = [frames_bgr]
        else:
            seq = list(frames_bgr)
        if not seq:
            return None

        # Pad/sample to 4 frames for a 2x2 1280x720 temporal grid (1->2->3->4)
        while len(seq) < 4:
            seq.insert(0, seq[0])
        seq = seq[-4:]

        tiles = [cv2.resize(f, (640, 360), interpolation=cv2.INTER_LINEAR) for f in seq]
        for idx, tile in enumerate(tiles, start=1):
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
        top_row = np.hstack([tiles[0], tiles[1]])
        bot_row = np.hstack([tiles[2], tiles[3]])
        grid = np.vstack([top_row, bot_row])  # 1280x720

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
                    "This 2x2 grid shows 4 sequential frames in time (T1 to T4). "
                    "Is there an ACTUAL physical fight or violent assault occurring between people "
                    "(active punching, kicking, slapping, violent shoving, or grappling)? "
                    "Answer false if people are merely standing in a crowd, walking close "
                    "together, talking, gesturing normally, or if there is no clear physical "
                    "violence."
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
        except Exception as exc:
            logger.warning("Jev classification request failed: %s", exc)
            return None

        answers = data.get("answers", {})
        fall_score = float(answers.get("fall", {}).get("noul", 0.0))
        agg_score = (
            float(answers.get("aggression", {}).get("noul", 0.0)) if check_aggression else 0.0
        )
        return JevClassification(fall_score=fall_score, aggression_score=agg_score)
