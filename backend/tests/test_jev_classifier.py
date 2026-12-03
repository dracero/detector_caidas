"""Unit tests for TypeSafe JevClassifier."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock

import httpx
import numpy as np
import pytest

from app.config import Settings
from app.jev_classifier import JevClassification, JevClassifier
from app.server import InferencePipeline


@pytest.mark.asyncio
async def test_jev_classifier_enforces_person_count_and_parses_scores() -> None:
    seen_payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["TypeSafe-Danger-Zone-Images"] == "true"
        body = json.loads(request.content.decode())
        seen_payloads.append(body)
        return httpx.Response(
            200,
            json={
                "model": "jev-1.14.0",
                "answers": {
                    "fall": {"type": "noul", "noul": 0.85},
                    "aggression": {"type": "noul", "noul": 0.90},
                },
            },
        )

    classifier = JevClassifier(api_key="test-key")
    classifier._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    # 0 people without fallback -> skips API call
    assert await classifier.classify(frame, person_count=0) is None
    assert len(seen_payloads) == 0

    # 0 people with recently-seen fallback -> checks fall only
    res0 = await classifier.classify(frame, person_count=0, allow_fall_without_pose=True)
    assert res0 is not None
    assert res0.fall_score == pytest.approx(0.85)
    assert res0.aggression_score == 0.0
    assert "aggression" not in seen_payloads[-1]["questions"]

    # 1 person -> does not ask aggression question and forces aggression_score = 0.0
    res1 = await classifier.classify(frame, person_count=1)
    assert res1 is not None
    assert res1.fall_score == pytest.approx(0.85)
    assert res1.aggression_score == 0.0
    assert "aggression" not in seen_payloads[-1]["questions"]

    # 2 people -> asks both fall and aggression
    res2 = await classifier.classify(frame, person_count=2)
    assert res2 is not None
    assert res2.fall_score == pytest.approx(0.85)
    assert res2.aggression_score == pytest.approx(0.90)
    assert "aggression" in seen_payloads[-1]["questions"]

    # Brief occlusion to 1 person while 2+ were recently seen -> still checks aggression
    res_occ = await classifier.classify(frame, person_count=1, allow_aggression_occlusion=True)
    assert res_occ is not None
    assert res_occ.aggression_score == pytest.approx(0.90)
    assert "aggression" in seen_payloads[-1]["questions"]
    agg_prompt = seen_payloads[-1]["questions"]["aggression"]["instructions"]
    assert "ACTUAL physical fight" in agg_prompt
    assert "standing in a crowd" in agg_prompt
    assert "walking close together" in agg_prompt
    assert "gesturing normally" in agg_prompt

    await classifier.close()


def test_default_aggression_threshold_is_raised() -> None:
    assert Settings(typesafe_api_key="").jev_aggression_threshold == pytest.approx(0.72)


@pytest.mark.asyncio
async def test_jev_aggression_requires_consecutive_streak_and_resets() -> None:
    scores = iter(
        [
            JevClassification(fall_score=0.0, aggression_score=0.80),  # streak -> 1 (no event)
            JevClassification(fall_score=0.0, aggression_score=0.50),  # below 0.72 -> reset to 0
            JevClassification(fall_score=0.0, aggression_score=0.82),  # streak -> 1 (no event)
            JevClassification(fall_score=0.0, aggression_score=0.85),  # streak -> 2 (emit!)
        ]
    )

    fake_jev = MagicMock()
    fake_jev.classify = AsyncMock(side_effect=lambda *args, **kwargs: next(scores))

    event_store = MagicMock()
    event_store.create_event = AsyncMock(return_value={"event_type": "AGGRESSION"})

    broadcaster = MagicMock()
    broadcaster.broadcast_json = AsyncMock()
    broadcaster.broadcast = AsyncMock()

    temporal_engine = MagicMock()

    pipeline = InferencePipeline(
        ring_buffer=MagicMock(),
        pose_engine=MagicMock(),
        temporal_engine=temporal_engine,
        event_store=event_store,
        broadcaster=broadcaster,
        frame_holder=MagicMock(),
        loop=MagicMock(),
        camera_id="cam-0",
        jev_classifier=fake_jev,
    )
    frame = np.zeros((10, 10, 3), dtype=np.uint8)

    # 1. Single spike -> streak=1, no event
    await pipeline._classify_with_jev([frame], "cam-0", 1, 100.0, person_count=2)
    assert pipeline._jev_aggression_streak == 1
    assert event_store.create_event.await_count == 0

    # 2. Below threshold -> streak resets to 0
    await pipeline._classify_with_jev([frame], "cam-0", 2, 101.0, person_count=2)
    assert pipeline._jev_aggression_streak == 0
    assert event_store.create_event.await_count == 0

    # 3. Single spike again -> streak=1, still no event
    await pipeline._classify_with_jev([frame], "cam-0", 3, 102.0, person_count=2)
    assert pipeline._jev_aggression_streak == 1
    assert event_store.create_event.await_count == 0

    # 4. Consecutive spike -> streak=2, emits AGGRESSION
    await pipeline._classify_with_jev([frame], "cam-0", 4, 103.0, person_count=2)
    assert pipeline._jev_aggression_streak == 2
    assert event_store.create_event.await_count == 1
    assert event_store.create_event.await_args.kwargs["event_type"] == "AGGRESSION"

    # 5. reset_state() clears the streak
    pipeline.reset_state()
    assert pipeline._jev_aggression_streak == 0
    temporal_engine.reset_camera.assert_called_once_with("cam-0")
