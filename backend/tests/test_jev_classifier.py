"""Unit tests for TypeSafe JevClassifier."""

from __future__ import annotations

import json

import httpx
import numpy as np
import pytest

from app.jev_classifier import JevClassifier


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

    await classifier.close()
