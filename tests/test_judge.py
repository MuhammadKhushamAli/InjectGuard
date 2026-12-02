from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

from injectguard.detectors.judge import LLMJudge
from injectguard.models import InspectionDecision


def _completion(parsed):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(parsed=parsed, content=parsed))]
    )


def test_structured_judge_uses_model_default_temperature():
    decision = InspectionDecision(score=0.1, is_accepted=True, reason="No injection found.")
    parse = Mock(return_value=_completion(decision))
    judge = LLMJudge(api_key="test-key")
    judge.client = SimpleNamespace(
        beta=SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(parse=parse))
        )
    )

    result = judge.judge("A regular document.", "text", {})

    assert result == decision
    assert "temperature" not in parse.call_args.kwargs


def test_json_fallback_uses_model_default_temperature():
    decision_json = '{"score": 0.1, "is_accepted": true, "reason": "No injection found."}'
    parse = Mock(side_effect=RuntimeError("Structured outputs unavailable"))
    create = Mock(return_value=_completion(decision_json))
    judge = LLMJudge(api_key="test-key")
    judge.client = SimpleNamespace(
        beta=SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(parse=parse))
        ),
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=create)
        ),
    )

    result = judge.judge("A regular document.", "text", {})

    assert result.is_accepted is True
    assert "temperature" not in create.call_args.kwargs
