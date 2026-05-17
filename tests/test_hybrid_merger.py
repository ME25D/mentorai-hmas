"""
Tests for core/hybrid_merger.py

Çalıştırma:
    pytest tests/test_hybrid_merger.py -v
"""

from __future__ import annotations

from contracts.message_schema import (
    AgentMessage,
    CostSnapshot,
    DecisionMessage,
    MessageStatus,
    ReviewMessage,
    RiskFlag,
    SuggestedAction,
)
from core.hybrid_merger import DecisionLayer, HybridMerger


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _agent_msg(
    status: str = "success",
    confidence: float | None = 0.85,
    step_id: str = "step-001",
) -> AgentMessage:
    return AgentMessage(
        task_id="task-001",
        step_id=step_id,
        agent_name="agent_processor",
        model_name="gemma-4-mock-cloud",
        provider="mock_google",
        input_summary="AI roadmap request",
        output_payload={"roadmap": "6 month plan", "normalized": True},
        confidence=confidence,
        status=status,
    )


def _review(
    score: float = 0.85,
    flags: list[str] | None = None,
    checkpoint_required: bool = False,
    suggested_action: str = "approve",
) -> ReviewMessage:
    return ReviewMessage(
        task_id="task-001",
        reviewer_name="external_eye_mock_v1",
        review_score=score,
        flags=flags or [],
        checkpoint_required=checkpoint_required,
        suggested_action=suggested_action,
        reason_summary="Test review.",
    )


# ---------------------------------------------------------------------------
# 1. High confidence approve
# ---------------------------------------------------------------------------

def test_high_confidence_review_approves() -> None:
    merger = HybridMerger()
    decision = merger.decide(_agent_msg(), _review(score=0.85))

    assert isinstance(decision, DecisionMessage)
    assert decision.selected_action == SuggestedAction.APPROVE
    assert decision.checkpoint_required is False
    assert decision.final_confidence == 0.85
    assert decision.selected_output_id == "step-001"


# ---------------------------------------------------------------------------
# 2. Checkpoint required uses review suggested_action
# ---------------------------------------------------------------------------

def test_checkpoint_required_uses_review_suggested_action() -> None:
    merger = HybridMerger()
    review = _review(score=0.70, checkpoint_required=True, suggested_action="revise")
    decision = merger.decide(_agent_msg(), review)

    assert decision.selected_action == SuggestedAction.REVISE
    assert decision.checkpoint_required is True


# ---------------------------------------------------------------------------
# 3. Unsafe recommendation escalates
# ---------------------------------------------------------------------------

def test_unsafe_recommendation_escalates() -> None:
    merger = HybridMerger()
    review = _review(score=0.30, flags=["unsafe_recommendation"])
    decision = merger.decide(_agent_msg(), review)

    assert decision.selected_action == SuggestedAction.ESCALATE
    assert decision.checkpoint_required is True


# ---------------------------------------------------------------------------
# 4. Needs human review triggers checkpoint
# ---------------------------------------------------------------------------

def test_needs_human_review_triggers_checkpoint() -> None:
    merger = HybridMerger()
    review = _review(
        score=0.50,
        flags=["needs_human_review"],
        suggested_action="revise",
    )
    decision = merger.decide(_agent_msg(), review)

    assert decision.checkpoint_required is True
    assert decision.selected_action == SuggestedAction.REVISE


# ---------------------------------------------------------------------------
# 5. Failed agent message rejects
# ---------------------------------------------------------------------------

def test_failed_agent_message_rejects() -> None:
    merger = HybridMerger()
    agent = _agent_msg(status="failed", confidence=None)
    review = _review(score=0.90)
    decision = merger.decide(agent, review)

    assert decision.selected_action == SuggestedAction.REJECT
    assert decision.checkpoint_required is True
    assert decision.final_confidence == 0.0


# ---------------------------------------------------------------------------
# 6. Medium score revises
# ---------------------------------------------------------------------------

def test_medium_score_revises() -> None:
    merger = HybridMerger()
    review = _review(score=0.70)
    decision = merger.decide(_agent_msg(), review)

    assert decision.selected_action == SuggestedAction.REVISE
    assert decision.checkpoint_required is True
    assert decision.final_confidence == 0.70


# ---------------------------------------------------------------------------
# 7. Low score revises with checkpoint
# ---------------------------------------------------------------------------

def test_low_score_revises_with_checkpoint() -> None:
    merger = HybridMerger()
    review = _review(score=0.45)
    decision = merger.decide(_agent_msg(), review)

    assert decision.selected_action == SuggestedAction.REVISE
    assert decision.checkpoint_required is True
    assert decision.final_confidence == 0.45


# ---------------------------------------------------------------------------
# 8. Schema valid JSON
# ---------------------------------------------------------------------------

def test_decision_message_schema_valid_json() -> None:
    merger = HybridMerger()
    decision = merger.decide(_agent_msg(), _review())

    assert isinstance(decision, DecisionMessage)
    json_str = decision.model_dump_json()
    restored = DecisionMessage.model_validate_json(json_str)
    assert restored.task_id == decision.task_id
    assert restored.selected_action == decision.selected_action
    assert restored.final_confidence == decision.final_confidence


# ---------------------------------------------------------------------------
# 9. Priority: failed agent over high review
# ---------------------------------------------------------------------------

def test_priority_failed_agent_over_high_review() -> None:
    merger = HybridMerger()
    agent = _agent_msg(status="failed", confidence=None)
    review = _review(score=0.95)
    decision = merger.decide(agent, review)

    assert decision.selected_action == SuggestedAction.REJECT
    assert decision.final_confidence == 0.0


# ---------------------------------------------------------------------------
# 10. Priority: unsafe over approve
# ---------------------------------------------------------------------------

def test_priority_unsafe_over_approve() -> None:
    merger = HybridMerger()
    review = _review(score=0.95, flags=["unsafe_recommendation"])
    decision = merger.decide(_agent_msg(), review)

    assert decision.selected_action == SuggestedAction.ESCALATE
    assert decision.checkpoint_required is True


# ---------------------------------------------------------------------------
# Extras
# ---------------------------------------------------------------------------

def test_decision_layer_alias_works() -> None:
    layer = DecisionLayer()
    decision = layer.decide(_agent_msg(), _review())
    assert isinstance(decision, DecisionMessage)


def test_task_id_propagated() -> None:
    merger = HybridMerger()
    decision = merger.decide(_agent_msg(), _review())
    assert decision.task_id == "task-001"


def test_decision_reason_not_empty() -> None:
    merger = HybridMerger()
    for score in (0.90, 0.70, 0.40):
        decision = merger.decide(_agent_msg(), _review(score=score))
        assert len(decision.decision_reason) > 10


def test_module_does_not_import_external_eye() -> None:
    import core.hybrid_merger as module
    names = dir(module)
    assert "ExternalEye" not in names
    assert "Router" not in names
    assert "ApiClient" not in names


# ---------------------------------------------------------------------------
# Safety Patch Tests
# ---------------------------------------------------------------------------

def test_task_id_mismatch_raises_value_error() -> None:
    merger = HybridMerger()
    agent = _agent_msg()  # task_id="task-001"
    review = ReviewMessage(
        task_id="task-OTHER",
        reviewer_name="external_eye_mock_v1",
        review_score=0.85,
        flags=[],
        checkpoint_required=False,
        suggested_action="approve",
        reason_summary="Test.",
    )
    import pytest
    with pytest.raises(ValueError, match="task_id"):
        merger.decide(agent, review)


def test_checkpoint_required_with_approve_falls_back_to_revise() -> None:
    merger = HybridMerger()
    review = _review(
        score=0.90,
        checkpoint_required=True,
        suggested_action="approve",
    )
    decision = merger.decide(_agent_msg(), review)

    assert decision.checkpoint_required is True
    assert decision.selected_action == SuggestedAction.REVISE
    assert decision.task_id == "task-001"
    assert decision.selected_output_id == "step-001"


def test_needs_human_review_with_approve_falls_back_to_revise() -> None:
    merger = HybridMerger()
    review = _review(
        score=0.85,
        flags=["needs_human_review"],
        suggested_action="approve",
    )
    decision = merger.decide(_agent_msg(), review)

    assert decision.checkpoint_required is True
    assert decision.selected_action == SuggestedAction.REVISE


def test_checkpoint_required_with_revise_stays_revise() -> None:
    merger = HybridMerger()
    review = _review(
        score=0.70,
        checkpoint_required=True,
        suggested_action="revise",
    )
    decision = merger.decide(_agent_msg(), review)

    assert decision.selected_action == SuggestedAction.REVISE


def test_checkpoint_required_with_escalate_stays_escalate() -> None:
    merger = HybridMerger()
    review = _review(
        score=0.50,
        checkpoint_required=True,
        suggested_action="escalate",
    )
    decision = merger.decide(_agent_msg(), review)

    assert decision.selected_action == SuggestedAction.ESCALATE
