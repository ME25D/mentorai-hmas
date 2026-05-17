"""
Tests for contracts/message_schema.py (Hardened)

Çalıştırma:
    pytest tests/test_message_schema.py -v
"""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from contracts.message_schema import (
    AgentMessage,
    CostSnapshot,
    DecisionMessage,
    ExecutionMode,
    MessageStatus,
    ReviewMessage,
    RiskFlag,
    RoadmapRequest,
    SuggestedAction,
    UserAction,
    UserFeedbackMessage,
    validate_agent_message,
    validate_decision_message,
    validate_review_message,
    validate_user_feedback_message,
)


# ---------------------------------------------------------------------------
# Fixtures — minimal valid data dicts
# ---------------------------------------------------------------------------

def _valid_agent_data() -> dict:
    return {
        "task_id": "task-001",
        "step_id": "step-001",
        "agent_name": "gemma4_planner",
        "model_name": "gemma-4-12b",
        "provider": "google",
        "input_summary": "Student wants AI career roadmap",
        "output_payload": {"answer": "test roadmap"},
        "confidence": 0.85,
        "status": "success",
    }


def _valid_review_data() -> dict:
    return {
        "task_id": "task-001",
        "reviewer_name": "external_eye",
        "review_score": 0.7,
        "flags": ["low_evidence"],
        "checkpoint_required": True,
        "suggested_action": "revise",
        "reason_summary": "Plan needs more evidence.",
    }


def _valid_decision_data() -> dict:
    return {
        "task_id": "task-001",
        "selected_action": "revise",
        "checkpoint_required": True,
        "decision_reason": "Review flagged issues.",
        "final_confidence": 0.6,
        "selected_output_id": "step-001",
    }


def _valid_feedback_data() -> dict:
    return {
        "task_id": "task-001",
        "user_action": "revise_requested",
        "feedback_text": "Please extend timeline.",
    }


# ---------------------------------------------------------------------------
# 1) test_valid_agent_message_passes
# ---------------------------------------------------------------------------

def test_valid_agent_message_passes() -> None:
    msg = validate_agent_message(_valid_agent_data())
    assert msg.task_id == "task-001"
    assert msg.confidence == 0.85
    assert msg.status == MessageStatus.SUCCESS
    assert msg.output_payload == {"answer": "test roadmap"}
    assert msg.schema_version == "1.0"
    assert msg.timestamp_utc is not None


# ---------------------------------------------------------------------------
# 2) test_missing_required_field_fails
# ---------------------------------------------------------------------------

def test_missing_task_id_fails() -> None:
    data = _valid_agent_data()
    del data["task_id"]
    with pytest.raises(ValidationError):
        validate_agent_message(data)


def test_missing_status_fails() -> None:
    data = _valid_agent_data()
    del data["status"]
    with pytest.raises(ValidationError):
        validate_agent_message(data)


# ---------------------------------------------------------------------------
# 3) test_confidence_out_of_range_fails
# ---------------------------------------------------------------------------

def test_confidence_above_one_fails() -> None:
    data = _valid_agent_data()
    data["confidence"] = 1.2
    with pytest.raises(ValidationError, match="confidence"):
        validate_agent_message(data)


def test_confidence_below_zero_fails() -> None:
    data = _valid_agent_data()
    data["confidence"] = -0.1
    with pytest.raises(ValidationError, match="confidence"):
        validate_agent_message(data)


# ---------------------------------------------------------------------------
# 4) test_output_payload_must_be_dict
# ---------------------------------------------------------------------------

def test_output_payload_string_fails() -> None:
    data = _valid_agent_data()
    data["output_payload"] = "plain string"
    with pytest.raises(ValidationError):
        validate_agent_message(data)


# ---------------------------------------------------------------------------
# 5) test_output_payload_cannot_be_empty
# ---------------------------------------------------------------------------

def test_output_payload_empty_dict_fails() -> None:
    data = _valid_agent_data()
    data["output_payload"] = {}
    with pytest.raises(ValidationError, match="output_payload"):
        validate_agent_message(data)


# ---------------------------------------------------------------------------
# 6) test_empty_required_string_fails
# ---------------------------------------------------------------------------

def test_task_id_empty_string_fails() -> None:
    data = _valid_agent_data()
    data["task_id"] = ""
    with pytest.raises(ValidationError):
        validate_agent_message(data)


def test_task_id_whitespace_only_fails() -> None:
    data = _valid_agent_data()
    data["task_id"] = "   "
    with pytest.raises(ValidationError):
        validate_agent_message(data)


def test_agent_name_empty_fails() -> None:
    data = _valid_agent_data()
    data["agent_name"] = ""
    with pytest.raises(ValidationError):
        validate_agent_message(data)


# ---------------------------------------------------------------------------
# 7) test_extra_unknown_field_fails
# ---------------------------------------------------------------------------

def test_extra_field_in_agent_message_fails() -> None:
    data = _valid_agent_data()
    data["unknown_field"] = "boom"
    with pytest.raises(ValidationError):
        validate_agent_message(data)


def test_extra_field_in_review_message_fails() -> None:
    data = _valid_review_data()
    data["surprise"] = 42
    with pytest.raises(ValidationError):
        validate_review_message(data)


# ---------------------------------------------------------------------------
# 8) test_valid_review_message_passes
# ---------------------------------------------------------------------------

def test_valid_review_message_passes() -> None:
    msg = validate_review_message(_valid_review_data())
    assert msg.review_score == 0.7
    assert msg.flags == [RiskFlag.LOW_EVIDENCE]
    assert msg.checkpoint_required is True
    assert msg.suggested_action == SuggestedAction.REVISE
    assert msg.schema_version == "1.0"


# ---------------------------------------------------------------------------
# 9) test_review_score_out_of_range_fails
# ---------------------------------------------------------------------------

def test_review_score_above_one_fails() -> None:
    data = _valid_review_data()
    data["review_score"] = 1.5
    with pytest.raises(ValidationError, match="review_score"):
        validate_review_message(data)


def test_review_score_below_zero_fails() -> None:
    data = _valid_review_data()
    data["review_score"] = -0.2
    with pytest.raises(ValidationError, match="review_score"):
        validate_review_message(data)


# ---------------------------------------------------------------------------
# 10) test_invalid_suggested_action_fails
# ---------------------------------------------------------------------------

def test_invalid_suggested_action_fails() -> None:
    data = _valid_review_data()
    data["suggested_action"] = "maybe"
    with pytest.raises(ValidationError):
        validate_review_message(data)


# ---------------------------------------------------------------------------
# 11) test_risk_flag_string_parses_to_enum
# ---------------------------------------------------------------------------

def test_risk_flag_string_parses_to_enum() -> None:
    data = _valid_review_data()
    data["flags"] = ["low_evidence", "unrealistic_timeline"]
    msg = validate_review_message(data)
    assert msg.flags == [RiskFlag.LOW_EVIDENCE, RiskFlag.UNREALISTIC_TIMELINE]
    assert all(isinstance(f, RiskFlag) for f in msg.flags)


# ---------------------------------------------------------------------------
# 12) test_valid_decision_message_passes
# ---------------------------------------------------------------------------

def test_valid_decision_message_passes() -> None:
    msg = validate_decision_message(_valid_decision_data())
    assert msg.selected_action == SuggestedAction.REVISE
    assert msg.checkpoint_required is True
    assert msg.final_confidence == 0.6
    assert msg.decision_reason == "Review flagged issues."
    assert msg.schema_version == "1.0"


# ---------------------------------------------------------------------------
# 13) test_final_confidence_out_of_range_fails
# ---------------------------------------------------------------------------

def test_final_confidence_above_one_fails() -> None:
    data = _valid_decision_data()
    data["final_confidence"] = 2.0
    with pytest.raises(ValidationError, match="final_confidence"):
        validate_decision_message(data)


def test_final_confidence_below_zero_fails() -> None:
    data = _valid_decision_data()
    data["final_confidence"] = -0.5
    with pytest.raises(ValidationError, match="final_confidence"):
        validate_decision_message(data)


# ---------------------------------------------------------------------------
# 14) test_valid_user_feedback_message_passes
# ---------------------------------------------------------------------------

def test_valid_user_feedback_message_passes() -> None:
    msg = validate_user_feedback_message(_valid_feedback_data())
    assert msg.user_action == UserAction.REVISE_REQUESTED
    assert msg.feedback_text == "Please extend timeline."
    assert msg.schema_version == "1.0"


# ---------------------------------------------------------------------------
# 15) test_invalid_user_action_fails
# ---------------------------------------------------------------------------

def test_invalid_user_action_fails() -> None:
    data = _valid_feedback_data()
    data["user_action"] = "retry"
    with pytest.raises(ValidationError):
        validate_user_feedback_message(data)


# ---------------------------------------------------------------------------
# 16) test_cost_snapshot_negative_values_fail
# ---------------------------------------------------------------------------

def test_cost_snapshot_negative_cost_fails() -> None:
    with pytest.raises(ValidationError, match="Cost cannot be negative"):
        CostSnapshot(estimated_cost_usd=-1.0)


def test_cost_snapshot_negative_tokens_fails() -> None:
    with pytest.raises(ValidationError, match="Token count cannot be negative"):
        CostSnapshot(input_tokens=-5)


# ---------------------------------------------------------------------------
# 17) test_cost_snapshot_total_tokens_consistency_fails
# ---------------------------------------------------------------------------

def test_cost_snapshot_total_tokens_consistency_fails() -> None:
    with pytest.raises(ValidationError, match="total_tokens must equal"):
        CostSnapshot(input_tokens=10, output_tokens=5, total_tokens=20)


def test_cost_snapshot_total_tokens_consistency_passes() -> None:
    cs = CostSnapshot(input_tokens=10, output_tokens=5, total_tokens=15)
    assert cs.total_tokens == 15


def test_cost_snapshot_total_zero_skips_check() -> None:
    cs = CostSnapshot(input_tokens=10, output_tokens=5, total_tokens=0)
    assert cs.total_tokens == 0


# ---------------------------------------------------------------------------
# 18) test_json_round_trip_agent_message
# ---------------------------------------------------------------------------

def test_json_round_trip_agent_message() -> None:
    msg = validate_agent_message(_valid_agent_data())
    json_str = msg.model_dump_json()
    parsed = json.loads(json_str)
    assert parsed["task_id"] == "task-001"
    assert parsed["confidence"] == 0.85

    restored = AgentMessage.model_validate_json(json_str)
    assert restored.task_id == msg.task_id
    assert restored.confidence == msg.confidence
    assert restored.output_payload == msg.output_payload


# ---------------------------------------------------------------------------
# 19) test_validate_helpers
# ---------------------------------------------------------------------------

def test_validate_agent_helper() -> None:
    msg = validate_agent_message(_valid_agent_data())
    assert isinstance(msg, AgentMessage)


def test_validate_review_helper() -> None:
    msg = validate_review_message(_valid_review_data())
    assert isinstance(msg, ReviewMessage)


def test_validate_decision_helper() -> None:
    msg = validate_decision_message(_valid_decision_data())
    assert isinstance(msg, DecisionMessage)


def test_validate_user_feedback_helper() -> None:
    msg = validate_user_feedback_message(_valid_feedback_data())
    assert isinstance(msg, UserFeedbackMessage)


# ---------------------------------------------------------------------------
# 20) test_roadmap_request_requires_non_empty_profile
# ---------------------------------------------------------------------------

def test_roadmap_request_empty_profile_fails() -> None:
    with pytest.raises(ValidationError, match="student_profile"):
        RoadmapRequest(
            task_id="task-002",
            student_profile={},
            user_question="AI yol haritası",
            execution_mode="online",
        )


def test_roadmap_request_valid_profile_passes() -> None:
    req = RoadmapRequest(
        task_id="task-002",
        student_profile={"education_level": "Üniversite 1", "target_field": "AI"},
        user_question="AI yol haritası istiyorum",
        execution_mode="online",
    )
    assert req.execution_mode == ExecutionMode.ONLINE
    assert req.schema_version == "1.0"


# ---------------------------------------------------------------------------
# Bonus: optional string blank checks
# ---------------------------------------------------------------------------

def test_agent_error_empty_string_fails() -> None:
    data = _valid_agent_data()
    data["error"] = ""
    with pytest.raises(ValidationError):
        validate_agent_message(data)


def test_agent_error_whitespace_only_fails() -> None:
    data = _valid_agent_data()
    data["error"] = "   "
    with pytest.raises(ValidationError):
        validate_agent_message(data)


def test_agent_error_none_passes() -> None:
    data = _valid_agent_data()
    data["error"] = None
    msg = validate_agent_message(data)
    assert msg.error is None


def test_feedback_text_empty_string_fails() -> None:
    data = _valid_feedback_data()
    data["feedback_text"] = ""
    with pytest.raises(ValidationError):
        validate_user_feedback_message(data)


def test_selected_output_id_blank_fails() -> None:
    data = _valid_decision_data()
    data["selected_output_id"] = "  "
    with pytest.raises(ValidationError):
        validate_decision_message(data)
