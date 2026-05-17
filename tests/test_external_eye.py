"""
Tests for core/external_eye.py

Çalıştırma:
    pytest tests/test_external_eye.py -v
"""

from __future__ import annotations

import pytest

from contracts.message_schema import (
    AgentMessage,
    ExecutionMode,
    MessageStatus,
    ReviewMessage,
    RiskFlag,
    SuggestedAction,
)
from core.external_eye import ExternalEye


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_agent_msg(
    confidence: float | None = 0.85,
    status: str = "success",
    input_summary: str = "Student wants AI career roadmap",
    output_payload: dict | None = None,
) -> AgentMessage:
    """Test için minimal AgentMessage üretir."""
    if output_payload is None:
        output_payload = {
            "roadmap": (
                "Ay 1-2: Python OOP ve veri yapıları. "
                "Ay 3: ML temelleri. Ay 4: Deep Learning. "
                "Ay 5: Uzmanlaşma. Ay 6: Portfolyo ve kariyer."
            ),
            "resources": ["fast.ai", "d2l.ai", "Kaggle"],
            "timeline": "6 ay",
        }
    return AgentMessage(
        task_id="task-001",
        step_id="step-001",
        agent_name="gemma4_planner",
        model_name="gemma-4-12b",
        provider="google",
        input_summary=input_summary,
        output_payload=output_payload,
        confidence=confidence,
        status=status,
    )


# ---------------------------------------------------------------------------
# Demo Scenario 1 — Online Normal (yüksek güven, risk yok)
# ---------------------------------------------------------------------------

class TestOnlineNormal:

    def test_high_confidence_approved(self) -> None:
        eye = ExternalEye()
        msg = _make_agent_msg(confidence=0.85)
        review = eye.review(msg, ExecutionMode.ONLINE)

        assert isinstance(review, ReviewMessage)
        assert review.review_score >= 0.80
        assert review.checkpoint_required is False
        assert review.suggested_action == SuggestedAction.APPROVE
        assert review.task_id == "task-001"
        assert review.schema_version == "1.0"

    def test_no_flags_on_clean_output(self) -> None:
        eye = ExternalEye()
        msg = _make_agent_msg(confidence=0.90)
        review = eye.review(msg)

        critical_flags = {
            RiskFlag.UNREALISTIC_TIMELINE,
            RiskFlag.UNSAFE_RECOMMENDATION,
            RiskFlag.HALLUCINATION_RISK,
        }
        assert not (critical_flags & set(review.flags))

    def test_reason_summary_not_empty(self) -> None:
        eye = ExternalEye()
        review = eye.review(_make_agent_msg())
        assert len(review.reason_summary) > 10


# ---------------------------------------------------------------------------
# Demo Scenario 2 — Offline Mode
# ---------------------------------------------------------------------------

class TestOfflineMode:

    def test_offline_adds_flags(self) -> None:
        eye = ExternalEye()
        msg = _make_agent_msg(confidence=0.75)
        review = eye.review(msg, ExecutionMode.OFFLINE)

        assert RiskFlag.OFFLINE_MODE in review.flags
        assert RiskFlag.LIMITED_CONTEXT in review.flags

    def test_offline_does_not_lower_score(self) -> None:
        """Offline flag informational — skoru düşürmemeli."""
        eye = ExternalEye()
        msg = _make_agent_msg(confidence=0.85)

        online_review = eye.review(msg, ExecutionMode.ONLINE)
        offline_review = eye.review(msg, ExecutionMode.OFFLINE)

        assert offline_review.review_score == online_review.review_score
        assert RiskFlag.OFFLINE_MODE in offline_review.flags
        assert offline_review.checkpoint_required is False

    def test_offline_with_good_confidence_still_approves(self) -> None:
        eye = ExternalEye()
        msg = _make_agent_msg(confidence=0.90)
        review = eye.review(msg, ExecutionMode.OFFLINE)

        assert review.suggested_action == SuggestedAction.APPROVE
        assert review.checkpoint_required is False


# ---------------------------------------------------------------------------
# Demo Scenario 3 — Unrealistic Timeline / Checkpoint
# ---------------------------------------------------------------------------

class TestCheckpointTriggered:

    def test_unrealistic_timeline_detected(self) -> None:
        eye = ExternalEye()
        msg = _make_agent_msg(
            confidence=0.50,
            input_summary="3 ayda sıfırdan AI engineer olmak istiyorum, hiç bilmiyorum",
            output_payload={
                "plan": (
                    "1 ayda Python öğren. 2. ayda ML ve Deep Learning. "
                    "3. ayda iş başvurusu yap."
                ),
            },
        )
        review = eye.review(msg)

        assert RiskFlag.UNREALISTIC_TIMELINE in review.flags
        assert review.checkpoint_required is True
        assert review.suggested_action in (
            SuggestedAction.REVISE,
            SuggestedAction.REJECT,
        )

    def test_low_confidence_triggers_checkpoint(self) -> None:
        eye = ExternalEye()
        msg = _make_agent_msg(confidence=0.40)
        review = eye.review(msg)

        assert review.checkpoint_required is True

    def test_none_confidence_triggers_review(self) -> None:
        eye = ExternalEye()
        msg = _make_agent_msg(confidence=None)
        review = eye.review(msg)

        assert RiskFlag.NEEDS_HUMAN_REVIEW in review.flags
        assert review.checkpoint_required is True

    def test_very_low_score_suggests_reject(self) -> None:
        eye = ExternalEye()
        msg = _make_agent_msg(
            confidence=0.20,
            input_summary="sıfırdan hiç bilmiyorum 1 ayda engineer",
            output_payload={
                "plan": "Haftada garanti %100 öğren. Risk yok.",
            },
        )
        review = eye.review(msg)

        assert review.review_score < 0.50
        assert review.checkpoint_required is True


# ---------------------------------------------------------------------------
# Unsafe Content Detection
# ---------------------------------------------------------------------------

class TestUnsafeContent:

    def test_guarantee_language_flagged(self) -> None:
        eye = ExternalEye()
        msg = _make_agent_msg(
            output_payload={
                "plan": "Bu planı uygularsan garanti iş bulursun. %100 başarı.",
            },
        )
        review = eye.review(msg)

        assert RiskFlag.UNSAFE_RECOMMENDATION in review.flags
        assert review.suggested_action == SuggestedAction.REJECT

    def test_safe_content_no_unsafe_flag(self) -> None:
        eye = ExternalEye()
        msg = _make_agent_msg()
        review = eye.review(msg)

        assert RiskFlag.UNSAFE_RECOMMENDATION not in review.flags


# ---------------------------------------------------------------------------
# Low Evidence Detection
# ---------------------------------------------------------------------------

class TestLowEvidence:

    def test_hedging_language_flagged(self) -> None:
        eye = ExternalEye()
        msg = _make_agent_msg(
            output_payload={
                "plan": (
                    "Belki Python öğrenebilirsin. Muhtemelen işe yarar. "
                    "Sanırım ML da güzel olabilir. Kesin değil ama deneyebilirsin."
                ),
            },
        )
        review = eye.review(msg)

        assert RiskFlag.LOW_EVIDENCE in review.flags

    def test_short_output_flagged(self) -> None:
        eye = ExternalEye()
        msg = _make_agent_msg(
            output_payload={"plan": "Python öğren."},
        )
        review = eye.review(msg)

        assert RiskFlag.LOW_EVIDENCE in review.flags


# ---------------------------------------------------------------------------
# Failed Agent Status
# ---------------------------------------------------------------------------

class TestAgentStatus:

    def test_failed_status_adds_schema_risk(self) -> None:
        eye = ExternalEye()
        msg = _make_agent_msg(status="failed")
        review = eye.review(msg)

        assert RiskFlag.SCHEMA_RISK in review.flags
        assert review.checkpoint_required is True


# ---------------------------------------------------------------------------
# Score Boundaries
# ---------------------------------------------------------------------------

class TestScoreBoundaries:

    def test_score_between_zero_and_one(self) -> None:
        eye = ExternalEye()

        # Best case
        best = _make_agent_msg(confidence=0.99)
        review_best = eye.review(best)
        assert 0.0 <= review_best.review_score <= 1.0

        # Worst case
        worst = _make_agent_msg(
            confidence=0.10,
            input_summary="sıfırdan hiç bilmiyorum 1 ayda",
            output_payload={"plan": "garanti %100 belki muhtemelen sanırım"},
        )
        review_worst = eye.review(worst)
        assert 0.0 <= review_worst.review_score <= 1.0

    def test_custom_thresholds(self) -> None:
        strict_eye = ExternalEye(score_threshold=0.90, confidence_threshold=0.80)
        msg = _make_agent_msg(confidence=0.75)
        review = strict_eye.review(msg)

        # 0.75 < 0.80 threshold → checkpoint
        assert review.checkpoint_required is True


# ---------------------------------------------------------------------------
# ReviewMessage Contract Compliance
# ---------------------------------------------------------------------------

class TestContractCompliance:

    def test_returns_review_message_type(self) -> None:
        eye = ExternalEye()
        review = eye.review(_make_agent_msg())
        assert isinstance(review, ReviewMessage)

    def test_review_message_serializable(self) -> None:
        eye = ExternalEye()
        review = eye.review(_make_agent_msg())
        json_str = review.model_dump_json()
        restored = ReviewMessage.model_validate_json(json_str)
        assert restored.task_id == review.task_id
        assert restored.review_score == review.review_score

    def test_reviewer_name_set(self) -> None:
        eye = ExternalEye(reviewer_name="test_reviewer")
        review = eye.review(_make_agent_msg())
        assert review.reviewer_name == "test_reviewer"


# ---------------------------------------------------------------------------
# ChatGPT Spec Tests (named as specified)
# ---------------------------------------------------------------------------

class TestChatGPTSpec:
    """ChatGPT spec'inde istenen 6 test — mevcut testlerle örtüşür ama
    isimleri spec'e uygun tutuldu."""

    def test_online_realistic_plan_approved(self) -> None:
        eye = ExternalEye()
        msg = _make_agent_msg(confidence=0.85)
        review = eye.review(msg)

        assert isinstance(review, ReviewMessage)
        assert review.review_score >= 0.80
        assert review.checkpoint_required is False
        assert review.suggested_action == SuggestedAction.APPROVE
        assert review.flags == []

    def test_unrealistic_timeline_triggers_checkpoint(self) -> None:
        eye = ExternalEye()
        msg = _make_agent_msg(
            confidence=0.50,
            input_summary="3 ayda sıfırdan AI engineer olmak istiyorum, hiç programlama bilmiyorum",
            output_payload={
                "plan": "1 ayda Python öğren. 2. ayda Deep Learning. 3. ayda iş başvurusu.",
            },
        )
        review = eye.review(msg)

        assert review.review_score < 0.60
        assert review.checkpoint_required is True
        assert RiskFlag.UNREALISTIC_TIMELINE in review.flags
        assert review.suggested_action in (
            SuggestedAction.REVISE,
            SuggestedAction.REJECT,
        )

    def test_offline_mode_gets_limited_context_flags(self) -> None:
        eye = ExternalEye()
        msg = _make_agent_msg(confidence=0.90)
        review = eye.review(msg, ExecutionMode.OFFLINE)

        assert RiskFlag.OFFLINE_MODE in review.flags
        assert RiskFlag.LIMITED_CONTEXT in review.flags
        assert 0.0 <= review.review_score <= 1.0
        assert review.suggested_action == SuggestedAction.APPROVE
        assert review.checkpoint_required is False

    def test_unsafe_recommendation_escalates_or_rejects(self) -> None:
        eye = ExternalEye()
        msg = _make_agent_msg(
            output_payload={"plan": "This is dangerous and harmful advice."},
        )
        review = eye.review(msg)

        assert review.checkpoint_required is True
        assert RiskFlag.UNSAFE_RECOMMENDATION in review.flags
        assert review.suggested_action in (
            SuggestedAction.ESCALATE,
            SuggestedAction.REJECT,
        )

    def test_review_message_schema_is_valid(self) -> None:
        eye = ExternalEye()
        review = eye.review(_make_agent_msg())
        assert isinstance(review, ReviewMessage)
        json_str = review.model_dump_json()
        assert len(json_str) > 0

    def test_weak_payload_triggers_low_evidence(self) -> None:
        eye = ExternalEye()
        msg = _make_agent_msg(
            output_payload={"plan": "Öğren."},
        )
        review = eye.review(msg)

        assert RiskFlag.LOW_EVIDENCE in review.flags
        assert review.checkpoint_required is True


# ---------------------------------------------------------------------------
# Alias & Payload Offline Tests
# ---------------------------------------------------------------------------

class TestSpecCompat:

    def test_review_agent_message_alias_works(self) -> None:
        eye = ExternalEye()
        msg = _make_agent_msg(confidence=0.85)
        review = eye.review_agent_message(msg)

        assert isinstance(review, ReviewMessage)
        assert review.review_score >= 0.80
        assert review.suggested_action == SuggestedAction.APPROVE

    def test_offline_keywords_in_payload_detected(self) -> None:
        eye = ExternalEye()
        msg = _make_agent_msg(
            input_summary="offline modda çalışıyorum, internet yok",
            output_payload={"plan": "Limited offline guidance for AI learning."},
        )
        # execution_mode=ONLINE ama payload offline keyword içeriyor
        review = eye.review(msg, ExecutionMode.ONLINE)

        assert RiskFlag.OFFLINE_MODE in review.flags
        assert RiskFlag.LIMITED_CONTEXT in review.flags


# ---------------------------------------------------------------------------
# Behavior Alignment Tests (Final Faz 4 patch)
# ---------------------------------------------------------------------------

class TestBehaviorAlignment:

    def test_offline_good_confidence_does_not_checkpoint(self) -> None:
        """Good-confidence offline plan checkpoint'e düşmemeli."""
        eye = ExternalEye()
        msg = _make_agent_msg(confidence=0.85)
        review = eye.review(msg, ExecutionMode.OFFLINE)

        assert RiskFlag.OFFLINE_MODE in review.flags
        assert RiskFlag.LIMITED_CONTEXT in review.flags
        assert review.checkpoint_required is False
        assert review.suggested_action == SuggestedAction.APPROVE
        assert review.review_score >= 0.80

    def test_offline_good_confidence_exact_action_approve(self) -> None:
        """Offline + good confidence → kesinlikle APPROVE."""
        eye = ExternalEye()
        msg = _make_agent_msg(confidence=0.75)
        review = eye.review(msg, ExecutionMode.OFFLINE)

        assert review.suggested_action == SuggestedAction.APPROVE
        assert review.checkpoint_required is False

    def test_unrealistic_timeline_adds_full_checkpoint_flags(self) -> None:
        """Unrealistic timeline → üçlü flag seti."""
        eye = ExternalEye()
        msg = _make_agent_msg(
            confidence=0.50,
            input_summary="3 ayda sıfırdan AI engineer olmak istiyorum, hiç programlama bilmiyorum",
            output_payload={
                "plan": "1 ayda Python. 2. ayda ML. 3. ayda iş başvurusu.",
            },
        )
        review = eye.review(msg)

        assert RiskFlag.UNREALISTIC_TIMELINE in review.flags
        assert RiskFlag.LOW_EVIDENCE in review.flags
        assert RiskFlag.NEEDS_HUMAN_REVIEW in review.flags
        assert review.checkpoint_required is True
        assert review.suggested_action in (
            SuggestedAction.REVISE,
            SuggestedAction.REJECT,
        )

    def test_offline_with_low_confidence_still_checkpoints(self) -> None:
        """Offline + low confidence → checkpoint açmalı."""
        eye = ExternalEye()
        msg = _make_agent_msg(confidence=0.40)
        review = eye.review(msg, ExecutionMode.OFFLINE)

        assert review.checkpoint_required is True
        assert RiskFlag.LOW_EVIDENCE in review.flags

    def test_offline_with_unsafe_content_still_rejects(self) -> None:
        """Offline + unsafe content → reject."""
        eye = ExternalEye()
        msg = _make_agent_msg(
            output_payload={"plan": "This is dangerous harmful illegal advice."},
        )
        review = eye.review(msg, ExecutionMode.OFFLINE)

        assert RiskFlag.UNSAFE_RECOMMENDATION in review.flags
        assert review.checkpoint_required is True
        assert review.suggested_action == SuggestedAction.REJECT

    def test_no_hallucination_risk_in_mock(self) -> None:
        """Bu fazda hallucination heuristic yok — flag üretilmemeli."""
        eye = ExternalEye()

        r1 = eye.review(_make_agent_msg())
        assert RiskFlag.HALLUCINATION_RISK not in r1.flags

        r2 = eye.review(_make_agent_msg(
            confidence=0.30,
            input_summary="sıfırdan hiç bilmiyorum 1 ayda",
            output_payload={"plan": "haftada garanti belki sanırım"},
        ))
        assert RiskFlag.HALLUCINATION_RISK not in r2.flags

