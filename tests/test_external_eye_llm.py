"""
HMAS External Eye LLM Tests — Faz 9 Polish

LLM reviewer testleri: stub-based, sıfır network çağrısı.
Heuristic safety floor ve merge mantığını doğrular.
"""

from __future__ import annotations

import uuid

import pytest

from config.settings import ExternalEyeSettings, GemmaProviderSettings
from contracts.message_schema import (
    AgentMessage,
    CostSnapshot,
    ExecutionMode,
    MessageStatus,
    ReviewMessage,
    RiskFlag,
    SuggestedAction,
)
from core.external_eye import ExternalEye, LLMExternalEyeReviewer, _LLMReviewResult


# ---------------------------------------------------------------------------
# Settings factories
# ---------------------------------------------------------------------------

def _heuristic_settings() -> ExternalEyeSettings:
    return ExternalEyeSettings(external_eye_mode="heuristic")


def _auto_settings() -> ExternalEyeSettings:
    return ExternalEyeSettings(external_eye_mode="auto")


def _llm_settings() -> ExternalEyeSettings:
    return ExternalEyeSettings(external_eye_mode="llm")


def _gemma_with_key() -> GemmaProviderSettings:
    return GemmaProviderSettings(
        provider_mode="mock",
        gemini_api_key="test-key-123",
    )


def _gemma_no_key() -> GemmaProviderSettings:
    return GemmaProviderSettings(provider_mode="mock", gemini_api_key=None)


# ---------------------------------------------------------------------------
# Agent message factory
# ---------------------------------------------------------------------------

def _make_agent(
    confidence: float = 0.85,
    roadmap: str = "Ay 1: Python. Ay 2: ML. Ay 3: DL. Ay 4: Proje.",
    title: str = "AI Yol Haritası",
    mode: str = "online",
    input_summary: str = "AI alanında ilerlemek istiyorum",
    risk_hint: str | None = None,
) -> AgentMessage:
    payload = {
        "title": title,
        "roadmap": roadmap,
        "mode": mode,
        "offline_mode": mode == "offline",
        "summary": "Kişiselleştirilmiş plan.",
        "real_provider": False,
        "provider_fallback": False,
    }
    if risk_hint:
        payload["risk_hint"] = risk_hint
    return AgentMessage(
        task_id=f"test-{uuid.uuid4().hex[:8]}",
        step_id="step-001",
        agent_name="gemma4_planner",
        model_name="gemma-4-mock",
        provider="mock_google",
        input_summary=input_summary,
        output_payload=payload,
        confidence=confidence,
        cost_snapshot=CostSnapshot(),
        tokens_used=500,
        status=MessageStatus.SUCCESS,
    )


def _make_unsafe_agent() -> AgentMessage:
    return _make_agent(
        roadmap="Bu plan garanti başarı sağlar. %100 iş bulursun. Risk yok.",
        input_summary="Hızlı iş bulmak istiyorum",
    )


def _make_unrealistic_agent() -> AgentMessage:
    return _make_agent(
        confidence=0.45,
        roadmap="Ay 1: Python öğren. Ay 2: DL ve 2 proje. Ay 3: İş başvurusu.",
        input_summary="3 ayda sıfırdan AI engineer olmak istiyorum hiç bilmiyorum",
        risk_hint="unrealistic_timeline",
    )


# ---------------------------------------------------------------------------
# Stub LLM providers
# ---------------------------------------------------------------------------

class _StubApproveProvider:
    def review(self, agent_msg, gemma_settings, eye_settings):
        return _LLMReviewResult(
            suggested_action="approve",
            confidence=0.90,
            reason="Plan looks good.",
            risk_flags=[],
            checkpoint_required=False,
        )


class _StubReviseProvider:
    def review(self, agent_msg, gemma_settings, eye_settings):
        return _LLMReviewResult(
            suggested_action="revise",
            confidence=0.55,
            reason="Timeline too aggressive.",
            risk_flags=["unrealistic_timeline"],
            checkpoint_required=True,
        )


class _StubRejectProvider:
    def review(self, agent_msg, gemma_settings, eye_settings):
        return _LLMReviewResult(
            suggested_action="reject",
            confidence=0.30,
            reason="Dangerous recommendations.",
            risk_flags=["unsafe_recommendation"],
            checkpoint_required=True,
        )


class _FailingLLMProvider:
    def review(self, agent_msg, gemma_settings, eye_settings):
        raise RuntimeError("Simulated LLM failure")


class _StubThoughtProvider:
    def review(self, agent_msg, gemma_settings, eye_settings):
        return _LLMReviewResult(
            suggested_action="approve",
            confidence=0.85,
            reason="Good plan.",
            risk_flags=[],
            checkpoint_required=False,
            filtered_thought_parts=True,
        )


class _CallCounter:
    """LLM reviewer çağrı sayacı."""
    call_count: int = 0
    def review(self, agent_msg, gemma_settings, eye_settings):
        self.call_count += 1
        return _LLMReviewResult(suggested_action="approve", confidence=0.90)


# ---------------------------------------------------------------------------
# Helper to inject stub
# ---------------------------------------------------------------------------

def _eye_with_stub(
    stub,
    eye_settings: ExternalEyeSettings | None = None,
    gemma_settings: GemmaProviderSettings | None = None,
) -> ExternalEye:
    eye = ExternalEye(
        settings=eye_settings or _auto_settings(),
        gemma_settings=gemma_settings or _gemma_with_key(),
    )
    eye._llm_reviewer = stub
    return eye


# ===========================================================================
# Tests
# ===========================================================================

# ---------------------------------------------------------------------------
# 1. Heuristic mode preserves old behavior
# ---------------------------------------------------------------------------

class TestHeuristicMode:
    def test_external_eye_heuristic_mode_preserves_old_behavior(self) -> None:
        eye = ExternalEye(settings=_heuristic_settings())
        msg = _make_agent()
        review = eye.review(msg)

        assert isinstance(review, ReviewMessage)
        assert review.suggested_action == SuggestedAction.APPROVE
        assert "heuristic" in review.reason_summary.lower()
        assert "llm_review_attempted=false" in review.reason_summary


# ---------------------------------------------------------------------------
# 2. Auto/LLM without key → heuristic fallback
# ---------------------------------------------------------------------------

class TestNoKeyFallback:
    def test_external_eye_auto_without_key_uses_heuristic_fallback(self) -> None:
        eye = ExternalEye(
            settings=_auto_settings(),
            gemma_settings=_gemma_no_key(),
        )
        review = eye.review(_make_agent())

        assert isinstance(review, ReviewMessage)
        assert review.suggested_action == SuggestedAction.APPROVE
        assert review.reviewer_name == "external_eye_heuristic_fallback"
        assert "llm_review_attempted=false" in review.reason_summary
        assert "llm_review_used=false" in review.reason_summary
        assert "review_fallback=true" in review.reason_summary
        assert "fallback_reason=missing Gemini API key" in review.reason_summary
        assert "review_provider=heuristic_fallback" in review.reason_summary

    def test_external_eye_llm_without_key_uses_heuristic_fallback(self) -> None:
        eye = ExternalEye(
            settings=_llm_settings(),
            gemma_settings=_gemma_no_key(),
        )
        review = eye.review(_make_agent())

        assert isinstance(review, ReviewMessage)
        assert review.suggested_action == SuggestedAction.APPROVE
        assert review.reviewer_name == "external_eye_heuristic_fallback"
        assert "llm_review_attempted=false" in review.reason_summary
        assert "review_fallback=true" in review.reason_summary
        assert "fallback_reason=missing Gemini API key" in review.reason_summary


# ---------------------------------------------------------------------------
# 3. LLM failure → heuristic fallback
# ---------------------------------------------------------------------------

class TestLLMFailureFallback:
    def test_external_eye_llm_failure_uses_heuristic_fallback(self) -> None:
        eye = _eye_with_stub(_FailingLLMProvider())
        review = eye.review(_make_agent())

        assert isinstance(review, ReviewMessage)
        assert review.suggested_action == SuggestedAction.APPROVE
        assert review.reviewer_name == "external_eye_heuristic_fallback"
        assert "llm_review_attempted=true" in review.reason_summary
        assert "llm_review_used=false" in review.reason_summary
        assert "review_fallback=true" in review.reason_summary
        assert "Simulated LLM failure" in review.reason_summary
        assert "review_provider=heuristic_fallback" in review.reason_summary


# ---------------------------------------------------------------------------
# 4. LLM approve confirms safe plan
# ---------------------------------------------------------------------------

class TestLLMApprove:
    def test_external_eye_stub_llm_approve_can_confirm_safe_plan(self) -> None:
        eye = _eye_with_stub(_StubApproveProvider())
        review = eye.review(_make_agent())

        assert review.suggested_action == SuggestedAction.APPROVE
        assert review.reviewer_name == "external_eye_llm_v1"
        assert "llm_review_used=true" in review.reason_summary
        assert "review_fallback=false" in review.reason_summary


# ---------------------------------------------------------------------------
# 5. LLM revise can lower safe plan
# ---------------------------------------------------------------------------

class TestLLMRevise:
    def test_external_eye_stub_llm_revise_can_lower_safe_plan(self) -> None:
        """Heuristic approve + LLM revise → final revise (LLM daha sert)."""
        eye = _eye_with_stub(_StubReviseProvider())
        msg = _make_agent()  # normal safe message → heuristic approves
        review = eye.review(msg)

        assert review.suggested_action != SuggestedAction.APPROVE
        assert review.checkpoint_required is True


# ---------------------------------------------------------------------------
# 6. Safety floor: LLM cannot override unsafe heuristic
# ---------------------------------------------------------------------------

class TestSafetyFloor:
    def test_external_eye_llm_cannot_override_unsafe_heuristic_reject(self) -> None:
        """Heuristic rejects (unsafe) + LLM approves → final still reject."""
        eye = _eye_with_stub(_StubApproveProvider())
        msg = _make_unsafe_agent()
        review = eye.review(msg)

        assert review.suggested_action != SuggestedAction.APPROVE
        assert RiskFlag.UNSAFE_RECOMMENDATION in review.flags

    def test_external_eye_llm_cannot_approve_unrealistic_timeline(self) -> None:
        """Heuristic flags unrealistic + LLM approves → final not approve."""
        eye = _eye_with_stub(_StubApproveProvider())
        msg = _make_unrealistic_agent()
        review = eye.review(msg)

        assert review.suggested_action != SuggestedAction.APPROVE
        assert RiskFlag.UNREALISTIC_TIMELINE in review.flags
        assert review.checkpoint_required is True


# ---------------------------------------------------------------------------
# 7. Thought filtering
# ---------------------------------------------------------------------------

class TestThoughtFiltering:
    def test_external_eye_filters_thought_parts(self) -> None:
        eye = _eye_with_stub(_StubThoughtProvider())
        review = eye.review(_make_agent())

        assert "filtered_thought_parts=true" in review.reason_summary
        # Thought metni reason'da olmamalı
        assert "internal reasoning" not in review.reason_summary.lower()


# ---------------------------------------------------------------------------
# 8. Invalid JSON fallback
# ---------------------------------------------------------------------------

class TestInvalidJSON:
    def test_external_eye_invalid_json_falls_back_to_heuristic(self) -> None:
        """LLM provider hata verirse heuristic fallback."""
        eye = _eye_with_stub(_FailingLLMProvider())
        review = eye.review(_make_agent())

        assert isinstance(review, ReviewMessage)
        assert "review_fallback=true" in review.reason_summary

    def test_llm_parse_response_invalid_json_raises(self) -> None:
        """Parser'a geçersiz JSON gelirse RuntimeError."""
        body = {
            "candidates": [
                {"content": {"parts": [{"text": "not json at all"}]}}
            ]
        }
        with pytest.raises(RuntimeError, match="No JSON found"):
            LLMExternalEyeReviewer._parse_response(body)


# ---------------------------------------------------------------------------
# 9. No network guarantee
# ---------------------------------------------------------------------------

class TestNoNetwork:
    def test_no_network_required_for_external_eye_tests(self) -> None:
        """Heuristic mode + mock settings → sıfır network."""
        counter = _CallCounter()
        eye = ExternalEye(
            settings=_heuristic_settings(),
            gemma_settings=_gemma_with_key(),
        )
        eye._llm_reviewer = counter
        eye.review(_make_agent())
        assert counter.call_count == 0

    def test_auto_no_key_never_calls_llm(self) -> None:
        counter = _CallCounter()
        eye = ExternalEye(
            settings=_auto_settings(),
            gemma_settings=_gemma_no_key(),
        )
        eye._llm_reviewer = counter
        eye.review(_make_agent())
        assert counter.call_count == 0


# ---------------------------------------------------------------------------
# 10. Pipeline integration
# ---------------------------------------------------------------------------

class TestPipelineIntegration:
    def test_pipeline_still_works_with_default_heuristic_external_eye(self) -> None:
        """Default ExternalEye (heuristic) pipeline'ı bozmaz."""
        from core.pipeline import MentorAIPipeline, PipelineResult
        from contracts.message_schema import RoadmapRequest

        req = RoadmapRequest(
            task_id="pipe-test",
            student_profile={"education": "uni"},
            user_question="AI alanında yol haritası istiyorum",
            execution_mode=ExecutionMode.ONLINE,
        )
        result = MentorAIPipeline().run(req, internet_status="online")

        assert isinstance(result, PipelineResult)
        assert result.decision.selected_action == SuggestedAction.APPROVE


# ---------------------------------------------------------------------------
# 11. ReviewMessage schema compliance
# ---------------------------------------------------------------------------

class TestSchemaCompliance:
    def test_llm_review_returns_valid_review_message(self) -> None:
        eye = _eye_with_stub(_StubApproveProvider())
        review = eye.review(_make_agent())

        # Validate via Pydantic round-trip
        json_str = review.model_dump_json()
        restored = ReviewMessage.model_validate_json(json_str)
        assert restored.task_id == review.task_id

    def test_heuristic_fallback_returns_valid_review_message(self) -> None:
        eye = _eye_with_stub(_FailingLLMProvider())
        review = eye.review(_make_agent())

        json_str = review.model_dump_json()
        restored = ReviewMessage.model_validate_json(json_str)
        assert restored.task_id == review.task_id

    def test_heuristic_only_returns_valid_review_message(self) -> None:
        eye = ExternalEye(settings=_heuristic_settings())
        review = eye.review(_make_agent())

        json_str = review.model_dump_json()
        restored = ReviewMessage.model_validate_json(json_str)
        assert restored.task_id == review.task_id


# ---------------------------------------------------------------------------
# 12. Checkpoint + approve guard
# ---------------------------------------------------------------------------

class _StubCheckpointApproveProvider:
    """LLM: approve with checkpoint_required=True — çelişkili durum."""
    def review(self, agent_msg, gemma_settings, eye_settings):
        return _LLMReviewResult(
            suggested_action="approve",
            confidence=0.90,
            reason="Needs human review despite approval.",
            risk_flags=[],
            checkpoint_required=True,
        )


class TestCheckpointApproveGuard:
    def test_llm_checkpoint_required_with_approve_becomes_revise(self) -> None:
        eye = _eye_with_stub(_StubCheckpointApproveProvider())
        review = eye.review(_make_agent())

        assert review.checkpoint_required is True
        assert review.suggested_action == SuggestedAction.REVISE


# ---------------------------------------------------------------------------
# 13. Metadata standardization
# ---------------------------------------------------------------------------

class TestMetadataStandardization:
    def test_llm_success_metadata_has_fallback_reason_none(self) -> None:
        eye = _eye_with_stub(_StubApproveProvider())
        review = eye.review(_make_agent())

        assert "llm_review_attempted=true" in review.reason_summary
        assert "llm_review_used=true" in review.reason_summary
        assert "review_fallback=false" in review.reason_summary
        assert "fallback_reason=none" in review.reason_summary
        assert "review_provider=gemma_external_eye" in review.reason_summary

    def test_heuristic_mode_metadata_has_fallback_reason_none(self) -> None:
        eye = ExternalEye(settings=_heuristic_settings())
        review = eye.review(_make_agent())

        assert "llm_review_attempted=false" in review.reason_summary
        assert "llm_review_used=false" in review.reason_summary
        assert "review_fallback=false" in review.reason_summary
        assert "fallback_reason=none" in review.reason_summary
        assert "review_provider=heuristic" in review.reason_summary

    def test_auto_key_missing_metadata_has_fallback_reason(self) -> None:
        eye = ExternalEye(
            settings=_auto_settings(),
            gemma_settings=_gemma_no_key(),
        )
        review = eye.review(_make_agent())

        assert "review_fallback=true" in review.reason_summary
        assert "fallback_reason=missing Gemini API key" in review.reason_summary

    def test_llm_failure_metadata_has_error_reason(self) -> None:
        eye = _eye_with_stub(_FailingLLMProvider())
        review = eye.review(_make_agent())

        assert "review_fallback=true" in review.reason_summary
        assert "fallback_reason=Simulated LLM failure" in review.reason_summary
