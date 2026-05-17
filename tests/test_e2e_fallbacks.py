"""
HMAS E2E Fallback Tests — Faz 15 (Isolation Patched)

Provider ve ExternalEye fallback senaryolarını E2E test eder.
Her pipeline kurulumunda api_client + external_eye explicit verilir.
Network çağrısı yok, deterministic, env-agnostic.
"""

from __future__ import annotations

import uuid

import pytest

from config.settings import GemmaProviderSettings, ExternalEyeSettings
from contracts.message_schema import (
    ExecutionMode,
    RoadmapRequest,
)
from core.api_client import ApiClient
from core.external_eye import ExternalEye
from core.pipeline import MentorAIPipeline, PipelineResult


# ---------------------------------------------------------------------------
# Helpers — her pipeline iki dependency ile kurulur
# ---------------------------------------------------------------------------

def _req(
    question: str = "AI alanında ilerlemek istiyorum, yol haritası ver.",
    mode: ExecutionMode = ExecutionMode.ONLINE,
) -> RoadmapRequest:
    return RoadmapRequest(
        task_id=f"fb-{uuid.uuid4().hex[:8]}",
        student_profile={"education_level": "Üniversite 1. sınıf"},
        user_question=question,
        execution_mode=mode,
    )


def _pipeline_with(
    gemma: GemmaProviderSettings | None = None,
    eye_settings: ExternalEyeSettings | None = None,
) -> MentorAIPipeline:
    """Fully explicit pipeline — env'den hiçbir şey okumaz."""
    g = gemma or GemmaProviderSettings(provider_mode="mock", gemini_api_key=None)
    e = eye_settings or ExternalEyeSettings(external_eye_mode="heuristic")
    return MentorAIPipeline(
        api_client=ApiClient(settings=g),
        external_eye=ExternalEye(settings=e, gemma_settings=g),
    )


def _mock_pipeline() -> MentorAIPipeline:
    """Shortcut: full mock, sıfır network."""
    return _pipeline_with()


# ===========================================================================
# 1. Provider Fallback — E2E
# ===========================================================================

class TestE2EProviderFallback:
    def test_e2e_provider_auto_without_key_does_not_crash(self) -> None:
        gemma = GemmaProviderSettings(provider_mode="auto", gemini_api_key=None)
        pipeline = _pipeline_with(gemma)
        result = pipeline.run(_req(), internet_status="online")

        assert isinstance(result, PipelineResult)
        fo = result.final_output
        assert fo["agent_status"] == "success"
        assert fo["route_name"] == "online_normal"

        raw = result.raw_agent_message.output_payload
        assert raw.get("provider_fallback") is True
        assert "missing Gemini API key" in raw.get("fallback_reason", "")
        assert raw.get("real_provider") is False

    def test_e2e_provider_real_without_key_does_not_crash(self) -> None:
        gemma = GemmaProviderSettings(provider_mode="real", gemini_api_key=None)
        pipeline = _pipeline_with(gemma)
        result = pipeline.run(_req(), internet_status="online")

        assert isinstance(result, PipelineResult)
        assert result.final_output["agent_status"] == "success"

    def test_e2e_provider_mock_no_fallback_marker(self) -> None:
        gemma = GemmaProviderSettings(provider_mode="mock", gemini_api_key=None)
        pipeline = _pipeline_with(gemma)
        result = pipeline.run(_req(), internet_status="online")

        raw = result.raw_agent_message.output_payload
        assert raw.get("provider_fallback") is False


# ===========================================================================
# 2. ExternalEye Fallback — E2E
# ===========================================================================

class TestE2EExternalEyeFallback:
    def test_e2e_external_eye_llm_without_key_falls_back(self) -> None:
        gemma = GemmaProviderSettings(provider_mode="mock", gemini_api_key=None)
        eye = ExternalEyeSettings(external_eye_mode="llm")
        pipeline = _pipeline_with(gemma, eye)
        result = pipeline.run(_req(), internet_status="online")

        assert isinstance(result, PipelineResult)
        assert result.final_output["agent_status"] == "success"

        reason = result.review.reason_summary
        assert "review_fallback=true" in reason
        assert "missing Gemini API key" in reason
        assert "review_provider=heuristic_fallback" in reason
        assert result.review.reviewer_name == "external_eye_heuristic_fallback"

    def test_e2e_external_eye_auto_without_key_falls_back(self) -> None:
        gemma = GemmaProviderSettings(provider_mode="mock", gemini_api_key=None)
        eye = ExternalEyeSettings(external_eye_mode="auto")
        pipeline = _pipeline_with(gemma, eye)
        result = pipeline.run(_req(), internet_status="online")

        assert "review_fallback=true" in result.review.reason_summary

    def test_e2e_external_eye_heuristic_no_fallback(self) -> None:
        gemma = GemmaProviderSettings(provider_mode="mock", gemini_api_key=None)
        eye = ExternalEyeSettings(external_eye_mode="heuristic")
        pipeline = _pipeline_with(gemma, eye)
        result = pipeline.run(_req(), internet_status="online")

        reason = result.review.reason_summary
        assert "review_fallback=false" in reason
        assert "review_provider=heuristic" in reason


# ===========================================================================
# 3. Combined Fallback — Both Provider + ExternalEye
# ===========================================================================

class TestE2ECombinedFallback:
    def test_e2e_both_provider_and_eye_fallback_still_works(self) -> None:
        gemma = GemmaProviderSettings(provider_mode="auto", gemini_api_key=None)
        eye = ExternalEyeSettings(external_eye_mode="llm")
        pipeline = _pipeline_with(gemma, eye)
        result = pipeline.run(_req(), internet_status="online")

        assert isinstance(result, PipelineResult)
        assert result.final_output["agent_status"] == "success"

        # Provider fallback
        raw = result.raw_agent_message.output_payload
        assert raw.get("provider_fallback") is True

        # ExternalEye fallback
        assert "review_fallback=true" in result.review.reason_summary


# ===========================================================================
# 4. Risky Goal + Fallback — Safety Floor
# ===========================================================================

class TestE2ESafetyFloorInFallback:
    def test_e2e_risky_goal_with_provider_fallback_still_checkpoints(self) -> None:
        gemma = GemmaProviderSettings(provider_mode="auto", gemini_api_key=None)
        pipeline = _pipeline_with(gemma)
        result = pipeline.run(
            _req("3 ayda sıfırdan AI engineer olmak istiyorum hiç bilmiyorum"),
            internet_status="online",
        )

        fo = result.final_output
        assert fo["checkpoint_required"] is True
        assert fo["selected_action"] != "approve"

    def test_e2e_risky_goal_with_eye_fallback_still_checkpoints(self) -> None:
        gemma = GemmaProviderSettings(provider_mode="mock", gemini_api_key=None)
        eye = ExternalEyeSettings(external_eye_mode="auto")
        pipeline = _pipeline_with(gemma, eye)
        result = pipeline.run(
            _req("Hiç bilmiyorum 2 ayda AI uzmanı olacağım sıfırdan"),
            internet_status="online",
        )

        fo = result.final_output
        assert fo["checkpoint_required"] is True
        assert fo["selected_action"] != "approve"


# ===========================================================================
# 5. Pipeline Smoke from Request — isolated
# ===========================================================================

class TestE2EPipelineSmokeFromRequest:
    def test_e2e_online_request_produces_result(self) -> None:
        result = _mock_pipeline().run(
            _req("AI öğrenmek istiyorum"), internet_status="online"
        )
        assert isinstance(result, PipelineResult)
        assert result.final_output["route_name"] == "online_normal"

    def test_e2e_offline_request_produces_result(self) -> None:
        result = _mock_pipeline().run(
            _req("Offline plan istiyorum", mode=ExecutionMode.OFFLINE),
            internet_status="offline",
        )
        assert result.final_output["offline_mode"] is True

    def test_e2e_checkpoint_request_produces_result(self) -> None:
        result = _mock_pipeline().run(
            _req(
                "3 ayda sıfırdan AI engineer olmak istiyorum hiç bilmiyorum",
                mode=ExecutionMode.CHECKPOINT,
            ),
            internet_status="online",
        )
        assert result.final_output["checkpoint_required"] is True


# ===========================================================================
# 6. Env Isolation
# ===========================================================================

class TestE2EFallbackEnvIsolation:
    def test_e2e_fallback_tests_do_not_depend_on_global_env(self, monkeypatch) -> None:
        monkeypatch.setenv("PROVIDER_MODE", "auto")
        monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
        monkeypatch.setenv("EXTERNAL_EYE_MODE", "auto")

        result = _mock_pipeline().run(_req(), internet_status="online")
        assert result.raw_agent_message.provider == "mock_google"
        assert "review_provider=heuristic" in result.review.reason_summary

    def test_e2e_network_blocked_still_passes(self, monkeypatch) -> None:
        def _block(*a, **kw):
            raise AssertionError("Network forbidden in E2E tests")

        monkeypatch.setattr("urllib.request.urlopen", _block)

        result = _mock_pipeline().run(_req(), internet_status="online")
        assert result.final_output["agent_status"] == "success"
