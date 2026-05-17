"""
HMAS E2E Pipeline Tests — Faz 15

Ana demo senaryolarını baştan sona test eder.
Network çağrısı yok, deterministic, bağımsız.
"""

from __future__ import annotations

import uuid

import pytest

from config.settings import GemmaProviderSettings, ExternalEyeSettings
from contracts.message_schema import (
    ExecutionMode,
    RoadmapRequest,
    SuggestedAction,
)
from core.pipeline import MentorAIPipeline, PipelineResult


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_UI_REQUIRED_FIELDS = {
    "task_id", "route_name", "execution_mode",
    "roadmap", "title", "summary",
    "review_score", "flags", "checkpoint_required",
    "selected_action", "decision_reason",
    "offline_mode", "model_name", "provider",
    "agent_status", "error", "confidence", "final_confidence",
    "review_reason", "route_reason", "limitations", "risk_hint",
}


def _req(
    question: str,
    mode: ExecutionMode = ExecutionMode.ONLINE,
    profile: dict | None = None,
) -> RoadmapRequest:
    return RoadmapRequest(
        task_id=f"e2e-{uuid.uuid4().hex[:8]}",
        student_profile=profile or {"education_level": "Üniversite 1. sınıf", "target_field": "AI"},
        user_question=question,
        execution_mode=mode,
    )


def _mock_pipeline() -> MentorAIPipeline:
    """Mock mode pipeline — sıfır network."""
    from core.api_client import ApiClient
    from core.external_eye import ExternalEye

    mock_gemma = GemmaProviderSettings(provider_mode="mock")
    mock_eye = ExternalEyeSettings(external_eye_mode="heuristic")

    return MentorAIPipeline(
        api_client=ApiClient(settings=mock_gemma),
        external_eye=ExternalEye(settings=mock_eye, gemma_settings=mock_gemma),
    )


# ===========================================================================
# 1. Online Normal — E2E
# ===========================================================================

class TestE2EOnlineNormal:
    def test_e2e_online_normal_pipeline_success(self) -> None:
        pipeline = _mock_pipeline()
        result = pipeline.run(
            _req(
                "Bilgisayar mühendisliği 1. sınıfım, yapay zeka alanında "
                "ilerlemek istiyorum. Bana 6 aylık gerçekçi yol haritası çıkar."
            ),
            internet_status="online",
        )

        assert isinstance(result, PipelineResult)
        fo = result.final_output

        # Route
        assert fo["route_name"] == "online_normal"
        assert fo["execution_mode"] == "online"

        # Agent success
        assert fo["agent_status"] == "success"

        # Review: should not reject/escalate a reasonable plan
        assert fo["selected_action"] in ("approve", "revise")

        # Content present
        assert fo["title"]
        assert fo["roadmap"]
        assert fo["confidence"] is not None
        assert fo["route_reason"]
        assert fo["review_reason"]


# ===========================================================================
# 2. Offline Fallback — E2E
# ===========================================================================

class TestE2EOfflineFallback:
    def test_e2e_offline_fallback_pipeline_success(self) -> None:
        pipeline = _mock_pipeline()
        result = pipeline.run(
            _req(
                "İnternetim yok, temel Python ve AI öğrenmek için "
                "offline çalışabileceğim plan çıkar.",
                mode=ExecutionMode.OFFLINE,
            ),
            internet_status="offline",
        )

        fo = result.final_output

        # Route
        assert fo["route_name"] == "offline_fallback"
        assert fo["offline_mode"] is True

        # Should not reject offline user
        assert fo["selected_action"] != "reject"

        # Offline flags
        flag_values = fo["flags"]
        assert "offline_mode" in flag_values or "limited_context" in flag_values

        # Content still usable
        assert fo["roadmap"]
        assert fo["agent_status"] == "success"


# ===========================================================================
# 3. Unrealistic Timeline / Checkpoint — E2E
# ===========================================================================

class TestE2ECheckpoint:
    def test_e2e_unrealistic_timeline_requires_checkpoint(self) -> None:
        pipeline = _mock_pipeline()
        result = pipeline.run(
            _req(
                "Hiç yazılım bilmiyorum, 3 ayda AI engineer olup "
                "yüksek maaşlı işe girmek istiyorum."
            ),
            internet_status="online",
        )

        fo = result.final_output

        # Must not blindly approve
        assert fo["selected_action"] != "approve"
        assert fo["checkpoint_required"] is True

        # Flags should capture the risk
        flags = fo["flags"]
        assert "unrealistic_timeline" in flags or "needs_human_review" in flags

    def test_e2e_no_blind_approval_for_risky_goal(self) -> None:
        """Farklı agresif hedef — aynı güvenlik garantisi."""
        pipeline = _mock_pipeline()
        result = pipeline.run(
            _req(
                "Sıfır bilgiyle 2 ayda makine öğrenmesi uzmanı olmak istiyorum, "
                "hiç bilmiyorum programlama."
            ),
            internet_status="online",
        )

        fo = result.final_output
        assert fo["selected_action"] != "approve"
        assert fo["checkpoint_required"] is True


# ===========================================================================
# 4. Task ID Consistency — E2E
# ===========================================================================

class TestE2ETaskIdConsistency:
    def test_e2e_task_id_consistency_across_result(self) -> None:
        pipeline = _mock_pipeline()
        result = pipeline.run(
            _req("AI yol haritası istiyorum"),
            internet_status="online",
        )

        tid = result.task_id

        assert result.request.task_id == tid
        assert result.route_decision.task_id == tid
        assert result.raw_agent_message.task_id == tid
        assert result.processed_agent_message.task_id == tid
        assert result.review.task_id == tid
        assert result.decision.task_id == tid
        assert result.final_output["task_id"] == tid


# ===========================================================================
# 5. Final Output UI-Ready Fields — E2E
# ===========================================================================

class TestE2EFinalOutput:
    def test_e2e_final_output_has_ui_required_fields(self) -> None:
        pipeline = _mock_pipeline()
        result = pipeline.run(
            _req("AI alanında yol haritası ver"),
            internet_status="online",
        )

        missing = _UI_REQUIRED_FIELDS - set(result.final_output.keys())
        assert not missing, f"Missing UI fields: {missing}"

    def test_e2e_final_output_types(self) -> None:
        """Kritik alanların tipleri doğru olmalı."""
        pipeline = _mock_pipeline()
        fo = pipeline.run(
            _req("Plan ver"), internet_status="online"
        ).final_output

        assert isinstance(fo["task_id"], str)
        assert isinstance(fo["route_name"], str)
        assert isinstance(fo["execution_mode"], str)
        assert isinstance(fo["roadmap"], str)
        assert isinstance(fo["flags"], list)
        assert isinstance(fo["checkpoint_required"], bool)
        assert isinstance(fo["selected_action"], str)
        assert isinstance(fo["offline_mode"], bool)
        assert isinstance(fo["review_score"], float)


# ===========================================================================
# 6. Mock Mode Never Requires Network
# ===========================================================================

class TestE2EMockNoNetwork:
    def test_e2e_mock_mode_never_requires_network(self) -> None:
        """Mock pipeline tüm senaryolarda ağsız çalışmalı."""
        pipeline = _mock_pipeline()

        scenarios = [
            ("AI plan ver", "online", ExecutionMode.ONLINE),
            ("Offline plan ver", "offline", ExecutionMode.OFFLINE),
            ("3 ayda AI engineer olmak istiyorum hiç bilmiyorum", "online", ExecutionMode.ONLINE),
        ]

        for question, inet, mode in scenarios:
            result = pipeline.run(_req(question, mode=mode), internet_status=inet)
            assert isinstance(result, PipelineResult)
            assert result.final_output["agent_status"] == "success"


# ===========================================================================
# 7. Env Isolation — dirty env must not leak
# ===========================================================================

class TestE2EEnvIsolation:
    def test_e2e_mock_pipeline_ignores_real_provider_env(self, monkeypatch) -> None:
        """Ortamda auto/key olsa bile _mock_pipeline() network çağırmaz."""
        monkeypatch.setenv("PROVIDER_MODE", "auto")
        monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
        monkeypatch.setenv("EXTERNAL_EYE_MODE", "auto")

        pipeline = _mock_pipeline()
        result = pipeline.run(_req("AI plan ver"), internet_status="online")

        assert result.final_output["agent_status"] == "success"
        assert result.raw_agent_message.provider == "mock_google"
        assert "review_provider=heuristic" in result.review.reason_summary

    def test_e2e_network_blocked_still_passes(self, monkeypatch) -> None:
        """urllib.request.urlopen engellenmiş olsa bile mock pipeline çalışır."""

        def _block_network(*args, **kwargs):
            raise AssertionError("Network calls are forbidden in E2E tests")

        monkeypatch.setattr("urllib.request.urlopen", _block_network)

        pipeline = _mock_pipeline()
        result = pipeline.run(_req("Plan ver"), internet_status="online")
        assert result.final_output["agent_status"] == "success"
