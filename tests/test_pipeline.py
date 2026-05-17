"""
HMAS Pipeline Tests — Faz 14A

Minimal backend pipeline runner entegrasyon testleri.
Mevcut modüllere dokunmaz, sadece pipeline.py'yi test eder.
"""

from __future__ import annotations

import ast
import inspect
import uuid
from dataclasses import FrozenInstanceError

import pytest

from contracts.message_schema import (
    AgentMessage,
    CostSnapshot,
    DecisionMessage,
    ExecutionMode,
    MessageStatus,
    ReviewMessage,
    RoadmapRequest,
    RiskFlag,
    SuggestedAction,
)
from core.pipeline import MentorAIPipeline, PipelineResult
from core.router import RouteDecision


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_request(
    user_question: str = "AI alanında kariyer yol haritası istiyorum",
    execution_mode: ExecutionMode = ExecutionMode.ONLINE,
    task_id: str | None = None,
) -> RoadmapRequest:
    """Test için RoadmapRequest factory."""
    return RoadmapRequest(
        task_id=task_id or f"test-{uuid.uuid4().hex[:8]}",
        student_profile={"name": "Test Student", "grade": "12"},
        user_question=user_question,
        execution_mode=execution_mode,
    )


_REQUIRED_FINAL_OUTPUT_KEYS = {
    "task_id",
    "route_name",
    "execution_mode",
    "roadmap",
    "title",
    "summary",
    "review_score",
    "flags",
    "checkpoint_required",
    "selected_action",
    "decision_reason",
    "offline_mode",
    "model_name",
    "provider",
    # Extended metadata (safety patch)
    "agent_status",
    "error",
    "confidence",
    "final_confidence",
    "review_reason",
    "route_reason",
    "limitations",
    "risk_hint",
}


# ---------------------------------------------------------------------------
# 1. Online Normal — approve
# ---------------------------------------------------------------------------

class TestPipelineOnlineNormal:
    def test_pipeline_online_normal_approves(self) -> None:
        pipeline = MentorAIPipeline()
        request = _make_request()
        result = pipeline.run(request, internet_status="online")

        assert isinstance(result, PipelineResult)
        assert result.route_decision.route_name == "online_normal"
        assert result.decision.selected_action == SuggestedAction.APPROVE
        assert result.decision.checkpoint_required is False
        assert result.final_output["roadmap"]


# ---------------------------------------------------------------------------
# 2. Offline Fallback — approve with offline flags
# ---------------------------------------------------------------------------

class TestPipelineOfflineFallback:
    def test_pipeline_offline_fallback_approves_with_offline_flags(self) -> None:
        pipeline = MentorAIPipeline()
        request = _make_request(execution_mode=ExecutionMode.OFFLINE)
        result = pipeline.run(request, internet_status="offline")

        assert result.route_decision.route_name == "offline_fallback"
        assert result.processed_agent_message.output_payload.get("offline_mode") is True
        assert result.final_output["offline_mode"] is True

        # Review should detect offline context
        flag_values = [f.value for f in result.review.flags]
        has_offline_flag = (
            "offline_mode" in flag_values or "limited_context" in flag_values
        )
        assert has_offline_flag, f"Expected offline flag, got: {flag_values}"


# ---------------------------------------------------------------------------
# 3. Checkpoint — aggressive goal triggers checkpoint
# ---------------------------------------------------------------------------

class TestPipelineCheckpoint:
    def test_pipeline_checkpoint_goal_triggers_checkpoint(self) -> None:
        pipeline = MentorAIPipeline()
        request = _make_request(
            user_question=(
                "3 ayda sıfırdan AI engineer olmak istiyorum, "
                "hiç programlama bilmiyorum"
            ),
        )
        result = pipeline.run(request, internet_status="online")

        assert result.route_decision.route_name == "checkpoint_review"

        # Either review or decision must flag checkpoint
        assert (
            result.review.checkpoint_required
            or result.decision.checkpoint_required
        )

        # Should NOT be a plain approve
        assert result.decision.selected_action != SuggestedAction.APPROVE


# ---------------------------------------------------------------------------
# 4. Immutability — PipelineResult is frozen
# ---------------------------------------------------------------------------

class TestPipelineImmutability:
    def test_pipeline_result_is_immutable(self) -> None:
        pipeline = MentorAIPipeline()
        result = pipeline.run(_make_request())

        with pytest.raises(FrozenInstanceError):
            result.task_id = "tampered"  # type: ignore[misc]


# ---------------------------------------------------------------------------
# 5. Task ID Consistency
# ---------------------------------------------------------------------------

class TestPipelineTaskIdConsistency:
    def test_pipeline_task_ids_are_consistent(self) -> None:
        pipeline = MentorAIPipeline()
        request = _make_request()
        result = pipeline.run(request)

        expected_id = request.task_id

        assert result.task_id == expected_id
        assert result.request.task_id == expected_id
        assert result.route_decision.task_id == expected_id
        assert result.raw_agent_message.task_id == expected_id
        assert result.processed_agent_message.task_id == expected_id
        assert result.review.task_id == expected_id
        assert result.decision.task_id == expected_id
        assert result.final_output["task_id"] == expected_id


# ---------------------------------------------------------------------------
# 6. Final Output — required fields
# ---------------------------------------------------------------------------

class TestPipelineFinalOutput:
    def test_pipeline_final_output_has_required_fields(self) -> None:
        pipeline = MentorAIPipeline()
        result = pipeline.run(_make_request())

        missing = _REQUIRED_FINAL_OUTPUT_KEYS - set(result.final_output.keys())
        assert not missing, f"Missing keys in final_output: {missing}"


# ---------------------------------------------------------------------------
# 7. Module isolation — no streamlit import
# ---------------------------------------------------------------------------

class TestPipelineModuleIsolation:
    def test_pipeline_does_not_import_streamlit(self) -> None:
        source = inspect.getsource(MentorAIPipeline)
        assert "streamlit" not in source.lower()

        # Also check the module file via AST
        import core.pipeline as pm

        tree = ast.parse(inspect.getsource(pm))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "streamlit" not in alias.name.lower()
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    assert "streamlit" not in node.module.lower()

    def test_pipeline_does_not_log_or_use_cost_tracker(self) -> None:
        import core.pipeline as pm

        source = inspect.getsource(pm)
        assert "data_logger" not in source
        assert "cost_tracker" not in source


# ---------------------------------------------------------------------------
# 8. Dependency Injection
# ---------------------------------------------------------------------------

class TestPipelineDependencyInjection:
    def test_pipeline_components_can_be_injected(self) -> None:
        """Default component'ler yerine custom instance enjekte edilebilmeli."""
        from core.agent_processor import AgentProcessor
        from core.api_client import ApiClient
        from core.external_eye import ExternalEye
        from core.hybrid_merger import HybridMerger
        from core.router import Router

        pipeline = MentorAIPipeline(
            router=Router(),
            api_client=ApiClient(),
            agent_processor=AgentProcessor(),
            external_eye=ExternalEye(),
            merger=HybridMerger(),
        )
        result = pipeline.run(_make_request())
        assert isinstance(result, PipelineResult)

    def test_pipeline_accepts_none_components(self) -> None:
        """None geçildiğinde default'lar oluşturulmalı."""
        pipeline = MentorAIPipeline(
            router=None,
            api_client=None,
            agent_processor=None,
            external_eye=None,
            merger=None,
        )
        result = pipeline.run(_make_request())
        assert isinstance(result, PipelineResult)


# ---------------------------------------------------------------------------
# 9. Edge cases
# ---------------------------------------------------------------------------

class TestPipelineEdgeCases:
    def test_pipeline_returns_pipeline_result_type(self) -> None:
        result = MentorAIPipeline().run(_make_request())
        assert type(result).__name__ == "PipelineResult"

    def test_pipeline_route_decision_attached(self) -> None:
        result = MentorAIPipeline().run(_make_request())
        assert hasattr(result.route_decision, "route_name")
        assert hasattr(result.route_decision, "execution_mode")

    def test_pipeline_review_has_score(self) -> None:
        result = MentorAIPipeline().run(_make_request())
        assert 0.0 <= result.review.review_score <= 1.0

    def test_pipeline_weak_connection_uses_local(self) -> None:
        result = MentorAIPipeline().run(_make_request(), internet_status="weak")
        assert result.route_decision.should_use_local is True
        assert result.route_decision.should_use_cloud is False

    def test_pipeline_invalid_internet_status_raises(self) -> None:
        with pytest.raises(ValueError, match="Invalid internet_status"):
            MentorAIPipeline().run(_make_request(), internet_status="5g_turbo")

    def test_pipeline_final_output_flags_are_strings(self) -> None:
        """Flags listesi serializable string'ler olmalı."""
        result = MentorAIPipeline().run(_make_request())
        for flag in result.final_output["flags"]:
            assert isinstance(flag, str)

    def test_pipeline_execution_mode_in_final_output_is_string(self) -> None:
        result = MentorAIPipeline().run(_make_request())
        assert isinstance(result.final_output["execution_mode"], str)


# ===========================================================================
# Safety Patch Tests — task_id guards, failed path, extended metadata
# ===========================================================================

# ---------------------------------------------------------------------------
# Fake components for mismatch injection
# ---------------------------------------------------------------------------

def _fake_agent_message(task_id: str, status: MessageStatus = MessageStatus.SUCCESS,
                        error: str | None = None) -> AgentMessage:
    """Minimal AgentMessage for fake components."""
    payload = {"error": error} if status == MessageStatus.FAILED else {
        "title": "Test", "roadmap": "Step 1...", "mode": "online",
        "offline_mode": False, "summary": "Test summary.",
    }
    return AgentMessage(
        task_id=task_id,
        step_id="fake-step-001",
        agent_name="fake_agent",
        model_name="fake-model",
        provider="fake_provider",
        input_summary="test question",
        output_payload=payload,
        confidence=0.85 if status == MessageStatus.SUCCESS else None,
        cost_snapshot=CostSnapshot(),
        tokens_used=100,
        status=status,
        error=error,
    )


def _fake_review_message(task_id: str) -> ReviewMessage:
    return ReviewMessage(
        task_id=task_id,
        reviewer_name="fake_reviewer",
        review_score=0.90,
        flags=[],
        checkpoint_required=False,
        suggested_action=SuggestedAction.APPROVE,
        reason_summary="Fake review passed.",
    )


class _FakeRouterMismatch:
    """Route kararında yanlış task_id döndürür."""
    def route(self, request, internet_status="online"):
        return RouteDecision(
            task_id="WRONG-ID",
            execution_mode=ExecutionMode.ONLINE,
            route_name="online_normal",
            should_use_cloud=True,
            should_use_local=False,
            checkpoint_required=False,
            reason="Fake route",
        )


class _FakeApiClientMismatch:
    """generate_roadmap'te yanlış task_id döndürür."""
    def generate_roadmap(self, request, route_decision):
        return _fake_agent_message("WRONG-ID")


class _FakeProcessorMismatch:
    """process'te yanlış task_id döndürür."""
    def process(self, message):
        return _fake_agent_message("WRONG-ID")


class _FakeExternalEyeMismatch:
    """review'de yanlış task_id döndürür."""
    def review(self, agent_msg, execution_mode=None):
        return _fake_review_message("WRONG-ID")


class _FakeApiClientFailed:
    """Failed status döndüren mock provider."""
    def generate_roadmap(self, request, route_decision):
        return _fake_agent_message(
            request.task_id,
            status=MessageStatus.FAILED,
            error="Provider unavailable",
        )


# ---------------------------------------------------------------------------
# 10. Task ID mismatch guards
# ---------------------------------------------------------------------------

class TestPipelineTaskIdGuards:
    def test_pipeline_raises_on_router_task_id_mismatch(self) -> None:
        pipeline = MentorAIPipeline(router=_FakeRouterMismatch())
        with pytest.raises(ValueError, match="router"):
            pipeline.run(_make_request())

    def test_pipeline_raises_on_api_client_task_id_mismatch(self) -> None:
        pipeline = MentorAIPipeline(api_client=_FakeApiClientMismatch())
        with pytest.raises(ValueError, match="api_client"):
            pipeline.run(_make_request())

    def test_pipeline_raises_on_processor_task_id_mismatch(self) -> None:
        pipeline = MentorAIPipeline(agent_processor=_FakeProcessorMismatch())
        with pytest.raises(ValueError, match="agent_processor"):
            pipeline.run(_make_request())

    def test_pipeline_raises_on_external_eye_task_id_mismatch(self) -> None:
        pipeline = MentorAIPipeline(external_eye=_FakeExternalEyeMismatch())
        with pytest.raises(ValueError, match="external_eye"):
            pipeline.run(_make_request())


# ---------------------------------------------------------------------------
# 11. Failed provider path
# ---------------------------------------------------------------------------

class TestPipelineFailedProviderPath:
    def test_pipeline_failed_provider_path_rejects_with_error_output(self) -> None:
        pipeline = MentorAIPipeline(api_client=_FakeApiClientFailed())
        result = pipeline.run(_make_request())

        assert result.raw_agent_message.status == MessageStatus.FAILED
        assert result.processed_agent_message.status == MessageStatus.FAILED
        assert result.decision.selected_action == SuggestedAction.REJECT
        assert result.decision.checkpoint_required is True
        assert result.final_output["agent_status"] == "failed"
        assert result.final_output["error"] == "Provider unavailable"
        assert result.final_output["selected_action"] == "reject"


# ---------------------------------------------------------------------------
# 12. Extended metadata in final_output
# ---------------------------------------------------------------------------

class TestPipelineExtendedMetadata:
    def test_pipeline_final_output_contains_ui_ready_metadata(self) -> None:
        result = MentorAIPipeline().run(_make_request())
        fo = result.final_output

        extended_keys = {
            "agent_status", "error", "confidence", "final_confidence",
            "review_reason", "route_reason", "limitations", "risk_hint",
        }
        missing = extended_keys - set(fo.keys())
        assert not missing, f"Missing extended keys: {missing}"

        # Type checks
        assert isinstance(fo["agent_status"], str)
        assert isinstance(fo["review_reason"], str)
        assert isinstance(fo["route_reason"], str)
