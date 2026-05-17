"""
HMAS MentorAI Pipeline — Minimal Backend Pipeline Runner (Faz 14A)

Mevcut testli modülleri tek bir senkron akışta birleştirir:

    RoadmapRequest
    → Router
    → ApiClient
    → AgentProcessor
    → ExternalEye
    → HybridMerger
    → PipelineResult

Kullanım:
    from core.pipeline import MentorAIPipeline

    pipeline = MentorAIPipeline()
    result = pipeline.run(request, internet_status="online")
"""

from __future__ import annotations

from dataclasses import dataclass

from contracts.message_schema import (
    AgentMessage,
    DecisionMessage,
    ExecutionMode,
    ReviewMessage,
    RoadmapRequest,
    SuggestedAction,
)
from core.agent_processor import AgentProcessor
from core.api_client import ApiClient
from core.external_eye import ExternalEye
from core.hybrid_merger import HybridMerger
from core.router import RouteDecision, Router


# ---------------------------------------------------------------------------
# Pipeline Result
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PipelineResult:
    """Pipeline'ın ürettiği değişmez sonuç paketi."""

    task_id: str
    request: RoadmapRequest
    route_decision: RouteDecision
    raw_agent_message: AgentMessage
    processed_agent_message: AgentMessage
    review: ReviewMessage
    decision: DecisionMessage
    final_output: dict


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

class MentorAIPipeline:
    """
    Minimal senkron backend pipeline.

    Tüm bileşenler constructor injection ile dışarıdan verilebilir.
    Verilmezse default instance'lar oluşturulur.
    """

    def __init__(
        self,
        router: Router | None = None,
        api_client: ApiClient | None = None,
        agent_processor: AgentProcessor | None = None,
        external_eye: ExternalEye | None = None,
        merger: HybridMerger | None = None,
    ) -> None:
        self._router = router or Router()
        self._api_client = api_client or ApiClient()
        self._agent_processor = agent_processor or AgentProcessor()
        self._external_eye = external_eye or ExternalEye()
        self._merger = merger or HybridMerger()

    @staticmethod
    def _assert_task_id(stage: str, expected: str, actual: str) -> None:
        """Stage çıktısının task_id'sini doğrula. Uyuşmazlıkta ValueError."""
        if expected != actual:
            raise ValueError(
                f"Pipeline task_id mismatch at {stage}: "
                f"expected {expected}, got {actual}"
            )

    def run(
        self,
        request: RoadmapRequest,
        internet_status: str = "online",
    ) -> PipelineResult:
        """
        Tek bir isteği pipeline'dan geçir.

        Args:
            request: Kullanıcının yol haritası isteği.
            internet_status: "online", "offline", "weak", "weak_connection".

        Returns:
            PipelineResult: Tüm ara sonuçları ve final çıktıyı içeren paket.

        Raises:
            ValueError: Geçersiz internet_status veya task_id tutarsızlığı.
        """
        expected_task_id = request.task_id

        # 1. Route
        route_decision = self._router.route(request, internet_status)
        self._assert_task_id("router", expected_task_id, route_decision.task_id)

        # 2. Generate raw agent output
        raw_agent = self._api_client.generate_roadmap(request, route_decision)
        self._assert_task_id("api_client", expected_task_id, raw_agent.task_id)

        # 3. Normalize
        processed_agent = self._agent_processor.process(raw_agent)
        self._assert_task_id("agent_processor", expected_task_id, processed_agent.task_id)

        # 4. Review — execution_mode'u route decision'dan al
        review = self._external_eye.review(
            processed_agent,
            execution_mode=route_decision.execution_mode,
        )
        self._assert_task_id("external_eye", expected_task_id, review.task_id)

        # 5. Decision
        decision = self._merger.decide(processed_agent, review)
        self._assert_task_id("hybrid_merger", expected_task_id, decision.task_id)

        # 6. Final output assembly
        payload = processed_agent.output_payload
        final_output = self._build_final_output(
            task_id=request.task_id,
            route_decision=route_decision,
            processed_agent=processed_agent,
            review=review,
            decision=decision,
            payload=payload,
        )

        return PipelineResult(
            task_id=request.task_id,
            request=request,
            route_decision=route_decision,
            raw_agent_message=raw_agent,
            processed_agent_message=processed_agent,
            review=review,
            decision=decision,
            final_output=final_output,
        )

    # ── Private ─────────────────────────────────────────────────────────

    @staticmethod
    def _build_final_output(
        *,
        task_id: str,
        route_decision: RouteDecision,
        processed_agent: AgentMessage,
        review: ReviewMessage,
        decision: DecisionMessage,
        payload: dict,
    ) -> dict:
        """Final output dict oluştur. UI katmanı bu dict'i doğrudan kullanabilir."""
        return {
            # Identity
            "task_id": task_id,
            # Route
            "route_name": route_decision.route_name,
            "execution_mode": route_decision.execution_mode.value,
            # Content
            "roadmap": payload.get("roadmap", ""),
            "title": payload.get("title", ""),
            "summary": payload.get("summary", ""),
            # Review
            "review_score": review.review_score,
            "flags": [f.value for f in review.flags],
            "checkpoint_required": decision.checkpoint_required,
            # Decision
            "selected_action": decision.selected_action.value,
            "decision_reason": decision.decision_reason,
            # Context
            "offline_mode": bool(payload.get("offline_mode", False)),
            "model_name": processed_agent.model_name,
            "provider": processed_agent.provider,
            # Extended metadata (safety patch)
            "agent_status": processed_agent.status.value,
            "error": processed_agent.error,
            "confidence": processed_agent.confidence,
            "final_confidence": decision.final_confidence,
            "review_reason": review.reason_summary,
            "route_reason": route_decision.reason,
            "limitations": payload.get("limitations"),
            "risk_hint": payload.get("risk_hint"),
        }
