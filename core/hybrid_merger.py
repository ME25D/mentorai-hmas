"""
HMAS Decision / Checkpoint Layer (Faz 8)

İç dosya adı: hybrid_merger.py
Dış anlatı: Decision / Checkpoint Layer

Processed AgentMessage + ReviewMessage üzerinden final karar üretir.
Ağır ensemble, weighted merge veya öğrenilmiş ağırlıklar yok.

Kullanım:
    from core.hybrid_merger import HybridMerger

    merger = HybridMerger()
    decision = merger.decide(agent_message, review)
"""

from __future__ import annotations

from contracts.message_schema import (
    AgentMessage,
    DecisionMessage,
    MessageStatus,
    ReviewMessage,
    RiskFlag,
    SuggestedAction,
)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_APPROVE_THRESHOLD = 0.80
_MEDIUM_THRESHOLD = 0.60


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _has_flag(review: ReviewMessage, flag: RiskFlag) -> bool:
    """Review'da belirtilen risk flag var mı?"""
    return flag in review.flags


def _build_decision(
    task_id: str,
    selected_action: SuggestedAction,
    checkpoint_required: bool,
    final_confidence: float | None,
    selected_output_id: str | None,
    decision_reason: str,
) -> DecisionMessage:
    """DecisionMessage factory."""
    return DecisionMessage(
        task_id=task_id,
        selected_action=selected_action,
        checkpoint_required=checkpoint_required,
        decision_reason=decision_reason,
        final_confidence=final_confidence,
        selected_output_id=selected_output_id,
    )


# ---------------------------------------------------------------------------
# HybridMerger
# ---------------------------------------------------------------------------

class HybridMerger:
    """
    Deterministic decision/checkpoint layer.

    Öncelik sırası:
    1. Failed agent → reject
    2. Unsafe recommendation → escalate
    3. Needs human review → checkpoint
    4. Explicit checkpoint_required → checkpoint
    5. High score (≥0.80) → approve
    6. Medium score (0.60–0.80) → revise
    7. Low score (<0.60) → revise + checkpoint
    """

    @staticmethod
    def _safe_checkpoint_action(action: SuggestedAction) -> SuggestedAction:
        """Checkpoint durumlarında approve'u revise'a çevir."""
        if action == SuggestedAction.APPROVE:
            return SuggestedAction.REVISE
        return action

    def decide(
        self,
        agent_message: AgentMessage,
        review: ReviewMessage,
    ) -> DecisionMessage:
        """
        Final karar üret.

        Args:
            agent_message: Processed agent çıktısı.
            review: ExternalEye review sonucu.

        Returns:
            DecisionMessage: Onay/revize/red/escalate kararı.
        """
        task_id = agent_message.task_id
        step_id = agent_message.step_id
        score = review.review_score

        # 0. Task ID safety check
        if agent_message.task_id != review.task_id:
            raise ValueError(
                "agent_message.task_id and review.task_id must match"
            )

        # 1. Failed agent
        if agent_message.status == MessageStatus.FAILED:
            return _build_decision(
                task_id=task_id,
                selected_action=SuggestedAction.REJECT,
                checkpoint_required=True,
                final_confidence=0.0,
                selected_output_id=step_id,
                decision_reason="Agent message failed. Output cannot be approved.",
            )

        # 2. Unsafe recommendation
        if _has_flag(review, RiskFlag.UNSAFE_RECOMMENDATION):
            return _build_decision(
                task_id=task_id,
                selected_action=SuggestedAction.ESCALATE,
                checkpoint_required=True,
                final_confidence=score,
                selected_output_id=step_id,
                decision_reason="Unsafe recommendation detected. Human escalation is required.",
            )

        # 3. Needs human review flag
        if _has_flag(review, RiskFlag.NEEDS_HUMAN_REVIEW):
            return _build_decision(
                task_id=task_id,
                selected_action=self._safe_checkpoint_action(review.suggested_action),
                checkpoint_required=True,
                final_confidence=score,
                selected_output_id=step_id,
                decision_reason="Human review flag detected. Checkpoint is required.",
            )

        # 4. Explicit checkpoint_required from review
        if review.checkpoint_required:
            return _build_decision(
                task_id=task_id,
                selected_action=self._safe_checkpoint_action(review.suggested_action),
                checkpoint_required=True,
                final_confidence=score,
                selected_output_id=step_id,
                decision_reason="External Eye requires checkpoint.",
            )

        # 5. High confidence approve
        if score >= _APPROVE_THRESHOLD:
            return _build_decision(
                task_id=task_id,
                selected_action=SuggestedAction.APPROVE,
                checkpoint_required=False,
                final_confidence=score,
                selected_output_id=step_id,
                decision_reason="Review score is high and no checkpoint is required.",
            )

        # 6. Medium score revise
        if score >= _MEDIUM_THRESHOLD:
            return _build_decision(
                task_id=task_id,
                selected_action=SuggestedAction.REVISE,
                checkpoint_required=True,
                final_confidence=score,
                selected_output_id=step_id,
                decision_reason="Review score is below approval threshold. Revision is recommended.",
            )

        # 7. Low score revise + checkpoint
        return _build_decision(
            task_id=task_id,
            selected_action=SuggestedAction.REVISE,
            checkpoint_required=True,
            final_confidence=score,
            selected_output_id=step_id,
            decision_reason="Review score is low. Human checkpoint is required.",
        )


# Public alias for demo/documentation
DecisionLayer = HybridMerger
