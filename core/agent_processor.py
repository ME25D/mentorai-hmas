"""
HMAS Agent Processor — Output Normalization Layer (Faz 7)

API Client'tan gelen AgentMessage çıktısını normalize eder.
Tutarlı payload yapısı üretir: title, summary, roadmap, mode, offline_mode.

Kullanım:
    from core.agent_processor import AgentProcessor

    processor = AgentProcessor()
    normalized = processor.process(agent_message)
"""

from __future__ import annotations

import uuid

from contracts.message_schema import (
    AgentMessage,
    MessageStatus,
)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_DEFAULT_TITLE = "MentorAI Roadmap"
_SUMMARY_MAX_LEN = 160
_WEAK_ROADMAP_THRESHOLD = 30
_ROADMAP_KEYS = ("roadmap", "answer", "content", "text", "plan", "response")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _new_step_id(prefix: str = "processed") -> str:
    """Unique processed step id üret."""
    return f"{prefix}-{uuid.uuid4().hex[:8]}"


def _normalize_text(value: object, default: str) -> str:
    """Değeri string'e çevir, strip et. None/boş ise default döndür."""
    if value is None:
        return default
    text = str(value).strip()
    return text if text else default


def _extract_roadmap(payload: dict) -> str:
    """Payload'dan roadmap metnini bul. Birden fazla aday key dener."""
    for key in _ROADMAP_KEYS:
        val = payload.get(key)
        if val and isinstance(val, str) and val.strip():
            return val.strip()

    # Hiçbir key yoksa tüm string değerleri birleştir
    texts = [str(v).strip() for v in payload.values() if isinstance(v, str) and v.strip()]
    return " ".join(texts) if texts else ""


def _make_summary(roadmap: str) -> str:
    """Roadmap'ten kısa summary üret."""
    if not roadmap:
        return "Roadmap content is weak or missing."
    if len(roadmap) <= _SUMMARY_MAX_LEN:
        return roadmap
    return roadmap[:_SUMMARY_MAX_LEN].rsplit(" ", 1)[0] + "..."


# ---------------------------------------------------------------------------
# AgentProcessor
# ---------------------------------------------------------------------------

class AgentProcessor:
    """
    AgentMessage normalize katmanı.

    Success mesajlarını tutarlı payload yapısına dönüştürür.
    Failed mesajları olduğu gibi korur.
    """

    def process(self, message: AgentMessage) -> AgentMessage:
        """
        AgentMessage'ı normalize et.

        Args:
            message: API Client'tan gelen ham çıktı.

        Returns:
            AgentMessage: Normalize edilmiş çıktı.
        """
        if message.status != MessageStatus.SUCCESS:
            return self._pass_through_failure(message)

        return self._normalize_success(message)

    # ── Private ─────────────────────────────────────────────────────────

    def _normalize_success(self, msg: AgentMessage) -> AgentMessage:
        """Success mesajını normalize et."""
        payload = dict(msg.output_payload)

        roadmap = _extract_roadmap(payload)
        is_weak = len(roadmap) < _WEAK_ROADMAP_THRESHOLD

        if not roadmap:
            roadmap = "No roadmap content available."

        title = _normalize_text(payload.get("title"), _DEFAULT_TITLE)
        summary_raw = payload.get("summary")
        summary = (
            _normalize_text(summary_raw, _make_summary(roadmap))
            if summary_raw
            else _make_summary(roadmap)
        )
        mode = _normalize_text(payload.get("mode"), "unknown")
        offline_mode = bool(payload.get("offline_mode", False))

        normalized_payload: dict[str, object] = {
            "title": title,
            "summary": summary,
            "roadmap": roadmap,
            "mode": mode,
            "offline_mode": offline_mode,
            "processed_by": "agent_processor",
            "normalized": True,
            "original_step_id": msg.step_id,
        }

        if is_weak:
            normalized_payload["quality_warning"] = "weak_or_missing_roadmap"
            normalized_payload["summary"] = "Roadmap content is weak or missing."

        # Carry over extra useful keys (risk_hint, limitations, etc.)
        _carry_keys = ("risk_hint", "limitations")
        for key in _carry_keys:
            if key in payload:
                normalized_payload[key] = payload[key]

        return AgentMessage(
            task_id=msg.task_id,
            step_id=_new_step_id(),
            agent_name="agent_processor",
            model_name=msg.model_name,
            provider=msg.provider,
            input_summary=msg.input_summary,
            output_payload=normalized_payload,
            confidence=msg.confidence,
            cost_snapshot=msg.cost_snapshot,
            tokens_used=msg.tokens_used,
            status=MessageStatus.SUCCESS,
            error=None,
        )

    def _pass_through_failure(self, msg: AgentMessage) -> AgentMessage:
        """Failed mesajı minimal değişiklikle geçir."""
        return AgentMessage(
            task_id=msg.task_id,
            step_id=_new_step_id("failed"),
            agent_name="agent_processor",
            model_name=msg.model_name,
            provider=msg.provider,
            input_summary=msg.input_summary,
            output_payload=dict(msg.output_payload),
            confidence=msg.confidence,
            cost_snapshot=msg.cost_snapshot,
            tokens_used=msg.tokens_used,
            status=msg.status,
            error=msg.error,
        )
