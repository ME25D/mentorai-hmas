"""
Tests for core/agent_processor.py

Çalıştırma:
    pytest tests/test_agent_processor.py -v
"""

from __future__ import annotations

from contracts.message_schema import AgentMessage, CostSnapshot, MessageStatus
from core.agent_processor import AgentProcessor


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _success_msg(
    output_payload: dict | None = None,
    confidence: float = 0.85,
) -> AgentMessage:
    if output_payload is None:
        output_payload = {
            "title": "6 Aylık AI Yol Haritası",
            "roadmap": "Ay 1-2: Python. Ay 3: ML. Ay 4: DL. Ay 5: Uzmanlaşma. Ay 6: Portfolyo.",
            "mode": "online",
            "offline_mode": False,
            "summary": "Kişiselleştirilmiş AI öğrenme planı.",
        }
    return AgentMessage(
        task_id="task-001",
        step_id="step-orig-001",
        agent_name="gemma4_planner",
        model_name="gemma-4-mock-cloud",
        provider="mock_google",
        input_summary="AI alanında ilerlemek istiyorum.",
        output_payload=output_payload,
        confidence=confidence,
        cost_snapshot=CostSnapshot(input_tokens=200, output_tokens=500, total_tokens=700),
        tokens_used=700,
        status="success",
    )


def _failed_msg() -> AgentMessage:
    return AgentMessage(
        task_id="task-002",
        step_id="step-fail-001",
        agent_name="api_client",
        model_name="none",
        provider="none",
        input_summary="Test failure",
        output_payload={"error": "Provider timeout"},
        confidence=None,
        status="failed",
        error="Provider timeout",
    )


# ---------------------------------------------------------------------------
# 1. Success returns AgentMessage
# ---------------------------------------------------------------------------

def test_process_success_message_returns_agent_message() -> None:
    proc = AgentProcessor()
    result = proc.process(_success_msg())

    assert isinstance(result, AgentMessage)
    assert result.status == MessageStatus.SUCCESS
    assert result.agent_name == "agent_processor"
    assert result.output_payload["normalized"] is True
    assert result.output_payload["processed_by"] == "agent_processor"


# ---------------------------------------------------------------------------
# 2. Preserves task_id and confidence
# ---------------------------------------------------------------------------

def test_process_preserves_task_id_and_confidence() -> None:
    proc = AgentProcessor()
    result = proc.process(_success_msg(confidence=0.72))

    assert result.task_id == "task-001"
    assert result.confidence == 0.72


def test_process_preserves_cost_and_tokens() -> None:
    proc = AgentProcessor()
    result = proc.process(_success_msg())

    assert result.cost_snapshot.total_tokens == 700
    assert result.tokens_used == 700


# ---------------------------------------------------------------------------
# 3. Adds required normalized fields
# ---------------------------------------------------------------------------

def test_process_adds_required_normalized_fields() -> None:
    proc = AgentProcessor()
    result = proc.process(_success_msg())
    p = result.output_payload

    for key in ("title", "summary", "roadmap", "mode", "offline_mode",
                "processed_by", "normalized", "original_step_id"):
        assert key in p, f"Missing key: {key}"

    assert p["original_step_id"] == "step-orig-001"
    assert result.step_id.startswith("processed-")


# ---------------------------------------------------------------------------
# 4. Extracts roadmap from 'answer' when 'roadmap' missing
# ---------------------------------------------------------------------------

def test_process_extracts_roadmap_from_answer_when_roadmap_missing() -> None:
    proc = AgentProcessor()
    msg = _success_msg(output_payload={
        "answer": "Python öğren, sonra ML, sonra DL, sonra portfolyo hazırla.",
    })
    result = proc.process(msg)

    assert "Python" in result.output_payload["roadmap"]
    assert result.output_payload["title"] == "MentorAI Roadmap"  # default


def test_process_extracts_roadmap_from_content() -> None:
    proc = AgentProcessor()
    msg = _success_msg(output_payload={
        "content": "Detaylı AI öğrenme planı: 6 ay boyunca aşamalı çalışma.",
    })
    result = proc.process(msg)
    assert "AI öğrenme planı" in result.output_payload["roadmap"]


def test_process_extracts_roadmap_from_plan() -> None:
    proc = AgentProcessor()
    msg = _success_msg(output_payload={
        "plan": "Adım 1: Python. Adım 2: ML. Adım 3: Proje.",
    })
    result = proc.process(msg)
    assert "Python" in result.output_payload["roadmap"]


# ---------------------------------------------------------------------------
# 5. Weak payload adds quality_warning
# ---------------------------------------------------------------------------

def test_process_weak_payload_adds_quality_warning() -> None:
    proc = AgentProcessor()
    msg = _success_msg(output_payload={"roadmap": "Kısa."})
    result = proc.process(msg)

    assert result.output_payload.get("quality_warning") == "weak_or_missing_roadmap"
    assert "weak or missing" in result.output_payload["summary"].lower()


def test_process_empty_roadmap_adds_quality_warning() -> None:
    proc = AgentProcessor()
    msg = _success_msg(output_payload={"flag": True})  # no string values at all
    result = proc.process(msg)

    assert "quality_warning" in result.output_payload
    assert result.output_payload["roadmap"] == "No roadmap content available."


# ---------------------------------------------------------------------------
# 6. Failed message preserves failure
# ---------------------------------------------------------------------------

def test_process_failed_message_preserves_failure() -> None:
    proc = AgentProcessor()
    result = proc.process(_failed_msg())

    assert result.status == MessageStatus.FAILED
    assert result.error == "Provider timeout"
    assert result.task_id == "task-002"
    assert result.confidence is None


# ---------------------------------------------------------------------------
# 7. Does not create ReviewMessage
# ---------------------------------------------------------------------------

def test_process_does_not_create_review_message() -> None:
    proc = AgentProcessor()
    result = proc.process(_success_msg())

    assert isinstance(result, AgentMessage)
    assert not hasattr(result, "review_score")
    assert not hasattr(result, "flags")
    assert not hasattr(result, "suggested_action")


# ---------------------------------------------------------------------------
# 8. Schema valid JSON
# ---------------------------------------------------------------------------

def test_processed_message_schema_valid_json() -> None:
    proc = AgentProcessor()
    result = proc.process(_success_msg())

    json_str = result.model_dump_json()
    restored = AgentMessage.model_validate_json(json_str)
    assert restored.task_id == result.task_id
    assert restored.output_payload["normalized"] is True


def test_failed_message_schema_valid_json() -> None:
    proc = AgentProcessor()
    result = proc.process(_failed_msg())

    json_str = result.model_dump_json()
    restored = AgentMessage.model_validate_json(json_str)
    assert restored.status == MessageStatus.FAILED


# ---------------------------------------------------------------------------
# 9. Does not import ExternalEye
# ---------------------------------------------------------------------------

def test_processor_does_not_import_external_eye() -> None:
    import core.agent_processor as module
    names = dir(module)
    assert "ExternalEye" not in names
    assert "ReviewMessage" not in names


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

def test_risk_hint_carried_over() -> None:
    proc = AgentProcessor()
    msg = _success_msg(output_payload={
        "roadmap": "Ay 1: Python öğren. Ay 2: DL. Ay 3: İş başvurusu.",
        "risk_hint": "unrealistic_timeline",
        "mode": "checkpoint",
    })
    result = proc.process(msg)
    assert result.output_payload.get("risk_hint") == "unrealistic_timeline"


def test_step_id_changes_on_process() -> None:
    proc = AgentProcessor()
    result = proc.process(_success_msg())
    assert result.step_id != "step-orig-001"
    assert result.step_id.startswith("processed-")


def test_whitespace_in_title_stripped() -> None:
    proc = AgentProcessor()
    msg = _success_msg(output_payload={
        "title": "  Messy Title  ",
        "roadmap": "Ay 1: Python. Ay 2: ML. Ay 3: DL. Ay 4: Proje.",
    })
    result = proc.process(msg)
    assert result.output_payload["title"] == "Messy Title"
