"""
Tests for core/api_client.py

Çalıştırma:
    pytest tests/test_api_client.py -v
"""

from __future__ import annotations

import pytest

from contracts.message_schema import (
    AgentMessage,
    ExecutionMode,
    MessageStatus,
    RoadmapRequest,
)
from core.api_client import ApiClient
from core.router import RouteDecision


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_request(
    user_question: str = "AI alanında ilerlemek istiyorum.",
    execution_mode: str = "online",
) -> RoadmapRequest:
    return RoadmapRequest(
        task_id="task-001",
        student_profile={"education": "CS 1st year"},
        user_question=user_question,
        execution_mode=execution_mode,
    )


def _online_route() -> RouteDecision:
    return RouteDecision(
        task_id="task-001",
        execution_mode=ExecutionMode.ONLINE,
        route_name="online_normal",
        should_use_cloud=True,
        should_use_local=False,
        checkpoint_required=False,
        reason="Online mode.",
    )


def _offline_route() -> RouteDecision:
    return RouteDecision(
        task_id="task-001",
        execution_mode=ExecutionMode.OFFLINE,
        route_name="offline_fallback",
        should_use_cloud=False,
        should_use_local=True,
        checkpoint_required=False,
        reason="Offline mode.",
    )


def _weak_route() -> RouteDecision:
    return RouteDecision(
        task_id="task-001",
        execution_mode=ExecutionMode.OFFLINE,
        route_name="weak_connection_fallback",
        should_use_cloud=False,
        should_use_local=True,
        checkpoint_required=False,
        reason="Weak connection.",
    )


def _checkpoint_route(cloud: bool = True) -> RouteDecision:
    return RouteDecision(
        task_id="task-001",
        execution_mode=ExecutionMode.CHECKPOINT,
        route_name="checkpoint_review",
        should_use_cloud=cloud,
        should_use_local=not cloud,
        checkpoint_required=True,
        reason="Checkpoint review.",
    )


# ---------------------------------------------------------------------------
# 1. Online normal
# ---------------------------------------------------------------------------

def test_online_normal_returns_agent_message() -> None:
    client = ApiClient()
    msg = client.generate_roadmap(_make_request(), _online_route())

    assert isinstance(msg, AgentMessage)
    assert msg.status == MessageStatus.SUCCESS
    assert msg.provider == "mock_google"
    assert msg.model_name == "gemma-4-mock-cloud"
    assert msg.confidence is not None and msg.confidence >= 0.80
    assert msg.output_payload["offline_mode"] is False
    assert msg.output_payload["mode"] == "online"
    assert msg.task_id == "task-001"


# ---------------------------------------------------------------------------
# 2. Offline fallback
# ---------------------------------------------------------------------------

def test_offline_fallback_returns_local_agent_message() -> None:
    client = ApiClient()
    msg = client.generate_roadmap(_make_request(), _offline_route())

    assert msg.provider == "mock_local"
    assert msg.model_name == "local-gemma-mock"
    assert msg.output_payload["offline_mode"] is True
    assert msg.output_payload["mode"] == "offline"
    assert msg.confidence is not None
    assert 0.0 <= msg.confidence <= 1.0
    assert "limitations" in msg.output_payload


# ---------------------------------------------------------------------------
# 3. Weak connection
# ---------------------------------------------------------------------------

def test_weak_connection_uses_local_fallback() -> None:
    client = ApiClient()
    route = _weak_route()
    msg = client.generate_roadmap(_make_request(), route)

    assert route.should_use_local is True
    assert msg.provider == "mock_local"
    assert msg.output_payload["offline_mode"] is True


# ---------------------------------------------------------------------------
# 4. Checkpoint route
# ---------------------------------------------------------------------------

def test_checkpoint_route_returns_low_confidence_message() -> None:
    client = ApiClient()
    msg = client.generate_roadmap(_make_request(), _checkpoint_route())

    assert msg.confidence is not None and msg.confidence < 0.60
    assert "risk_hint" in msg.output_payload
    assert msg.output_payload["risk_hint"] == "unrealistic_timeline"
    assert msg.output_payload["mode"] == "checkpoint"


def test_checkpoint_offline_uses_local_provider() -> None:
    client = ApiClient()
    msg = client.generate_roadmap(_make_request(), _checkpoint_route(cloud=False))

    assert msg.provider == "mock_local"
    assert msg.model_name == "local-gemma-mock"
    assert msg.output_payload["offline_mode"] is True


def test_checkpoint_online_uses_cloud_provider() -> None:
    client = ApiClient()
    msg = client.generate_roadmap(_make_request(), _checkpoint_route(cloud=True))

    assert msg.provider == "mock_google"
    assert msg.model_name == "gemma-4-mock-cloud"


# ---------------------------------------------------------------------------
# 5. Failure message
# ---------------------------------------------------------------------------

def test_failure_message_returns_failed_agent_message() -> None:
    client = ApiClient()
    msg = client.generate_failure_message(_make_request(), reason="Provider timeout")

    assert msg.status == MessageStatus.FAILED
    assert msg.confidence is None
    assert msg.error == "Provider timeout"
    assert msg.output_payload["error"] == "Provider timeout"


# ---------------------------------------------------------------------------
# 6. Schema validation
# ---------------------------------------------------------------------------

def test_generated_messages_validate_schema() -> None:
    client = ApiClient()
    req = _make_request()

    routes = [_online_route(), _offline_route(), _weak_route(), _checkpoint_route()]
    for route in routes:
        msg = client.generate_roadmap(req, route)
        assert isinstance(msg, AgentMessage)
        json_str = msg.model_dump_json()
        restored = AgentMessage.model_validate_json(json_str)
        assert restored.task_id == msg.task_id


def test_cost_snapshot_tokens_consistent() -> None:
    client = ApiClient()
    msg = client.generate_roadmap(_make_request(), _online_route())
    cs = msg.cost_snapshot
    assert cs.total_tokens == cs.input_tokens + cs.output_tokens
    assert cs.total_tokens == msg.tokens_used


# ---------------------------------------------------------------------------
# 7. No ExternalEye coupling
# ---------------------------------------------------------------------------

def test_api_client_does_not_call_external_eye() -> None:
    """ApiClient sadece AgentMessage döndürür — ReviewMessage üretmez."""
    client = ApiClient()
    msg = client.generate_roadmap(_make_request(), _online_route())

    assert isinstance(msg, AgentMessage)
    assert not hasattr(msg, "review_score")
    assert not hasattr(msg, "flags")
    assert not hasattr(msg, "suggested_action")


def test_api_client_module_does_not_import_external_eye() -> None:
    import core.api_client as module
    names = dir(module)
    assert "ExternalEye" not in names
    assert "ReviewMessage" not in names


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

def test_unknown_route_returns_failure() -> None:
    client = ApiClient()
    weird_route = RouteDecision(
        task_id="task-001",
        execution_mode=ExecutionMode.ONLINE,
        route_name="teleport_mode",
        should_use_cloud=True,
        should_use_local=False,
        checkpoint_required=False,
        reason="Made up.",
    )
    msg = client.generate_roadmap(_make_request(), weird_route)

    assert msg.status == MessageStatus.FAILED
    assert "Unknown route" in (msg.error or "")


def test_step_id_is_unique() -> None:
    client = ApiClient()
    req = _make_request()
    route = _online_route()
    msg1 = client.generate_roadmap(req, route)
    msg2 = client.generate_roadmap(req, route)
    assert msg1.step_id != msg2.step_id


# ===========================================================================
# Provider Mode Tests — Faz 6 Polish
# ===========================================================================

from config.settings import GemmaProviderSettings
from core.api_client import GeminiGemmaProvider, _parse_real_response_to_payload


# ---------------------------------------------------------------------------
# Mock settings factory
# ---------------------------------------------------------------------------

def _mock_settings(mode: str = "mock", key: str | None = None) -> GemmaProviderSettings:
    return GemmaProviderSettings(
        provider_mode=mode,
        gemini_api_key=key,
        gemma_model_name="gemma-4-31b-it",
        gemma_fallback_model_name="gemma-4-26b-a4b-it",
        gemini_api_base_url="https://generativelanguage.googleapis.com/v1beta",
        request_timeout_seconds=5,
        max_retries=1,
    )


# ---------------------------------------------------------------------------
# 1. Provider mode behavior — mock
# ---------------------------------------------------------------------------

def test_provider_mode_mock_uses_mock_response() -> None:
    """provider_mode=mock → daima mock, API key olsa bile. Fallback marker yok."""
    client = ApiClient(settings=_mock_settings("mock", key="fake-key-123"))
    msg = client.generate_roadmap(_make_request(), _online_route())

    assert msg.provider == "mock_google"
    assert msg.model_name == "gemma-4-mock-cloud"
    assert msg.status == MessageStatus.SUCCESS
    assert msg.output_payload.get("provider_fallback") is False
    assert msg.output_payload.get("real_provider") is False
    assert msg.output_payload.get("fallback_reason") is None


# ---------------------------------------------------------------------------
# 2. Provider mode behavior — auto/real without key
# ---------------------------------------------------------------------------

def test_provider_mode_auto_without_key_falls_back_to_mock() -> None:
    """provider_mode=auto, key yok → mock fallback + marker."""
    client = ApiClient(settings=_mock_settings("auto", key=None))
    msg = client.generate_roadmap(_make_request(), _online_route())

    assert msg.provider == "mock_google"
    assert msg.status == MessageStatus.SUCCESS
    assert msg.output_payload["provider_fallback"] is True
    assert msg.output_payload["real_provider"] is False
    assert "missing Gemini API key" in msg.output_payload["fallback_reason"]


def test_provider_mode_real_without_key_falls_back_to_mock() -> None:
    """provider_mode=real, key yok → mock fallback + marker."""
    client = ApiClient(settings=_mock_settings("real", key=None))
    msg = client.generate_roadmap(_make_request(), _online_route())

    assert msg.provider == "mock_google"
    assert msg.status == MessageStatus.SUCCESS
    assert msg.output_payload["provider_fallback"] is True
    assert msg.output_payload["real_provider"] is False
    assert "missing Gemini API key" in msg.output_payload["fallback_reason"]


# ---------------------------------------------------------------------------
# 3. Fallback marking — stub provider failure (no network)
# ---------------------------------------------------------------------------

class _FailingProvider:
    """Simulated provider failure — ağ çağrısı yapmaz."""
    def generate(self, request, route_decision, settings):
        raise RuntimeError("simulated provider failure")


def test_provider_fallback_marks_payload() -> None:
    """Real provider hata verirse mock fallback + payload işaretleme."""
    client = ApiClient(settings=_mock_settings("auto", key="fake-key"))
    client._real_provider = _FailingProvider()
    msg = client.generate_roadmap(_make_request(), _online_route())

    assert msg.status == MessageStatus.SUCCESS
    assert msg.output_payload["provider_fallback"] is True
    assert msg.output_payload["real_provider"] is False
    assert "simulated provider failure" in msg.output_payload["fallback_reason"]


# ---------------------------------------------------------------------------
# 4. Schema consistency
# ---------------------------------------------------------------------------

def test_api_client_still_returns_agent_message() -> None:
    """Settings enjekte edilse bile her zaman AgentMessage döner."""
    for mode in ("mock", "auto", "real"):
        client = ApiClient(settings=_mock_settings(mode))
        msg = client.generate_roadmap(_make_request(), _online_route())
        assert isinstance(msg, AgentMessage)
        assert msg.task_id == "task-001"


def test_existing_online_offline_checkpoint_routes_still_work() -> None:
    """Settings değişse bile tüm route'lar çalışmalı."""
    client = ApiClient(settings=_mock_settings("mock"))
    req = _make_request()

    routes = [_online_route(), _offline_route(), _weak_route(), _checkpoint_route()]
    for route in routes:
        msg = client.generate_roadmap(req, route)
        assert isinstance(msg, AgentMessage)
        assert msg.status == MessageStatus.SUCCESS


# ---------------------------------------------------------------------------
# 5. Module isolation
# ---------------------------------------------------------------------------

def test_no_ui_imports() -> None:
    import inspect
    import core.api_client as mod
    source = inspect.getsource(mod)
    assert "streamlit" not in source.lower()


def test_no_logger_or_cost_tracker_imports() -> None:
    import inspect
    import core.api_client as mod
    source = inspect.getsource(mod)
    assert "data_logger" not in source
    assert "cost_tracker" not in source


# ---------------------------------------------------------------------------
# 6. Real provider stubbing (no network)
# ---------------------------------------------------------------------------

def test_real_provider_adapter_can_be_stubbed_without_network() -> None:
    """GeminiGemmaProvider.generate() stub ile değiştirilebilmeli."""
    class StubProvider:
        def generate(self, request, route_decision, settings):
            return "# Stubbed Roadmap\n\nAy 1: Test\nAy 2: Test\n\nÖzet: Stub plan."

    client = ApiClient(settings=_mock_settings("auto", key="stub-key"))
    client._real_provider = StubProvider()

    msg = client.generate_roadmap(_make_request(), _online_route())

    assert msg.status == MessageStatus.SUCCESS
    assert msg.provider == "google_gemini_api"
    assert msg.output_payload.get("real_provider") is True
    assert msg.output_payload.get("provider_fallback") is False
    assert "Stub" in msg.output_payload.get("roadmap", "")


def test_generate_roadmap_does_not_require_api_key_in_tests() -> None:
    """Default settings (mock mode) → API key gereksiz."""
    client = ApiClient(settings=_mock_settings("mock"))
    msg = client.generate_roadmap(_make_request(), _online_route())
    assert msg.status == MessageStatus.SUCCESS


# ---------------------------------------------------------------------------
# 7. Checkpoint route — key missing fallback
# ---------------------------------------------------------------------------

def test_checkpoint_cloud_without_key_falls_back_with_marker() -> None:
    """Checkpoint cloud route + real mode + key yok → mock + marker."""
    client = ApiClient(settings=_mock_settings("real", key=None))
    msg = client.generate_roadmap(_make_request(), _checkpoint_route(cloud=True))

    assert msg.status == MessageStatus.SUCCESS
    assert msg.output_payload["mode"] == "checkpoint"
    assert msg.output_payload["provider_fallback"] is True
    assert "missing Gemini API key" in msg.output_payload["fallback_reason"]


def test_checkpoint_offline_ignores_provider_mode() -> None:
    """Checkpoint offline → local mock, provider_mode fark etmez."""
    client = ApiClient(settings=_mock_settings("real", key="some-key"))
    msg = client.generate_roadmap(_make_request(), _checkpoint_route(cloud=False))

    assert msg.provider == "mock_local"
    assert msg.output_payload["provider_fallback"] is False


# ---------------------------------------------------------------------------
# 8. No-network guarantee — call counter
# ---------------------------------------------------------------------------

class _CountingProvider:
    """Real provider çağrılıp çağrılmadığını sayar."""
    call_count: int = 0
    def generate(self, request, route_decision, settings):
        self.call_count += 1
        return "should not be called"


def test_mock_mode_never_calls_real_provider() -> None:
    counter = _CountingProvider()
    client = ApiClient(settings=_mock_settings("mock", key="some-key"))
    client._real_provider = counter
    client.generate_roadmap(_make_request(), _online_route())
    assert counter.call_count == 0


def test_auto_without_key_never_calls_real_provider() -> None:
    counter = _CountingProvider()
    client = ApiClient(settings=_mock_settings("auto", key=None))
    client._real_provider = counter
    client.generate_roadmap(_make_request(), _online_route())
    assert counter.call_count == 0


def test_real_without_key_never_calls_real_provider() -> None:
    counter = _CountingProvider()
    client = ApiClient(settings=_mock_settings("real", key=None))
    client._real_provider = counter
    client.generate_roadmap(_make_request(), _online_route())
    assert counter.call_count == 0


# ---------------------------------------------------------------------------
# 9. Invalid provider_mode — controlled fallback
# ---------------------------------------------------------------------------

def test_invalid_provider_mode_falls_back_with_marker() -> None:
    settings = GemmaProviderSettings(provider_mode="quantum")
    client = ApiClient(settings=settings)
    msg = client.generate_roadmap(_make_request(), _online_route())

    assert msg.status == MessageStatus.SUCCESS
    assert msg.output_payload["provider_fallback"] is True
    assert "invalid provider_mode" in msg.output_payload["fallback_reason"]
    assert msg.output_payload["real_provider"] is False


# ---------------------------------------------------------------------------
# 10. Settings import safety
# ---------------------------------------------------------------------------

def test_settings_import_does_not_require_mock_responses_json() -> None:
    """config.settings import mock_responses.json olmadan patlamamalı."""
    import importlib
    import config.settings as mod
    # Re-import zorla
    importlib.reload(mod)
    # Eğer buraya ulaşıyorsak import başarılı


# ---------------------------------------------------------------------------
# 6. Response parsing — thought filtering
# ---------------------------------------------------------------------------

def test_parse_response_filters_thought_parts() -> None:
    """thought=true olan parçalar filtrelenmeli."""
    body = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {"text": "internal reasoning...", "thought": True},
                        {"text": "# Yol Haritası\n\nAy 1: Python öğren."},
                    ]
                }
            }
        ]
    }
    result = GeminiGemmaProvider._parse_response(body)
    assert "internal reasoning" not in result
    assert "Yol Haritası" in result


def test_parse_response_raises_on_only_thought_parts() -> None:
    """Sadece thought parçası varsa hata fırlatmalı."""
    body = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {"text": "thinking...", "thought": True},
                    ]
                }
            }
        ]
    }
    with pytest.raises(RuntimeError, match="only thought parts"):
        GeminiGemmaProvider._parse_response(body)


def test_parse_response_raises_on_empty_candidates() -> None:
    body = {"candidates": []}
    with pytest.raises(RuntimeError, match="empty candidates"):
        GeminiGemmaProvider._parse_response(body)


def test_parse_real_response_to_payload_structure() -> None:
    """Parsed text → payload dict minimum alanları içermeli."""
    payload = _parse_real_response_to_payload(
        "# Test Title\n\nAy 1: Öğren\nAy 2: Uygula\n\nÖzet cümle."
    )
    assert "title" in payload
    assert "roadmap" in payload
    assert "summary" in payload
    assert payload["real_provider"] is True
    assert payload["provider_fallback"] is False
    assert payload["offline_mode"] is False
