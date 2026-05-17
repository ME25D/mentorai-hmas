"""
Tests for core/router.py

Çalıştırma:
    pytest tests/test_router.py -v
"""

from __future__ import annotations

import pytest

from contracts.message_schema import ExecutionMode, RoadmapRequest
from core.router import RouteDecision, Router


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_request(
    execution_mode: str = "online",
    user_question: str = "AI alanında ilerlemek istiyorum. Python biliyorum ama yol haritam yok.",
) -> RoadmapRequest:
    return RoadmapRequest(
        task_id="task-001",
        student_profile={"education": "CS 1st year"},
        user_question=user_question,
        execution_mode=execution_mode,
    )


# ---------------------------------------------------------------------------
# 1. Online normal
# ---------------------------------------------------------------------------

def test_online_request_routes_to_online_normal() -> None:
    router = Router()
    request = _make_request(execution_mode="online")
    decision = router.route(request, internet_status="online")

    assert decision.route_name == "online_normal"
    assert decision.execution_mode == ExecutionMode.ONLINE
    assert decision.should_use_cloud is True
    assert decision.should_use_local is False
    assert decision.checkpoint_required is False
    assert decision.task_id == "task-001"


# ---------------------------------------------------------------------------
# 2. Offline status
# ---------------------------------------------------------------------------

def test_offline_status_routes_to_offline_fallback() -> None:
    router = Router()
    request = _make_request(execution_mode="online")
    decision = router.route(request, internet_status="offline")

    assert decision.route_name == "offline_fallback"
    assert decision.execution_mode == ExecutionMode.OFFLINE
    assert decision.should_use_cloud is False
    assert decision.should_use_local is True
    assert decision.checkpoint_required is False


def test_offline_execution_mode_routes_to_offline() -> None:
    """request.execution_mode=OFFLINE overrides online internet_status."""
    router = Router()
    request = _make_request(execution_mode="offline")
    decision = router.route(request, internet_status="online")

    assert decision.route_name == "offline_fallback"
    assert decision.execution_mode == ExecutionMode.OFFLINE
    assert decision.should_use_local is True


# ---------------------------------------------------------------------------
# 3. Weak connection
# ---------------------------------------------------------------------------

def test_weak_connection_routes_to_fallback() -> None:
    router = Router()
    request = _make_request()
    decision = router.route(request, internet_status="weak")

    assert decision.route_name == "weak_connection_fallback"
    assert decision.execution_mode == ExecutionMode.OFFLINE
    assert decision.should_use_cloud is False
    assert decision.should_use_local is True


def test_weak_connection_variant_routes_to_fallback() -> None:
    router = Router()
    decision = router.route(_make_request(), internet_status="weak_connection")

    assert decision.route_name == "weak_connection_fallback"


# ---------------------------------------------------------------------------
# 4. Checkpoint mode
# ---------------------------------------------------------------------------

def test_checkpoint_mode_routes_to_checkpoint_review() -> None:
    router = Router()
    request = _make_request(execution_mode="checkpoint")
    decision = router.route(request, internet_status="online")

    assert decision.route_name == "checkpoint_review"
    assert decision.execution_mode == ExecutionMode.CHECKPOINT
    assert decision.checkpoint_required is True
    assert decision.should_use_cloud is True
    assert decision.should_use_local is False


# ---------------------------------------------------------------------------
# 5. Aggressive goal heuristic
# ---------------------------------------------------------------------------

def test_aggressive_goal_routes_to_checkpoint() -> None:
    router = Router()
    request = _make_request(
        user_question="3 ayda sıfırdan AI engineer olmak istiyorum, hiç programlama bilmiyorum",
    )
    decision = router.route(request, internet_status="online")

    assert decision.execution_mode == ExecutionMode.CHECKPOINT
    assert decision.checkpoint_required is True
    assert decision.route_name == "checkpoint_review"
    assert "Aggressive" in decision.reason or "unrealistic" in decision.reason.lower()


def test_non_aggressive_goal_stays_online() -> None:
    """Normal soru agresif hedef olarak algılanmamalı."""
    router = Router()
    request = _make_request(
        user_question="6 aylık AI öğrenme yol haritası istiyorum, Python biliyorum.",
    )
    decision = router.route(request, internet_status="online")

    assert decision.route_name == "online_normal"
    assert decision.checkpoint_required is False


# ---------------------------------------------------------------------------
# 6. Invalid internet status
# ---------------------------------------------------------------------------

def test_invalid_internet_status_raises() -> None:
    router = Router()
    request = _make_request()

    with pytest.raises(ValueError, match="Invalid internet_status"):
        router.route(request, internet_status="banana")


def test_empty_internet_status_raises() -> None:
    router = Router()
    with pytest.raises(ValueError):
        router.route(_make_request(), internet_status="")


# ---------------------------------------------------------------------------
# 7. RouteDecision immutability
# ---------------------------------------------------------------------------

def test_route_decision_is_immutable() -> None:
    router = Router()
    decision = router.route(_make_request(), internet_status="online")

    with pytest.raises(AttributeError):
        decision.route_name = "hacked"  # type: ignore[misc]

    with pytest.raises(AttributeError):
        decision.checkpoint_required = True  # type: ignore[misc]


# ---------------------------------------------------------------------------
# 8. Router does not call ExternalEye
# ---------------------------------------------------------------------------

def test_router_returns_route_decision_only() -> None:
    """Router sadece RouteDecision döndürür — ReviewMessage üretmez."""
    router = Router()
    decision = router.route(_make_request(), internet_status="online")

    assert isinstance(decision, RouteDecision)
    assert not hasattr(decision, "review_score")
    assert not hasattr(decision, "flags")
    assert not hasattr(decision, "suggested_action")


def test_router_module_does_not_import_external_eye() -> None:
    """router.py modülünde ExternalEye import edilmemiş olmalı."""
    import core.router as router_module

    module_names = dir(router_module)
    assert "ExternalEye" not in module_names
    assert "ReviewMessage" not in module_names


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

def test_internet_status_case_insensitive() -> None:
    router = Router()
    decision = router.route(_make_request(), internet_status="ONLINE")
    assert decision.route_name == "online_normal"


def test_internet_status_with_whitespace() -> None:
    router = Router()
    decision = router.route(_make_request(), internet_status="  offline  ")
    assert decision.route_name == "offline_fallback"


def test_reason_is_not_empty() -> None:
    router = Router()
    for status in ("online", "offline", "weak"):
        decision = router.route(_make_request(), internet_status=status)
        assert len(decision.reason) > 10


# ---------------------------------------------------------------------------
# Precedence Tests (Final Faz 5 patch)
# ---------------------------------------------------------------------------

_AGGRESSIVE_QUESTION = (
    "3 ayda sıfırdan AI engineer olmak istiyorum, hiç programlama bilmiyorum"
)


def test_explicit_checkpoint_overrides_offline_status() -> None:
    router = Router()
    request = _make_request(execution_mode="checkpoint")
    decision = router.route(request, internet_status="offline")

    assert decision.execution_mode == ExecutionMode.CHECKPOINT
    assert decision.route_name == "checkpoint_review"
    assert decision.checkpoint_required is True
    assert decision.should_use_cloud is False
    assert decision.should_use_local is True


def test_explicit_checkpoint_overrides_weak_connection() -> None:
    router = Router()
    request = _make_request(execution_mode="checkpoint")
    decision = router.route(request, internet_status="weak")

    assert decision.execution_mode == ExecutionMode.CHECKPOINT
    assert decision.route_name == "checkpoint_review"
    assert decision.checkpoint_required is True
    assert decision.should_use_cloud is False
    assert decision.should_use_local is True


def test_aggressive_goal_offline_routes_to_checkpoint_local() -> None:
    router = Router()
    request = _make_request(
        execution_mode="online",
        user_question=_AGGRESSIVE_QUESTION,
    )
    decision = router.route(request, internet_status="offline")

    assert decision.execution_mode == ExecutionMode.CHECKPOINT
    assert decision.route_name == "checkpoint_review"
    assert decision.checkpoint_required is True
    assert decision.should_use_cloud is False
    assert decision.should_use_local is True


def test_aggressive_goal_weak_routes_to_checkpoint_local() -> None:
    router = Router()
    request = _make_request(user_question=_AGGRESSIVE_QUESTION)
    decision = router.route(request, internet_status="weak")

    assert decision.execution_mode == ExecutionMode.CHECKPOINT
    assert decision.route_name == "checkpoint_review"
    assert decision.checkpoint_required is True
    assert decision.should_use_cloud is False
    assert decision.should_use_local is True


def test_normal_offline_still_routes_to_offline_fallback() -> None:
    router = Router()
    request = _make_request(user_question="6 aylık AI yol haritası istiyorum.")
    decision = router.route(request, internet_status="offline")

    assert decision.execution_mode == ExecutionMode.OFFLINE
    assert decision.route_name == "offline_fallback"
    assert decision.checkpoint_required is False
    assert decision.should_use_cloud is False
    assert decision.should_use_local is True


def test_normal_weak_still_routes_to_weak_connection_fallback() -> None:
    router = Router()
    request = _make_request(user_question="6 aylık AI yol haritası istiyorum.")
    decision = router.route(request, internet_status="weak")

    assert decision.execution_mode == ExecutionMode.OFFLINE
    assert decision.route_name == "weak_connection_fallback"
    assert decision.checkpoint_required is False
    assert decision.should_use_cloud is False
    assert decision.should_use_local is True


def test_online_normal_still_routes_to_online_normal() -> None:
    router = Router()
    request = _make_request(user_question="6 aylık AI yol haritası istiyorum.")
    decision = router.route(request, internet_status="online")

    assert decision.execution_mode == ExecutionMode.ONLINE
    assert decision.route_name == "online_normal"
    assert decision.checkpoint_required is False
    assert decision.should_use_cloud is True
    assert decision.should_use_local is False
