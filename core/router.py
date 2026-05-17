"""
HMAS Router — Minimal Routing Layer (Faz 5)

İstek ve bağlantı durumuna göre çalışma modunu belirler.
Online/offline/checkpoint path seçimi yapar.
Gerçek risk kararı burada alınmaz — o ExternalEye'ın işi.

Kullanım:
    from core.router import Router

    router = Router()
    decision = router.route(request, internet_status="online")
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from contracts.message_schema import ExecutionMode, RoadmapRequest


# ---------------------------------------------------------------------------
# Route Decision
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RouteDecision:
    """Router'ın ürettiği değişmez yönlendirme kararı."""

    task_id: str
    execution_mode: ExecutionMode
    route_name: str
    should_use_cloud: bool
    should_use_local: bool
    checkpoint_required: bool
    reason: str


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_VALID_INTERNET_STATUSES = {"online", "offline", "weak", "weak_connection"}

_AGGRESSIVE_GOAL_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\b3\s*(ay|month)", re.IGNORECASE),
    re.compile(r"\b(1|2)\s*(ay|month)\b", re.IGNORECASE),
    re.compile(r"\bsıfırdan", re.IGNORECASE),
    re.compile(r"\bfrom zero", re.IGNORECASE),
    re.compile(r"\bhiç programlama bilmiyorum", re.IGNORECASE),
    re.compile(r"\bno programming", re.IGNORECASE),
    re.compile(r"\bAI engineer", re.IGNORECASE),
]

_AGGRESSIVE_MATCH_THRESHOLD = 2


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _normalize_internet_status(status: str) -> str:
    """Internet status string'ini normalize et. Geçersizse ValueError."""
    normalized = status.strip().lower().replace(" ", "_")
    if normalized not in _VALID_INTERNET_STATUSES:
        raise ValueError(
            f"Invalid internet_status: '{status}'. "
            f"Valid values: {sorted(_VALID_INTERNET_STATUSES)}"
        )
    return normalized


def _looks_like_aggressive_goal(text: str) -> bool:
    """Kullanıcı sorusunda agresif/gerçekçi olmayan hedef var mı?"""
    match_count = sum(
        1 for pattern in _AGGRESSIVE_GOAL_PATTERNS
        if pattern.search(text)
    )
    return match_count >= _AGGRESSIVE_MATCH_THRESHOLD


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------

class Router:
    """
    Minimal deterministic router.

    İstek ve internet durumuna göre ExecutionMode + path seçer.
    Gerçek risk değerlendirmesi yapmaz — sadece yönlendirir.
    """

    def route(
        self,
        request: RoadmapRequest,
        internet_status: str = "online",
    ) -> RouteDecision:
        """
        Yönlendirme kararı üret.

        Args:
            request: Kullanıcının yol haritası isteği.
            internet_status: "online", "offline", "weak", "weak_connection".

        Returns:
            RouteDecision: Frozen dataclass.

        Raises:
            ValueError: Geçersiz internet_status.
        """
        status = _normalize_internet_status(internet_status)
        task_id = request.task_id

        is_offline_like = (
            status in ("offline", "weak", "weak_connection")
            or request.execution_mode == ExecutionMode.OFFLINE
        )

        # 1. Explicit checkpoint mode — offline/weak tarafından ezilmez
        if request.execution_mode == ExecutionMode.CHECKPOINT:
            return RouteDecision(
                task_id=task_id,
                execution_mode=ExecutionMode.CHECKPOINT,
                route_name="checkpoint_review",
                should_use_cloud=not is_offline_like,
                should_use_local=is_offline_like,
                checkpoint_required=True,
                reason="Checkpoint scenario selected. Human review path will be prepared.",
            )

        # 2. Aggressive goal heuristic — offline/weak tarafından ezilmez
        if _looks_like_aggressive_goal(request.user_question):
            return RouteDecision(
                task_id=task_id,
                execution_mode=ExecutionMode.CHECKPOINT,
                route_name="checkpoint_review",
                should_use_cloud=not is_offline_like,
                should_use_local=is_offline_like,
                checkpoint_required=True,
                reason="Aggressive or unrealistic goal detected. Checkpoint review path selected.",
            )

        # 3. Offline — internet yok
        if status == "offline" or request.execution_mode == ExecutionMode.OFFLINE:
            return RouteDecision(
                task_id=task_id,
                execution_mode=ExecutionMode.OFFLINE,
                route_name="offline_fallback",
                should_use_cloud=False,
                should_use_local=True,
                checkpoint_required=False,
                reason="Offline mode selected. Local fallback path will be used.",
            )

        # 4. Weak connection — local'e düş
        if status in ("weak", "weak_connection"):
            return RouteDecision(
                task_id=task_id,
                execution_mode=ExecutionMode.OFFLINE,
                route_name="weak_connection_fallback",
                should_use_cloud=False,
                should_use_local=True,
                checkpoint_required=False,
                reason="Weak connection detected. Local fallback path will be used.",
            )

        # 5. Online normal — default
        return RouteDecision(
            task_id=task_id,
            execution_mode=ExecutionMode.ONLINE,
            route_name="online_normal",
            should_use_cloud=True,
            should_use_local=False,
            checkpoint_required=False,
            reason="Online mode selected. Cloud path is available.",
        )
