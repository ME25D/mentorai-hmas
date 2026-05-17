"""
HMAS Message Schema — Pydantic v2 (Hardened)

Tüm bileşenler (agent_processor, external_eye, hybrid_merger, data_logger)
arasındaki ortak veri sözleşmesi.

Kullanım:
    from contracts.message_schema import AgentMessage, ReviewMessage, ...
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class ExecutionMode(str, Enum):
    """Router tarafından belirlenen çalışma modu."""

    ONLINE = "online"
    OFFLINE = "offline"
    CHECKPOINT = "checkpoint"


class MessageStatus(str, Enum):
    """Agent çıktısının durumu."""

    SUCCESS = "success"
    FAILED = "failed"
    PENDING = "pending"
    SKIPPED = "skipped"


class SuggestedAction(str, Enum):
    """External eye veya decision layer tarafından önerilen eylem."""

    APPROVE = "approve"
    REVISE = "revise"
    REJECT = "reject"
    ESCALATE = "escalate"


class UserAction(str, Enum):
    """Human checkpoint'te kullanıcının seçtiği eylem."""

    APPROVED = "approved"
    REJECTED = "rejected"
    REVISE_REQUESTED = "revise_requested"


class RiskFlag(str, Enum):
    """External eye tarafından üretilen risk bayrakları."""

    LOGIC_RISK = "logic_risk"
    HALLUCINATION_RISK = "hallucination_risk"
    SCHEMA_RISK = "schema_risk"
    LOW_EVIDENCE = "low_evidence"
    UNSAFE_RECOMMENDATION = "unsafe_recommendation"
    UNREALISTIC_TIMELINE = "unrealistic_timeline"
    NEEDS_HUMAN_REVIEW = "needs_human_review"
    OFFLINE_LIMITED_CONTEXT = "offline_limited_context"
    OFFLINE_MODE = "offline_mode"
    LIMITED_CONTEXT = "limited_context"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _utc_now() -> datetime:
    """Timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


def _check_optional_string_not_blank(v: str | None) -> str | None:
    """None kabul, boş veya sadece boşluk string reddet."""
    if v is not None and not v.strip():
        raise ValueError("Field cannot be an empty or whitespace-only string")
    return v


# ---------------------------------------------------------------------------
# Base Model
# ---------------------------------------------------------------------------

class HMASBaseModel(BaseModel):
    """Tüm HMAS modellerinin ortak konfigürasyonu."""

    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

class CostSnapshot(HMASBaseModel):
    """Tek bir API çağrısının maliyet özeti."""

    estimated_cost_usd: float = 0.0
    actual_cost_usd: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    currency: str = "USD"

    @field_validator("estimated_cost_usd", "actual_cost_usd")
    @classmethod
    def cost_not_negative(cls, v: float) -> float:
        if v < 0:
            raise ValueError("Cost cannot be negative")
        return v

    @field_validator("input_tokens", "output_tokens", "total_tokens")
    @classmethod
    def tokens_not_negative(cls, v: int) -> int:
        if v < 0:
            raise ValueError("Token count cannot be negative")
        return v

    @model_validator(mode="after")
    def total_tokens_consistent(self) -> CostSnapshot:
        if (
            self.total_tokens > 0
            and self.total_tokens != self.input_tokens + self.output_tokens
        ):
            raise ValueError(
                "total_tokens must equal input_tokens + output_tokens "
                "when total_tokens is provided"
            )
        return self


class RoadmapRequest(HMASBaseModel):
    """Kullanıcıdan gelen yol haritası isteği."""

    task_id: str = Field(..., min_length=1)
    student_profile: dict[str, Any]
    user_question: str = Field(..., min_length=1)
    execution_mode: ExecutionMode
    created_at_utc: datetime = Field(default_factory=_utc_now)
    schema_version: str = Field(default="1.0", min_length=1)

    @field_validator("task_id", "user_question", "schema_version", mode="before")
    @classmethod
    def strip_required_strings(cls, v: str) -> str:
        if isinstance(v, str):
            return v.strip()
        return v

    @field_validator("student_profile")
    @classmethod
    def student_profile_not_empty(cls, v: dict[str, Any]) -> dict[str, Any]:
        if not v:
            raise ValueError("student_profile cannot be empty")
        return v


class AgentMessage(HMASBaseModel):
    """Bir ajanın ürettiği çıktı mesajı."""

    task_id: str = Field(..., min_length=1)
    step_id: str = Field(..., min_length=1)
    agent_name: str = Field(..., min_length=1)
    model_name: str = Field(..., min_length=1)
    provider: str = Field(..., min_length=1)
    input_summary: str = Field(..., min_length=1)
    output_payload: dict[str, Any]
    confidence: float | None = None
    cost_snapshot: CostSnapshot = Field(default_factory=CostSnapshot)
    tokens_used: int = 0
    status: MessageStatus
    error: str | None = None
    timestamp_utc: datetime = Field(default_factory=_utc_now)
    schema_version: str = Field(default="1.0", min_length=1)

    @field_validator(
        "task_id", "step_id", "agent_name", "model_name",
        "provider", "input_summary", "schema_version",
        mode="before",
    )
    @classmethod
    def strip_required_strings(cls, v: str) -> str:
        if isinstance(v, str):
            return v.strip()
        return v

    @field_validator("confidence")
    @classmethod
    def confidence_in_range(cls, v: float | None) -> float | None:
        if v is not None and not (0.0 <= v <= 1.0):
            raise ValueError("confidence must be between 0.0 and 1.0")
        return v

    @field_validator("tokens_used")
    @classmethod
    def tokens_used_not_negative(cls, v: int) -> int:
        if v < 0:
            raise ValueError("tokens_used cannot be negative")
        return v

    @field_validator("output_payload")
    @classmethod
    def output_payload_not_empty(cls, v: dict[str, Any]) -> dict[str, Any]:
        if not v:
            raise ValueError("output_payload cannot be empty")
        return v

    @field_validator("error")
    @classmethod
    def error_not_blank(cls, v: str | None) -> str | None:
        return _check_optional_string_not_blank(v)


class ReviewMessage(HMASBaseModel):
    """External eye review çıktısı."""

    task_id: str = Field(..., min_length=1)
    reviewer_name: str = Field(..., min_length=1)
    review_score: float
    flags: list[RiskFlag] = Field(default_factory=list)
    checkpoint_required: bool
    suggested_action: SuggestedAction
    reason_summary: str = Field(..., min_length=1)
    timestamp_utc: datetime = Field(default_factory=_utc_now)
    schema_version: str = Field(default="1.0", min_length=1)

    @field_validator(
        "task_id", "reviewer_name", "reason_summary", "schema_version",
        mode="before",
    )
    @classmethod
    def strip_required_strings(cls, v: str) -> str:
        if isinstance(v, str):
            return v.strip()
        return v

    @field_validator("review_score")
    @classmethod
    def score_in_range(cls, v: float) -> float:
        if not (0.0 <= v <= 1.0):
            raise ValueError("review_score must be between 0.0 and 1.0")
        return v


class DecisionMessage(HMASBaseModel):
    """Decision/checkpoint layer çıktısı."""

    task_id: str = Field(..., min_length=1)
    selected_action: SuggestedAction
    checkpoint_required: bool
    decision_reason: str = Field(..., min_length=1)
    final_confidence: float | None = None
    selected_output_id: str | None = None
    timestamp_utc: datetime = Field(default_factory=_utc_now)
    schema_version: str = Field(default="1.0", min_length=1)

    @field_validator("task_id", "decision_reason", "schema_version", mode="before")
    @classmethod
    def strip_required_strings(cls, v: str) -> str:
        if isinstance(v, str):
            return v.strip()
        return v

    @field_validator("final_confidence")
    @classmethod
    def final_confidence_in_range(cls, v: float | None) -> float | None:
        if v is not None and not (0.0 <= v <= 1.0):
            raise ValueError("final_confidence must be between 0.0 and 1.0")
        return v

    @field_validator("selected_output_id")
    @classmethod
    def selected_output_id_not_blank(cls, v: str | None) -> str | None:
        return _check_optional_string_not_blank(v)


class UserFeedbackMessage(HMASBaseModel):
    """Kullanıcının checkpoint kararı."""

    task_id: str = Field(..., min_length=1)
    user_action: UserAction
    feedback_text: str | None = None
    timestamp_utc: datetime = Field(default_factory=_utc_now)
    schema_version: str = Field(default="1.0", min_length=1)

    @field_validator("task_id", "schema_version", mode="before")
    @classmethod
    def strip_required_strings(cls, v: str) -> str:
        if isinstance(v, str):
            return v.strip()
        return v

    @field_validator("feedback_text")
    @classmethod
    def feedback_text_not_blank(cls, v: str | None) -> str | None:
        return _check_optional_string_not_blank(v)


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------

def validate_agent_message(data: dict) -> AgentMessage:
    """Dict'ten AgentMessage oluşturur. Geçersizse ValidationError fırlatır."""
    return AgentMessage(**data)


def validate_review_message(data: dict) -> ReviewMessage:
    """Dict'ten ReviewMessage oluşturur. Geçersizse ValidationError fırlatır."""
    return ReviewMessage(**data)


def validate_decision_message(data: dict) -> DecisionMessage:
    """Dict'ten DecisionMessage oluşturur. Geçersizse ValidationError fırlatır."""
    return DecisionMessage(**data)


def validate_user_feedback_message(data: dict) -> UserFeedbackMessage:
    """Dict'ten UserFeedbackMessage oluşturur. Geçersizse ValidationError fırlatır."""
    return UserFeedbackMessage(**data)
