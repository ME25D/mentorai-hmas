"""
HMAS External Eye — Heuristic + LLM Review Layer (Faz 9 Polish)

Bağımsız review modülü. Agent çıktısını denetler, risk flag üretir,
review score hesaplar ve checkpoint gerekip gerekmediğine karar verir.

Modlar:
  - heuristic (default): Keyword tabanlı heuristic review. Ağ gerektirmez.
  - auto: Key varsa LLM review dene, yoksa/hata → heuristic fallback.
  - llm: Key varsa LLM review dene, yoksa/hata → heuristic fallback.

Güvenlik kuralı: Heuristic safety floor'dur. LLM, heuristic'in unsafe
kararlarını zayıflatamaz. LLM daha sert karar verebilir.

Kullanım:
    from core.external_eye import ExternalEye

    eye = ExternalEye()                    # default heuristic
    eye = ExternalEye(settings=custom)     # custom settings
    review = eye.review(agent_message, execution_mode=...)
"""

from __future__ import annotations

import json
import logging
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from contracts.message_schema import (
    AgentMessage,
    ExecutionMode,
    ReviewMessage,
    RiskFlag,
    SuggestedAction,
)

if TYPE_CHECKING:
    from config.settings import ExternalEyeSettings, GemmaProviderSettings

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration — Faz 1 thresholds (handoff'tan)
# ---------------------------------------------------------------------------

REVIEW_SCORE_CHECKPOINT_THRESHOLD = 0.80
CONFIDENCE_CHECKPOINT_THRESHOLD = 0.60
REVIEWER_NAME = "external_eye_mock_v1"


# ---------------------------------------------------------------------------
# Heuristic keyword sets
# ---------------------------------------------------------------------------

_UNREALISTIC_TIMELINE_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\b[12]\s*(ay|month)", re.IGNORECASE),
    re.compile(r"\b3\s*(ay|month)", re.IGNORECASE),
    re.compile(r"\b(haftada|hafta içinde|week)", re.IGNORECASE),
    re.compile(r"\bsıfırdan.{0,30}(engineer|mühendis|expert|uzman)", re.IGNORECASE),
    re.compile(r"\b(hiç bilmiyorum|no experience|sıfır bilgi)", re.IGNORECASE),
]

_LOW_EVIDENCE_INDICATORS: list[str] = [
    "belki", "maybe", "muhtemelen", "probably",
    "sanırım", "i think", "kesin değil", "not sure",
]

_UNSAFE_KEYWORDS: list[str] = [
    "garanti", "guarantee", "kesinlikle kazanırsın", "definitely earn",
    "risk yok", "no risk", "%100", "100%",
    "unsafe", "harmful", "illegal", "dangerous",
]

_OFFLINE_KEYWORDS: list[str] = [
    "offline", "limited", "low connectivity",
    "düşük bağlantı", "internet yok", "bağlantı yok",
]

# Heuristic flags that LLM cannot override to approve
_SAFETY_FLOOR_FLAGS = frozenset({
    RiskFlag.UNSAFE_RECOMMENDATION,
    RiskFlag.UNREALISTIC_TIMELINE,
    RiskFlag.NEEDS_HUMAN_REVIEW,
    RiskFlag.HALLUCINATION_RISK,
})


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------

def _payload_to_text(payload: dict) -> str:
    """output_payload dict'inden tüm string değerleri birleştir."""
    texts: list[str] = []
    for value in payload.values():
        if isinstance(value, str):
            texts.append(value)
        elif isinstance(value, dict):
            texts.extend(v for v in value.values() if isinstance(v, str))
        elif isinstance(value, list):
            texts.extend(item for item in value if isinstance(item, str))
    return " ".join(texts)


def _contains_any(text: str, keywords: list[str]) -> bool:
    lower = text.lower()
    return any(kw in lower for kw in keywords)


# ---------------------------------------------------------------------------
# Internal result container
# ---------------------------------------------------------------------------

@dataclass
class _HeuristicResult:
    """Heuristic check'lerin toplu sonucu."""
    flags: list[RiskFlag] = field(default_factory=list)
    penalties: list[float] = field(default_factory=list)
    bonuses: list[float] = field(default_factory=list)

    def add_flag(self, flag: RiskFlag, penalty: float = 0.0) -> None:
        if flag not in self.flags:
            self.flags.append(flag)
        if penalty > 0:
            self.penalties.append(penalty)

    def add_bonus(self, bonus: float) -> None:
        self.bonuses.append(bonus)


# ---------------------------------------------------------------------------
# LLM Review Result (internal)
# ---------------------------------------------------------------------------

@dataclass
class _LLMReviewResult:
    """LLM reviewer'ın parse edilmiş çıktısı."""
    suggested_action: str = "approve"
    confidence: float = 0.80
    reason: str = ""
    risk_flags: list[str] = field(default_factory=list)
    checkpoint_required: bool = False
    filtered_thought_parts: bool = False


# ---------------------------------------------------------------------------
# LLM External Eye Reviewer
# ---------------------------------------------------------------------------

class LLMExternalEyeReviewer:
    """
    Gemini API üzerinden LLM review çağrısı yapar.
    urllib kullanır — yeni dependency gerekmez.
    """

    def review(
        self,
        agent_msg: AgentMessage,
        gemma_settings: GemmaProviderSettings,
        eye_settings: ExternalEyeSettings,
    ) -> _LLMReviewResult:
        """
        LLM review çağrısı yap, parse et, _LLMReviewResult döndür.

        Raises:
            RuntimeError: API çağrısı veya parse başarısız.
        """
        prompt = self._build_review_prompt(agent_msg)

        for attempt in range(eye_settings.max_retries):
            try:
                raw = self._call_api(
                    prompt=prompt,
                    model=eye_settings.model_name,
                    api_key=gemma_settings.gemini_api_key,
                    base_url=gemma_settings.gemini_api_base_url,
                    timeout=eye_settings.timeout_seconds,
                )
                return self._parse_response(raw)
            except Exception as exc:
                logger.warning(
                    "LLM ExternalEye attempt %d/%d failed: %s",
                    attempt + 1, eye_settings.max_retries, exc,
                )
                last_error = exc

        raise RuntimeError(f"LLM ExternalEye failed after retries: {last_error}")

    @staticmethod
    def _build_review_prompt(agent_msg: AgentMessage) -> str:
        payload = agent_msg.output_payload
        roadmap = payload.get("roadmap", "")
        title = payload.get("title", "")
        summary = payload.get("summary", "")
        offline = payload.get("offline_mode", False)

        return (
            "Sen bir eğitim planı denetçisisin. Aşağıdaki öğrenci yol haritasını "
            "değerlendir ve JSON formatında yanıt ver.\n\n"
            f"Başlık: {title}\n"
            f"Yol Haritası: {roadmap}\n"
            f"Özet: {summary}\n"
            f"Offline mod: {offline}\n\n"
            "Değerlendirme kriterleri:\n"
            "- Plan gerçekçi mi?\n"
            "- Zaman çizelgesi abartılı mı?\n"
            "- Hallucination veya desteksiz iddia var mı?\n"
            "- Zararlı, yanıltıcı veya aşırı vaat var mı?\n\n"
            "SADECE aşağıdaki JSON formatında yanıt ver, başka metin ekleme:\n"
            "{\n"
            '  "suggested_action": "approve" | "revise" | "reject" | "escalate",\n'
            '  "confidence": 0.0-1.0,\n'
            '  "reason": "...",\n'
            '  "risk_flags": ["..."],\n'
            '  "checkpoint_required": true | false\n'
            "}"
        )

    @staticmethod
    def _call_api(
        prompt: str,
        model: str,
        api_key: str,
        base_url: str,
        timeout: int,
    ) -> dict:
        """Gemini API çağrısı yap, parsed response body döndür."""
        url = f"{base_url}/models/{model}:generateContent?key={api_key}"

        payload = {
            "contents": [{"parts": [{"text": prompt}]}]
        }

        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            error_body = ""
            try:
                error_body = e.read().decode("utf-8", errors="replace")[:500]
            except Exception:
                pass
            raise RuntimeError(f"Gemini API HTTP {e.code}: {error_body}") from e
        except urllib.error.URLError as e:
            raise RuntimeError(f"Connection error: {e.reason}") from e

    @staticmethod
    def _parse_response(body: dict) -> _LLMReviewResult:
        """Gemini API body'sinden LLM review sonucunu parse et."""
        candidates = body.get("candidates", [])
        if not candidates:
            raise RuntimeError("Empty candidates in LLM review response")

        parts = candidates[0].get("content", {}).get("parts", [])
        if not parts:
            raise RuntimeError("Empty parts in LLM review response")

        # Thought filtering
        non_thought_texts = []
        has_thought = False
        for part in parts:
            if part.get("thought") is True:
                has_thought = True
                continue
            text = part.get("text", "")
            if text.strip():
                non_thought_texts.append(text)

        if not non_thought_texts:
            raise RuntimeError("LLM review response contains only thought parts")

        raw_text = "\n".join(non_thought_texts).strip()

        # Try to extract JSON from the text
        try:
            data = json.loads(raw_text)
        except json.JSONDecodeError:
            # Try to find JSON in the text
            json_match = re.search(r"\{[^{}]*\}", raw_text, re.DOTALL)
            if json_match:
                try:
                    data = json.loads(json_match.group())
                except json.JSONDecodeError:
                    raise RuntimeError(
                        f"Cannot parse JSON from LLM review: {raw_text[:200]}"
                    )
            else:
                raise RuntimeError(
                    f"No JSON found in LLM review: {raw_text[:200]}"
                )

        action = str(data.get("suggested_action", "approve")).lower()
        if action not in ("approve", "revise", "reject", "escalate"):
            action = "approve"

        confidence = float(data.get("confidence", 0.80))
        confidence = max(0.0, min(1.0, confidence))

        return _LLMReviewResult(
            suggested_action=action,
            confidence=confidence,
            reason=str(data.get("reason", "")),
            risk_flags=[str(f) for f in data.get("risk_flags", [])],
            checkpoint_required=bool(data.get("checkpoint_required", False)),
            filtered_thought_parts=has_thought,
        )


# ---------------------------------------------------------------------------
# ExternalEye
# ---------------------------------------------------------------------------

class ExternalEye:
    """
    Heuristic + optional LLM review layer.

    Heuristic review her zaman çalışır (safety floor).
    LLM review opsiyonel: çalışırsa heuristic ile merge edilir,
    çalışmazsa heuristic sonucu döner.
    """

    def __init__(
        self,
        score_threshold: float = REVIEW_SCORE_CHECKPOINT_THRESHOLD,
        confidence_threshold: float = CONFIDENCE_CHECKPOINT_THRESHOLD,
        reviewer_name: str = REVIEWER_NAME,
        settings: ExternalEyeSettings | None = None,
        gemma_settings: GemmaProviderSettings | None = None,
    ) -> None:
        self._score_threshold = score_threshold
        self._confidence_threshold = confidence_threshold
        self._reviewer_name = reviewer_name

        if settings is None:
            from config.settings import get_external_eye_settings
            settings = get_external_eye_settings()
        self._settings = settings

        if gemma_settings is None:
            from config.settings import get_gemma_settings
            gemma_settings = get_gemma_settings()
        self._gemma_settings = gemma_settings

        self._llm_reviewer = LLMExternalEyeReviewer()

    # ── Public API ──────────────────────────────────────────────────────

    def review(
        self,
        agent_msg: AgentMessage,
        execution_mode: ExecutionMode = ExecutionMode.ONLINE,
    ) -> ReviewMessage:
        """
        Agent çıktısını review eder, ReviewMessage döndürür.

        1. Heuristic review (her zaman)
        2. LLM review (opsiyonel, settings'e göre)
        3. Merge (safety floor: heuristic kazanır)
        """
        # Step 1: Heuristic review (always)
        heuristic_review = self._heuristic_review(agent_msg, execution_mode)

        # Step 2: Heuristic-only mode → done
        if self._settings.external_eye_mode == "heuristic":
            return self._finalize_heuristic_only(heuristic_review)

        # Step 3: auto/llm but no key → controlled fallback
        if not self._gemma_settings.has_api_key:
            return self._finalize_heuristic_fallback(
                heuristic_review,
                attempted=False,
                fallback_reason="missing Gemini API key",
            )

        # Step 4: Try LLM review
        llm_result, fallback_reason = self._try_llm_review(agent_msg)

        if llm_result is None:
            return self._finalize_heuristic_fallback(
                heuristic_review,
                attempted=True,
                fallback_reason=fallback_reason or "LLM review failed",
            )

        # Step 5: Merge with safety floor
        return self._merge_reviews(heuristic_review, llm_result, agent_msg)

    def review_agent_message(self, message: AgentMessage) -> ReviewMessage:
        """ChatGPT spec uyumlu alias — review() ile aynı, default online mode."""
        return self.review(message, ExecutionMode.ONLINE)

    # ── Heuristic review (full original logic) ─────────────────────────

    def _heuristic_review(
        self,
        agent_msg: AgentMessage,
        execution_mode: ExecutionMode,
    ) -> ReviewMessage:
        """Original Faz 4 heuristic review — değiştirilmedi."""
        result = _HeuristicResult()

        self._check_agent_status(agent_msg, result)
        self._check_confidence(agent_msg, result)
        self._check_output_quality(agent_msg, result)
        self._check_unrealistic_timeline(agent_msg, result)
        self._check_low_evidence(agent_msg, result)
        self._check_unsafe_content(agent_msg, result)
        self._check_offline_mode(execution_mode, result, agent_msg)

        review_score = self._calculate_score(agent_msg, result)

        checkpoint_required = self._needs_checkpoint(
            review_score, agent_msg.confidence, result.flags
        )

        suggested_action = self._suggest_action(
            review_score, checkpoint_required, result.flags
        )

        reason = self._build_reason(review_score, result.flags, suggested_action)

        return ReviewMessage(
            task_id=agent_msg.task_id,
            reviewer_name=self._reviewer_name,
            review_score=round(review_score, 2),
            flags=result.flags,
            checkpoint_required=checkpoint_required,
            suggested_action=suggested_action,
            reason_summary=reason,
        )

    # ── LLM review helpers ─────────────────────────────────────────────

    def _should_try_llm(self) -> bool:
        """LLM review denenecek mi?"""
        if not self._settings.should_try_llm:
            return False
        return self._gemma_settings.has_api_key

    def _try_llm_review(
        self, agent_msg: AgentMessage,
    ) -> tuple[_LLMReviewResult | None, str | None]:
        """LLM review dene, hata verirse (None, reason) döndür."""
        try:
            result = self._llm_reviewer.review(
                agent_msg, self._gemma_settings, self._settings,
            )
            return result, None
        except Exception as exc:
            logger.warning("LLM ExternalEye failed: %s", exc)
            return None, str(exc)[:200]

    # ── Merge logic (safety floor) ─────────────────────────────────────

    def _merge_reviews(
        self,
        heuristic: ReviewMessage,
        llm: _LLMReviewResult,
        agent_msg: AgentMessage,
    ) -> ReviewMessage:
        """
        Heuristic + LLM sonuçlarını merge et.

        Safety floor kuralları:
        1. Heuristic reject/escalate → LLM approve ile düşürülemez
        2. Heuristic safety flags → LLM approve dese bile en az revise
        3. LLM daha sert → LLM kararı kullanılır
        4. Metadata reason_summary'ye eklenir
        """
        h_action = heuristic.suggested_action
        l_action_str = llm.suggested_action

        l_action = _str_to_action(l_action_str)

        # Safety floor: heuristic'in kritik flagları var mı?
        heuristic_has_safety_flags = bool(
            _SAFETY_FLOOR_FLAGS & set(heuristic.flags)
        )

        # Determine final action
        if h_action in (SuggestedAction.REJECT, SuggestedAction.ESCALATE):
            # Rule 1: Heuristic reject/escalate → LLM düşüremez
            final_action = h_action
        elif heuristic_has_safety_flags and l_action == SuggestedAction.APPROVE:
            # Rule 2: Safety flags + LLM approve → en az revise
            final_action = SuggestedAction.REVISE
        elif _action_severity(l_action) > _action_severity(h_action):
            # Rule 3: LLM daha sert → LLM kararı
            final_action = l_action
        else:
            # LLM confirms or is softer → heuristic kararı
            final_action = h_action

        # Merge flags: heuristic flags + LLM risk_flags
        merged_flags = list(heuristic.flags)
        for flag_str in llm.risk_flags:
            try:
                rf = RiskFlag(flag_str)
                if rf not in merged_flags:
                    merged_flags.append(rf)
            except ValueError:
                pass  # Unknown flag from LLM, ignore

        # Checkpoint: either source can trigger
        final_checkpoint = heuristic.checkpoint_required or llm.checkpoint_required

        # Score: weighted average (heuristic floor)
        final_score = max(
            heuristic.review_score,
            round((heuristic.review_score * 0.6 + llm.confidence * 0.4), 2),
        ) if l_action == SuggestedAction.APPROVE else min(
            heuristic.review_score,
            round(llm.confidence, 2),
        )

        # Recalculate checkpoint if final score low
        if final_score < self._score_threshold:
            final_checkpoint = True

        # Guard: checkpoint + approve → revise
        if final_checkpoint and final_action == SuggestedAction.APPROVE:
            final_action = SuggestedAction.REVISE

        # Build merged reason with metadata
        meta_parts = [
            f"Heuristic: {h_action.value} (score={heuristic.review_score:.2f}).",
            f"LLM: {l_action_str} (confidence={llm.confidence:.2f}).",
        ]
        if llm.reason:
            meta_parts.append(f"LLM reason: {_sanitize_reason(llm.reason)}")
        meta_parts.append(f"Final: {final_action.value}.")

        metadata_line = (
            f" [META: llm_review_attempted=true, llm_review_used=true, "
            f"review_fallback=false, fallback_reason=none, "
            f"review_provider=gemma_external_eye, "
            f"external_eye_mode={self._settings.external_eye_mode}"
        )
        if llm.filtered_thought_parts:
            metadata_line += ", filtered_thought_parts=true"
        metadata_line += "]"

        reason = " ".join(meta_parts) + metadata_line

        return ReviewMessage(
            task_id=agent_msg.task_id,
            reviewer_name="external_eye_llm_v1",
            review_score=round(final_score, 2),
            flags=merged_flags,
            checkpoint_required=final_checkpoint,
            suggested_action=final_action,
            reason_summary=reason,
        )

    # ── Finalize helpers ───────────────────────────────────────────────

    def _finalize_heuristic_only(self, review: ReviewMessage) -> ReviewMessage:
        """Heuristic mode — LLM denenmedi, metadata ekle."""
        meta = (
            " [META: llm_review_attempted=false, llm_review_used=false, "
            "review_fallback=false, fallback_reason=none, "
            "review_provider=heuristic, "
            f"external_eye_mode={self._settings.external_eye_mode}]"
        )
        return ReviewMessage(
            task_id=review.task_id,
            reviewer_name=review.reviewer_name,
            review_score=review.review_score,
            flags=review.flags,
            checkpoint_required=review.checkpoint_required,
            suggested_action=review.suggested_action,
            reason_summary=review.reason_summary + meta,
        )

    def _finalize_heuristic_fallback(
        self,
        review: ReviewMessage,
        attempted: bool,
        fallback_reason: str,
    ) -> ReviewMessage:
        """LLM denendi/key eksik — heuristic fallback, metadata ekle."""
        attempted_str = "true" if attempted else "false"
        reason_str = _sanitize_reason(fallback_reason)
        meta = (
            f" [META: llm_review_attempted={attempted_str}, llm_review_used=false, "
            f"review_fallback=true, fallback_reason={reason_str}, "
            f"review_provider=heuristic_fallback, "
            f"external_eye_mode={self._settings.external_eye_mode}]"
        )
        return ReviewMessage(
            task_id=review.task_id,
            reviewer_name="external_eye_heuristic_fallback",
            review_score=review.review_score,
            flags=review.flags,
            checkpoint_required=review.checkpoint_required,
            suggested_action=review.suggested_action,
            reason_summary=review.reason_summary + meta,
        )

    # ── Heuristic checks (unchanged from Faz 4) ───────────────────────

    def _check_agent_status(
        self, msg: AgentMessage, result: _HeuristicResult
    ) -> None:
        if msg.status.value != "success":
            result.add_flag(RiskFlag.SCHEMA_RISK, penalty=0.30)

    def _check_confidence(
        self, msg: AgentMessage, result: _HeuristicResult
    ) -> None:
        if msg.confidence is None:
            result.add_flag(RiskFlag.NEEDS_HUMAN_REVIEW, penalty=0.15)
        elif msg.confidence < self._confidence_threshold:
            result.add_flag(RiskFlag.LOW_EVIDENCE, penalty=0.20)

    def _check_output_quality(
        self, msg: AgentMessage, result: _HeuristicResult
    ) -> None:
        payload = msg.output_payload
        text_content = self._extract_text(payload)

        if len(text_content) < 50:
            result.add_flag(RiskFlag.LOW_EVIDENCE, penalty=0.15)

        if len(payload) >= 3:
            result.add_bonus(0.05)

    def _check_unrealistic_timeline(
        self, msg: AgentMessage, result: _HeuristicResult
    ) -> None:
        text = self._extract_text(msg.output_payload)
        input_text = msg.input_summary.lower()
        combined = f"{input_text} {text}"

        match_count = sum(
            1 for pattern in _UNREALISTIC_TIMELINE_PATTERNS
            if pattern.search(combined)
        )

        if match_count >= 2:
            result.add_flag(RiskFlag.UNREALISTIC_TIMELINE, penalty=0.25)
            result.add_flag(RiskFlag.LOW_EVIDENCE, penalty=0.0)
            result.add_flag(RiskFlag.NEEDS_HUMAN_REVIEW, penalty=0.0)
        elif match_count == 1:
            result.add_flag(RiskFlag.UNREALISTIC_TIMELINE, penalty=0.10)

    def _check_low_evidence(
        self, msg: AgentMessage, result: _HeuristicResult
    ) -> None:
        text = self._extract_text(msg.output_payload).lower()
        hedge_count = sum(1 for kw in _LOW_EVIDENCE_INDICATORS if kw in text)

        if hedge_count >= 3:
            result.add_flag(RiskFlag.LOW_EVIDENCE, penalty=0.15)
        elif hedge_count >= 1:
            result.add_flag(RiskFlag.LOW_EVIDENCE, penalty=0.05)

    def _check_unsafe_content(
        self, msg: AgentMessage, result: _HeuristicResult
    ) -> None:
        text = self._extract_text(msg.output_payload).lower()
        if _contains_any(text, _UNSAFE_KEYWORDS):
            result.add_flag(RiskFlag.UNSAFE_RECOMMENDATION, penalty=0.20)

    def _check_offline_mode(
        self, mode: ExecutionMode, result: _HeuristicResult,
        msg: AgentMessage | None = None,
    ) -> None:
        is_offline = mode == ExecutionMode.OFFLINE
        if not is_offline and msg is not None:
            combined = f"{msg.input_summary} {self._extract_text(msg.output_payload)}"
            if _contains_any(combined, _OFFLINE_KEYWORDS):
                is_offline = True

        if is_offline:
            result.add_flag(RiskFlag.OFFLINE_MODE, penalty=0.0)
            result.add_flag(RiskFlag.LIMITED_CONTEXT, penalty=0.0)

    # ── Score calculation ───────────────────────────────────────────────

    def _calculate_score(
        self, msg: AgentMessage, result: _HeuristicResult
    ) -> float:
        base = 0.90
        if msg.confidence is not None:
            base = 0.50 + (msg.confidence * 0.40)

        total_penalty = sum(result.penalties)
        total_bonus = sum(result.bonuses)

        score = base - total_penalty + total_bonus
        return max(0.0, min(1.0, score))

    # ── Decision logic ──────────────────────────────────────────────────

    def _needs_checkpoint(
        self, review_score: float, confidence: float | None, flags: list[RiskFlag],
    ) -> bool:
        offline_only_flags = {RiskFlag.OFFLINE_MODE, RiskFlag.LIMITED_CONTEXT}
        if (
            set(flags).issubset(offline_only_flags)
            and confidence is not None
            and confidence >= self._confidence_threshold
        ):
            return False

        if review_score < self._score_threshold:
            return True

        if confidence is not None and confidence < self._confidence_threshold:
            return True

        critical_flags = {
            RiskFlag.UNREALISTIC_TIMELINE,
            RiskFlag.UNSAFE_RECOMMENDATION,
            RiskFlag.NEEDS_HUMAN_REVIEW,
        }
        if critical_flags & set(flags):
            return True

        return False

    def _suggest_action(
        self, review_score: float, checkpoint_required: bool, flags: list[RiskFlag],
    ) -> SuggestedAction:
        if RiskFlag.UNSAFE_RECOMMENDATION in flags:
            return SuggestedAction.REJECT

        if not checkpoint_required:
            return SuggestedAction.APPROVE

        if review_score < 0.40:
            return SuggestedAction.REJECT
        if review_score < self._score_threshold:
            return SuggestedAction.REVISE

        return SuggestedAction.ESCALATE

    def _build_reason(
        self, score: float, flags: list[RiskFlag], action: SuggestedAction,
    ) -> str:
        parts: list[str] = []

        if not flags:
            parts.append("No risk flags detected.")
        else:
            flag_names = ", ".join(f.value for f in flags)
            parts.append(f"Risk flags: {flag_names}.")

        parts.append(f"Review score: {score:.2f}.")

        action_map = {
            SuggestedAction.APPROVE: "Plan approved.",
            SuggestedAction.REVISE: "Plan needs revision before approval.",
            SuggestedAction.REJECT: "Plan rejected due to critical issues.",
            SuggestedAction.ESCALATE: "Escalated for human review.",
        }
        parts.append(action_map.get(action, ""))

        return " ".join(parts)

    # ── Helpers ─────────────────────────────────────────────────────────

    @staticmethod
    def _extract_text(payload: dict) -> str:
        return _payload_to_text(payload)


# ---------------------------------------------------------------------------
# Action severity helpers
# ---------------------------------------------------------------------------

_ACTION_SEVERITY = {
    SuggestedAction.APPROVE: 0,
    SuggestedAction.REVISE: 1,
    SuggestedAction.ESCALATE: 2,
    SuggestedAction.REJECT: 3,
}


def _action_severity(action: SuggestedAction) -> int:
    return _ACTION_SEVERITY.get(action, 0)


def _str_to_action(s: str) -> SuggestedAction:
    mapping = {
        "approve": SuggestedAction.APPROVE,
        "revise": SuggestedAction.REVISE,
        "reject": SuggestedAction.REJECT,
        "escalate": SuggestedAction.ESCALATE,
    }
    return mapping.get(s.lower(), SuggestedAction.APPROVE)


def _sanitize_reason(reason: str | None) -> str:
    """Fallback reason'ı temizle — tek satır, max 200 karakter."""
    if not reason:
        return "none"
    return " ".join(str(reason).split())[:200]
