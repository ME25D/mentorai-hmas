"""
HMAS API Client — Mock + Real Gemma Provider Layer (Faz 6 Polish)

Router kararına göre mock veya gerçek Gemma model çıktısı üretir.
provider_mode ayarına göre davranış:
  - "mock"  → Daima mock response
  - "real"  → Gerçek Gemini API, key/hata → mock fallback
  - "auto"  → Key varsa real dene, yoksa/hata → mock fallback

Kullanım:
    from core.api_client import ApiClient

    client = ApiClient()                    # default: settings'ten oku
    client = ApiClient(settings=custom)     # inject
    agent_msg = client.generate_roadmap(request, route_decision)
"""

from __future__ import annotations

import json
import logging
import uuid
import urllib.error
import urllib.request
from typing import TYPE_CHECKING

from contracts.message_schema import (
    AgentMessage,
    CostSnapshot,
    ExecutionMode,
    MessageStatus,
    RoadmapRequest,
)
from core.router import RouteDecision

if TYPE_CHECKING:
    from config.settings import GemmaProviderSettings

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Mock roadmap content
# ---------------------------------------------------------------------------

_ONLINE_ROADMAP = (
    "Ay 1-2: Python ileri konular (OOP, decorators, async). "
    "Ay 3: ML temelleri (scikit-learn, Kaggle). "
    "Ay 4: Deep Learning (PyTorch, CNN). "
    "Ay 5: Uzmanlaşma (NLP veya CV). "
    "Ay 6: Portfolyo, yarışma, staj başvurusu."
)

_OFFLINE_ROADMAP = (
    "Ay 1-2: Python ve matematik temelleri. "
    "Ay 3-4: ML ve basit sinir ağları. "
    "Ay 5-6: Proje ve portfolyo. "
    "Not: İnternet erişiminiz olduğunda detaylı kaynaklar için tekrar deneyin."
)

_CHECKPOINT_ROADMAP = (
    "Ay 1: Python öğren. "
    "Ay 2: Deep Learning ve 2 proje. "
    "Ay 3: İş başvurusu yap. "
    "UYARI: Bu plan aşırı agresif bir zaman çizelgesi içeriyor."
)


# ---------------------------------------------------------------------------
# Mock cost helper
# ---------------------------------------------------------------------------

def _mock_cost(input_tok: int = 150, output_tok: int = 350) -> CostSnapshot:
    """Tutarlı mock CostSnapshot üret."""
    return CostSnapshot(
        input_tokens=input_tok,
        output_tokens=output_tok,
        total_tokens=input_tok + output_tok,
        estimated_cost_usd=0.0,
        actual_cost_usd=0.0,
    )


# ---------------------------------------------------------------------------
# Prompt builder
# ---------------------------------------------------------------------------

def _build_gemma_prompt(request: RoadmapRequest) -> str:
    """RoadmapRequest'ten Gemma'ya gönderilecek prompt oluştur."""
    profile = request.student_profile
    profile_str = ", ".join(f"{k}: {v}" for k, v in profile.items()) if profile else "Belirtilmemiş"

    return (
        "Sen MentorAI adlı bir eğitim danışmanısın. "
        "Birinci nesil, düşük gelirli öğrencilere yardımcı oluyorsun.\n\n"
        f"Öğrenci Profili: {profile_str}\n"
        f"Soru/Hedef: {request.user_question}\n\n"
        "Lütfen Türkçe olarak kişiselleştirilmiş, gerçekçi ve aşamalı bir "
        "akademik/kariyer yol haritası üret. Cevabın şu başlıkları içersin:\n"
        "1. Başlık (tek satır)\n"
        "2. Yol Haritası (aylık plan)\n"
        "3. Özet (2-3 cümle)\n\n"
        "Cevabın 500 kelimeyi geçmesin. Gerçekçi ol, abartma."
    )


# ---------------------------------------------------------------------------
# Real Gemma Provider — Gemini API üzerinden
# ---------------------------------------------------------------------------

class GeminiGemmaProvider:
    """
    Gemma modeline Gemini API üzerinden HTTP çağrısı yapar.
    urllib kullanır — yeni dependency gerekmez.
    """

    def generate(
        self,
        request: RoadmapRequest,
        route_decision: RouteDecision,
        settings: GemmaProviderSettings,
    ) -> str:
        """
        Gerçek Gemma API çağrısı.

        Returns:
            Model çıktı metni (thought parçaları filtrelenmiş).

        Raises:
            RuntimeError: API çağrısı başarısız olursa.
        """
        model_name = settings.gemma_model_name
        last_error: Exception | None = None

        # Retry: primary model, then fallback model
        models_to_try = [model_name]
        if settings.gemma_fallback_model_name != model_name:
            models_to_try.append(settings.gemma_fallback_model_name)

        for model in models_to_try:
            for attempt in range(settings.max_retries):
                try:
                    return self._call_api(request, model, settings)
                except Exception as exc:
                    last_error = exc
                    logger.warning(
                        "Gemma API attempt %d/%d for %s failed: %s",
                        attempt + 1, settings.max_retries, model, exc,
                    )

        raise RuntimeError(
            f"All Gemma API attempts failed. Last error: {last_error}"
        )

    def _call_api(
        self,
        request: RoadmapRequest,
        model_name: str,
        settings: GemmaProviderSettings,
    ) -> str:
        """Tek bir API çağrısı."""
        url = (
            f"{settings.gemini_api_base_url}/models/{model_name}:generateContent"
            f"?key={settings.gemini_api_key}"
        )

        payload = {
            "contents": [
                {
                    "parts": [
                        {"text": _build_gemma_prompt(request)}
                    ]
                }
            ]
        }

        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urllib.request.urlopen(
                req, timeout=settings.request_timeout_seconds
            ) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            error_body = ""
            try:
                error_body = e.read().decode("utf-8", errors="replace")[:500]
            except Exception:
                pass
            raise RuntimeError(
                f"Gemini API HTTP {e.code}: {error_body}"
            ) from e
        except urllib.error.URLError as e:
            raise RuntimeError(f"Gemini API connection error: {e.reason}") from e

        return self._parse_response(body)

    @staticmethod
    def _parse_response(body: dict) -> str:
        """
        Gemini API response'unu parse et.
        thought=true olan parçaları filtrele — sadece gerçek çıktıyı döndür.
        """
        candidates = body.get("candidates", [])
        if not candidates:
            raise RuntimeError("Gemini API returned empty candidates")

        parts = candidates[0].get("content", {}).get("parts", [])
        if not parts:
            raise RuntimeError("Gemini API returned empty parts")

        # Filter: thought=true olan parçaları çıkar
        non_thought_texts = []
        has_thought_parts = False

        for part in parts:
            if part.get("thought") is True:
                has_thought_parts = True
                continue
            text = part.get("text", "")
            if text.strip():
                non_thought_texts.append(text)

        if not non_thought_texts:
            raise RuntimeError(
                "Gemini API response contains only thought parts, no usable output"
            )

        return "\n".join(non_thought_texts)


# ---------------------------------------------------------------------------
# Response parser — real API text → structured payload
# ---------------------------------------------------------------------------

def _parse_real_response_to_payload(text: str, has_thought: bool = False) -> dict:
    """
    Gemma'nın ham metin çıktısını output_payload dict'e dönüştür.
    Basit heuristik — markdown başlıkları arar.
    """
    lines = text.strip().split("\n")

    title = ""
    roadmap_lines: list[str] = []
    summary = ""

    # Basit parsing: ilk satırı title, son 1-2 cümleyi summary, geri kalanı roadmap
    if lines:
        first_line = lines[0].strip().lstrip("#").strip()
        if first_line:
            title = first_line

    # Tüm metin roadmap olarak kullanılabilir
    roadmap = text.strip()

    # Son paragrafı summary olarak al
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    if len(paragraphs) >= 2:
        summary = paragraphs[-1][:300]
    elif lines:
        summary = lines[-1][:300]

    payload = {
        "title": title or "AI Öğrenme Yol Haritası",
        "roadmap": roadmap,
        "mode": "online",
        "offline_mode": False,
        "summary": summary or "Gemma 4 tarafından üretilmiş kişiselleştirilmiş plan.",
        "real_provider": True,
        "provider_fallback": False,
    }

    if has_thought:
        payload["filtered_thought_parts"] = True

    return payload


# ---------------------------------------------------------------------------
# ApiClient
# ---------------------------------------------------------------------------

class ApiClient:
    """
    Provider client — mock veya gerçek Gemma.

    RouteDecision'a göre uygun AgentMessage üretir.
    provider_mode:
      "mock"  → Daima mock
      "real"  → Real dene, hata → mock fallback
      "auto"  → Key varsa real dene, yoksa/hata → mock fallback
    """

    def __init__(self, settings: GemmaProviderSettings | None = None) -> None:
        if settings is None:
            from config.settings import get_gemma_settings
            settings = get_gemma_settings()
        self._settings = settings
        self._real_provider = GeminiGemmaProvider()

    def generate_roadmap(
        self,
        request: RoadmapRequest,
        route_decision: RouteDecision,
    ) -> AgentMessage:
        """
        Yol haritası üret.

        Online normal route'da provider_mode'a göre real veya mock çağrılır.
        Offline/weak route'larda daima mock (local model simülasyonu).
        """
        route = route_decision.route_name
        mode = self._settings.provider_mode

        # Invalid provider_mode → route'a uygun mock + fallback marker
        if mode not in ("mock", "auto", "real"):
            return self._mock_with_fallback_marker(
                request, route_decision,
                reason=f"invalid provider_mode: {mode}",
            )

        # Offline ve weak → daima mock (local model)
        if route in ("offline_fallback", "weak_connection_fallback"):
            return self._offline_fallback(request, route_decision)

        # Online normal
        if route == "online_normal":
            if mode in ("auto", "real") and not self._settings.has_api_key:
                return self._mock_with_fallback_marker(
                    request, route_decision,
                    reason="missing Gemini API key",
                )
            if self._settings.should_try_real:
                return self._try_real_then_fallback(
                    request, route_decision, is_checkpoint=False
                )
            return self._online_normal(request, route_decision)

        # Checkpoint
        if route == "checkpoint_review":
            if route_decision.should_use_cloud and mode in ("auto", "real"):
                if not self._settings.has_api_key:
                    return self._mock_with_fallback_marker(
                        request, route_decision,
                        reason="missing Gemini API key",
                    )
                return self._try_real_then_fallback(
                    request, route_decision, is_checkpoint=True
                )
            return self._checkpoint_review(request, route_decision)

        # Bilinmeyen route — failure
        return self.generate_failure_message(
            request, reason=f"Unknown route: {route}"
        )

    def _mock_with_fallback_marker(
        self,
        request: RoadmapRequest,
        route_decision: RouteDecision,
        *,
        reason: str,
    ) -> AgentMessage:
        """Route'a uygun mock üret + provider_fallback marker ekle."""
        route = route_decision.route_name

        if route in ("offline_fallback", "weak_connection_fallback"):
            msg = self._offline_fallback(request, route_decision)
        elif route == "checkpoint_review":
            msg = self._checkpoint_review(request, route_decision)
        else:
            msg = self._online_normal(request, route_decision)

        msg.output_payload["provider_fallback"] = True
        msg.output_payload["fallback_reason"] = reason
        msg.output_payload["real_provider"] = False
        return msg

        # Bilinmeyen route — failure
        return self.generate_failure_message(
            request, reason=f"Unknown route: {route}"
        )

    def generate_failure_message(
        self,
        request: RoadmapRequest,
        reason: str,
    ) -> AgentMessage:
        """Provider hatası simülasyonu."""
        return AgentMessage(
            task_id=request.task_id,
            step_id=self._step_id(),
            agent_name="api_client",
            model_name="none",
            provider="none",
            input_summary=request.user_question[:200],
            output_payload={"error": reason},
            confidence=None,
            cost_snapshot=CostSnapshot(),
            tokens_used=0,
            status=MessageStatus.FAILED,
            error=reason,
        )

    # ── Real provider with fallback ────────────────────────────────────

    def _try_real_then_fallback(
        self,
        req: RoadmapRequest,
        rd: RouteDecision,
        *,
        is_checkpoint: bool,
    ) -> AgentMessage:
        """Real Gemma API dene, hata verirse mock fallback'e düş."""
        try:
            raw_text = self._real_provider.generate(req, rd, self._settings)

            # Thought filtering check
            has_thought = False
            # Re-check from the raw provider for thought detection
            # (already filtered in provider, but flag it in payload)

            payload = _parse_real_response_to_payload(raw_text, has_thought=False)

            # Checkpoint route ise risk_hint ekle
            if is_checkpoint:
                payload["risk_hint"] = "unrealistic_timeline"
                payload["mode"] = "checkpoint"

            return AgentMessage(
                task_id=req.task_id,
                step_id=self._step_id(),
                agent_name="gemma4_planner",
                model_name=self._settings.gemma_model_name,
                provider="google_gemini_api",
                input_summary=req.user_question[:200],
                output_payload=payload,
                confidence=0.78 if not is_checkpoint else 0.45,
                cost_snapshot=_mock_cost(300, 600),  # Gerçek token sayımı Faz 2+'de
                tokens_used=900,
                status=MessageStatus.SUCCESS,
            )

        except Exception as exc:
            logger.warning("Real Gemma provider failed, falling back to mock: %s", exc)
            fallback_reason = str(exc)[:200]

            if is_checkpoint:
                msg = self._checkpoint_review(req, rd)
            else:
                msg = self._online_normal(req, rd)

            # Fallback olduğunu payload'a işaretle
            msg.output_payload["provider_fallback"] = True
            msg.output_payload["fallback_reason"] = fallback_reason
            msg.output_payload["real_provider"] = False
            return msg

    # ── Mock generators (preserved from Faz 6) ─────────────────────────

    def _online_normal(
        self, req: RoadmapRequest, rd: RouteDecision
    ) -> AgentMessage:
        return AgentMessage(
            task_id=req.task_id,
            step_id=self._step_id(),
            agent_name="gemma4_planner",
            model_name="gemma-4-mock-cloud",
            provider="mock_google",
            input_summary=req.user_question[:200],
            output_payload={
                "title": "6 Aylık AI Öğrenme Yol Haritası",
                "roadmap": _ONLINE_ROADMAP,
                "mode": "online",
                "offline_mode": False,
                "summary": "Kişiselleştirilmiş, aşamalı AI öğrenme planı.",
                "real_provider": False,
                "provider_fallback": False,
            },
            confidence=0.85,
            cost_snapshot=_mock_cost(200, 500),
            tokens_used=700,
            status=MessageStatus.SUCCESS,
        )

    def _offline_fallback(
        self, req: RoadmapRequest, rd: RouteDecision
    ) -> AgentMessage:
        return AgentMessage(
            task_id=req.task_id,
            step_id=self._step_id(),
            agent_name="local_fallback_planner",
            model_name="local-gemma-mock",
            provider="mock_local",
            input_summary=req.user_question[:200],
            output_payload={
                "title": "AI Öğrenme Yol Haritası (Offline)",
                "roadmap": _OFFLINE_ROADMAP,
                "mode": "offline",
                "offline_mode": True,
                "summary": "Sınırlı bağlantıda üretilmiş temel plan.",
                "limitations": "Detaylı kaynaklar ve güncel bilgiler mevcut değil.",
                "real_provider": False,
                "provider_fallback": False,
            },
            confidence=0.72,
            cost_snapshot=_mock_cost(100, 250),
            tokens_used=350,
            status=MessageStatus.SUCCESS,
        )

    def _checkpoint_review(
        self, req: RoadmapRequest, rd: RouteDecision
    ) -> AgentMessage:
        provider = "mock_google" if rd.should_use_cloud else "mock_local"
        model = "gemma-4-mock-cloud" if rd.should_use_cloud else "local-gemma-mock"

        return AgentMessage(
            task_id=req.task_id,
            step_id=self._step_id(),
            agent_name="gemma4_planner",
            model_name=model,
            provider=provider,
            input_summary=req.user_question[:200],
            output_payload={
                "title": "Agresif AI Öğrenme Planı (Dikkat Gerekiyor)",
                "roadmap": _CHECKPOINT_ROADMAP,
                "mode": "checkpoint",
                "offline_mode": rd.should_use_local,
                "summary": "Bu plan aşırı agresif bir zaman çizelgesi içeriyor.",
                "risk_hint": "unrealistic_timeline",
                "real_provider": False,
                "provider_fallback": False,
            },
            confidence=0.45,
            cost_snapshot=_mock_cost(180, 400),
            tokens_used=580,
            status=MessageStatus.SUCCESS,
        )

    # ── Helpers ─────────────────────────────────────────────────────────

    @staticmethod
    def _step_id() -> str:
        return f"step-{uuid.uuid4().hex[:8]}"
