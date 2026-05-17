"""
HMAS — Merkezi Konfigürasyon
============================
Sistemin tüm davranış sabitleri bu dosyada tanımlıdır.
Hiçbir sabit (magic number) kod içine gömülmez; her şey buradan okunur.

Karar gerekçeleri: docs/DECISIONS_RATIONALE.md
"""

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv


# ============================================================
# .env Yükleme
# ============================================================
_ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(_ENV_PATH)


# ============================================================
# .env Doğrulama — Eksik key varsa spesifik hata fırlat
# ============================================================
class EnvValidationError(Exception):
    """Eksik veya geçersiz environment variable hatası."""
    pass


def _get_env(key: str, required: bool = True, default: Optional[str] = None) -> Optional[str]:
    """
    Environment variable oku.
    required=True ise ve değer yoksa, hangi key'in eksik olduğunu
    açıkça söyleyen bir hata fırlatır.
    """
    value = os.getenv(key, default)
    if required and (value is None or value.strip() == ""):
        raise EnvValidationError(
            f"\n{'='*60}\n"
            f"HATA: '{key}' environment variable tanımlı değil.\n"
            f"Çözüm: .env dosyasına {key}=... satırını ekle.\n"
            f"Örnek: .env.example dosyasına bak.\n"
            f"{'='*60}"
        )
    return value


# ============================================================
# Çalışma Modu
# ============================================================
HMAS_MODE: str = _get_env("HMAS_MODE", required=False, default="mock")
IS_MOCK_MODE: bool = HMAS_MODE.lower() == "mock"


# ============================================================
# API Key'leri — Sadece live modda zorunlu
# ============================================================
@dataclass(frozen=True)
class APIKeys:
    """API anahtarlarını tutan immutable veri sınıfı."""
    deepseek: str = ""
    gemini: str = ""
    anthropic: str = ""
    openai: str = ""

    @classmethod
    def load(cls) -> "APIKeys":
        """
        Mock modda key'ler boş kalabilir.
        Live modda en az 1 provider key'i zorunludur.
        """
        if IS_MOCK_MODE:
            return cls(
                deepseek=os.getenv("DEEPSEEK_API_KEY", ""),
                gemini=os.getenv("GEMINI_API_KEY", ""),
                anthropic=os.getenv("ANTHROPIC_API_KEY", ""),
                openai=os.getenv("OPENAI_API_KEY", ""),
            )

        keys = cls(
            deepseek=_get_env("DEEPSEEK_API_KEY", required=False, default=""),
            gemini=_get_env("GEMINI_API_KEY", required=False, default=""),
            anthropic=_get_env("ANTHROPIC_API_KEY", required=False, default=""),
            openai=_get_env("OPENAI_API_KEY", required=False, default=""),
        )

        active_keys = [k for k in [keys.deepseek, keys.gemini, keys.anthropic, keys.openai] if k]
        if not active_keys:
            raise EnvValidationError(
                f"\n{'='*60}\n"
                f"HATA: Live modda en az 1 API key gerekli.\n"
                f"Tanımlı key bulunamadı. .env dosyasını kontrol et.\n"
                f"{'='*60}"
            )
        return keys


API_KEYS: APIKeys = APIKeys.load()


# ============================================================
# Ollama (Yerel Model) Ayarları
# ============================================================
@dataclass(frozen=True)
class OllamaConfig:
    """Yerel Ollama sunucu konfigürasyonu."""
    base_url: str = "http://localhost:11434"
    default_model: str = "qwen2.5:8b"
    timeout_seconds: int = 120


OLLAMA: OllamaConfig = OllamaConfig(
    base_url=_get_env("OLLAMA_BASE_URL", required=False, default="http://localhost:11434"),
    default_model=_get_env("OLLAMA_DEFAULT_MODEL", required=False, default="qwen2.5:8b"),
)


# ============================================================
# Provider Modelleri
# ============================================================
@dataclass(frozen=True)
class ProviderModels:
    """Her provider için varsayılan model adları."""
    deepseek: str = "deepseek-chat"
    gemini: str = "gemini-2.0-flash"
    anthropic: str = "claude-sonnet-4-20250514"
    openai: str = "gpt-4o-mini"
    local: str = "qwen2.5:8b"


MODELS: ProviderModels = ProviderModels()


# ============================================================
# Fallback Sırası
# ============================================================
# STRATEJİ: MALİYET ÖNCELİKLİ (bilinçli karar)
#
# Bu sıra "en ucuzdan en pahalıya" gider. Neden?
# - Faz 1'de bütçe kısıtlı (öğrenci, ücretsiz tier'lar)
# - Fallback, zaten bir hata durumunda devreye girer
# - Hata durumunda pahalı modele sıçramak bütçeyi patlatır
# - Kalite gerektiren görevlerde router zaten Tier 3 seçer;
#   fallback sırası sadece "Tier 3 provider çöktüğünde" devreye girer
#
# Alternatif: KALİTE ÖNCELİKLİ sıra (anthropic → openai → gemini → deepseek → ollama)
# Bu, bütçe serbestleştiğinde (Faz 2+) değerlendirilebilir.
FALLBACK_ORDER: list[str] = [
    "deepseek",     # ~$0.001/1M — neredeyse bedava
    "gemini",       # ~$0.30/1M  — ücretsiz tier mevcut
    "ollama",       # $0          — yerel, internet gereksiz
    "anthropic",    # ~$15/1M    — pahalı ama güçlü
    "openai",       # ~$0.60/1M  — son çare
]


# ============================================================
# Maliyet Sabitleri — Fiyatlar USD / 1M token
# ============================================================
@dataclass(frozen=True)
class ProviderPricing:
    """Tek bir provider'ın token fiyatları (USD / 1M token)."""
    input_per_million: float
    output_per_million: float


PRICING: dict[str, ProviderPricing] = {
    "deepseek":  ProviderPricing(input_per_million=0.0013, output_per_million=0.0013),
    "gemini":    ProviderPricing(input_per_million=0.075,  output_per_million=0.30),
    "anthropic": ProviderPricing(input_per_million=3.00,   output_per_million=15.00),
    "openai":    ProviderPricing(input_per_million=0.15,   output_per_million=0.60),
    "ollama":    ProviderPricing(input_per_million=0.0,    output_per_million=0.0),
}


# ============================================================
# Maliyet Limitleri
# ============================================================
@dataclass(frozen=True)
class CostLimits:
    """
    Maliyet kontrol eşikleri (USD).
    Hard limit aşılırsa çağrı DURDURULUR.
    Soft limit aşılırsa UYARI verilir.

    NOT: Tier 3 hedef maliyeti ($3.00) task_hard_limit'in ($2.00)
    üstündedir. Bu çelişki bilinçlidir:
    - Tier 1 ve 2 görevleri hard limit'e tabidir.
    - Tier 3 görevleri YALNIZCA human checkpoint onayı ile
      hard limit'i aşabilir (human_override_allows_bypass=True).
    - İnsan onayı olmadan hiçbir görev $2.00'ı geçemez.
    """
    task_hard_limit: float = 2.00       # Tek görev max (human override hariç)
    daily_soft_limit: float = 15.00     # Günlük uyarı eşiği
    daily_hard_limit: float = 25.00     # Günlük kesin dur (override yok)

    # Tier 3'te insan onayı varsa task_hard_limit bypass edilebilir mi?
    human_override_allows_bypass: bool = True
    # Override ile bile aşılamayacak mutlak tavan
    task_absolute_max: float = 5.00


COST_LIMITS: CostLimits = CostLimits()


# ============================================================
# Tier Yapısı — Görev karmaşıklığına göre provider seçimi
# ============================================================
@dataclass(frozen=True)
class TierConfig:
    """Tek bir tier'ın konfigürasyonu."""
    name: str
    providers: list[str]
    target_cost: float      # Hedef maliyet (USD/görev)
    description: str


TIERS: dict[int, TierConfig] = {
    1: TierConfig(
        name="Hafif",
        providers=["ollama", "deepseek"],
        target_cost=0.05,
        description="Basit görevler: veri temizleme, format dönüşümü, basit sınıflandırma",
    ),
    2: TierConfig(
        name="Orta",
        providers=["deepseek", "gemini"],
        target_cost=0.50,
        description="Orta görevler: kod analizi, doküman sentezi, karşılaştırma",
    ),
    3: TierConfig(
        name="Ağır",
        providers=["deepseek", "gemini", "anthropic", "openai"],
        target_cost=3.00,
        description="Karmaşık görevler: mimari tasarım, derin analiz, çoklu perspektif",
    ),
}


# ============================================================
# Agent ve Pipeline Sabitleri
# ============================================================
@dataclass(frozen=True)
class PipelineConfig:
    """Pipeline davranış sabitleri."""

    # Review döngüsü — sonsuz döngüyü önler
    # Faz 1'de 2 yeterli: insan zaten arada, 3. döngü gereksiz maliyet.
    # Faz 2'de (tam otonom) 3'e çıkarılabilir.
    review_max_cycle: int = 2

    # Confidence eşiği — bunun altı "güvenilmez" sayılır
    confidence_threshold: float = 0.60

    # Circuit breaker — ardışık hata sayısı
    circuit_breaker_threshold: int = 3

    # Circuit breaker recovery süresi (saniye)
    circuit_breaker_recovery_seconds: int = 300

    # API timeout (saniye)
    api_timeout_seconds: int = 60

    # Retry ayarları
    max_retries: int = 3
    retry_backoff_base: float = 2.0  # Exponential backoff tabanı

    # Local fallback varsayılanı
    local_fallback_model: str = "qwen2.5:8b"


PIPELINE: PipelineConfig = PipelineConfig()


# ============================================================
# Human Checkpoint — İnsan onayı gerektiren durumlar
# ============================================================
@dataclass(frozen=True)
class HumanCheckpointConfig:
    """
    Faz 1'de sen (Eren) arada olduğun için, belirli durumlarda
    sistem durup senden onay bekleyecek.
    """
    # Confidence bu eşiğin altındaysa → onay iste
    confidence_below: float = 0.60

    # Görev maliyeti bu eşiği aşarsa → onay iste
    cost_above_usd: float = 0.50

    # Tier 3 görevler → her zaman onay iste
    always_confirm_tier3: bool = True

    # Reviewer risk flag'lerinden herhangi biri True ise → onay iste
    confirm_on_risk_flags: list[str] = field(default_factory=lambda: [
        "logic_risk",
        "hallucination_risk",
        "schema_risk",
        "insufficient_evidence",
    ])

    # Checkpoint modu aktif mi?
    enabled: bool = True


HUMAN_CHECKPOINT: HumanCheckpointConfig = HumanCheckpointConfig()


# ============================================================
# Data Logger Ayarları
# ============================================================
@dataclass(frozen=True)
class LoggerConfig:
    """Loglama konfigürasyonu."""
    log_dir: Path = Path(__file__).resolve().parent.parent / "logs"
    task_log_file: str = "tasks.jsonl"
    cost_log_file: str = "costs.jsonl"
    human_feedback_file: str = "human_feedback.jsonl"
    max_log_size_mb: int = 50


LOGGER: LoggerConfig = LoggerConfig()


# ============================================================
# Async Backend
# ============================================================
# Karar: asyncio + aiohttp
# Gerekçe: En yaygın, en iyi dokümante edilmiş, solo geliştirici
# için yeterli. trio/anyio gereksiz karmaşıklık.
ASYNC_BACKEND: str = "asyncio"


# ============================================================
# Gemma Provider Ayarları (Faz 6 Polish)
# ============================================================
@dataclass(frozen=True)
class GemmaProviderSettings:
    """
    Gemma model provider konfigürasyonu.

    provider_mode:
      - "mock"  → Daima mock response (default, testler için)
      - "real"  → Gerçek Gemini API, key yoksa mock fallback
      - "auto"  → Key varsa real dene, yoksa/hata verirse mock fallback
    """
    provider_mode: str = "mock"
    gemini_api_key: Optional[str] = None
    gemma_model_name: str = "gemma-4-31b-it"
    gemma_fallback_model_name: str = "gemma-4-26b-a4b-it"
    gemini_api_base_url: str = "https://generativelanguage.googleapis.com/v1beta"
    request_timeout_seconds: int = 15
    max_retries: int = 2

    @classmethod
    def from_env(cls) -> "GemmaProviderSettings":
        """Environment variable'lardan oku. Geçersiz provider_mode → ValueError."""
        mode = os.getenv("PROVIDER_MODE", "mock").lower().strip()
        if mode not in ("mock", "auto", "real"):
            raise ValueError(
                f"Invalid PROVIDER_MODE: '{mode}'. Allowed: mock, auto, real."
            )
        return cls(
            provider_mode=mode,
            gemini_api_key=os.getenv("GEMINI_API_KEY", None) or None,
            gemma_model_name=os.getenv("GEMMA_MODEL_NAME", "gemma-4-31b-it"),
            gemma_fallback_model_name=os.getenv("GEMMA_FALLBACK_MODEL_NAME", "gemma-4-26b-a4b-it"),
            gemini_api_base_url=os.getenv(
                "GEMINI_API_BASE_URL",
                "https://generativelanguage.googleapis.com/v1beta",
            ),
            request_timeout_seconds=int(os.getenv("REQUEST_TIMEOUT_SECONDS", "15")),
            max_retries=int(os.getenv("MAX_RETRIES", "2")),
        )

    @property
    def has_api_key(self) -> bool:
        return bool(self.gemini_api_key and self.gemini_api_key.strip())

    @property
    def should_try_real(self) -> bool:
        """Real provider denenecek mi?"""
        if self.provider_mode == "mock":
            return False
        if self.provider_mode == "real":
            return self.has_api_key
        if self.provider_mode == "auto":
            return self.has_api_key
        return False


GEMMA_PROVIDER: GemmaProviderSettings = GemmaProviderSettings.from_env()


def get_gemma_settings() -> GemmaProviderSettings:
    """Global Gemma provider settings getter."""
    return GEMMA_PROVIDER


# ============================================================
# External Eye Settings (Faz 9 Polish)
# ============================================================
@dataclass(frozen=True)
class ExternalEyeSettings:
    """
    ExternalEye review konfigürasyonu.

    external_eye_mode:
      - "heuristic" → Sadece keyword/heuristic review (default)
      - "auto"      → Key varsa LLM dene, yoksa/hata → heuristic fallback
      - "llm"       → Key varsa LLM dene, yoksa/hata → heuristic fallback
    """
    external_eye_mode: str = "heuristic"
    model_name: str = "gemma-4-26b-a4b-it"
    timeout_seconds: int = 15
    max_retries: int = 1

    @classmethod
    def from_env(cls) -> "ExternalEyeSettings":
        """Environment variable'lardan oku."""
        mode = os.getenv("EXTERNAL_EYE_MODE", "heuristic").lower().strip()
        if mode not in ("heuristic", "auto", "llm"):
            raise ValueError(
                f"Invalid EXTERNAL_EYE_MODE: '{mode}'. "
                f"Allowed: heuristic, auto, llm."
            )
        return cls(
            external_eye_mode=mode,
            model_name=os.getenv("EXTERNAL_EYE_MODEL_NAME", "gemma-4-26b-a4b-it"),
            timeout_seconds=int(os.getenv("EXTERNAL_EYE_TIMEOUT_SECONDS", "15")),
            max_retries=int(os.getenv("EXTERNAL_EYE_MAX_RETRIES", "1")),
        )

    @property
    def should_try_llm(self) -> bool:
        if self.external_eye_mode == "heuristic":
            return False
        return True


EXTERNAL_EYE: ExternalEyeSettings = ExternalEyeSettings.from_env()


def get_external_eye_settings() -> ExternalEyeSettings:
    """Global External Eye settings getter."""
    return EXTERNAL_EYE


# ============================================================
# Proje Yolları
# ============================================================
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
MOCK_RESPONSES_PATH: Path = PROJECT_ROOT / "tests" / "mock_responses.json"


# ============================================================
# Startup Doğrulama
# ============================================================
def validate_config() -> None:
    """
    Uygulama başlarken çağrılır.
    Kritik konfigürasyon sorunlarını erken yakalar.
    """
    errors: list[str] = []

    # Mod kontrolü
    if HMAS_MODE not in ("mock", "live"):
        errors.append(f"HMAS_MODE '{HMAS_MODE}' geçersiz. 'mock' veya 'live' olmalı.")

    # Log dizini kontrolü (explicit çağrıldığında)
    if not LOGGER.log_dir.exists():
        LOGGER.log_dir.mkdir(parents=True, exist_ok=True)

    # Fallback order'da bilinmeyen provider var mı?
    known_providers = {"deepseek", "gemini", "anthropic", "openai", "ollama"}
    for provider in FALLBACK_ORDER:
        if provider not in known_providers:
            errors.append(f"FALLBACK_ORDER'da bilinmeyen provider: '{provider}'")

    # Tier 3 hedef maliyeti absolute max'ı aşmamalı
    if TIERS[3].target_cost > COST_LIMITS.task_absolute_max:
        errors.append(
            f"Tier 3 hedef maliyeti (${TIERS[3].target_cost}) "
            f"task_absolute_max'ı (${COST_LIMITS.task_absolute_max}) aşıyor."
        )

    # Human override kapalıysa Tier 3 hedefi hard limit'i aşmamalı
    if not COST_LIMITS.human_override_allows_bypass:
        if TIERS[3].target_cost > COST_LIMITS.task_hard_limit:
            errors.append(
                f"Tier 3 hedef maliyeti (${TIERS[3].target_cost}) "
                f"task_hard_limit'i (${COST_LIMITS.task_hard_limit}) aşıyor "
                f"ama human_override_allows_bypass kapalı. "
                f"Ya limiti yükselt ya da override'ı aç."
            )

    if errors:
        error_msg = "\n".join(f"  - {e}" for e in errors)
        raise EnvValidationError(
            f"\n{'='*60}\n"
            f"HMAS Konfigürasyon Hataları:\n{error_msg}\n"
            f"{'='*60}"
        )


# Modül import edildiğinde OTOMATİK doğrulama yapılmaz.
# validate_config() explicit çağrılmalıdır (ör. main.py startup).
# validate_config()
