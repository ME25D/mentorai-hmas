# MentorAI — Hackathon Writeup

## Submission: Gemma 4 For Good Hackathon

---

## Impact & Vision

### The Problem

First-generation, low-income students face a structural disadvantage: they lack access to the mentorship networks that guide career decisions. In Turkey alone, approximately 2.5 million students sit the national university exam (YKS) annually, and the majority make field and career choices without structured guidance. Private tutoring costs 2,000–10,000 TL/month — unaffordable for most families outside major cities.

The consequence is not just suboptimal choices but actively harmful ones. Students set unrealistic expectations ("I'll become an AI engineer in 3 months with no coding experience"), follow outdated advice, or abandon promising paths due to lack of encouragement. The gap is not information — it is personalized, trustworthy guidance.

### The Solution

MentorAI uses Gemma 4 to generate personalized academic and career roadmaps with built-in safety review. The student provides their profile (education level, target field, skill level, available study hours) and describes their goal. Gemma 4 produces a structured plan with monthly milestones. Before the plan reaches the student, a trust engine (HMAS) reviews it for unrealistic timelines, unsupported claims, and harmful recommendations.

If the plan is flagged as risky, a human checkpoint is triggered. The student is explicitly warned and given the choice to proceed, request a revision, or reject the plan. This prevents the most dangerous failure mode of educational AI: confidently wrong advice that a trusting student follows without question.

### Scale Potential

The architecture is language-agnostic and field-agnostic. While the current demo targets Turkish university students, the same pipeline can serve Arabic-speaking students in MENA, Hindi-speaking students in India, or Swahili-speaking students in East Africa. The safety review logic (unrealistic timelines, harmful guarantees) applies universally across cultures and education systems.

The offline fallback demonstrates pipeline resilience in low-connectivity environments. In the current prototype, this uses deterministic mock responses — not a production-grade local LLM. The output is clearly labeled as limited.

---

## Video Pitch & Storytelling

The demo video (see `docs/DEMO_SCRIPT.md`) shows three scenarios in under 2 minutes:

1. **Normal roadmap**: A student gets an approved, realistic plan. The trust engine reviews it and finds no issues.
2. **Risky goal checkpoint**: A student with no experience asks for an unrealistic 3-month plan. The system flags it, warns the student, and offers choices. This is the core differentiator — the AI does not blindly agree.
3. **Offline fallback**: No API access? The demo pipeline stays usable through a clearly labeled limited fallback, demonstrating resilience.

The narrative arc is: *problem → solution → proof it works → proof it's safe → vision*.

---

## Technical Depth & Execution

### Architecture

MentorAI is a six-stage synchronous pipeline:

```
RoadmapRequest → Router → Gemma Provider → AgentProcessor → ExternalEye → HybridMerger → PipelineResult
```

Each stage is a separate Python module with its own test suite, connected through Pydantic v2 schemas with `extra="forbid"` validation. A single `task_id` tracks each request through all stages; any mismatch raises a `ValueError`.

### Gemma 4 Integration

The system connects to Gemma 4 via the Gemini API (`gemma-4-31b-it` primary, `gemma-4-26b-a4b-it` fallback). The integration handles:

- **Thought filtering**: Gemma 4 responses may include internal reasoning parts (`thought: true`). These are stripped before reaching the student — internal model reasoning should never appear in educational output.
- **Structured prompt**: The prompt requests Turkish-language, structured output with title, monthly roadmap, and summary. Token limits prevent runaway responses.
- **Graceful fallback**: If the API key is missing or the call fails, the system falls back to deterministic mock responses. In mock mode, the UI, pipeline, and safety flow can be demonstrated without an API key or network access. In real-provider mode, Gemma 4 generates actual roadmaps. The demo is designed to degrade gracefully in either mode.

### Trust Engine (HMAS)

The ExternalEye implements a two-layer review:

1. **Heuristic floor** (always runs): Regex-based detection of unrealistic timelines ("3 ayda sıfırdan engineer"), hedge words indicating low evidence, unsafe guarantees ("garanti", "%100", "risk yok"), and offline context markers. This layer is deterministic and fast.

2. **LLM review** (optional, via Gemma): A second Gemma call evaluates the plan's realism, flags, and recommended action. The LLM review can make decisions stricter (e.g., heuristic approves but LLM says revise → final is revise) but can never make them weaker (heuristic rejects → LLM approve is ignored).

This asymmetric merge is the core safety invariant: deterministic review checks cannot be overridden by probabilistic LLM judgment.

### Testing

254 automated tests across 11 test groups:

| Category | Tests | Coverage |
|----------|-------|----------|
| Schema validation | 39 | Pydantic models, extra=forbid, validators |
| Router | 23 | Online/offline/weak/checkpoint routing |
| API Client | 34 | Mock/real provider, fallback markers, thought filtering |
| Agent Processor | 17 | Output normalization |
| External Eye (heuristic) | 34 | Risk flags, scoring, checkpoint logic |
| External Eye (LLM) | 22 | Safety floor, merge logic, stub providers |
| Hybrid Merger | 19 | Decision layer, task_id checks |
| Pipeline | 23 | Integration, task_id guards, immutability |
| UI Mapping | 19 | Streamlit helper functions (via fake stub) |
| E2E Pipeline | 10 | Online, offline, checkpoint, output fields |
| E2E Fallbacks | 14 | Provider fallback, eye fallback, env isolation |

Key properties:
- Zero tests require network access
- Zero tests require an API key
- Tests pass in dirty environments (`PROVIDER_MODE=auto GEMINI_API_KEY=fake-key`)
- Network guard tests confirm mock pipelines make zero `urllib` calls

### Code Quality

- **SOLID principles**: Each module has a single responsibility. Dependencies are injected via constructors.
- **No silent errors**: `except: pass` is forbidden. All exceptions are either handled with fallback behavior or propagated.
- **Frozen results**: `PipelineResult` is a frozen dataclass — pipeline output is immutable after creation.
- **Schema strictness**: All message types use Pydantic v2 with `extra="forbid"`, `min_length` validators, and `strip` preprocessing.

---

## What This Is Not

MentorAI is a hackathon prototype. It does not have:

- Production deployment infrastructure
- Real hallucination detection (keyword heuristics, not fact-checking)
- Persistent storage or user accounts
- Async processing for concurrent users
- Comprehensive multi-language support

These are acknowledged limitations, not hidden gaps. The prototype demonstrates the architecture, the safety logic, and the user experience. Production readiness is a matter of engineering investment, not architectural change.

---

## Repository

- **Public repo**: [github.com/ME25D/hmas_repo](https://github.com/ME25D/hmas_repo)
- **Primary model**: `gemma-4-31b-it` via Gemini API
- **Fallback model**: `gemma-4-26b-a4b-it`
- **Language**: Python 3.12, Pydantic v2, Streamlit
- **Tests**: 254 passed (pytest)
