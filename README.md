# MentorAI — Gemma 4 Powered Mentor for Students Without Access to Guidance

MentorAI is an AI-powered academic and career mentoring assistant designed for first-generation, low-income students who lack access to private tutors, career counselors, or structured guidance. It generates personalized, realistic roadmaps using **Gemma 4** as its core model, with a lightweight trust and safety engine (HMAS) that reviews every plan before it reaches the student.

Built for the **Gemma 4 For Good Hackathon**.

---

## Problem

Millions of students — especially first-generation university students in developing countries — make critical academic and career decisions without any structured mentorship. Private tutoring and career counseling are expensive and geographically concentrated. A student in rural Turkey deciding between AI, cybersecurity, or web development has no one to ask for a realistic 6-month learning plan.

Bad advice is worse than no advice. An AI that confidently tells a student with zero programming experience they can become an AI engineer in 3 months does active harm.

## Solution

MentorAI provides personalized academic and career roadmaps with built-in safety guardrails.

The student describes their background (education level, target field, skill level, available study hours) and asks a question. Gemma 4 generates a structured roadmap. Before the student sees it, the HMAS trust engine reviews the plan for unrealistic timelines, unsupported claims, and harmful recommendations. If the plan is risky, a human checkpoint is triggered — the student is warned and given the choice to approve, revise, or reject.

The system handles offline scenarios. When API access or internet is unavailable, MentorAI uses deterministic mock fallback responses. The output is shorter, clearly labeled as limited, and demonstrates the pipeline's resilience. This is not a production-grade local LLM — it is a demo fallback that keeps the UI functional.

## Why Gemma 4

Gemma 4 is the right model for this use case for three reasons.

First, it produces high-quality Turkish-language educational content. The target users are Turkish students. We use Gemma 4 for Turkish-language roadmap generation, and the demo is designed around Turkish student guidance scenarios.

Second, Gemma 4 is available via the Gemini API with hosted access, making it deployable without expensive GPU infrastructure — critical for a product targeting low-income communities.

Third, Gemma 4's instruction-following capability allows structured output (roadmaps with monthly plans, skill prerequisites, and realistic timelines) without extensive prompt engineering.

The system uses `gemma-4-31b-it` as the primary model and `gemma-4-26b-a4b-it` as a fallback.

## How HMAS Works

HMAS (Hybrid Multi-Agent System) is a lightweight trust, review, and checkpoint engine. It is not a fully autonomous multi-agent system — it is a structured pipeline that coordinates model output, safety review, and human decision points.

Every request passes through six stages:

```
RoadmapRequest
  → Router (online/offline/checkpoint decision)
  → Gemma Provider (real API or mock fallback)
  → AgentProcessor (output normalization)
  → ExternalEye (heuristic + optional LLM review)
  → HybridMerger (final decision: approve / revise / reject)
  → PipelineResult (UI-ready output)
```

The ExternalEye uses a heuristic safety floor that cannot be overridden by LLM review. If heuristics detect an unsafe recommendation or unrealistic timeline, the plan cannot be blindly approved — even if a separate LLM reviewer says it looks fine. This is a deliberate design choice: the safety floor is deterministic and predictable.

## Architecture

```
┌─────────────────────────────────────────────────────┐
│                   Streamlit UI                       │
│  Student Profile → Question → Generate Roadmap       │
└──────────────┬──────────────────────────┬────────────┘
               │ RoadmapRequest           │ PipelineResult
               ▼                          │
┌──────────────────────────────────────────┴────────────┐
│                 MentorAIPipeline                       │
│                                                        │
│  ┌────────┐  ┌─────────────┐  ┌────────────────┐      │
│  │ Router │→ │ ApiClient   │→ │ AgentProcessor │      │
│  └────────┘  │ Gemma 4 API │  └────────┬───────┘      │
│              │ or Mock     │           │               │
│              └─────────────┘           ▼               │
│                              ┌─────────────────┐      │
│                              │  ExternalEye    │      │
│                              │  Heuristic +    │      │
│                              │  LLM Review     │      │
│                              └────────┬────────┘      │
│                                       ▼               │
│                              ┌─────────────────┐      │
│                              │  HybridMerger   │      │
│                              │  approve/revise/ │      │
│                              │  reject/escalate │      │
│                              └─────────────────┘      │
└───────────────────────────────────────────────────────┘
```

Key design decisions:

- **Provider-agnostic**: Gemma 4 via Gemini API is the primary provider, but the system falls back to mock responses if the API key is missing or the call fails. The demo is designed to degrade gracefully through fallback behavior.
- **Heuristic safety floor**: Keyword-based risk detection (unrealistic timelines, unsafe guarantees, hedge words) runs on every request. LLM review is optional and additive — it can make decisions stricter but never weaker.
- **Thought filtering**: Gemma 4 responses may include internal reasoning (`thought: true` parts). These are stripped before they reach the student.
- **Task ID consistency**: A single task ID tracks a request through all six pipeline stages. Any mismatch raises a `ValueError`.

## Demo Scenarios

### 1. Online Normal Roadmap

A computer engineering student asks for a 6-month AI learning roadmap. Gemma 4 generates a structured plan with monthly milestones. The ExternalEye reviews it — no risk flags, confidence is high. The plan is approved and displayed.

### 2. Offline / Limited Context Fallback

The same student has no internet. The Router detects offline status, routes to a deterministic fallback. A shorter plan is generated with an "Offline Mode Active" badge. The review notes limited context but does not reject. This demonstrates pipeline resilience — in a production extension, a real local model could replace this mock fallback.

### 3. Risky Goal — Human Checkpoint

A student with zero programming experience asks to become an AI engineer in 3 months. The ExternalEye detects `unrealistic_timeline` and `needs_human_review` flags. The plan is not approved — a checkpoint is triggered. The student sees Approve / Revise / Reject buttons and a warning that the timeline is unrealistic.

## Safety / Trust Engine

The trust engine enforces four engineering safety invariants:

1. **Heuristic reject/escalate cannot be overridden by LLM approve.** If deterministic checks say a plan is unsafe, it stays unsafe.
2. **Safety-critical flags block blind approval.** `unsafe_recommendation`, `unrealistic_timeline`, `needs_human_review`, and `hallucination_risk` always trigger at least a revise action.
3. **LLM can make decisions stricter.** If heuristics approve but LLM flags a risk, the stricter decision wins.
4. **Checkpoint + approve = revise.** If a checkpoint is required but the action is approve, the system automatically downgrades to revise for consistency.

## Reliability & Testing

The project has **254 automated tests** across 11 test groups, covering unit tests, integration tests, and end-to-end scenarios.

```
Full regression:    254 passed
E2E pipeline:        10 tests (online, offline, checkpoint, task ID, output fields)
E2E fallbacks:       14 tests (provider fallback, eye fallback, combined, safety floor)
```

Key testing guarantees:

- **No network required.** All automated tests run with mock providers and stub LLM reviewers. No API key is needed to run the test suite.
- **Environment-agnostic.** Tests pass even with `PROVIDER_MODE=auto GEMINI_API_KEY=fake-key EXTERNAL_EYE_MODE=auto` in the environment. Explicit dependency injection prevents env leakage.
- **Network guard.** E2E tests include a `monkeypatch` that blocks `urllib.request.urlopen` — confirming mock pipelines make zero network calls.
- **Real provider tested manually.** Gemma 4 API integration is verified by running `streamlit run ui/streamlit_app.py` with a real API key.

## How to Run

### Prerequisites

```bash
pip install -r requirements.txt
# or manually:
pip install pydantic python-dotenv streamlit pytest
```

### Mock Mode (no API key needed)

In mock mode, deterministic fallback responses are used so the UI, pipeline, and safety flow can be demonstrated without an API key. No network access is required.

```bash
cp .env.example .env
streamlit run ui/streamlit_app.py
```

### Real Gemma 4 Mode

In real-provider mode, Gemma 4 via the Gemini API generates the roadmap. This requires a valid API key.

```bash
cp .env.example .env
# Edit .env:
#   PROVIDER_MODE=real
#   GEMINI_API_KEY=your-key-here
#   EXTERNAL_EYE_MODE=auto
streamlit run ui/streamlit_app.py
```

### Run Tests

```bash
pytest tests/                    # Full suite (254 tests)
pytest tests/test_e2e_pipeline.py tests/test_e2e_fallbacks.py  # E2E only
```

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `PROVIDER_MODE` | `mock` | `mock` / `auto` / `real` — controls Gemma API usage |
| `GEMINI_API_KEY` | (empty) | Gemini API key for Gemma hosted access |
| `GEMMA_MODEL_NAME` | `gemma-4-31b-it` | Primary Gemma model |
| `GEMMA_FALLBACK_MODEL_NAME` | `gemma-4-26b-a4b-it` | Fallback Gemma model |
| `EXTERNAL_EYE_MODE` | `heuristic` | `heuristic` / `auto` / `llm` — review mode |
| `EXTERNAL_EYE_MODEL_NAME` | `gemma-4-26b-a4b-it` | Model for LLM review |
| `REQUEST_TIMEOUT_SECONDS` | `15` | API call timeout |
| `MAX_RETRIES` | `2` | API retry count |

## Limitations

This is a hackathon prototype, not a production system.

- **Mock-first design.** Without an API key, the system runs on hardcoded mock responses. These demonstrate the pipeline and safety logic but do not reflect real Gemma 4 output quality.
- **No persistence.** There is no database. Session state is lost on refresh.
- **No real hallucination detection.** The ExternalEye uses keyword heuristics, not a dedicated fact-checking model. LLM review is optional and relies on the same Gemma model family.
- **Single language.** The demo is Turkish-focused. Internationalization is not implemented.
- **No async.** The pipeline is synchronous. For production, async processing with proper rate limiting would be needed.

## Future Work

- Weighted ensemble merger (multiple agent responses with confidence-weighted merging)
- Real hallucination detection via cross-referencing with curated educational databases
- Multi-language support (Arabic, Hindi, Swahili — other underserved populations)
- Mobile-first PWA for low-bandwidth environments
- Integration with national exam systems (YKS, ÖSYM) for Turkey-specific guidance
- Community mentor matching — connecting AI-generated plans with volunteer human mentors

## License

This project was built for the Gemma 4 For Good Hackathon.
