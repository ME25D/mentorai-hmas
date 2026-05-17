# MentorAI — Video Demo Script (90–120 seconds)

## Pre-Recording Checklist

- [ ] Streamlit running: `streamlit run ui/streamlit_app.py`
- [ ] `.env` set to `PROVIDER_MODE=real` (or `mock` if no key)
- [ ] Browser at `localhost:8501`, sidebar visible
- [ ] Screen recording tool ready (1920×1080 or 1280×720)

---

## SCENE 1 — Problem (0:00 – 0:15)

**[Slide or voiceover, no screen share yet]**

"Millions of first-generation students make life-changing career decisions with zero structured guidance. Private tutoring costs money. Career counselors are concentrated in cities. A student in rural Turkey choosing between AI and web development has no one to ask."

**Key phrase to say:** *"Bad advice is worse than no advice."*

---

## SCENE 2 — MentorAI Solution (0:15 – 0:35)

**[Switch to browser — Streamlit app visible]**

"MentorAI solves this with Gemma 4. The student fills in their profile — education level, target field, skill level, available hours — and asks a question. Gemma 4 powers roadmap generation in real-provider mode, while mock mode lets us demonstrate the same UI, pipeline, and safety flow without an API key. Before the student sees any plan, our trust engine reviews it for unrealistic claims and harmful advice."

**[Point to sidebar: show profile fields, demo mode selector]**

**Key phrase:** *"Every plan is reviewed before it reaches the student."*

---

## SCENE 3 — Live Demo: Normal Roadmap (0:35 – 1:05)

**[Sidebar: "Online Normal" mode selected]**

1. Fill student profile:
   - Education: Üniversite 1. sınıf
   - Target: AI / Machine Learning
   - Skill: Başlangıç
   - Timeline: 6 ay
   - Hours: 15

2. Type question: *"Yapay zeka alanında ilerlemek istiyorum. Bana gerçekçi bir yol haritası çıkar."*

3. Click **Generate Roadmap**

4. **[Show result]** — roadmap appears with monthly plan

5. **[Point to Review Panel]** — "Review score: high. No risk flags. Plan approved by HMAS."

6. **[Expand Pipeline Details]** — "Route: online_normal. Model: gemma-4-31b-it."

**Key phrase:** *"Approved — safe, realistic, personalized."*

---

## SCENE 4 — Risky Goal: Checkpoint (1:05 – 1:30)

**[Sidebar: "Low Confidence / Human Checkpoint" mode]**

1. Type question: *"Hiç programlama bilmiyorum, 3 ayda AI engineer olup iş bulmak istiyorum."*

2. Click **Generate Roadmap**

3. **[Show result]** — plan appears BUT with warnings

4. **[Point to Review Panel]** — "Risk flags: unrealistic_timeline, needs_human_review. Checkpoint required."

5. **[Show Approve/Revise/Reject buttons]** — "The student is warned. They choose what to do."

6. Click **Revise** — "Revise requested."

**Key phrase:** *"The AI doesn't blindly approve unrealistic plans. The student decides."*

---

## SCENE 5 — Offline Fallback (1:30 – 1:45)

**[Sidebar: "Offline / Low Connectivity" mode]**

1. Click **Generate Roadmap** (same or similar question)

2. **[Show result]** — shorter plan with "Offline Mode Active" badge

3. **[Point to Review Panel]** — "Flags: offline_mode, limited_context. But not rejected."

**Key phrase:** *"Even without API access, the demo pipeline stays usable through a clearly labeled limited fallback."*

---

## SCENE 6 — Architecture & Testing (1:45 – 2:00)

**[Show terminal or slide]**

```
pytest tests/ → 254 passed
```

"254 automated tests. No network required. The safety floor is deterministic — heuristic checks cannot be overridden by LLM review. Gemma 4 powers the generation, HMAS adds a review and checkpoint layer before advice reaches the student."

**[Show architecture diagram from README or slide]**

**Closing phrase:** *"MentorAI — because every student deserves a mentor."*

---

## Recording Tips

- Keep mouse movements slow and deliberate
- Pause 1–2 seconds after each click to let the UI render
- If using real Gemma API, expect 3–5 second generation time (fill with narration)
- If using mock mode, generation is instant — narrate the pipeline stages during the brief pause
- Total target: 90–120 seconds. Scenes 3+4 are the core — prioritize them if trimming
