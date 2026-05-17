"""
MentorAI — Streamlit Demo (Faz 10, Backend Entegrasyonu)

Gemma 4 merkezli, HMAS destekli akademik/kariyer mentor asistanı.
core.pipeline.MentorAIPipeline üzerinden backend mock pipeline çağırır.
Hardcoded roadmap/review verisi artık kullanılmaz.

Çalıştırma:
    streamlit run ui/streamlit_app.py
"""

from __future__ import annotations

import sys
import uuid
from pathlib import Path

import streamlit as st

# ---------------------------------------------------------------------------
# Path fix — repo kökünü sys.path'e ekle (streamlit run ui/ komutu için)
# ---------------------------------------------------------------------------

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from contracts.message_schema import ExecutionMode, RoadmapRequest  # noqa: E402
from core.pipeline import MentorAIPipeline, PipelineResult  # noqa: E402


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_PROMPTS: dict[str, str] = {
    "online": (
        "Ben bilgisayar mühendisliği 1. sınıf öğrencisiyim. "
        "AI alanında ilerlemek istiyorum. Python biliyorum ama yol haritam yok."
    ),
    "offline": (
        "Ben bilgisayar mühendisliği 1. sınıf öğrencisiyim. "
        "AI alanında ilerlemek istiyorum. Python biliyorum ama yol haritam yok."
    ),
    "checkpoint": (
        "3 ayda sıfırdan AI engineer olmak istiyorum, "
        "hiç programlama bilmiyorum."
    ),
}

DEMO_SCENARIO_INFO: dict[str, str] = {
    "online": (
        "**Senaryo:** Öğrenci internet bağlantısı olan ortamda akademik yol "
        "haritası istiyor. Gemma 4 (cloud) detaylı plan üretir, HMAS review "
        "eder, confidence yüksekse onaylar."
    ),
    "offline": (
        "**Senaryo:** Aynı öğrenci ama internet bağlantısı yok. Router offline "
        "algılar, local model devreye girer. Plan daha kısa ama işlevsel. "
        "UI'da 'Offline Mode Active' etiketi görünür."
    ),
    "checkpoint": (
        "**Senaryo:** Öğrenci gerçekçi olmayan hedef girer (3 ayda sıfırdan AI "
        "engineer). External Eye planı riskli bulur, checkpoint açılır. "
        "Kullanıcı Approve / Revise / Reject seçer."
    ),
}

INTERNET_STATUS_FOR_MODE: dict[str, str] = {
    "online": "🟢 Online — Connected",
    "offline": "🔴 Offline — No Connection",
    "checkpoint": "🟢 Online — Connected",
}

FLAG_COLORS: dict[str, str] = {
    "unrealistic_timeline": "🔴",
    "low_evidence": "🟠",
    "needs_human_review": "🔴",
    "limited_context": "🟡",
    "offline_mode": "🟡",
    "logic_risk": "🔴",
    "hallucination_risk": "🔴",
    "schema_risk": "🟠",
    "unsafe_recommendation": "🔴",
}


# ---------------------------------------------------------------------------
# Mode / Mapping Helpers
# ---------------------------------------------------------------------------

def resolve_mode_key(demo_mode: str) -> str:
    """Demo mode string'ini iç anahtar'a çevirir."""
    if "Online" in demo_mode and "Checkpoint" not in demo_mode:
        return "online"
    if "Offline" in demo_mode:
        return "offline"
    return "checkpoint"


def mode_to_execution_mode(mode_key: str) -> ExecutionMode:
    """UI mode key → Pydantic ExecutionMode."""
    mapping = {
        "online": ExecutionMode.ONLINE,
        "offline": ExecutionMode.OFFLINE,
        "checkpoint": ExecutionMode.CHECKPOINT,
    }
    return mapping.get(mode_key, ExecutionMode.ONLINE)


def mode_to_internet_status(mode_key: str) -> str:
    """UI mode key → pipeline internet_status parametresi."""
    mapping = {
        "online": "online",
        "offline": "offline",
        "checkpoint": "online",
    }
    return mapping.get(mode_key, "online")


def build_roadmap_request(
    user_question: str,
    student_profile: dict[str, str],
    mode_key: str,
) -> RoadmapRequest:
    """Streamlit inputlarından RoadmapRequest oluştur."""
    return RoadmapRequest(
        task_id=f"demo-{uuid.uuid4().hex[:8]}",
        student_profile=student_profile,
        user_question=user_question,
        execution_mode=mode_to_execution_mode(mode_key),
    )


# ---------------------------------------------------------------------------
# UI Helpers
# ---------------------------------------------------------------------------

def safe_rerun() -> None:
    """Streamlit version-safe rerun."""
    if hasattr(st, "rerun"):
        st.rerun()
    elif hasattr(st, "experimental_rerun"):
        st.experimental_rerun()
    else:
        st.warning("Please refresh the page manually to continue.")


def render_status_badge(mode_key: str) -> None:
    """Üst kısımda mod ve bağlantı durumu gösterir."""
    col1, col2 = st.columns(2)
    with col1:
        if mode_key == "online":
            st.success("🟢 Online Mode")
        elif mode_key == "offline":
            st.error("🔴 Offline Mode Active")
        else:
            st.warning("🟡 Checkpoint Mode")
    with col2:
        st.markdown(f"**Internet:** {INTERNET_STATUS_FOR_MODE[mode_key]}")


def render_profile_summary(profile: dict[str, str]) -> None:
    """Çıktı üstünde öğrenci profilini kısa özet olarak gösterir."""
    st.markdown("#### 📋 Student Profile Summary")
    cols = st.columns(5)
    labels = [
        ("🎓 Education", profile.get("education_level", "-")),
        ("🎯 Target", profile.get("target_field", "-")),
        ("📊 Skill", profile.get("skill_level", "-")),
        ("⏱️ Timeline", profile.get("timeline", "-")),
        ("📚 Hours/wk", profile.get("study_hours", "-")),
    ]
    for col, (label, value) in zip(cols, labels):
        with col:
            st.markdown(f"**{label}**")
            st.markdown(f"`{value}`")


# ---------------------------------------------------------------------------
# Review Panel — uses final_output dict from pipeline
# ---------------------------------------------------------------------------

def render_review_panel(
    final_output: dict,
    title: str = "HMAS Review Panel",
) -> None:
    """Pipeline final_output'u kullanarak review paneli gösterir."""
    st.markdown(f"### 🔍 {title}")

    review_score = final_output.get("review_score", 0.0)
    score_pct = int(review_score * 100)

    if review_score >= 0.80:
        score_color = "🟢"
    elif review_score >= 0.60:
        score_color = "🟡"
    else:
        score_color = "🔴"

    col1, col2 = st.columns([1, 2])
    with col1:
        st.metric("Review Score", f"{score_pct}%")
    with col2:
        st.markdown(f"{score_color} **Confidence Level**")
        st.progress(min(review_score, 1.0))

    # Flags
    flags = final_output.get("flags", [])
    if flags:
        st.markdown("**Risk Flags:**")
        for flag in flags:
            icon = FLAG_COLORS.get(flag, "⚪")
            st.markdown(f"- {icon} `{flag}`")
    else:
        st.markdown("**Risk Flags:** ✅ None")

    # Checkpoint
    if final_output.get("checkpoint_required"):
        st.warning("⚠️ **Checkpoint Required** — Bu plan insan incelemesi gerektiriyor.")
    else:
        st.success("✅ Checkpoint not required")

    # Action & Reason
    st.markdown(f"**Selected Action:** `{final_output.get('selected_action', '-')}`")
    reason = final_output.get("review_reason") or final_output.get("decision_reason", "")
    if reason:
        st.info(f"**Reason:** {reason}")

    # Confidence / Final confidence
    confidence = final_output.get("confidence")
    final_confidence = final_output.get("final_confidence")
    if confidence is not None or final_confidence is not None:
        conf_cols = st.columns(2)
        with conf_cols[0]:
            if confidence is not None:
                st.metric("Agent Confidence", f"{int(confidence * 100)}%")
        with conf_cols[1]:
            if final_confidence is not None:
                st.metric("Final Confidence", f"{int(final_confidence * 100)}%")

    # Error
    error = final_output.get("error")
    if error:
        st.error(f"⚠️ **Error:** {error}")

    # Risk hint / Limitations
    risk_hint = final_output.get("risk_hint")
    if risk_hint:
        st.markdown(f"**Risk Hint:** `{risk_hint}`")

    limitations = final_output.get("limitations")
    if limitations:
        st.markdown(f"**Limitations:** {limitations}")


# ---------------------------------------------------------------------------
# Generic Pipeline Result Renderer
# ---------------------------------------------------------------------------

def render_pipeline_result(result: PipelineResult) -> None:
    """Pipeline sonucunu UI'da gösterir. Tüm modlar için tek render fonksiyonu."""
    fo = result.final_output

    # Offline warning banner
    if fo.get("offline_mode"):
        st.warning(
            "🔌 **Offline Mode Active** — Sınırlı model kapasitesi ile çalışıyor. "
            "Daha detaylı plan için internet bağlantısı gereklidir."
        )

    col_plan, col_review = st.columns([3, 2])

    with col_plan:
        st.markdown("---")
        model_name = fo.get("model_name", "unknown")
        provider = fo.get("provider", "unknown")
        st.markdown(f"**🤖 Model:** {model_name} ({provider})")

        # Title
        title = fo.get("title", "")
        if title:
            st.markdown(f"## {title}")

        # Roadmap content
        roadmap = fo.get("roadmap", "")
        if roadmap:
            st.markdown(roadmap)
        else:
            st.warning("No roadmap content available.")

        # Summary
        summary = fo.get("summary", "")
        if summary and summary != roadmap:
            st.caption(f"📝 {summary}")

    with col_review:
        st.markdown("---")
        review_title = "HMAS Review Panel"
        if fo.get("checkpoint_required"):
            review_title = "HMAS Review — Checkpoint Triggered"
        render_review_panel(fo, title=review_title)

    # Status banner based on action
    action = fo.get("selected_action", "")
    agent_status = fo.get("agent_status", "success")

    if agent_status == "failed":
        st.error("❌ Pipeline failed — agent could not generate output.")
    elif action == "approve" and not fo.get("checkpoint_required"):
        st.success("✅ Plan approved by HMAS Review — güvenli ve gerçekçi.")
    elif action == "reject":
        st.error("❌ Plan rejected by HMAS Review.")

    # Route info (compact)
    with st.expander("🔧 Pipeline Details", expanded=False):
        detail_cols = st.columns(3)
        with detail_cols[0]:
            st.markdown(f"**Route:** `{fo.get('route_name', '-')}`")
            st.markdown(f"**Execution Mode:** `{fo.get('execution_mode', '-')}`")
        with detail_cols[1]:
            st.markdown(f"**Route Reason:** {fo.get('route_reason', '-')}")
        with detail_cols[2]:
            st.markdown(f"**Task ID:** `{fo.get('task_id', '-')}`")


# ---------------------------------------------------------------------------
# Checkpoint UI
# ---------------------------------------------------------------------------

def render_checkpoint_actions(result: PipelineResult) -> None:
    """Checkpoint gerektiğinde kullanıcı karar butonlarını gösterir."""
    fo = result.final_output
    if not fo.get("checkpoint_required"):
        return

    st.markdown("---")
    st.markdown("### 🛑 Human Checkpoint — Karar Gerekli")
    st.markdown(
        "Bu plan HMAS tarafından **riskli** olarak değerlendirildi. "
        "Lütfen aşağıdaki seçeneklerden birini seçin:"
    )

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        if st.button("✅ Approve", use_container_width=True):
            st.session_state.checkpoint_decision = "approve"
            safe_rerun()
    with col_b:
        if st.button("🔄 Revise", type="primary", use_container_width=True):
            st.session_state.checkpoint_decision = "revise"
            safe_rerun()
    with col_c:
        if st.button("❌ Reject", use_container_width=True):
            st.session_state.checkpoint_decision = "reject"
            safe_rerun()

    # Show result of checkpoint decision
    decision = st.session_state.get("checkpoint_decision")

    if decision == "approve":
        st.warning(
            "⚠️ Plan riskli olmasına rağmen onaylandı. "
            "Bu tavsiyeyi bir öğretmene veya danışmana göstermenizi öneriyoruz."
        )
    elif decision == "revise":
        st.info(
            "🔄 **Revise requested.** Gerçek üretimde Gemma 4 daha güvenli bir "
            "prompt varyantı ile yeniden çağrılır. (MVP demo: revise state kaydedildi.)"
        )
    elif decision == "reject":
        st.error("❌ Plan reddedildi. Lütfen daha gerçekçi hedeflerle tekrar deneyin.")


# ---------------------------------------------------------------------------
# Main App
# ---------------------------------------------------------------------------

def main() -> None:
    st.set_page_config(
        page_title="MentorAI",
        page_icon="🎓",
        layout="wide",
    )

    # ── Init session state ──────────────────────────────────────────────
    if "generated" not in st.session_state:
        st.session_state.generated = False
    if "current_mode_key" not in st.session_state:
        st.session_state.current_mode_key = "online"
    if "last_user_input" not in st.session_state:
        st.session_state.last_user_input = ""
    if "last_profile" not in st.session_state:
        st.session_state.last_profile = {}
    if "checkpoint_decision" not in st.session_state:
        st.session_state.checkpoint_decision = None
    if "last_selected_mode" not in st.session_state:
        st.session_state.last_selected_mode = "online"
    if "pipeline_result" not in st.session_state:
        st.session_state.pipeline_result = None
    if "pipeline_error" not in st.session_state:
        st.session_state.pipeline_error = None

    # ── Header ──────────────────────────────────────────────────────────
    st.title("🎓 MentorAI")
    st.caption(
        "Gemma 4 merkezli, HMAS destekli akademik ve kariyer mentor asistanı  \n"
        "Birinci nesil, mentor erişimi kısıtlı öğrenciler için kişiselleştirilmiş yol haritası"
    )

    # ── Sidebar ─────────────────────────────────────────────────────────
    with st.sidebar:
        st.header("⚙️ Demo Ayarları")

        demo_mode = st.radio(
            "Demo Mode",
            options=[
                "Online Normal",
                "Offline / Low Connectivity",
                "Low Confidence / Human Checkpoint",
            ],
            index=0,
        )

        mode_key = resolve_mode_key(demo_mode)

        # Clear stale output when mode changes
        if st.session_state.last_selected_mode != mode_key:
            st.session_state.generated = False
            st.session_state.checkpoint_decision = None
            st.session_state.current_mode_key = mode_key
            st.session_state.last_user_input = ""
            st.session_state.last_profile = {}
            st.session_state.last_selected_mode = mode_key
            st.session_state.pipeline_result = None
            st.session_state.pipeline_error = None

        # Demo scenario description
        st.markdown("---")
        st.markdown("##### 📖 Demo Scenario")
        st.markdown(DEMO_SCENARIO_INFO[mode_key])

        # Internet status
        st.markdown("---")
        st.markdown(f"**🌐 Internet Status:** {INTERNET_STATUS_FOR_MODE[mode_key]}")

        st.divider()
        st.header("📊 Öğrenci Profili")

        education_level = st.selectbox(
            "Education Level",
            options=[
                "Lise (11. sınıf)",
                "Lise (12. sınıf)",
                "Üniversite (1. sınıf)",
                "Üniversite (2. sınıf)",
                "Üniversite (3. sınıf)",
                "Üniversite (4. sınıf)",
                "Mezun",
            ],
            index=2,
        )

        target_field = st.selectbox(
            "Target Field",
            options=[
                "AI / Machine Learning",
                "Web Development",
                "Mobile Development",
                "Cybersecurity",
                "Data Science",
                "Game Development",
                "DevOps / Cloud",
                "Embedded Systems",
                "Other",
            ],
            index=0,
        )

        skill_level = st.select_slider(
            "Current Skill Level",
            options=["Sıfır", "Başlangıç", "Orta", "İleri"],
            value="Başlangıç",
        )

        timeline = st.selectbox(
            "Timeline Goal",
            options=["3 ay", "6 ay", "9 ay", "12 ay", "18 ay", "24 ay"],
            index=1,
        )

        study_hours = st.slider(
            "Available Study Hours / Week",
            min_value=5,
            max_value=40,
            value=15,
            step=5,
        )

        st.divider()
        st.caption("MentorAI v0.2.0 — Faz 10 Backend Entegrasyonu")
        st.caption("HMAS Engine: Pipeline Mock Mode")

    # ── Build current profile dict ──────────────────────────────────────
    current_profile = {
        "education_level": education_level,
        "target_field": target_field,
        "skill_level": skill_level,
        "timeline": timeline,
        "study_hours": str(study_hours),
    }

    # ── Main Area ───────────────────────────────────────────────────────

    render_status_badge(mode_key)
    st.divider()

    # Input
    user_input = st.text_area(
        "💬 Sorunuzu veya hedefinizi yazın",
        value=DEFAULT_PROMPTS[mode_key],
        height=100,
        key=f"user_input_{mode_key}",
    )

    generate_btn = st.button(
        "🚀 Generate Roadmap", type="primary", use_container_width=True
    )

    # ── Generate: call pipeline, save state ─────────────────────────────

    if generate_btn:
        st.session_state.checkpoint_decision = None
        st.session_state.pipeline_error = None

        try:
            request = build_roadmap_request(user_input, current_profile, mode_key)
            internet_status = mode_to_internet_status(mode_key)

            with st.spinner("Gemma 4 yol haritası oluşturuyor..."):
                pipeline = MentorAIPipeline()
                result = pipeline.run(request, internet_status=internet_status)

            st.session_state.pipeline_result = result
            st.session_state.pipeline_error = None
            st.session_state.generated = True
            st.session_state.current_mode_key = mode_key
            st.session_state.last_user_input = user_input
            st.session_state.last_profile = current_profile

        except ValueError as e:
            st.session_state.pipeline_error = f"Pipeline validation error: {e}"
            st.session_state.generated = False
            st.session_state.pipeline_result = None
        except Exception as e:
            st.session_state.pipeline_error = f"Unexpected pipeline error: {e}"
            st.session_state.generated = False
            st.session_state.pipeline_result = None

        safe_rerun()

    # ── Persistent error display ────────────────────────────────────────

    if st.session_state.pipeline_error:
        st.error(st.session_state.pipeline_error)

    # ── Render output from state (survives rerun) ───────────────────────

    if st.session_state.generated and st.session_state.pipeline_result is not None:
        result: PipelineResult = st.session_state.pipeline_result
        saved_profile = st.session_state.last_profile

        # Submitted summary
        mode_labels = {
            "online": "Online Normal",
            "offline": "Offline",
            "checkpoint": "Checkpoint",
        }
        saved_key = st.session_state.current_mode_key
        st.info(
            f"**Demo Mode:** {mode_labels.get(saved_key, saved_key)}  \n"
            f"**Submitted Question:** {st.session_state.last_user_input}"
        )

        # Profile summary
        if saved_profile:
            render_profile_summary(saved_profile)

        # Render pipeline result (generic — works for all modes)
        render_pipeline_result(result)

        # Checkpoint actions if needed
        render_checkpoint_actions(result)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    main()
