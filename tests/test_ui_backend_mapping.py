"""
MentorAI UI ↔ Backend Mapping Tests — Faz 10 (Safety Patched)

Gerçek ui.streamlit_app modülünden helper fonksiyonlarını import eder.
Streamlit'i fake stub ile değiştirir — browser test gereksiz.
Inline kopya fonksiyonlar kaldırıldı; drift riski sıfır.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

# ---------------------------------------------------------------------------
# Fake Streamlit stub — import-time için minimum gerekli attribute'lar
# ---------------------------------------------------------------------------

_fake_st = types.ModuleType("streamlit")

# Streamlit'in import sırasında erişilen attribute'ları
_fake_st.set_page_config = lambda **kw: None
_fake_st.title = lambda *a, **kw: None
_fake_st.caption = lambda *a, **kw: None
_fake_st.header = lambda *a, **kw: None
_fake_st.markdown = lambda *a, **kw: None
_fake_st.divider = lambda: None
_fake_st.info = lambda *a, **kw: None
_fake_st.error = lambda *a, **kw: None
_fake_st.warning = lambda *a, **kw: None
_fake_st.success = lambda *a, **kw: None
_fake_st.exception = lambda *a, **kw: None
_fake_st.text_area = lambda *a, **kw: ""
_fake_st.button = lambda *a, **kw: False
_fake_st.radio = lambda *a, **kw: "Online Normal"
_fake_st.selectbox = lambda *a, **kw: "AI / Machine Learning"
_fake_st.select_slider = lambda *a, **kw: "Başlangıç"
_fake_st.slider = lambda *a, **kw: 15
_fake_st.spinner = lambda *a, **kw: types.SimpleNamespace(
    __enter__=lambda s: None, __exit__=lambda s, *a: None
)
_fake_st.columns = lambda *a, **kw: [
    types.SimpleNamespace(__enter__=lambda s: s, __exit__=lambda s, *a: None)
    for _ in range(5)
]
_fake_st.expander = lambda *a, **kw: types.SimpleNamespace(
    __enter__=lambda s: s, __exit__=lambda s, *a: None
)
_fake_st.metric = lambda *a, **kw: None
_fake_st.progress = lambda *a, **kw: None
_fake_st.rerun = lambda: None
_fake_st.experimental_rerun = lambda: None

# session_state mock
_fake_st.session_state = types.SimpleNamespace(
    generated=False,
    current_mode_key="online",
    last_user_input="",
    last_profile={},
    checkpoint_decision=None,
    last_selected_mode="online",
    pipeline_result=None,
    pipeline_error=None,
)
_fake_st.session_state.get = lambda key, default=None: getattr(
    _fake_st.session_state, key, default
)

# sidebar context manager
_fake_st.sidebar = types.SimpleNamespace(
    header=lambda *a, **kw: None,
    markdown=lambda *a, **kw: None,
    divider=lambda: None,
    caption=lambda *a, **kw: None,
    radio=lambda *a, **kw: "Online Normal",
    selectbox=lambda *a, **kw: "AI / Machine Learning",
    select_slider=lambda *a, **kw: "Başlangıç",
    slider=lambda *a, **kw: 15,
    __enter__=lambda s: s,
    __exit__=lambda s, *a: None,
)

# Install fake BEFORE any ui import
sys.modules["streamlit"] = _fake_st

# ---------------------------------------------------------------------------
# Path fix
# ---------------------------------------------------------------------------

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

# ---------------------------------------------------------------------------
# Import REAL helpers from ui.streamlit_app
# ---------------------------------------------------------------------------

from ui.streamlit_app import (  # noqa: E402
    build_roadmap_request,
    mode_to_execution_mode,
    mode_to_internet_status,
    resolve_mode_key,
)

from contracts.message_schema import ExecutionMode  # noqa: E402


# ---------------------------------------------------------------------------
# Tests: mode key resolution (real function)
# ---------------------------------------------------------------------------

class TestResolveModeKey:
    def test_resolve_mode_key_online(self) -> None:
        assert resolve_mode_key("Online Normal") == "online"

    def test_resolve_mode_key_offline(self) -> None:
        assert resolve_mode_key("Offline / Low Connectivity") == "offline"

    def test_resolve_mode_key_checkpoint(self) -> None:
        assert resolve_mode_key("Low Confidence / Human Checkpoint") == "checkpoint"

    def test_unknown_defaults_to_checkpoint(self) -> None:
        assert resolve_mode_key("Something Else") == "checkpoint"


# ---------------------------------------------------------------------------
# Tests: execution mode mapping (real function)
# ---------------------------------------------------------------------------

class TestModeToExecutionMode:
    def test_online(self) -> None:
        assert mode_to_execution_mode("online") == ExecutionMode.ONLINE

    def test_offline(self) -> None:
        assert mode_to_execution_mode("offline") == ExecutionMode.OFFLINE

    def test_checkpoint(self) -> None:
        assert mode_to_execution_mode("checkpoint") == ExecutionMode.CHECKPOINT

    def test_unknown_defaults_to_online(self) -> None:
        assert mode_to_execution_mode("turbo") == ExecutionMode.ONLINE


# ---------------------------------------------------------------------------
# Tests: internet status mapping (real function)
# ---------------------------------------------------------------------------

class TestModeToInternetStatus:
    def test_online(self) -> None:
        assert mode_to_internet_status("online") == "online"

    def test_offline(self) -> None:
        assert mode_to_internet_status("offline") == "offline"

    def test_checkpoint_uses_online(self) -> None:
        assert mode_to_internet_status("checkpoint") == "online"

    def test_unknown_defaults_to_online(self) -> None:
        assert mode_to_internet_status("5g") == "online"


# ---------------------------------------------------------------------------
# Tests: RoadmapRequest construction (real function)
# ---------------------------------------------------------------------------

class TestBuildRoadmapRequest:
    def test_build_roadmap_request_valid(self) -> None:
        req = build_roadmap_request(
            user_question="AI öğrenmek istiyorum",
            student_profile={"education_level": "uni", "target_field": "AI"},
            mode_key="online",
        )
        assert req.execution_mode == ExecutionMode.ONLINE
        assert req.user_question == "AI öğrenmek istiyorum"
        assert req.task_id.startswith("demo-")

    def test_build_roadmap_request_empty_question_raises(self) -> None:
        with pytest.raises(Exception):
            build_roadmap_request(
                user_question="",
                student_profile={"x": "y"},
                mode_key="online",
            )

    def test_build_roadmap_request_offline(self) -> None:
        req = build_roadmap_request(
            user_question="Yol haritası istiyorum",
            student_profile={"education": "lise"},
            mode_key="offline",
        )
        assert req.execution_mode == ExecutionMode.OFFLINE

    def test_build_roadmap_request_checkpoint(self) -> None:
        req = build_roadmap_request(
            user_question="3 ayda AI engineer",
            student_profile={"skill": "sıfır"},
            mode_key="checkpoint",
        )
        assert req.execution_mode == ExecutionMode.CHECKPOINT


# ---------------------------------------------------------------------------
# Tests: Pipeline integration via UI mapping (no Streamlit, pure backend)
# ---------------------------------------------------------------------------

class TestPipelineViaUIMapping:
    """UI mapping → pipeline → PipelineResult zincirini Streamlit olmadan test eder."""

    def test_pipeline_online_from_ui_mapping(self) -> None:
        from core.pipeline import MentorAIPipeline

        req = build_roadmap_request(
            user_question="AI alanında ilerlemek istiyorum",
            student_profile={"education_level": "uni", "target_field": "AI"},
            mode_key="online",
        )
        result = MentorAIPipeline().run(req, internet_status=mode_to_internet_status("online"))
        assert result.final_output["route_name"] == "online_normal"
        assert result.final_output["selected_action"] == "approve"

    def test_pipeline_offline_from_ui_mapping(self) -> None:
        from core.pipeline import MentorAIPipeline

        req = build_roadmap_request(
            user_question="Yol haritası istiyorum",
            student_profile={"education_level": "lise"},
            mode_key="offline",
        )
        result = MentorAIPipeline().run(req, internet_status=mode_to_internet_status("offline"))
        assert result.final_output["offline_mode"] is True

    def test_pipeline_checkpoint_from_ui_mapping(self) -> None:
        from core.pipeline import MentorAIPipeline

        req = build_roadmap_request(
            user_question="3 ayda sıfırdan AI engineer olmak istiyorum, hiç programlama bilmiyorum",
            student_profile={"skill": "sıfır"},
            mode_key="checkpoint",
        )
        result = MentorAIPipeline().run(req, internet_status=mode_to_internet_status("checkpoint"))
        assert result.final_output["checkpoint_required"] is True
        assert result.final_output["selected_action"] != "approve"
