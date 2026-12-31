"""Comprehensive unit tests for HandFreeAI (runs cross-platform with mocks)."""

from __future__ import annotations

import json
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from core import web_helper
from core.audio_stt import AudioSTT
from core.executor import ActionExecutor, ExecutionResult, normalize_key
from core.llm_planner import (
    ACTION_PLAN_JSON_SCHEMA,
    LLMPlanner,
    build_user_prompt,
    parse_and_validate_plan,
)
from core.safety import (
    SafetyController,
    is_high_risk_action,
    is_stop_command,
    parse_yes_no,
)
from core.screen_reader import (
    ScreenSnapshot,
    UIElement,
    format_elements,
    format_readable_text,
    is_element_valid,
    is_readable_text_valid,
)
from main import FastRouter, HandFreeOrchestrator
from ui.overlay import ConsoleOverlay


# ---------------------------------------------------------------------------
# config.py: RAM Tiering & Model Resolution
# ---------------------------------------------------------------------------
def test_ram_tiering_thresholds():
    assert config.select_model_spec(8.0).tier_name == "3B"
    assert config.select_model_spec(11.9).tier_name == "3B"
    assert config.select_model_spec(12.0).tier_name == "7B"
    assert config.select_model_spec(16.0).tier_name == "7B"


def test_resolve_model_path_missing_and_fallback(tmp_path: Path):
    # Empty models/ -> graceful None
    path, spec, fallback = config.resolve_model_path(config.MODEL_7B, models_dir=tmp_path)
    assert path is None
    assert spec == config.MODEL_7B
    assert fallback is False

    # Only 3B present on >=12GB system -> fallback cleanly
    model_3b = tmp_path / config.MODEL_3B.filename
    model_3b.write_bytes(b"fake-gguf")
    path, spec, fallback = config.resolve_model_path(config.MODEL_7B, models_dir=tmp_path)
    assert path == model_3b
    assert spec == config.MODEL_3B
    assert fallback is True

    # Preferred 7B present -> exact match
    model_7b = tmp_path / config.MODEL_7B.filename
    model_7b.write_bytes(b"fake-gguf-7b")
    path, spec, fallback = config.resolve_model_path(config.MODEL_7B, models_dir=tmp_path)
    assert path == model_7b
    assert spec == config.MODEL_7B
    assert fallback is False


def test_get_app_root_frozen(monkeypatch, tmp_path: Path):
    fake_exe = tmp_path / "HandFreeAI.exe"
    fake_exe.write_bytes(b"")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(fake_exe))
    assert config.get_app_root() == tmp_path.resolve()


# ---------------------------------------------------------------------------
# core/web_helper.py
# ---------------------------------------------------------------------------
def test_web_helper_urls():
    assert web_helper.normalize_url("example.com") == "https://example.com"
    assert web_helper.normalize_url("http://localhost:8000/test") == "http://localhost:8000/test"
    with pytest.raises(ValueError):
        web_helper.normalize_url("javascript:alert(1)")
    with pytest.raises(ValueError):
        web_helper.normalize_url("")

    yt_normal = web_helper.build_youtube_search_url("bbc news", latest=False)
    assert "search_query=bbc+news" in yt_normal
    assert "sp=" not in yt_normal

    yt_latest = web_helper.build_youtube_search_url("latest bbc news", latest=True)
    assert "search_query=latest+bbc+news" in yt_latest
    assert f"sp={web_helper.YOUTUBE_SORT_UPLOAD_DATE_SP}" in yt_latest

    assert web_helper.extract_youtube_query("play latest bbc news on youtube") == (
        "latest bbc news",
        True,
    )
    assert web_helper.extract_youtube_query("open notepad") is None


# ---------------------------------------------------------------------------
# core/screen_reader.py
# ---------------------------------------------------------------------------
def test_screen_reader_strict_filter():
    assert is_element_valid(False, True, "Search", "ButtonControl") is True
    assert is_element_valid(False, True, "URL", "EditControl") is True
    assert is_element_valid(False, True, "File", "MenuItemControl") is True
    assert is_element_valid(False, True, "Home", "TabItemControl") is True
    assert is_element_valid(False, True, "Docs", "HyperlinkControl") is True
    assert is_element_valid(False, True, "Item 1", "ListItemControl") is True
    assert is_element_valid(False, True, "Remember me", "CheckBoxControl") is True
    assert is_element_valid(False, True, "Language", "ComboBoxControl") is True

    # Must reject offscreen, disabled, empty/whitespace name, or non-interactive type
    assert is_element_valid(True, True, "Search", "ButtonControl") is False
    assert is_element_valid(False, False, "Search", "ButtonControl") is False
    assert is_element_valid(False, True, "   ", "ButtonControl") is False
    assert is_element_valid(False, True, "", "ButtonControl") is False
    assert is_element_valid(False, True, "Container", "PaneControl") is False
    assert is_element_valid(False, True, "Label", "TextControl") is False


def test_format_elements_numbered():
    elems = [
        UIElement(id=1, control_type="ButtonControl", name="Search", rect=(0, 0, 100, 40)),
        UIElement(id=2, control_type="EditControl", name="URL", rect=(10, 10, 300, 40)),
    ]
    formatted = format_elements(elems)
    assert formatted == '[1] Button: "Search"\n[2] Edit: "URL"'
    assert elems[0].center() == (50, 20)


def test_readable_text_filter_and_formatter():
    assert is_readable_text_valid(False, "BBC News headline", "TextControl") is True
    assert is_readable_text_valid(False, "Full article body...", "DocumentControl") is True
    # Reject offscreen, too short, or interactive control types
    assert is_readable_text_valid(True, "Hidden text", "TextControl") is False
    assert is_readable_text_valid(False, "a", "TextControl") is False
    assert is_readable_text_valid(False, "   ", "TextControl") is False
    assert is_readable_text_valid(False, "Search", "ButtonControl") is False

    # Deduplication & whitespace normalization
    formatted = format_readable_text(
        ["Headline   One", "headline one", "Paragraph two"],
        max_chars=200,
    )
    assert formatted == "Headline One\nParagraph two"

    # Truncation when exceeding max_chars
    truncated = format_readable_text(["First line text", "Second line text"], max_chars=20)
    assert "First line text" in truncated
    assert "omitted" in truncated


# ---------------------------------------------------------------------------
# core/llm_planner.py
# ---------------------------------------------------------------------------
def test_schema_and_validation_all_8_actions():
    valid_plan = [
        {"action": "open_url", "url": "https://example.com"},
        {"action": "play_youtube", "query": "latest bbc news", "latest": True},
        {"action": "open_app", "name": "notepad"},
        {"action": "click_id", "id": 3},
        {"action": "type_id", "id": 1, "text": "hello world", "press_enter": True},
        {"action": "hotkey", "keys": ["ctrl", "c"]},
        {"action": "scroll", "direction": "down", "amount": 5},
        {"action": "done", "message": "Opened the target tab"},
    ]
    parsed = parse_and_validate_plan(json.dumps(valid_plan))
    assert parsed == valid_plan

    # Confirm schema includes all 8 action variants
    consts = {
        variant["properties"]["action"]["const"]
        for variant in ACTION_PLAN_JSON_SCHEMA["items"]["oneOf"]
    }
    assert consts == {
        "open_url",
        "play_youtube",
        "open_app",
        "click_id",
        "type_id",
        "hotkey",
        "scroll",
        "done",
    }


def test_parse_and_validate_rejects_bad_plans():
    with pytest.raises(ValueError):
        parse_and_validate_plan("")
    with pytest.raises(ValueError):
        parse_and_validate_plan("[]")
    with pytest.raises(ValueError):
        parse_and_validate_plan('[{"action": "click_id", "id": 0}]')
    with pytest.raises(ValueError):
        parse_and_validate_plan('[{"action": "unknown_cmd"}]')
    with pytest.raises(ValueError):
        parse_and_validate_plan('[{"action": "scroll", "direction": "diagonal", "amount": 3}]')


def test_build_user_prompt_truncates_history_to_last_3():
    snap = ScreenSnapshot(
        window_title="Browser",
        process_id=123,
        elements=[UIElement(id=1, control_type="ButtonControl", name="Next")],
        element_map={},
        formatted_tree='[1] Button: "Next"',
    )
    history = ["step1 -> OK", "step2 -> OK", "step3 -> OK", "step4 -> OK"]
    prompt = build_user_prompt("Open settings", snap, history, iteration=5)
    assert "step1" not in prompt
    assert "step2 -> OK" in prompt
    assert "step3 -> OK" in prompt
    assert "step4 -> OK" in prompt
    assert '[1] Button: "Next"' in prompt


def test_build_user_prompt_separates_interactive_and_readable_text():
    snap = ScreenSnapshot(
        window_title="BBC News - Edge",
        process_id=456,
        elements=[UIElement(id=1, control_type="HyperlinkControl", name="Read full story")],
        element_map={},
        formatted_tree='[1] Hyperlink: "Read full story"',
        readable_text="US and trading partners announce new tariff discussions.",
        readable_snippet_count=1,
    )
    prompt = build_user_prompt("Verify BBC trade war news", snap, [], iteration=2)
    assert "Interactive UI elements (1 total" in prompt
    assert '[1] Hyperlink: "Read full story"' in prompt
    assert "Visible page text (read-only" in prompt
    assert "US and trading partners announce new tariff discussions." in prompt
    # Ensure interactive section appears strictly before the read-only text section
    assert prompt.index("Interactive UI elements") < prompt.index("Visible page text")


def test_llm_planner_graceful_degradation_missing_model(tmp_path: Path):
    planner = LLMPlanner(models_dir=tmp_path, ram_gb=8.0)
    assert planner.initialize() is False
    assert planner.available is False
    assert "qwen2.5-3b-instruct-q4_k_m.gguf" in planner.unavailable_reason
    assert "Offline" in planner.status_label


# ---------------------------------------------------------------------------
# core/safety.py
# ---------------------------------------------------------------------------
def test_stop_commands_and_yes_no():
    assert is_stop_command("stop") is True
    assert is_stop_command("Cancel!") is True
    assert is_stop_command("please stop now") is True
    assert is_stop_command("emergency stop") is True
    assert is_stop_command("search for bus stop near me") is False

    assert parse_yes_no("yes") is True
    assert parse_yes_no("yeah go ahead") is True
    assert parse_yes_no("no") is False
    assert parse_yes_no("cancel") is False
    assert parse_yes_no("maybe later") is None


def test_high_risk_detection():
    elems = {
        1: UIElement(id=1, control_type="ButtonControl", name="Delete file"),
        2: UIElement(id=2, control_type="ButtonControl", name="Send Email"),
        3: UIElement(id=3, control_type="ButtonControl", name="Search"),
        4: UIElement(id=4, control_type="MenuItemControl", name="Restart"),
    }
    assert is_high_risk_action({"action": "click_id", "id": 1}, elems)[0] is True
    assert is_high_risk_action({"action": "click_id", "id": 2}, elems)[0] is True
    assert is_high_risk_action({"action": "click_id", "id": 3}, elems)[0] is False
    assert is_high_risk_action({"action": "click_id", "id": 4}, elems)[0] is True
    assert is_high_risk_action({"action": "hotkey", "keys": ["shift", "delete"]}, elems)[0] is True
    assert is_high_risk_action({"action": "hotkey", "keys": ["ctrl", "c"]}, elems)[0] is False
    assert is_high_risk_action({"action": "type_id", "id": 3, "text": "shutdown /s /t 0", "press_enter": True}, elems)[0] is True
    assert is_high_risk_action({"action": "type_id", "id": 3, "text": "send me a cake recipe", "press_enter": True}, elems)[0] is False


def test_safety_confirmation_flow():
    safety = SafetyController()
    responses = iter(["unclear", "yes"])
    approved = safety.request_confirmation(
        reason="Clicking 'Delete'",
        action={"action": "click_id", "id": 1},
        listen_fn=lambda _t: next(responses, None),
    )
    assert approved is True

    # Emergency stop cancels confirmation safely
    safety.trigger_stop("Esc pressed")
    assert safety.request_confirmation(
        reason="Clicking 'Delete'",
        action={"action": "click_id", "id": 1},
        listen_fn=lambda _t: "yes",
    ) is False


# ---------------------------------------------------------------------------
# core/audio_stt.py (VAD chunk segmentation with fake detector)
# ---------------------------------------------------------------------------
class _FakeVAD:
    def __init__(self, flags: list[bool]) -> None:
        self._flags = list(flags)
        self._idx = 0
        self.backend = "fake"

    def reset_states(self) -> None:
        self._idx = 0

    def is_speech(self, _chunk: np.ndarray) -> bool:
        if self._idx >= len(self._flags):
            return False
        val = self._flags[self._idx]
        self._idx += 1
        return val


def test_audio_vad_segmentation_records_only_speech():
    # 512 samples @ 16kHz = 32ms; min_speech=64ms (2 chunks), silence=96ms (3 chunks), pre=32ms (1 chunk)
    vad = _FakeVAD([False, False, True, True, True, False, False, False, False])
    stt = AudioSTT(
        sample_rate=16000,
        chunk_samples=512,
        min_speech_ms=64,
        silence_ms=96,
        pre_speech_ms=32,
        vad_detector=vad,  # type: ignore[arg-type]
    )
    chunks = [np.full(512, float(i), dtype=np.float32) for i in range(9)]
    result = stt.segment_utterance(chunks)
    assert result is not None
    # Expected frames: pre-buffer [1], speech [2,3,4], trailing silence [5,6,7] -> 7 chunks
    assert result.shape == (7 * 512,)


# ---------------------------------------------------------------------------
# main.py: FastRouter & Multi-Step Agent Loop (with no hard step limit)
# ---------------------------------------------------------------------------
def test_fast_router_matches_simple_commands_and_skips_complex():
    router = FastRouter()
    assert router.match("scroll down").command == "scroll"
    assert router.match("scroll up 3").payload == {"direction": "up", "amount": 3}
    assert router.match("enter").command == "press_key"
    assert router.match("close window").payload == {"keys": ["alt", "f4"]}
    assert router.match("volume up").command == "volume_up"
    assert router.match("volume down").command == "volume_down"
    assert router.match("open notepad").command == "open_app"
    assert router.match("play latest bbc news on youtube").payload == {
        "query": "latest bbc news",
        "latest": True,
    }
    # Complex multi-step commands MUST go to the LLM Agent Loop
    assert router.match("open chrome and click the second news article") is None
    assert router.match("find the settings button and turn on dark mode") is None


def test_agent_loop_multi_step_and_history_and_done():
    class _FakeReader:
        def __init__(self) -> None:
            self.calls = 0

        def read_active_window(self) -> ScreenSnapshot:
            self.calls += 1
            elems = [UIElement(id=1, control_type="ButtonControl", name=f"Step{self.calls}")]
            return ScreenSnapshot(
                window_title="TestWin",
                process_id=1,
                elements=elems,
                element_map={1: elems[0]},
                formatted_tree=format_elements(elems),
            )

    class _FakePlanner:
        def __init__(self) -> None:
            self.available = True
            self.status_label = "LLM: Fake"
            self.unavailable_reason = ""
            self.seen_histories: list[list[str]] = []

        def plan(self, goal, snapshot, history, iteration, cancel_event):
            self.seen_histories.append(list(history))
            if iteration < 5:
                return [{"action": "click_id", "id": 1}]
            return [{"action": "done", "message": "Reached step 5"}]

    class _FakeExecutor:
        def __init__(self) -> None:
            self.executed: list[dict] = []

        def execute(self, action, element_map, cancel_event):
            self.executed.append(dict(action))
            if action["action"] == "done":
                return ExecutionResult(ok=True, action="done", summary='done("Reached step 5")', done=True)
            return ExecutionResult(ok=True, action="click_id", summary='click_id(1 "Step")')

    overlay = ConsoleOverlay()
    reader = _FakeReader()
    planner = _FakePlanner()
    executor = _FakeExecutor()

    orch = HandFreeOrchestrator(
        overlay=overlay,
        screen_reader=reader,
        llm_planner=planner,
        executor=executor,
        enable_voice_abort=False,
    )
    ok = orch.run_agent_loop("click through 5 dynamic tabs")
    assert ok is True
    assert reader.calls == 5
    # Verify short action history never exceeds 3 entries
    assert all(len(h) <= config.ACTION_HISTORY_LIMIT for h in planner.seen_histories)
    assert len(planner.seen_histories[4]) == 3


def test_agent_loop_halts_immediately_on_cancel_event():
    class _FakeReader:
        def read_active_window(self) -> ScreenSnapshot:
            return ScreenSnapshot("W", 1, [], {}, "(empty)")

    class _CancellingPlanner:
        available = True
        status_label = "LLM: Fake"
        unavailable_reason = ""

        def __init__(self, safety: SafetyController) -> None:
            self.safety = safety
            self.calls = 0

        def plan(self, goal, snapshot, history, iteration, cancel_event):
            self.calls += 1
            if iteration == 2:
                self.safety.trigger_stop("Esc pressed")
            return [{"action": "scroll", "direction": "down", "amount": 2}]

    class _NoopExecutor:
        def execute(self, action, element_map, cancel_event):
            return ExecutionResult(ok=True, action="scroll", summary='scroll("down", 2)')

    safety = SafetyController()
    planner = _CancellingPlanner(safety)
    orch = HandFreeOrchestrator(
        overlay=ConsoleOverlay(),
        safety=safety,
        screen_reader=_FakeReader(),
        llm_planner=planner,
        executor=_NoopExecutor(),
        enable_voice_abort=False,
    )
    ok = orch.run_agent_loop("infinite scroll task")
    assert ok is False
    assert planner.calls == 2


def test_orchestrator_graceful_degradation_when_llm_offline():
    class _OfflinePlanner:
        available = False
        status_label = "LLM: Offline (Fast Router)"
        unavailable_reason = "No GGUF"

    class _StubExecutor:
        def __init__(self) -> None:
            self.fast_calls = []

        def execute_fast_action(self, command, payload=None):
            self.fast_calls.append((command, payload))
            return ExecutionResult(ok=True, action=command, summary=command)

    overlay = ConsoleOverlay()
    executor = _StubExecutor()
    orch = HandFreeOrchestrator(
        overlay=overlay,
        llm_planner=_OfflinePlanner(),
        executor=executor,
        enable_voice_abort=False,
    )
    # Simple command succeeds
    orch.handle_command("scroll down")
    assert executor.fast_calls == [("scroll", {"direction": "down", "amount": 5})]
    # Complex command degrades gracefully with Error overlay state
    orch.handle_command("open settings and switch wifi")
    assert overlay.status == "Error"
    assert "LLM offline" in overlay.detail


def test_executor_key_normalization():
    assert normalize_key("Control") == "ctrl"
    assert normalize_key("Windows") == "win"
    assert normalize_key("Return") == "enter"
    assert normalize_key("Escape") == "esc"
