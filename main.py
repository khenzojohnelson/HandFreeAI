"""HandFreeAI — Offline-First Voice Control Orchestrator & Agent Loop.

End-to-End Pipeline:
  Mic -> Offline STT (Silero VAD + faster-whisper)
      -> Safety Stop Check / Fast Keyword Router (<100 ms)
      -> Local LLM Agent Loop (Observe -> Think -> Act -> Repeat, NO hard max-step limit)
      -> Filtered Windows UI Automation Executor

Threading model:
- Main thread: Tkinter floating status overlay (never blocks)
- Worker thread: Voice listener + Fast Router + Agent Loop
- Safety daemon thread: Global Esc emergency stop listener
- Optional VoiceAbortMonitor thread: catches spoken "stop"/"cancel" mid-loop
"""

from __future__ import annotations

import argparse
import collections
import logging
import re
import sys
import threading
import time
from dataclasses import dataclass
from typing import Any, Optional

import config
from core import web_helper
from core.audio_stt import AudioSTT, list_input_devices
from core.executor import APP_ALIASES, ActionExecutor
from core.llm_planner import LLMPlanner
from core.safety import SafetyController, is_high_risk_action, is_stop_command, normalize_spoken_text
from core.screen_reader import ScreenReader
from ui.overlay import ConsoleOverlay, StatusOverlay

logger = logging.getLogger("handfree.main")


@dataclass(frozen=True)
class FastRouteMatch:
    """Result returned by ``FastRouter.match()`` for zero-LLM commands."""

    command: str
    payload: dict[str, Any]
    description: str


_SCROLL_RE = re.compile(
    r"^(?:scroll|move)\s+(up|down|left|right)(?:\s+(\d+))?$"
)
_OPEN_APP_RE = re.compile(r"^(?:open|launch|start)\s+(.+?)$")


class FastRouter:
    """Low-latency (<100 ms) deterministic router for simple voice commands.

    Handles common commands directly without invoking the local LLM, so they
    execute instantaneously and continue working even when no GGUF model is installed.
    """

    def match(self, raw_text: str) -> Optional[FastRouteMatch]:
        norm = normalize_spoken_text(raw_text)
        if not norm:
            return None

        # Scrolling
        if norm in ("scroll down", "go down"):
            return FastRouteMatch("scroll", {"direction": "down", "amount": 5}, "Scroll down")
        if norm in ("scroll up", "go up"):
            return FastRouteMatch("scroll", {"direction": "up", "amount": 5}, "Scroll up")
        if norm in ("scroll left",):
            return FastRouteMatch("scroll", {"direction": "left", "amount": 5}, "Scroll left")
        if norm in ("scroll right",):
            return FastRouteMatch("scroll", {"direction": "right", "amount": 5}, "Scroll right")
        if norm in ("page down",):
            return FastRouteMatch("press_key", {"key": "pagedown"}, "Page down")
        if norm in ("page up",):
            return FastRouteMatch("press_key", {"key": "pageup"}, "Page up")

        scroll_match = _SCROLL_RE.match(norm)
        if scroll_match:
            direction = scroll_match.group(1)
            amount = int(scroll_match.group(2)) if scroll_match.group(2) else 5
            amount = max(1, min(amount, 20))
            return FastRouteMatch(
                "scroll",
                {"direction": direction, "amount": amount},
                f"Scroll {direction} {amount}",
            )

        # Basic keys
        key_commands = {
            "enter": ("enter", "Press Enter"),
            "press enter": ("enter", "Press Enter"),
            "hit enter": ("enter", "Press Enter"),
            "escape": ("esc", "Press Escape"),
            "press escape": ("esc", "Press Escape"),
            "tab": ("tab", "Press Tab"),
            "press tab": ("tab", "Press Tab"),
            "space": ("space", "Press Space"),
            "spacebar": ("space", "Press Space"),
            "backspace": ("backspace", "Press Backspace"),
        }
        if norm in key_commands:
            key, desc = key_commands[norm]
            return FastRouteMatch("press_key", {"key": key}, desc)

        # Window & browser navigation
        hotkey_commands: dict[str, tuple[list[str], str]] = {
            "close window": (["alt", "f4"], "Close window"),
            "close this window": (["alt", "f4"], "Close window"),
            "close tab": (["ctrl", "w"], "Close tab"),
            "new tab": (["ctrl", "t"], "New tab"),
            "switch window": (["alt", "tab"], "Switch window"),
            "next window": (["alt", "tab"], "Switch window"),
            "minimize window": (["win", "down"], "Minimize window"),
            "maximize window": (["win", "up"], "Maximize window"),
            "show desktop": (["win", "d"], "Show desktop"),
            "go back": (["alt", "left"], "Go back"),
            "back": (["alt", "left"], "Go back"),
            "go forward": (["alt", "right"], "Go forward"),
            "forward": (["alt", "right"], "Go forward"),
            "refresh": (["ctrl", "r"], "Refresh"),
            "reload": (["ctrl", "r"], "Reload"),
            "copy": (["ctrl", "c"], "Copy"),
            "copy that": (["ctrl", "c"], "Copy"),
            "paste": (["ctrl", "v"], "Paste"),
            "cut": (["ctrl", "x"], "Cut"),
            "undo": (["ctrl", "z"], "Undo"),
            "redo": (["ctrl", "y"], "Redo"),
            "select all": (["ctrl", "a"], "Select all"),
        }
        if norm in hotkey_commands:
            keys, desc = hotkey_commands[norm]
            return FastRouteMatch("hotkey", {"keys": keys}, desc)

        # Audio volume controls
        if norm in ("volume up", "turn volume up", "increase volume", "louder", "sound up"):
            return FastRouteMatch("volume_up", {"steps": 3}, "Volume up")
        if norm in ("volume down", "turn volume down", "decrease volume", "quieter", "sound down"):
            return FastRouteMatch("volume_down", {"steps": 3}, "Volume down")
        if norm in ("mute", "mute volume", "unmute", "toggle mute"):
            return FastRouteMatch("volume_mute", {"steps": 1}, "Toggle mute")

        # Direct single-app launch (only known aliases so complex goals still go to the LLM).
        app_match = _OPEN_APP_RE.match(norm)
        if app_match:
            candidate = app_match.group(1).strip()
            if candidate in APP_ALIASES:
                return FastRouteMatch("open_app", {"name": candidate}, f"Open {candidate}")

        # Direct single-intent YouTube command.
        yt = web_helper.extract_youtube_query(raw_text)
        if yt is not None and " and " not in norm and " then " not in norm:
            query, latest = yt
            return FastRouteMatch(
                "play_youtube",
                {"query": query, "latest": latest},
                f"YouTube: {query}" + (" (latest)" if latest else ""),
            )

        return None


class HandFreeOrchestrator:
    """Connects STT, Safety, FastRouter, ScreenReader, LLMPlanner, Executor, and Overlay."""

    def __init__(
        self,
        overlay: StatusOverlay | ConsoleOverlay,
        stt: Optional[AudioSTT] = None,
        safety: Optional[SafetyController] = None,
        screen_reader: Optional[ScreenReader] = None,
        llm_planner: Optional[LLMPlanner] = None,
        executor: Optional[ActionExecutor] = None,
        fast_router: Optional[FastRouter] = None,
        enable_voice_abort: bool = True,
    ) -> None:
        self.overlay = overlay
        self.safety = safety or SafetyController(on_stop=self._handle_emergency_stop)
        self.stt = stt or AudioSTT()
        self.screen_reader = screen_reader or ScreenReader()
        self.llm_planner = llm_planner or LLMPlanner()
        self.executor = executor or ActionExecutor()
        self.fast_router = fast_router or FastRouter()
        self.enable_voice_abort = enable_voice_abort

        self._shutdown_event = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None
        self._agent_busy = False

    def _handle_emergency_stop(self, reason: str) -> None:
        self.overlay.set_status("Error", f"Stopped: {reason[:30]}")

    def _set_idle_status(self, prefix: str = "") -> None:
        llm_info = self.llm_planner.status_label
        detail = f"{prefix} | {llm_info}" if prefix else llm_info
        self.overlay.set_status("Idle", detail)

    def _start_voice_abort_monitor(self, pause_event: threading.Event) -> Optional[threading.Thread]:
        """Background watcher that lets users say 'stop'/'cancel' during active agent loops."""
        if not self.enable_voice_abort or not self.stt.available:
            return None

        def _watch() -> None:
            while not pause_event.is_set() and not self.safety.is_cancelled() and not self._shutdown_event.is_set():
                heard = self.stt.listen_once(
                    cancel_event=pause_event,
                    timeout=0.5,
                    stop_on_cancel=True,
                )
                if heard and is_stop_command(heard):
                    self.safety.trigger_stop(f"Voice command '{heard}'")
                    return

        thread = threading.Thread(target=_watch, name="VoiceAbortMonitor", daemon=True)
        thread.start()
        return thread

    def initialize(self, init_stt: bool = True) -> None:
        """Initialize safety hotkey, local LLM (with graceful degradation), and STT."""
        logger.info("Starting %s v%s...", config.APP_NAME, config.APP_VERSION)
        self.overlay.set_status("Thinking", "Initializing models...")

        self.safety.start_hotkey_listener()

        # LLM init NEVER crashes if the .gguf file is missing.
        llm_ok = self.llm_planner.initialize()
        if not llm_ok:
            logger.warning("LLM mode inactive: %s", self.llm_planner.unavailable_reason)
            self.overlay.set_status("Error", "No GGUF model — Fast Router only")
            time.sleep(0.1)

        if init_stt:
            stt_ok = self.stt.initialize()
            if not stt_ok:
                self.overlay.set_status("Error", "STT unavailable — check logs")
                return

        self._set_idle_status("Ready")

    def start_background_loop(self) -> None:
        """Launch the continuous voice command loop in a daemon worker thread."""
        if self._worker_thread is not None and self._worker_thread.is_alive():
            return
        self._worker_thread = threading.Thread(
            target=self.run_voice_loop,
            name="HandFreeWorker",
            daemon=True,
        )
        self._worker_thread.start()

    def shutdown(self) -> None:
        """Stop all background listeners and worker threads cleanly."""
        logger.info("Shutting down %s...", config.APP_NAME)
        self._shutdown_event.set()
        self.safety.trigger_stop("Application shutdown")
        self.safety.stop_hotkey_listener()
        self.overlay.close()

    def run_voice_loop(self) -> None:
        """Main continuous Listen -> Route -> Execute/Agent loop."""
        self.initialize(init_stt=True)
        if not self.stt.available:
            logger.error("Voice loop aborted because STT could not initialize.")
            return

        logger.info("Voice loop ready. Speak a command (say 'stop'/'cancel' or press Esc to halt).")
        while not self._shutdown_event.is_set():
            # Reset cancel flag between top-level commands once previous task ended.
            self.safety.reset()
            self._set_idle_status("Say command")

            heard = self.stt.listen_once(
                cancel_event=self._shutdown_event,
                on_speech_start=lambda: self.overlay.set_status("Listening", "Hearing speech..."),
                timeout=1.0,
                stop_on_cancel=True,
            )
            if self._shutdown_event.is_set():
                break
            if not heard:
                continue

            self.handle_command(heard)

    def handle_command(self, text: str) -> None:
        """Route a transcribed (or CLI-supplied) command through Safety -> FastRouter -> Agent."""
        cleaned = (text or "").strip()
        if not cleaned:
            return

        logger.info("COMMAND RECEIVED: %r", cleaned)

        # 1. Emergency stop always takes top priority.
        if is_stop_command(cleaned):
            logger.info("ROUTE: SAFETY_STOP")
            self.safety.trigger_stop(f"Voice '{cleaned}'")
            self._set_idle_status("Cancelled")
            return

        # Clear any stale stop signal before executing a new intentional command.
        self.safety.reset()

        # 2. Fast keyword router (<100 ms, zero LLM call).
        fast_start = time.perf_counter()
        fast_match = self.fast_router.match(cleaned)
        if fast_match is not None:
            route_ms = (time.perf_counter() - fast_start) * 1000.0
            logger.info(
                "ROUTE: FAST_ROUTER [%.2f ms] -> %s (%s)",
                route_ms,
                fast_match.command,
                fast_match.payload,
            )
            self.overlay.set_status("Executing", fast_match.description)
            result = self.executor.execute_fast_action(fast_match.command, fast_match.payload)
            if result.ok:
                self._set_idle_status(fast_match.description)
            else:
                self.overlay.set_status("Error", result.error or "Command failed")
            return

        # 3. Graceful degradation when no local .gguf LLM is loaded.
        if not self.llm_planner.available:
            logger.warning(
                "ROUTE: LLM_UNAVAILABLE — Cannot run multi-step goal %r. %s",
                cleaned,
                self.llm_planner.unavailable_reason,
            )
            self.overlay.set_status("Error", "LLM offline — simple commands only")
            return

        # 4. Multi-step local LLM Agent Loop (Observe -> Think -> Act -> Repeat).
        logger.info("ROUTE: LLM_AGENT -> Goal=%r", cleaned)
        self.run_agent_loop(cleaned)

    def _confirm_high_risk(
        self,
        reason: str,
        action: dict[str, Any],
        abort_pause_event: threading.Event,
        abort_thread: Optional[threading.Thread] = None,
    ) -> bool:
        """Pause any background abort monitor and ask for yes/no voice confirmation."""
        abort_pause_event.set()
        if abort_thread is not None and abort_thread.is_alive():
            abort_thread.join(timeout=0.35)

        def _listen_for_confirm(remaining_s: float) -> Optional[str]:
            return self.stt.listen_once(
                cancel_event=self.safety.cancel_event,
                timeout=max(1.0, remaining_s),
                stop_on_cancel=True,
            )

        approved = self.safety.request_confirmation(
            reason=reason,
            action=action,
            listen_fn=_listen_for_confirm,
            status_callback=self.overlay.set_status,
        )
        return approved

    def run_agent_loop(self, goal: str) -> bool:
        """Execute Observe -> Think -> Act -> Repeat with NO hard max-step limit.

        Terminates ONLY when:
          - The LLM outputs ``{"action": "done", ...}``
          - Emergency stop ``cancel_event`` is triggered (Esc / STOP / voice "stop"/"cancel")
          - A high-risk action is denied by the user
          - An unrecoverable planner error occurs
        """
        history: collections.deque[str] = collections.deque(maxlen=config.ACTION_HISTORY_LIMIT)
        iteration = 0
        self._agent_busy = True

        abort_pause = threading.Event()
        abort_thread = self._start_voice_abort_monitor(abort_pause)

        try:
            while not self.safety.is_cancelled() and not self._shutdown_event.is_set():
                iteration += 1
                logger.info("========== AGENT LOOP ITERATION %d | Goal: %r ==========", iteration, goal)

                # --- OBSERVE ---
                self.overlay.set_status("Thinking", f"Step {iteration}: Reading UI...")
                snapshot = self.screen_reader.read_active_window()
                logger.info(
                    "OBSERVE [iter %d]: window=%r | interactive_elements=%d | readable_texts=%d",
                    iteration,
                    snapshot.window_title,
                    snapshot.element_count,
                    snapshot.readable_snippet_count,
                )

                if self.safety.is_cancelled():
                    break

                # --- THINK ---
                self.overlay.set_status("Thinking", f"Step {iteration}: Planning...")
                try:
                    actions = self.llm_planner.plan(
                        goal=goal,
                        snapshot=snapshot,
                        history=list(history),
                        iteration=iteration,
                        cancel_event=self.safety.cancel_event,
                    )
                except Exception as exc:
                    logger.error("THINK [iter %d] FAILED: %s", iteration, exc)
                    self.overlay.set_status("Error", f"Planner error: {str(exc)[:28]}")
                    return False

                if self.safety.is_cancelled():
                    break

                if not actions:
                    logger.warning("THINK [iter %d]: Empty action list returned; stopping loop.", iteration)
                    self.overlay.set_status("Error", "No actions planned")
                    return False

                # --- ACT ---
                self.overlay.set_status("Executing", f"Step {iteration}: Running {len(actions)} action(s)")
                for action in actions:
                    if self.safety.is_cancelled():
                        break

                    # High-risk safety gate (delete, remove, shutdown, restart, send).
                    risky, reason = is_high_risk_action(action, snapshot.element_map)
                    if risky:
                        approved = self._confirm_high_risk(reason, action, abort_pause, abort_thread)
                        if not approved:
                            history.append(f"BLOCKED({action.get('action')}): denied/cancelled")
                            if self.safety.is_cancelled():
                                self._set_idle_status("Emergency stopped")
                            else:
                                self._set_idle_status("Action cancelled")
                            return False
                        # Restart voice abort listener after confirmation completes.
                        abort_pause = threading.Event()
                        abort_thread = self._start_voice_abort_monitor(abort_pause)

                    result = self.executor.execute(
                        action=action,
                        element_map=snapshot.element_map,
                        cancel_event=self.safety.cancel_event,
                    )
                    history.append(result.to_history_entry())

                    if result.done:
                        done_msg = str(action.get("message", "Done"))
                        logger.info("AGENT DONE [iter %d]: %s", iteration, done_msg)
                        self._set_idle_status(done_msg[:26])
                        return True

                if self.safety.is_cancelled():
                    break

                # Wait briefly so newly opened tabs/dialogs appear in the next UIA scan.
                self.safety.cancel_event.wait(config.AGENT_STEP_SETTLE_SECONDS)

            if self.safety.is_cancelled():
                logger.info(
                    "AGENT STOPPED [iter %d]: %s",
                    iteration,
                    self.safety.last_stop_reason or "cancel_event set",
                )
                self._set_idle_status("Stopped")
            return False
        finally:
            abort_pause.set()
            if abort_thread is not None and abort_thread.is_alive():
                abort_thread.join(timeout=0.3)
            self._agent_busy = False


def run_diagnostics() -> int:
    """Print environment diagnostics: RAM tier, model resolution, and microphones."""
    ram_gb = config.detect_system_ram_gb()
    preferred = config.select_model_spec(ram_gb)
    model_path, resolved_spec, used_fallback = config.resolve_model_path(preferred)

    print(f"=== {config.APP_NAME} v{config.APP_VERSION} Diagnostics ===")
    print(f"Platform         : {sys.platform}")
    print(f"App root         : {config.APP_ROOT}")
    print(f"Models directory : {config.MODELS_DIR}")
    print(f"Detected RAM     : {ram_gb:.2f} GB")
    print(f"Selected tier    : {preferred.tier_name} ({preferred.display_name})")
    print(f"Expected GGUF    : {preferred.filename}")
    if model_path is not None:
        tag = " (fallback tier)" if used_fallback else ""
        print(f"Found GGUF       : {model_path}{tag} [{resolved_spec.tier_name}]")
    else:
        print("Found GGUF       : NONE (Fast Router mode only until model is placed in models/)")

    print(f"Whisper config   : {config.WHISPER_MODEL_SIZE} / {config.WHISPER_COMPUTE_TYPE} / {config.WHISPER_LANGUAGE}")
    print(f"VAD chunk size   : {config.VAD_CHUNK_SAMPLES} samples @ {config.AUDIO_SAMPLE_RATE} Hz")
    print(f"LLM threads (CPU): {config.get_llm_threads()} (n_gpu_layers={config.LLM_N_GPU_LAYERS})")

    mics = list_input_devices()
    print(f"Input devices    : {len(mics)}")
    for mic in mics:
        print(f"  [{mic['index']}] {mic['name']} ({mic['channels']} ch, {mic['default_samplerate']:.0f} Hz)")
    return 0


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="HandFreeAI offline voice control assistant")
    parser.add_argument("--check", action="store_true", help="Print RAM tier, model status, and exit")
    parser.add_argument("--list-mics", action="store_true", help="List available microphone devices and exit")
    parser.add_argument("--mic-index", type=int, default=None, help="Specific sounddevice input index")
    parser.add_argument("--text", type=str, default=None, help="Run a single text command (skip mic) and exit")
    parser.add_argument("--no-overlay", action="store_true", help="Run without Tkinter floating pill")
    parser.add_argument("--no-voice-abort", action="store_true", help="Disable concurrent mic abort watcher")
    parser.add_argument("--debug", action="store_true", help="Enable verbose debug logging")
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    config.configure_logging(level=logging.DEBUG if args.debug else logging.INFO)

    if args.check:
        return run_diagnostics()

    if args.list_mics:
        mics = list_input_devices()
        if not mics:
            print("No input microphone devices detected (or sounddevice is not installed).")
            return 1
        for mic in mics:
            print(f"[{mic['index']}] {mic['name']} ({mic['channels']} ch, {mic['default_samplerate']:.0f} Hz)")
        return 0

    stt = AudioSTT(device_index=args.mic_index)
    orchestrator: Optional[HandFreeOrchestrator] = None

    def _on_stop() -> None:
        if orchestrator is not None:
            orchestrator.safety.trigger_stop("Overlay STOP button")

    def _on_close() -> None:
        if orchestrator is not None:
            orchestrator.shutdown()

    overlay = ConsoleOverlay(on_stop=_on_stop) if args.no_overlay else StatusOverlay(on_stop=_on_stop, on_close=_on_close)
    orchestrator = HandFreeOrchestrator(
        overlay=overlay,
        stt=stt,
        enable_voice_abort=not args.no_voice_abort,
    )

    if args.text is not None:
        orchestrator.initialize(init_stt=False)
        orchestrator.handle_command(args.text)
        orchestrator.safety.stop_hotkey_listener()
        return 0

    try:
        overlay.run(on_ready=orchestrator.start_background_loop)
    except KeyboardInterrupt:
        pass
    finally:
        orchestrator.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
