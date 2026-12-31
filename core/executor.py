"""UI Action Executor for HandFreeAI.

Executes validated JSON actions using:
- ``uiautomation`` (Invoke/Selection/Toggle/ExpandCollapse/Value patterns & clicks)
- ``pyautogui`` (hotkeys, scroll, fallback coordinate clicks/typing)
- ``pywinauto`` (optional window focus / launch fallback on Windows)
- ``webbrowser`` (direct URL opening & YouTube search URLs)

Also provides fast OS-level helper actions used by the Fast Router (volume, keys, close window).
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import sys
import threading
import webbrowser
from dataclasses import dataclass
from typing import Any, Mapping, Optional

from core import web_helper
from core.screen_reader import UIElement

logger = logging.getLogger("handfree.executor")

# Normalized mapping from friendly app names to safe Windows executable/URI targets.
APP_ALIASES: dict[str, tuple[str, ...]] = {
    "notepad": ("notepad.exe",),
    "calculator": ("calc.exe",),
    "calc": ("calc.exe",),
    "paint": ("mspaint.exe",),
    "explorer": ("explorer.exe",),
    "file explorer": ("explorer.exe",),
    "files": ("explorer.exe",),
    "cmd": ("cmd.exe",),
    "command prompt": ("cmd.exe",),
    "powershell": ("powershell.exe",),
    "terminal": ("wt.exe", "powershell.exe"),
    "windows terminal": ("wt.exe", "powershell.exe"),
    "edge": ("msedge.exe",),
    "microsoft edge": ("msedge.exe",),
    "chrome": ("chrome.exe",),
    "google chrome": ("chrome.exe",),
    "firefox": ("firefox.exe",),
    "task manager": ("taskmgr.exe",),
    "settings": ("ms-settings:",),
    "control panel": ("control.exe",),
    "snipping tool": ("snippingtool.exe",),
    "wordpad": ("write.exe",),
    "word": ("winword.exe",),
    "excel": ("excel.exe",),
    "powerpoint": ("powerpnt.exe",),
    "outlook": ("outlook.exe",),
    "vscode": ("code.exe", "code"),
    "vs code": ("code.exe", "code"),
    "visual studio code": ("code.exe", "code"),
    "spotify": ("spotify.exe",),
}

# Friendly key normalization for pyautogui.hotkey().
KEY_ALIASES: dict[str, str] = {
    "control": "ctrl",
    "ctl": "ctrl",
    "command": "win",
    "windows": "win",
    "super": "win",
    "meta": "win",
    "return": "enter",
    "escape": "esc",
    "del": "delete",
    "pgup": "pageup",
    "pgdn": "pagedown",
    "spacebar": "space",
}


@dataclass
class ExecutionResult:
    """Outcome of executing a single action."""

    ok: bool
    action: str
    summary: str
    done: bool = False
    error: Optional[str] = None

    def to_history_entry(self) -> str:
        """Concise single-line entry stored in the LLM's last-3-actions history."""
        status = "OK" if self.ok else f"FAIL({self.error or 'error'})"
        return f"{self.summary} -> {status}"


def normalize_key(key: str) -> str:
    """Normalize key names for pyautogui."""
    cleaned = (key or "").strip().lower()
    return KEY_ALIASES.get(cleaned, cleaned)


class ActionExecutor:
    """Executes HandFreeAI JSON actions safely and deterministically."""

    def __init__(self, scroll_click_scale: int = 120) -> None:
        self.scroll_click_scale = scroll_click_scale
        self._pyautogui = None
        self._uiautomation = None

    def _get_pyautogui(self):
        if self._pyautogui is None:
            import pyautogui  # type: ignore[import-not-found]

            pyautogui.FAILSAFE = True
            pyautogui.PAUSE = 0.05
            self._pyautogui = pyautogui
        return self._pyautogui

    def _get_uiautomation(self):
        if sys.platform != "win32":
            return None
        if self._uiautomation is None:
            try:
                import uiautomation as auto  # type: ignore[import-not-found]

                self._uiautomation = auto
            except ImportError:
                return None
        return self._uiautomation

    def execute(
        self,
        action: Mapping[str, Any],
        element_map: Optional[Mapping[int, UIElement]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> ExecutionResult:
        """Dispatch a single validated action dict."""
        kind = str(action.get("action", "")).strip().lower()
        if cancel_event is not None and cancel_event.is_set():
            return ExecutionResult(
                ok=False,
                action=kind or "unknown",
                summary=f"{kind}(cancelled)",
                error="Cancelled by emergency stop",
            )

        handlers = {
            "open_url": self._do_open_url,
            "play_youtube": self._do_play_youtube,
            "open_app": self._do_open_app,
            "click_id": self._do_click_id,
            "type_id": self._do_type_id,
            "hotkey": self._do_hotkey,
            "scroll": self._do_scroll,
            "done": self._do_done,
        }
        handler = handlers.get(kind)
        if handler is None:
            return ExecutionResult(
                ok=False,
                action=kind or "unknown",
                summary=f"unknown({kind})",
                error=f"Unsupported action '{kind}'",
            )

        try:
            result = handler(action, element_map or {})
        except Exception as exc:
            logger.error("Execution error in '%s': %s", kind, exc)
            result = ExecutionResult(
                ok=False,
                action=kind,
                summary=f"{kind}({dict(action)})",
                error=str(exc),
            )

        logger.info("EXEC: %s", result.to_history_entry())
        return result

    # ------------------------------------------------------------------
    # Fast Router OS helpers (not part of the LLM's 8-action JSON schema)
    # ------------------------------------------------------------------
    def execute_fast_action(self, command: str, payload: Optional[dict[str, Any]] = None) -> ExecutionResult:
        """Execute a low-latency (<100ms) Fast Router command without the LLM."""
        data = payload or {}
        if command == "scroll":
            return self._do_scroll(
                {"direction": data.get("direction", "down"), "amount": data.get("amount", 5)},
                {},
            )
        if command == "hotkey":
            return self._do_hotkey({"keys": data.get("keys", [])}, {})
        if command == "press_key":
            key = normalize_key(str(data.get("key", "")))
            try:
                pg = self._get_pyautogui()
                pg.press(key)
                result = ExecutionResult(ok=True, action="press_key", summary=f"press_key({key})")
            except Exception as exc:
                result = ExecutionResult(
                    ok=False,
                    action="press_key",
                    summary=f"press_key({key})",
                    error=str(exc),
                )
            logger.info("EXEC [fast]: %s", result.to_history_entry())
            return result
        if command in ("volume_up", "volume_down", "volume_mute"):
            key_map = {
                "volume_up": "volumeup",
                "volume_down": "volumedown",
                "volume_mute": "volumemute",
            }
            presses = max(1, int(data.get("steps", 3 if command != "volume_mute" else 1)))
            try:
                pg = self._get_pyautogui()
                pg.press(key_map[command], presses=presses, interval=0.02)
                result = ExecutionResult(
                    ok=True,
                    action=command,
                    summary=f"{command}(steps={presses})",
                )
            except Exception as exc:
                result = ExecutionResult(
                    ok=False,
                    action=command,
                    summary=f"{command}",
                    error=str(exc),
                )
            logger.info("EXEC [fast]: %s", result.to_history_entry())
            return result
        if command == "open_app":
            return self._do_open_app({"name": str(data.get("name", ""))}, {})
        if command == "play_youtube":
            return self._do_play_youtube(
                {"query": str(data.get("query", "")), "latest": bool(data.get("latest", False))},
                {},
            )
        return ExecutionResult(
            ok=False,
            action=command,
            summary=f"fast({command})",
            error=f"Unknown fast command '{command}'",
        )

    # ------------------------------------------------------------------
    # LLM Contract Action Implementations
    # ------------------------------------------------------------------
    def _do_open_url(self, action: Mapping[str, Any], _elements: Mapping[int, UIElement]) -> ExecutionResult:
        raw_url = str(action.get("url", ""))
        url = web_helper.normalize_url(raw_url)
        opened = webbrowser.open(url)
        if not opened:
            return ExecutionResult(
                ok=False,
                action="open_url",
                summary=f'open_url("{url}")',
                error="Default browser declined to open URL",
            )
        return ExecutionResult(ok=True, action="open_url", summary=f'open_url("{url}")')

    def _do_play_youtube(self, action: Mapping[str, Any], _elements: Mapping[int, UIElement]) -> ExecutionResult:
        query = str(action.get("query", "")).strip()
        latest = bool(action.get("latest", False))
        url = web_helper.build_youtube_search_url(query, latest=latest)
        opened = webbrowser.open(url)
        summary = f'play_youtube("{query}", latest={latest})'
        if not opened:
            return ExecutionResult(
                ok=False,
                action="play_youtube",
                summary=summary,
                error="Default browser declined to open YouTube URL",
            )
        return ExecutionResult(ok=True, action="play_youtube", summary=summary)

    def _do_open_app(self, action: Mapping[str, Any], _elements: Mapping[int, UIElement]) -> ExecutionResult:
        raw_name = str(action.get("name", "")).strip()
        if not raw_name:
            return ExecutionResult(
                ok=False,
                action="open_app",
                summary='open_app("")',
                error="App name is empty",
            )

        key = raw_name.lower()
        candidates = APP_ALIASES.get(key, (raw_name,))
        summary = f'open_app("{raw_name}")'

        for target in candidates:
            # Handle Windows URI schemes like ms-settings:
            if ":" in target and not target.endswith(".exe") and sys.platform == "win32":
                os.startfile(target)  # type: ignore[attr-defined]
                return ExecutionResult(ok=True, action="open_app", summary=summary)

            resolved = shutil.which(target) or (target if target.lower().endswith(".exe") else None)
            if resolved:
                try:
                    subprocess.Popen(
                        [resolved],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        close_fds=(sys.platform != "win32"),
                    )
                    return ExecutionResult(ok=True, action="open_app", summary=summary)
                except OSError:
                    continue

        # Windows fallback: os.startfile handles App Paths registry entries (e.g., chrome, winword).
        if sys.platform == "win32":
            try:
                os.startfile(candidates[0])  # type: ignore[attr-defined]
                return ExecutionResult(ok=True, action="open_app", summary=summary)
            except OSError:
                pass

            # Last resort: launch via pywinauto Application if available.
            try:
                from pywinauto import Application  # type: ignore[import-not-found]

                Application(backend="uia").start(candidates[0])
                return ExecutionResult(ok=True, action="open_app", summary=summary)
            except Exception as exc:
                return ExecutionResult(ok=False, action="open_app", summary=summary, error=str(exc))

        return ExecutionResult(
            ok=False,
            action="open_app",
            summary=summary,
            error=f"Executable not found for '{raw_name}'",
        )

    def _invoke_control(self, el: UIElement) -> bool:
        """Attempt semantic UIA activation patterns before falling back to mouse clicks."""
        ctrl = el.control
        if ctrl is None:
            return False

        # Prefer semantic UIA patterns (more reliable and doesn't hijack the cursor if supported).
        for pattern_getter, method in (
            ("GetInvokePattern", "Invoke"),
            ("GetSelectionItemPattern", "Select"),
            ("GetTogglePattern", "Toggle"),
            ("GetExpandCollapsePattern", "Expand"),
        ):
            getter = getattr(ctrl, pattern_getter, None)
            if getter is None:
                continue
            try:
                pattern = getter()
                if pattern is not None and hasattr(pattern, method):
                    getattr(pattern, method)()
                    return True
            except Exception:
                continue

        # Fallback to UIA Click.
        try:
            ctrl.Click(simulateMove=False)
            return True
        except Exception:
            return False

    def _do_click_id(self, action: Mapping[str, Any], element_map: Mapping[int, UIElement]) -> ExecutionResult:
        el_id = int(action["id"])
        el = element_map.get(el_id)
        if el is None:
            return ExecutionResult(
                ok=False,
                action="click_id",
                summary=f"click_id({el_id})",
                error=f"Element ID {el_id} not found in current UI snapshot",
            )

        summary = f'click_id({el_id} "{el.name[:30]}")'
        auto = self._get_uiautomation()
        if auto is not None and el.control is not None:
            with auto.UIAutomationInitializerInThread():
                if self._invoke_control(el):
                    return ExecutionResult(ok=True, action="click_id", summary=summary)

        # Fallback: click bounding-box center via pyautogui.
        cx, cy = el.center()
        if cx == 0 and cy == 0:
            return ExecutionResult(
                ok=False,
                action="click_id",
                summary=summary,
                error="Element has no valid screen coordinates",
            )
        pg = self._get_pyautogui()
        pg.click(cx, cy)
        return ExecutionResult(ok=True, action="click_id", summary=summary)

    def _do_type_id(self, action: Mapping[str, Any], element_map: Mapping[int, UIElement]) -> ExecutionResult:
        el_id = int(action["id"])
        text = str(action.get("text", ""))
        press_enter = bool(action.get("press_enter", False))
        el = element_map.get(el_id)
        if el is None:
            return ExecutionResult(
                ok=False,
                action="type_id",
                summary=f"type_id({el_id})",
                error=f"Element ID {el_id} not found in current UI snapshot",
            )

        short_text = text if len(text) <= 25 else text[:22] + "..."
        summary = f'type_id({el_id}, "{short_text}", enter={press_enter})'
        typed_via_uia = False

        auto = self._get_uiautomation()
        if auto is not None and el.control is not None:
            with auto.UIAutomationInitializerInThread():
                ctrl = el.control
                try:
                    ctrl.SetFocus()
                except Exception:
                    try:
                        ctrl.Click(simulateMove=False)
                    except Exception:
                        pass

                # Fast, Unicode-safe UIA ValuePattern when supported by the control.
                try:
                    value_pattern = ctrl.GetValuePattern()
                    if value_pattern is not None:
                        value_pattern.SetValue(text)
                        typed_via_uia = True
                except Exception:
                    typed_via_uia = False

                if not typed_via_uia:
                    try:
                        ctrl.SendKeys("{Ctrl}a{Delete}")
                        # SendKeys uses brace escaping for special chars; send literally.
                        escaped = text.replace("{", "{{}").replace("}", "{}}")
                        ctrl.SendKeys(escaped, interval=0.01)
                        typed_via_uia = True
                    except Exception:
                        typed_via_uia = False

                if typed_via_uia and press_enter:
                    try:
                        ctrl.SendKeys("{Enter}")
                    except Exception:
                        self._get_pyautogui().press("enter")
                    return ExecutionResult(ok=True, action="type_id", summary=summary)

        if not typed_via_uia:
            cx, cy = el.center()
            pg = self._get_pyautogui()
            if cx > 0 or cy > 0:
                pg.click(cx, cy)
            pg.hotkey("ctrl", "a")
            pg.press("backspace")
            pg.write(text, interval=0.015)
            if press_enter:
                pg.press("enter")

        return ExecutionResult(ok=True, action="type_id", summary=summary)

    def _do_hotkey(self, action: Mapping[str, Any], _elements: Mapping[int, UIElement]) -> ExecutionResult:
        raw_keys = action.get("keys", [])
        keys = [normalize_key(str(k)) for k in raw_keys if str(k).strip()]
        if not keys:
            return ExecutionResult(
                ok=False,
                action="hotkey",
                summary="hotkey([])",
                error="No keys specified",
            )
        pg = self._get_pyautogui()
        pg.hotkey(*keys)
        return ExecutionResult(ok=True, action="hotkey", summary=f"hotkey({keys})")

    def _do_scroll(self, action: Mapping[str, Any], _elements: Mapping[int, UIElement]) -> ExecutionResult:
        direction = str(action.get("direction", "down")).strip().lower()
        amount = max(1, int(action.get("amount", 5)))
        clicks = amount * self.scroll_click_scale
        pg = self._get_pyautogui()

        if direction == "up":
            pg.scroll(clicks)
        elif direction == "down":
            pg.scroll(-clicks)
        elif direction == "left":
            pg.hscroll(-clicks)
        elif direction == "right":
            pg.hscroll(clicks)
        else:
            return ExecutionResult(
                ok=False,
                action="scroll",
                summary=f'scroll("{direction}", {amount})',
                error=f"Invalid scroll direction '{direction}'",
            )
        return ExecutionResult(ok=True, action="scroll", summary=f'scroll("{direction}", {amount})')

    def _do_done(self, action: Mapping[str, Any], _elements: Mapping[int, UIElement]) -> ExecutionResult:
        message = str(action.get("message", "Task complete")).strip() or "Task complete"
        return ExecutionResult(
            ok=True,
            action="done",
            summary=f'done("{message}")',
            done=True,
        )
