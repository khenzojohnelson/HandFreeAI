"""Safety subsystem: Emergency Stop kill switch and high-risk action confirmation.

Features:
- Shared ``cancel_event`` (``threading.Event``) for instant emergency stop
- Global ``Esc`` hotkey listener on a background daemon thread (via pynput)
- Voice kill-switch detection for "stop" / "cancel" (and close equivalents)
- High-risk action detector (delete, remove, shutdown, restart, send)
- Voice yes/no confirmation loop with visual overlay/console prompt (NO TTS)
"""

from __future__ import annotations

import logging
import re
import threading
import time
from typing import Any, Callable, Mapping, Optional

import config

logger = logging.getLogger("handfree.safety")

_PUNCT_RE = re.compile(r"[^a-z0-9\s']+")
_WHITESPACE_RE = re.compile(r"\s+")

_YES_PHRASES: frozenset[str] = frozenset(
    {
        "yes",
        "yeah",
        "yep",
        "yup",
        "sure",
        "confirm",
        "confirmed",
        "proceed",
        "do it",
        "go ahead",
        "affirmative",
        "ok",
        "okay",
        "yes please",
        "yes proceed",
        "yes confirm",
        "yes do it",
    }
)

_NO_PHRASES: frozenset[str] = frozenset(
    {
        "no",
        "nope",
        "nah",
        "cancel",
        "stop",
        "abort",
        "deny",
        "don't",
        "dont",
        "do not",
        "never mind",
        "nevermind",
        "negative",
        "no thanks",
        "no cancel",
        "no stop",
    }
)

# Short phrases like "stop", "please stop", "stop now", "cancel that" trigger stop,
# while unrelated sentences like "search for bus stop near me" do NOT.
_POLITE_STOP_FILLERS: frozenset[str] = frozenset(
    {"please", "now", "immediately", "that", "it", "everything", "all", "handfree", "hey"}
)

_DESTRUCTIVE_HOTKEYS: frozenset[str] = frozenset({"delete", "del"})


def normalize_spoken_text(text: str) -> str:
    """Lowercase and strip punctuation/extra whitespace for command matching."""
    cleaned = _PUNCT_RE.sub(" ", (text or "").lower())
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def is_stop_command(text: str) -> bool:
    """Return True if the utterance is an emergency stop/cancel command."""
    norm = normalize_spoken_text(text)
    if not norm:
        return False
    if norm in config.STOP_KEYWORDS:
        return True

    tokens = norm.split()
    if len(tokens) <= 3:
        stop_tokens = {kw for kw in config.STOP_KEYWORDS if " " not in kw}
        if any(tok in stop_tokens for tok in tokens):
            non_stop = [tok for tok in tokens if tok not in stop_tokens]
            if all(tok in _POLITE_STOP_FILLERS for tok in non_stop):
                return True
    return False


def parse_yes_no(text: str) -> Optional[bool]:
    """Parse a spoken yes/no confirmation response.

    Returns ``True`` for clear confirmation, ``False`` for clear denial/cancel,
    and ``None`` if the response is ambiguous.
    """
    norm = normalize_spoken_text(text)
    if not norm:
        return None
    if norm in _YES_PHRASES:
        return True
    if norm in _NO_PHRASES or is_stop_command(norm):
        return False

    tokens = set(norm.split())
    has_yes = bool(tokens & {"yes", "yeah", "yep", "confirm", "proceed", "affirmative"})
    has_no = bool(tokens & {"no", "nope", "cancel", "stop", "abort", "dont", "don't", "deny"})

    if has_no and not has_yes:
        return False
    if has_yes and not has_no:
        return True
    return None


def _matches_risk_keyword(text: str) -> Optional[str]:
    """Return the matching high-risk keyword if found on a word boundary."""
    norm = normalize_spoken_text(text)
    if not norm:
        return None
    for kw in config.HIGH_RISK_KEYWORDS:
        pattern = r"\b" + re.escape(kw) + r"\b"
        if re.search(pattern, norm):
            return kw
    return None


def is_high_risk_action(
    action: Mapping[str, Any],
    element_map: Optional[Mapping[int, Any]] = None,
) -> tuple[bool, str]:
    """Determine whether an action requires explicit yes/no voice confirmation.

    Checks high-risk keywords (delete, remove, shutdown, restart, send) against
    the target UI element label, app name, destructive hotkeys, or shell-like
    typed text.
    """
    kind = str(action.get("action", "")).lower().strip()

    if kind == "click_id":
        el_id = action.get("id")
        if element_map is not None and el_id in element_map:
            el = element_map[el_id]
            el_name = getattr(el, "name", "")
            matched = _matches_risk_keyword(el_name)
            if matched:
                return True, f"Clicking '{el_name}' triggers '{matched}'"
        return False, ""

    if kind == "type_id":
        typed = str(action.get("text", ""))
        el_id = action.get("id")
        el_name = ""
        if element_map is not None and el_id in element_map:
            el_name = getattr(element_map[el_id], "name", "")

        # Block if typing a destructive system command or submitting into a risky control.
        if action.get("press_enter") and element_map is not None and el_id in element_map:
            matched_el = _matches_risk_keyword(el_name)
            if matched_el:
                return True, f"Submitting into '{el_name}' triggers '{matched_el}'"

        norm_typed = normalize_spoken_text(typed)
        dangerous_cmd_patterns = (
            r"\bshutdown\b",
            r"\brestart-computer\b",
            r"\bstop-computer\b",
            r"\breboot\b",
            r"\brm\s+rf\b",
            r"\bremove-item\b",
            r"\bdel\b",
            r"\berase\b",
            r"\bformat\b",
        )
        for pat in dangerous_cmd_patterns:
            if re.search(pat, norm_typed):
                return True, f"Typing potentially destructive command: '{typed[:60]}'"
        return False, ""

    if kind == "open_app":
        app_name = str(action.get("name", ""))
        matched = _matches_risk_keyword(app_name)
        if matched:
            return True, f"Opening '{app_name}' matches risky keyword '{matched}'"
        return False, ""

    if kind == "hotkey":
        keys = [str(k).lower().strip() for k in action.get("keys", [])]
        if any(k in _DESTRUCTIVE_HOTKEYS for k in keys):
            return True, f"Hotkey {'+'.join(keys)} deletes selected item(s)"
        return False, ""

    if kind == "open_url":
        url = str(action.get("url", ""))
        lower_url = url.lower()
        for kw in ("delete", "remove", "shutdown", "restart"):
            if f"/{kw}" in lower_url or f"action={kw}" in lower_url:
                return True, f"URL '{url[:60]}' appears destructive ('{kw}')"
        return False, ""

    return False, ""


class SafetyController:
    """Coordinates global emergency stop and destructive-action confirmation."""

    def __init__(
        self,
        hotkey: str = config.EMERGENCY_STOP_HOTKEY,
        on_stop: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.hotkey = hotkey.lower().strip()
        self.cancel_event = threading.Event()
        self._on_stop = on_stop
        self._listener = None
        self._lock = threading.Lock()
        self._last_stop_reason: str = ""

    @property
    def last_stop_reason(self) -> str:
        return self._last_stop_reason

    def is_cancelled(self) -> bool:
        """Return True if an emergency stop has been triggered."""
        return self.cancel_event.is_set()

    def trigger_stop(self, reason: str = "Emergency stop triggered") -> None:
        """Immediately signal cancellation across all running threads."""
        with self._lock:
            self._last_stop_reason = reason
            already_set = self.cancel_event.is_set()
            self.cancel_event.set()

        if not already_set:
            logger.warning("EMERGENCY STOP: %s", reason)
        if self._on_stop is not None:
            try:
                self._on_stop(reason)
            except Exception as exc:
                logger.debug("on_stop callback failed: %s", exc)

    def reset(self) -> None:
        """Clear the emergency stop flag before starting a new top-level command."""
        with self._lock:
            self.cancel_event.clear()
            self._last_stop_reason = ""

    def start_hotkey_listener(self) -> bool:
        """Start background Esc hotkey listener using pynput."""
        if self._listener is not None:
            return True
        try:
            from pynput import keyboard  # type: ignore[import-not-found]
        except ImportError as exc:
            logger.warning(
                "pynput not installed (%s); Esc global hotkey disabled. "
                "Overlay STOP button and voice 'stop'/'cancel' remain active.",
                exc,
            )
            return False

        target_key = getattr(keyboard.Key, self.hotkey, keyboard.Key.esc)

        def _on_press(key) -> None:
            try:
                if key == target_key:
                    self.trigger_stop(f"Hotkey '{self.hotkey.upper()}' pressed")
            except Exception:
                pass

        try:
            self._listener = keyboard.Listener(on_press=_on_press, daemon=True)
            self._listener.start()
            logger.info("Global emergency stop listener active (hotkey: %s).", self.hotkey.upper())
            return True
        except Exception as exc:
            logger.warning(
                "Could not start global hotkey listener (%s). "
                "Overlay STOP button and voice 'stop'/'cancel' remain active.",
                exc,
            )
            self._listener = None
            return False

    def stop_hotkey_listener(self) -> None:
        """Stop the background hotkey listener cleanly."""
        if self._listener is not None:
            try:
                self._listener.stop()
            except Exception:
                pass
            self._listener = None

    def request_confirmation(
        self,
        reason: str,
        action: Mapping[str, Any],
        listen_fn: Callable[[float], Optional[str]],
        status_callback: Optional[Callable[[str, str], None]] = None,
        timeout_seconds: float = config.CONFIRM_TIMEOUT_SECONDS,
        max_attempts: int = config.CONFIRM_MAX_ATTEMPTS,
    ) -> bool:
        """Ask the user for a yes/no voice confirmation before a high-risk action.

        Defaults safely to ``False`` (abort action) on cancel, timeout, or ambiguity.
        NO TTS is used: prompt is displayed on the overlay and console logs.
        """
        prompt_msg = f"CONFIRM? {reason} — Say YES or NO"
        logger.warning("SAFETY GATE: %s | Action=%s", prompt_msg, dict(action))
        if status_callback is not None:
            status_callback("Listening", f"Confirm: {reason[:42]}? Yes/No")

        deadline = time.monotonic() + timeout_seconds
        attempts = 0

        while attempts < max_attempts and not self.cancel_event.is_set():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break

            attempts += 1
            logger.info(
                "Waiting for voice confirmation (attempt %d/%d, %.0fs left)...",
                attempts,
                max_attempts,
                remaining,
            )
            response = listen_fn(remaining)
            if self.cancel_event.is_set():
                logger.info("Confirmation cancelled by emergency stop.")
                return False
            if response is None:
                continue

            logger.info("Confirmation response heard: %r", response)
            if is_stop_command(response):
                self.trigger_stop(f"Voice '{response}' during confirmation")
                return False

            decision = parse_yes_no(response)
            if decision is True:
                logger.info("High-risk action CONFIRMED by user.")
                return True
            if decision is False:
                logger.info("High-risk action DENIED by user.")
                return False

            logger.info("Ambiguous confirmation %r. Please say YES or NO.", response)
            if status_callback is not None:
                status_callback("Listening", "Unclear. Say YES or NO")

        logger.warning("High-risk action NOT confirmed (timeout/max attempts); aborting safely.")
        return False
