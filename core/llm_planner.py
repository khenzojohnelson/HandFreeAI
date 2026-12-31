"""Local LLM action planner using llama-cpp-python with strict JSON Schema output.

Adaptive RAM tiering (CPU-only, Q4_K_M GGUF):
- RAM >= 12 GB -> Qwen 2.5 7B Instruct (Q4_K_M)
- RAM <  12 GB -> Qwen 2.5 3B Instruct (Q4_K_M)

Enforces strict structured JSON output matching the HandFreeAI 8-action contract
via ``LlamaGrammar.from_json_schema(...)`` (with ``response_format`` fallback)
plus deterministic Python-side schema validation.

Degrades gracefully if the ``.gguf`` model is missing or ``llama-cpp-python``
is unavailable so the Fast Router continues working uninterrupted.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from pathlib import Path
from typing import Any, Optional, Sequence

import config
from core.screen_reader import ScreenSnapshot

logger = logging.getLogger("handfree.llm_planner")

# ---------------------------------------------------------------------------
# Strict JSON Schema matching the HandFreeAI action contract
# ---------------------------------------------------------------------------
ACTION_PLAN_JSON_SCHEMA: dict[str, Any] = {
    "type": "array",
    "minItems": 1,
    "maxItems": 4,
    "items": {
        "oneOf": [
            {
                "type": "object",
                "properties": {
                    "action": {"const": "open_url"},
                    "url": {"type": "string", "minLength": 1},
                },
                "required": ["action", "url"],
                "additionalProperties": False,
            },
            {
                "type": "object",
                "properties": {
                    "action": {"const": "play_youtube"},
                    "query": {"type": "string", "minLength": 1},
                    "latest": {"type": "boolean"},
                },
                "required": ["action", "query", "latest"],
                "additionalProperties": False,
            },
            {
                "type": "object",
                "properties": {
                    "action": {"const": "open_app"},
                    "name": {"type": "string", "minLength": 1},
                },
                "required": ["action", "name"],
                "additionalProperties": False,
            },
            {
                "type": "object",
                "properties": {
                    "action": {"const": "click_id"},
                    "id": {"type": "integer", "minimum": 1},
                },
                "required": ["action", "id"],
                "additionalProperties": False,
            },
            {
                "type": "object",
                "properties": {
                    "action": {"const": "type_id"},
                    "id": {"type": "integer", "minimum": 1},
                    "text": {"type": "string"},
                    "press_enter": {"type": "boolean"},
                },
                "required": ["action", "id", "text", "press_enter"],
                "additionalProperties": False,
            },
            {
                "type": "object",
                "properties": {
                    "action": {"const": "hotkey"},
                    "keys": {
                        "type": "array",
                        "minItems": 1,
                        "maxItems": 4,
                        "items": {"type": "string", "minLength": 1},
                    },
                },
                "required": ["action", "keys"],
                "additionalProperties": False,
            },
            {
                "type": "object",
                "properties": {
                    "action": {"const": "scroll"},
                    "direction": {"enum": ["up", "down", "left", "right"]},
                    "amount": {"type": "integer", "minimum": 1, "maximum": 20},
                },
                "required": ["action", "direction", "amount"],
                "additionalProperties": False,
            },
            {
                "type": "object",
                "properties": {
                    "action": {"const": "done"},
                    "message": {"type": "string"},
                },
                "required": ["action", "message"],
                "additionalProperties": False,
            },
        ]
    },
}

# Wrapper schema for response_format implementations that require a top-level object.
ACTION_PLAN_OBJECT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"actions": ACTION_PLAN_JSON_SCHEMA},
    "required": ["actions"],
    "additionalProperties": False,
}

_VALID_SCROLL_DIRECTIONS: frozenset[str] = frozenset({"up", "down", "left", "right"})
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)

SYSTEM_PROMPT = """You are HandFreeAI, an offline Windows UI automation agent helping users with hand disabilities control their laptop using voice.

You are inside an Observe -> Think -> Act loop.
On every step you receive:
1. The user's goal
2. The active window title
3. Short action history (last 3 actions and results)
4. Interactive UI elements (clickable/editable controls WITH numbered IDs)
5. Visible page text (read-only screen content WITHOUT IDs, for checking relevance and summarizing)

Respond ONLY with a JSON array of actions matching this exact schema:
- {"action": "open_url", "url": "https://..."}
- {"action": "play_youtube", "query": "latest bbc news", "latest": true}
- {"action": "open_app", "name": "notepad"}
- {"action": "click_id", "id": 3}
- {"action": "type_id", "id": 1, "text": "hello world", "press_enter": true}
- {"action": "hotkey", "keys": ["ctrl", "c"]}
- {"action": "scroll", "direction": "down", "amount": 5}
- {"action": "done", "message": "Short summary of what was completed"}

Rules:
- Return 1 action (or at most 2-3 tightly coupled actions like type_id + done only when certain the goal finishes immediately).
- Prefer returning 1 step at a time when the next UI element only appears after clicking or opening an app/URL.
- Use ONLY element IDs present in "Interactive UI elements". Never try to click_id or type_id text from "Visible page text".
- Always check "Visible page text" to verify whether the opened page matches the user's goal, and use it to summarize key points when requested.
- Check Recent action history carefully:
  - Do NOT repeat the exact same click_id if it already ran with no useful change.
  - Do NOT repeat the same open_url, play_youtube, or open_app that already succeeded in recent history.
  - After opening a search page, do NOT search Google again — inspect the visible page text and click a relevant result link or scroll down to read more.
- For opening a website directly, use open_url. For YouTube requests, use play_youtube (set latest=true if the user asks for latest/recent/newest/today).
- NEVER guess or invent article/sub-page URLs (for example, do NOT invent "https://bbc.com/usa-trade-war"). For searching news or topics, use "https://www.google.com/search?q=..." or open a known homepage and click a real link from "Interactive UI elements".
- Use exact canonical URLs for common Google apps: Google Docs is "https://docs.google.com/" (NOT "https://www.google.com/docs/").
- When the goal is accomplished (or clearly cannot proceed further), return [{"action": "done", "message": "..."}].
- Output strict JSON array only. No prose or explanations."""


def _validate_single_action(item: Any) -> dict[str, Any]:
    """Validate and normalize one action dict against the strict contract."""
    if not isinstance(item, dict):
        raise ValueError(f"Action must be a JSON object, got {type(item).__name__}.")

    kind = item.get("action")
    if not isinstance(kind, str):
        raise ValueError("Action object is missing string field 'action'.")
    kind = kind.strip()

    if kind == "open_url":
        url = item.get("url")
        if not isinstance(url, str) or not url.strip():
            raise ValueError("open_url requires non-empty string 'url'.")
        return {"action": "open_url", "url": url.strip()}

    if kind == "play_youtube":
        query = item.get("query")
        latest = item.get("latest", False)
        if not isinstance(query, str) or not query.strip():
            raise ValueError("play_youtube requires non-empty string 'query'.")
        if not isinstance(latest, bool):
            raise ValueError("play_youtube requires boolean 'latest'.")
        return {"action": "play_youtube", "query": query.strip(), "latest": latest}

    if kind == "open_app":
        name = item.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("open_app requires non-empty string 'name'.")
        return {"action": "open_app", "name": name.strip()}

    if kind == "click_id":
        el_id = item.get("id")
        if not isinstance(el_id, int) or isinstance(el_id, bool) or el_id < 1:
            raise ValueError("click_id requires integer 'id' >= 1.")
        return {"action": "click_id", "id": el_id}

    if kind == "type_id":
        el_id = item.get("id")
        text = item.get("text")
        press_enter = item.get("press_enter", False)
        if not isinstance(el_id, int) or isinstance(el_id, bool) or el_id < 1:
            raise ValueError("type_id requires integer 'id' >= 1.")
        if not isinstance(text, str):
            raise ValueError("type_id requires string 'text'.")
        if not isinstance(press_enter, bool):
            raise ValueError("type_id requires boolean 'press_enter'.")
        return {"action": "type_id", "id": el_id, "text": text, "press_enter": press_enter}

    if kind == "hotkey":
        keys = item.get("keys")
        if not isinstance(keys, list) or not keys:
            raise ValueError("hotkey requires non-empty list 'keys'.")
        clean_keys: list[str] = []
        for k in keys:
            if not isinstance(k, str) or not k.strip():
                raise ValueError("hotkey 'keys' entries must be non-empty strings.")
            clean_keys.append(k.strip().lower())
        return {"action": "hotkey", "keys": clean_keys}

    if kind == "scroll":
        direction = item.get("direction")
        amount = item.get("amount", 5)
        if not isinstance(direction, str) or direction.strip().lower() not in _VALID_SCROLL_DIRECTIONS:
            raise ValueError("scroll 'direction' must be one of up/down/left/right.")
        if not isinstance(amount, int) or isinstance(amount, bool) or amount < 1:
            raise ValueError("scroll 'amount' must be an integer >= 1.")
        return {
            "action": "scroll",
            "direction": direction.strip().lower(),
            "amount": min(amount, 20),
        }

    if kind == "done":
        message = item.get("message", "Done")
        if not isinstance(message, str):
            raise ValueError("done requires string 'message'.")
        return {"action": "done", "message": message.strip() or "Done"}

    raise ValueError(f"Unknown action type: '{kind}'.")


def parse_and_validate_plan(raw_output: str) -> list[dict[str, Any]]:
    """Parse raw LLM output text into a strictly validated list of action dicts."""
    text = (raw_output or "").strip()
    if not text:
        raise ValueError("LLM returned empty output.")

    fence_match = _JSON_FENCE_RE.search(text)
    if fence_match:
        text = fence_match.group(1).strip()

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        # Attempt minimal extraction of the outermost JSON array if stray text appeared.
        start = text.find("[")
        end = text.rfind("]")
        if start != -1 and end > start:
            parsed = json.loads(text[start : end + 1])
        else:
            raise ValueError(f"Invalid JSON from LLM: {exc}") from exc

    # Unwrap {"actions": [...]} if response_format fallback wrapped the array.
    if isinstance(parsed, dict) and isinstance(parsed.get("actions"), list):
        parsed = parsed["actions"]

    if not isinstance(parsed, list) or not parsed:
        raise ValueError("Action plan must be a non-empty JSON array.")

    return [_validate_single_action(entry) for entry in parsed]


def build_user_prompt(
    goal: str,
    snapshot: ScreenSnapshot,
    history: Sequence[str],
    iteration: int = 1,
) -> str:
    """Build the compact user prompt with goal, window, last 3 actions, interactive UI, and readable text."""
    recent_history = list(history)[-config.ACTION_HISTORY_LIMIT :]
    if recent_history:
        history_block = "\n".join(f"- {entry}" for entry in recent_history)
    else:
        history_block = "(none yet)"

    readable_block = (
        snapshot.readable_text.strip()
        if getattr(snapshot, "readable_text", "") and snapshot.readable_text.strip()
        else "(No visible read-only text found in the active window.)"
    )

    return (
        f"Iteration: {iteration}\n"
        f"User goal: {goal.strip()}\n"
        f"Active window: {snapshot.window_title}\n"
        f"Recent action history (last {config.ACTION_HISTORY_LIMIT} actions):\n"
        f"{history_block}\n\n"
        f"Interactive UI elements ({snapshot.element_count} total — clickable/editable, use IDs):\n"
        f"{snapshot.formatted_tree}\n\n"
        f"Visible page text (read-only — NO IDs; use to verify relevance & summarize):\n"
        f"{readable_block}\n\n"
        "Output the JSON action array now."
    )


class LLMPlanner:
    """Manages local Qwen 2.5 GGUF loading and schema-constrained planning."""

    def __init__(
        self,
        models_dir: Optional[Path] = None,
        ram_gb: Optional[float] = None,
        llm_instance=None,
    ) -> None:
        self.models_dir = Path(models_dir) if models_dir is not None else config.MODELS_DIR
        self.ram_gb = config.detect_system_ram_gb() if ram_gb is None else float(ram_gb)
        self.preferred_spec = config.select_model_spec(self.ram_gb)
        self.active_spec = self.preferred_spec
        self.model_path: Optional[Path] = None
        self.used_fallback_tier: bool = False

        self._llm = llm_instance
        self._grammar = None
        self._use_response_format_fallback: bool = False
        self._lock = threading.Lock()
        self.available: bool = llm_instance is not None
        self.unavailable_reason: str = ""

    @property
    def status_label(self) -> str:
        """Compact label suitable for the Tkinter floating overlay."""
        if self.available:
            return f"LLM: {self.active_spec.tier_name} Ready"
        return "LLM: Offline (Fast Router)"

    def initialize(self) -> bool:
        """Detect RAM tier, locate the GGUF file, and load llama-cpp-python safely.

        Never raises if the model file or library is missing.
        """
        if self._llm is not None:
            self.available = True
            self.unavailable_reason = ""
            return True

        model_path, resolved_spec, used_fallback = config.resolve_model_path(
            spec=self.preferred_spec,
            models_dir=self.models_dir,
            allow_fallback_tier=True,
        )
        self.model_path = model_path
        self.active_spec = resolved_spec
        self.used_fallback_tier = used_fallback

        logger.info(
            "Detected RAM: %.1f GB -> selected tier: %s (%s)",
            self.ram_gb,
            self.preferred_spec.tier_name,
            self.preferred_spec.filename,
        )

        if model_path is None:
            self.available = False
            self.unavailable_reason = (
                f"Model file not found in '{self.models_dir}'. "
                f"Expected '{self.preferred_spec.filename}' for {self.ram_gb:.1f} GB RAM. "
                "Fast Router mode remains active."
            )
            logger.warning("LLM disabled (graceful degradation): %s", self.unavailable_reason)
            return False

        if used_fallback:
            logger.warning(
                "Preferred model '%s' not found; using fallback '%s'.",
                self.preferred_spec.filename,
                model_path.name,
            )

        try:
            from llama_cpp import Llama, LlamaGrammar  # type: ignore[import-not-found]
        except ImportError as exc:
            self.available = False
            self.unavailable_reason = (
                f"llama-cpp-python is not installed ({exc}). Fast Router mode remains active."
            )
            logger.warning("LLM disabled (graceful degradation): %s", self.unavailable_reason)
            return False

        n_threads = config.get_llm_threads()
        logger.info(
            "Loading local LLM '%s' (cpu, n_ctx=%d, n_threads=%d, n_batch=%d)...",
            model_path.name,
            self.active_spec.n_ctx,
            n_threads,
            self.active_spec.n_batch,
        )
        try:
            self._llm = Llama(
                model_path=str(model_path),
                n_ctx=self.active_spec.n_ctx,
                n_batch=self.active_spec.n_batch,
                n_threads=n_threads,
                n_gpu_layers=config.LLM_N_GPU_LAYERS,
                verbose=False,
            )
        except Exception as exc:
            self.available = False
            self.unavailable_reason = f"Failed to load '{model_path.name}': {exc}"
            logger.error("LLM load error (graceful degradation): %s", self.unavailable_reason)
            return False

        # Compile strict GBNF grammar from the JSON schema for top-level action arrays.
        try:
            schema_str = json.dumps(ACTION_PLAN_JSON_SCHEMA)
            self._grammar = LlamaGrammar.from_json_schema(schema_str)
            self._use_response_format_fallback = False
            logger.info("Strict JSON schema grammar compiled successfully.")
        except Exception as exc:
            self._grammar = None
            self._use_response_format_fallback = True
            logger.warning(
                "LlamaGrammar.from_json_schema failed (%s); falling back to response_format JSON schema.",
                exc,
            )

        self.available = True
        self.unavailable_reason = ""
        logger.info("Local LLM ready: %s", self.active_spec.display_name)
        return True

    def plan(
        self,
        goal: str,
        snapshot: ScreenSnapshot,
        history: Sequence[str],
        iteration: int = 1,
        cancel_event: Optional[threading.Event] = None,
    ) -> list[dict[str, Any]]:
        """Run one Think step and return a strictly validated list of action dicts."""
        if not self.available or self._llm is None:
            raise RuntimeError(self.unavailable_reason or "Local LLM is not active.")
        if cancel_event is not None and cancel_event.is_set():
            return []

        user_prompt = build_user_prompt(goal, snapshot, history, iteration=iteration)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]

        start = time.perf_counter()
        raw_content = ""

        with self._lock:
            if cancel_event is not None and cancel_event.is_set():
                return []

            kwargs: dict[str, Any] = {
                "messages": messages,
                "temperature": config.LLM_TEMPERATURE,
                "top_p": config.LLM_TOP_P,
                "max_tokens": self.active_spec.max_tokens,
            }
            if self._grammar is not None:
                kwargs["grammar"] = self._grammar
            else:
                kwargs["response_format"] = {
                    "type": "json_object",
                    "schema": ACTION_PLAN_OBJECT_SCHEMA,
                }

            try:
                response = self._llm.create_chat_completion(**kwargs)
            except TypeError:
                # Older llama-cpp-python fallback if grammar kwarg isn't accepted in chat API.
                kwargs.pop("grammar", None)
                kwargs["response_format"] = {
                    "type": "json_object",
                    "schema": ACTION_PLAN_OBJECT_SCHEMA,
                }
                response = self._llm.create_chat_completion(**kwargs)

            raw_content = (
                response.get("choices", [{}])[0]
                .get("message", {})
                .get("content", "")
            )

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        if cancel_event is not None and cancel_event.is_set():
            logger.info("LLM response discarded because emergency stop fired.")
            return []

        logger.info("LLM plan [%.0f ms] raw: %s", elapsed_ms, raw_content.strip())
        actions = parse_and_validate_plan(raw_content)
        logger.info("LLM plan validated (%d action(s)): %s", len(actions), actions)
        return actions
