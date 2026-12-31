"""Windows UI Automation screen reader (100% UIA — NO OCR, NO VLM).

Extracts the active foreground window's UI Tree into a concise, numbered list
of interactive, visible, enabled, named controls:
  [1] Button: "Search"
  [2] Edit: "URL"
  ...
"""

from __future__ import annotations

import logging
import sys
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Optional

import config

logger = logging.getLogger("handfree.screen_reader")


@dataclass
class UIElement:
    """Single filtered interactive control from the Windows UI Automation Tree."""

    id: int
    control_type: str
    name: str
    automation_id: str = ""
    rect: tuple[int, int, int, int] = (0, 0, 0, 0)
    runtime_id: Optional[tuple[int, ...]] = None
    control: Any = field(default=None, repr=False, compare=False)

    @property
    def short_type(self) -> str:
        """Compact label matching the prompt contract (e.g., ButtonControl -> Button)."""
        if self.control_type.endswith("Control"):
            return self.control_type[: -len("Control")]
        return self.control_type

    def center(self) -> tuple[int, int]:
        """Return bounding-box center ``(x, y)`` for fallback coordinate clicks."""
        left, top, right, bottom = self.rect
        return (int((left + right) / 2), int((top + bottom) / 2))

    def to_prompt_line(self) -> str:
        """Format element concisely for the local LLM prompt."""
        clean_name = " ".join(self.name.split())
        if len(clean_name) > 80:
            clean_name = clean_name[:77] + "..."
        escaped = clean_name.replace('"', '\\"')
        return f'[{self.id}] {self.short_type}: "{escaped}"'


@dataclass
class ScreenSnapshot:
    """Snapshot of the active window's UI Tree for one Observe step.

    Keeps clickable/editable controls strictly separated from read-only visible
    page text so both can be passed cleanly to the LLM planner.
    """

    window_title: str
    process_id: int
    elements: list[UIElement]
    element_map: dict[int, UIElement]
    formatted_tree: str
    readable_text: str = ""
    readable_snippet_count: int = 0
    error: Optional[str] = None

    @property
    def element_count(self) -> int:
        return len(self.elements)


def is_element_valid(
    is_offscreen: bool,
    is_enabled: bool,
    name: Optional[str],
    control_type_name: Optional[str],
    allowed_types: frozenset[str] = config.ALLOWED_CONTROL_TYPES,
) -> bool:
    """Strict UI Automation filter required by HandFreeAI.

    Keeps ONLY elements where:
      - ``IsOffscreen == False``
      - ``IsEnabled == True``
      - ``Name.strip() != ""``
      - ``ControlTypeName`` is in the interactive allow-list
    """
    if is_offscreen is not False:
        return False
    if is_enabled is not True:
        return False
    if not name or not name.strip():
        return False
    if not control_type_name or control_type_name not in allowed_types:
        return False
    return True


def is_readable_text_valid(
    is_offscreen: bool,
    text: Optional[str],
    control_type_name: Optional[str],
    readable_types: frozenset[str] = config.READABLE_CONTROL_TYPES,
    min_len: int = config.UI_MIN_READABLE_TEXT_LEN,
) -> bool:
    """Filter for visible, read-only screen text (kept separate from interactive IDs).

    Keeps ONLY elements where:
      - ``IsOffscreen == False``
      - ``ControlTypeName`` is in ``READABLE_CONTROL_TYPES`` (e.g. ``TextControl``)
      - Cleaned text has length >= ``min_len``
    """
    if is_offscreen is not False:
        return False
    if not control_type_name or control_type_name not in readable_types:
        return False
    if not text:
        return False
    cleaned = " ".join(text.split())
    return len(cleaned) >= min_len


def format_readable_text(
    snippets: list[str],
    max_chars: int = config.UI_MAX_READABLE_CHARS,
) -> str:
    """Render deduplicated visible page text within ``max_chars``."""
    if not snippets:
        return "(No visible read-only text found in the active window.)"

    lines: list[str] = []
    seen: set[str] = set()
    total_chars = 0

    for raw in snippets:
        clean = " ".join(raw.split())
        if not clean:
            continue
        key = clean.lower()
        if key in seen:
            continue
        seen.add(key)

        projected = total_chars + len(clean) + 1
        if projected > max_chars:
            if not lines:
                lines.append(clean[: max(0, max_chars - 3)] + "...")
            else:
                remaining = len(snippets) - len(lines)
                lines.append(f"... ({remaining} more text block(s) omitted)")
            break
        lines.append(clean)
        total_chars = projected

    if not lines:
        return "(No visible read-only text found in the active window.)"
    return "\n".join(lines)


def format_elements(
    elements: list[UIElement],
    max_chars: int = config.UI_MAX_PROMPT_CHARS,
) -> str:
    """Render numbered elements into a compact prompt block within ``max_chars``."""
    if not elements:
        return "(No interactive UI elements found in the active window.)"

    lines: list[str] = []
    total_chars = 0
    for el in elements:
        line = el.to_prompt_line()
        projected = total_chars + len(line) + 1
        if projected > max_chars and lines:
            remaining = len(elements) - len(lines)
            lines.append(f"... ({remaining} more elements omitted)")
            break
        lines.append(line)
        total_chars = projected
    return "\n".join(lines)


class ScreenReader:
    """Extracts filtered UI Automation trees from the active Windows foreground window."""

    def __init__(
        self,
        max_depth: int = config.UI_MAX_DEPTH,
        max_elements: int = config.UI_MAX_ELEMENTS,
        max_prompt_chars: int = config.UI_MAX_PROMPT_CHARS,
        max_readable_snippets: int = config.UI_MAX_READABLE_SNIPPETS,
        max_readable_chars: int = config.UI_MAX_READABLE_CHARS,
        skip_window_titles: Optional[set[str]] = None,
    ) -> None:
        self.max_depth = max_depth
        self.max_elements = max_elements
        self.max_prompt_chars = max_prompt_chars
        self.max_readable_snippets = max_readable_snippets
        self.max_readable_chars = max_readable_chars
        self.skip_window_titles = skip_window_titles or {config.OVERLAY_TITLE}
        self._last_good_window: Any = None

    def _safe_read_control_props(self, ctrl: Any) -> Optional[dict[str, Any]]:
        """Safely query UIA properties and classify as interactive or readable text."""
        try:
            is_offscreen = bool(ctrl.IsOffscreen)
            if is_offscreen:
                return None

            is_enabled = bool(ctrl.IsEnabled)
            name = (ctrl.Name or "").strip()
            control_type = ctrl.ControlTypeName or ""

            is_interactive = is_element_valid(is_offscreen, is_enabled, name, control_type)
            is_readable = False
            if not is_interactive:
                is_readable = is_readable_text_valid(is_offscreen, name, control_type)
                if not is_readable:
                    return None

            if is_interactive:
                rect_obj = ctrl.BoundingRectangle
                rect = (
                    int(rect_obj.left),
                    int(rect_obj.top),
                    int(rect_obj.right),
                    int(rect_obj.bottom),
                )
                # Ignore degenerate 0x0 controls even if UIA claims they are onscreen.
                if rect[2] <= rect[0] or rect[3] <= rect[1]:
                    return None
            else:
                rect = (0, 0, 0, 0)

            automation_id = ""
            if is_interactive:
                try:
                    automation_id = str(ctrl.AutomationId or "")
                except Exception:
                    pass

            runtime_id: Optional[tuple[int, ...]] = None
            try:
                raw_rid = ctrl.GetRuntimeId()
                if raw_rid:
                    runtime_id = tuple(int(x) for x in raw_rid)
            except Exception:
                pass

            return {
                "kind": "interactive" if is_interactive else "readable",
                "control_type": control_type,
                "name": name,
                "automation_id": automation_id,
                "rect": rect,
                "runtime_id": runtime_id,
            }
        except Exception:
            return None

    def _extract_from_root(
        self, root_control: Any
    ) -> tuple[list[UIElement], dict[int, UIElement], list[str]]:
        """Single BFS traversal extracting interactive controls and readable text separately."""
        elements: list[UIElement] = []
        element_map: dict[int, UIElement] = {}
        readable_snippets: list[str] = []
        seen_runtime_ids: set[tuple[int, ...]] = set()
        seen_text_keys: set[str] = set()
        queue: deque[tuple[Any, int]] = deque([(root_control, 0)])
        next_id = 1

        while queue and (
            len(elements) < self.max_elements
            or len(readable_snippets) < self.max_readable_snippets
        ):
            ctrl, depth = queue.popleft()
            if depth > self.max_depth:
                continue

            # Evaluate the control itself (skipping depth 0 window container).
            if depth > 0:
                props = self._safe_read_control_props(ctrl)
                if props is not None:
                    rid = props["runtime_id"]
                    if rid is not None:
                        if rid in seen_runtime_ids:
                            continue
                        seen_runtime_ids.add(rid)

                    if props["kind"] == "interactive" and len(elements) < self.max_elements:
                        element = UIElement(
                            id=next_id,
                            control_type=props["control_type"],
                            name=props["name"],
                            automation_id=props["automation_id"],
                            rect=props["rect"],
                            runtime_id=rid,
                            control=ctrl,
                        )
                        elements.append(element)
                        element_map[next_id] = element
                        next_id += 1
                    elif (
                        props["kind"] == "readable"
                        and len(readable_snippets) < self.max_readable_snippets
                    ):
                        clean_text = " ".join(props["name"].split())
                        text_key = clean_text.lower()
                        if text_key not in seen_text_keys:
                            seen_text_keys.add(text_key)
                            readable_snippets.append(clean_text)

            if depth == self.max_depth:
                continue
            if (
                len(elements) >= self.max_elements
                and len(readable_snippets) >= self.max_readable_snippets
            ):
                continue

            try:
                child = ctrl.GetFirstChildControl()
                while child is not None:
                    queue.append((child, depth + 1))
                    child = child.GetNextSiblingControl()
            except Exception:
                continue

        return elements, element_map, readable_snippets

    def _select_target_window(self, auto: Any) -> Any:
        """Pick the active foreground window, skipping HandFreeAI's own floating overlay."""
        fg = auto.GetForegroundControl()
        if fg is not None:
            try:
                title = (fg.Name or "").strip()
            except Exception:
                title = ""
            if title not in self.skip_window_titles:
                self._last_good_window = fg
                return fg

        # If the user clicked the overlay (e.g., to interact briefly), reuse the last window
        # or find the top-most visible non-overlay application window.
        if self._last_good_window is not None:
            try:
                if self._last_good_window.Exists(0, 0):
                    return self._last_good_window
            except Exception:
                pass

        try:
            desktop = auto.GetRootControl()
            child = desktop.GetFirstChildControl()
            while child is not None:
                try:
                    title = (child.Name or "").strip()
                    if title and title not in self.skip_window_titles and not child.IsOffscreen:
                        return child
                except Exception:
                    pass
                child = child.GetNextSiblingControl()
        except Exception:
            pass
        return fg

    def read_active_window(self) -> ScreenSnapshot:
        """Scan the active foreground window and return a filtered ``ScreenSnapshot``."""
        if sys.platform != "win32":
            msg = "Windows UI Automation requires Windows (win32)."
            logger.debug("ScreenReader: %s", msg)
            return ScreenSnapshot(
                window_title="(non-Windows environment)",
                process_id=0,
                elements=[],
                element_map={},
                formatted_tree=f"({msg})",
                error=msg,
            )

        try:
            import uiautomation as auto  # type: ignore[import-not-found]
        except ImportError as exc:
            msg = f"uiautomation package not installed: {exc}"
            logger.error("ScreenReader: %s", msg)
            return ScreenSnapshot(
                window_title="(unavailable)",
                process_id=0,
                elements=[],
                element_map={},
                formatted_tree=f"({msg})",
                error=msg,
            )

        # Initialize COM for this worker thread (mandatory for uiautomation in threads).
        with auto.UIAutomationInitializerInThread():
            try:
                window = self._select_target_window(auto)
                if window is None:
                    return ScreenSnapshot(
                        window_title="(no active window)",
                        process_id=0,
                        elements=[],
                        element_map={},
                        formatted_tree="(No active window detected.)",
                        error="No active window detected.",
                    )

                title = (window.Name or "(untitled)").strip()
                pid = int(getattr(window, "ProcessId", 0) or 0)
                elements, element_map, readable_snippets = self._extract_from_root(window)
                formatted = format_elements(elements, max_chars=self.max_prompt_chars)
                readable_text = format_readable_text(
                    readable_snippets, max_chars=self.max_readable_chars
                )
                logger.info(
                    "UI Tree: window=%r (pid=%d) | interactive_elements=%d | readable_texts=%d",
                    title,
                    pid,
                    len(elements),
                    len(readable_snippets),
                )
                return ScreenSnapshot(
                    window_title=title,
                    process_id=pid,
                    elements=elements,
                    element_map=element_map,
                    formatted_tree=formatted,
                    readable_text=readable_text,
                    readable_snippet_count=len(readable_snippets),
                )
            except Exception as exc:
                msg = f"UI Automation scan failed: {exc}"
                logger.error("ScreenReader: %s", msg)
                return ScreenSnapshot(
                    window_title="(error)",
                    process_id=0,
                    elements=[],
                    element_map={},
                    formatted_tree=f"({msg})",
                    error=msg,
                )
