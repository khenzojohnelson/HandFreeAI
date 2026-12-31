"""Minimal floating Tkinter status pill for HandFreeAI.

Design goals:
- Always-on-top corner pill displaying: Idle, Listening, Thinking, Executing, Error
- Prominent emergency STOP button wired directly to ``on_stop``
- Strict non-blocking cross-thread updates via ``queue.Queue`` + ``root.after``
- Draggable by grabbing the status text area
- Graceful fallback ``ConsoleOverlay`` if Tkinter or a display is unavailable
"""

from __future__ import annotations

import logging
import queue
import threading
from typing import Callable, Optional

import config

logger = logging.getLogger("handfree.overlay")

VALID_STATUSES: frozenset[str] = frozenset(config.OVERLAY_STATUS_COLORS.keys())


class ConsoleOverlay:
    """Fallback status reporter used in ``--no-overlay`` or headless environments."""

    def __init__(self, on_stop: Optional[Callable[[], None]] = None) -> None:
        self.on_stop = on_stop
        self.status: str = "Idle"
        self.detail: str = ""
        self._stop_event = threading.Event()

    def set_status(self, status: str, detail: str = "") -> None:
        normalized = status if status in VALID_STATUSES else "Error"
        self.status = normalized
        self.detail = detail
        if detail:
            logger.info("STATUS [%s]: %s", normalized, detail)
        else:
            logger.info("STATUS [%s]", normalized)

    def run(self, on_ready: Optional[Callable[[], None]] = None) -> None:
        if on_ready is not None:
            on_ready()
        try:
            while not self._stop_event.wait(0.25):
                pass
        except KeyboardInterrupt:
            if self.on_stop is not None:
                self.on_stop()

    def close(self) -> None:
        self._stop_event.set()


class StatusOverlay:
    """Always-on-top floating pill widget built with standard-library tkinter."""

    def __init__(
        self,
        on_stop: Optional[Callable[[], None]] = None,
        on_close: Optional[Callable[[], None]] = None,
        corner: str = config.OVERLAY_CORNER,
        title: str = config.OVERLAY_TITLE,
    ) -> None:
        self.on_stop = on_stop
        self.on_close = on_close
        self.corner = corner
        self.title = title

        self._queue: queue.Queue[tuple[str, str, str]] = queue.Queue()
        self._root = None
        self._dot_canvas = None
        self._dot_id = None
        self._status_label = None
        self._detail_label = None
        self._drag_origin: tuple[int, int] = (0, 0)
        self._closed = False
        self.status: str = "Idle"
        self.detail: str = "Starting..."

    # ------------------------------------------------------------------
    # Thread-safe public API (safe to call from any background thread)
    # ------------------------------------------------------------------
    def set_status(self, status: str, detail: str = "") -> None:
        """Enqueue a UI status update without touching Tk from worker threads."""
        normalized = status if status in VALID_STATUSES else "Error"
        self.status = normalized
        self.detail = detail
        self._queue.put(("status", normalized, detail))

    def close(self) -> None:
        """Request clean shutdown of the Tkinter event loop from any thread."""
        self._closed = True
        self._queue.put(("close", "", ""))

    # ------------------------------------------------------------------
    # Main-thread Tkinter lifecycle
    # ------------------------------------------------------------------
    def run(self, on_ready: Optional[Callable[[], None]] = None) -> None:
        """Create the overlay window and enter Tkinter's ``mainloop()``."""
        try:
            import tkinter as tk
        except ImportError as exc:
            logger.warning("tkinter unavailable (%s); using console status mode.", exc)
            fallback = ConsoleOverlay(on_stop=self.on_stop)
            fallback.run(on_ready=on_ready)
            return

        try:
            root = tk.Tk()
        except Exception as exc:
            logger.warning("Could not open Tkinter display (%s); using console status mode.", exc)
            fallback = ConsoleOverlay(on_stop=self.on_stop)
            fallback.run(on_ready=on_ready)
            return

        self._root = root
        root.title(self.title)
        root.overrideredirect(True)
        root.attributes("-topmost", True)
        try:
            root.attributes("-alpha", config.OVERLAY_ALPHA)
        except tk.TclError:
            pass

        bg = "#0f172a"
        border = "#334155"
        root.configure(bg=border)

        frame = tk.Frame(root, bg=bg, padx=10, pady=8)
        frame.pack(padx=1, pady=1, fill="both", expand=True)

        # Left status dot indicator.
        dot_canvas = tk.Canvas(
            frame,
            width=14,
            height=14,
            bg=bg,
            highlightthickness=0,
            bd=0,
        )
        dot_id = dot_canvas.create_oval(2, 2, 12, 12, fill="#22c55e", outline="")
        dot_canvas.pack(side="left", padx=(0, 8))

        # Middle status + concise detail stack.
        text_frame = tk.Frame(frame, bg=bg)
        text_frame.pack(side="left", fill="x", expand=True, padx=(0, 10))

        status_label = tk.Label(
            text_frame,
            text="Idle",
            fg="#e2e8f0",
            bg=bg,
            font=("Segoe UI", 10, "bold"),
            anchor="w",
        )
        status_label.pack(fill="x", anchor="w")

        detail_label = tk.Label(
            text_frame,
            text="Ready",
            fg="#94a3b8",
            bg=bg,
            font=("Segoe UI", 8),
            anchor="w",
            width=30,
        )
        detail_label.pack(fill="x", anchor="w")

        # Right high-contrast emergency STOP button.
        stop_btn = tk.Button(
            frame,
            text="STOP",
            command=self._handle_stop_click,
            bg="#dc2626",
            activebackground="#b91c1c",
            fg="#ffffff",
            activeforeground="#ffffff",
            relief="flat",
            bd=0,
            padx=12,
            pady=4,
            font=("Segoe UI", 9, "bold"),
            cursor="hand2",
        )
        stop_btn.pack(side="right")

        # Allow dragging the pill by grabbing the background/text labels.
        for widget in (frame, dot_canvas, text_frame, status_label, detail_label):
            widget.bind("<ButtonPress-1>", self._on_drag_start)
            widget.bind("<B1-Motion>", self._on_drag_motion)

        # Allow right-click context quit if user wants to close the app cleanly.
        menu = tk.Menu(root, tearoff=0)
        menu.add_command(label="Emergency Stop", command=self._handle_stop_click)
        menu.add_separator()
        menu.add_command(label="Exit HandFreeAI", command=self._handle_exit_click)
        for widget in (frame, status_label, detail_label):
            widget.bind("<Button-3>", lambda evt: menu.tk_popup(evt.x_root, evt.y_root))

        self._dot_canvas = dot_canvas
        self._dot_id = dot_id
        self._status_label = status_label
        self._detail_label = detail_label

        root.update_idletasks()
        self._position_in_corner()

        if on_ready is not None:
            root.after(10, on_ready)
        root.after(config.OVERLAY_POLL_MS, self._drain_queue)

        try:
            root.mainloop()
        finally:
            self._closed = True
            self._root = None

    def _position_in_corner(self) -> None:
        if self._root is None:
            return
        win_w = max(290, self._root.winfo_reqwidth())
        win_h = max(50, self._root.winfo_reqheight())
        screen_w = self._root.winfo_screenwidth()
        screen_h = self._root.winfo_screenheight()

        if "left" in self.corner:
            x = config.OVERLAY_MARGIN_X
        else:
            x = max(0, screen_w - win_w - config.OVERLAY_MARGIN_X)

        if "top" in self.corner:
            y = config.OVERLAY_MARGIN_Y
        else:
            y = max(0, screen_h - win_h - config.OVERLAY_MARGIN_Y)

        self._root.geometry(f"{win_w}x{win_h}+{x}+{y}")

    def _on_drag_start(self, event) -> None:
        self._drag_origin = (event.x_root, event.y_root)

    def _on_drag_motion(self, event) -> None:
        if self._root is None:
            return
        dx = event.x_root - self._drag_origin[0]
        dy = event.y_root - self._drag_origin[1]
        self._drag_origin = (event.x_root, event.y_root)
        x = self._root.winfo_x() + dx
        y = self._root.winfo_y() + dy
        self._root.geometry(f"+{x}+{y}")

    def _handle_stop_click(self) -> None:
        logger.warning("Overlay STOP button clicked.")
        self._apply_status("Error", "STOP triggered")
        if self.on_stop is not None:
            self.on_stop()

    def _handle_exit_click(self) -> None:
        if self.on_close is not None:
            self.on_close()
        if self._root is not None:
            self._root.destroy()

    def _apply_status(self, status: str, detail: str) -> None:
        if self._root is None:
            return
        dot_color, text_color = config.OVERLAY_STATUS_COLORS.get(
            status, config.OVERLAY_STATUS_COLORS["Error"]
        )
        if self._dot_canvas is not None and self._dot_id is not None:
            self._dot_canvas.itemconfig(self._dot_id, fill=dot_color)
        if self._status_label is not None:
            self._status_label.config(text=status, fg=text_color)
        if self._detail_label is not None:
            clipped = detail if len(detail) <= 38 else detail[:35] + "..."
            self._detail_label.config(text=clipped)

    def _drain_queue(self) -> None:
        if self._root is None:
            return
        try:
            while True:
                msg_type, status, detail = self._queue.get_nowait()
                if msg_type == "close":
                    self._root.destroy()
                    return
                if msg_type == "status":
                    self._apply_status(status, detail)
        except queue.Empty:
            pass

        if not self._closed:
            self._root.after(config.OVERLAY_POLL_MS, self._drain_queue)
