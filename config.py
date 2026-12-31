"""Central configuration for HandFreeAI.

Handles path resolution (source vs. PyInstaller frozen executable),
adaptive RAM-based LLM tiering, STT/VAD thresholds, hotkeys, safety
keywords, and UI overlay settings.
"""

from __future__ import annotations

import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

try:
    import psutil
except ImportError:  # pragma: no cover - graceful fallback if psutil is missing
    psutil = None  # type: ignore[assignment]


APP_NAME = "HandFreeAI"
APP_VERSION = "1.0.0"


def get_app_root() -> Path:
    """Return the directory containing the executable (frozen) or project root (source).

    Models live in ``<app_root>/models/`` and are intentionally NOT bundled
    inside the PyInstaller executable.
    """
    if getattr(sys, "frozen", False):
        return Path(os.path.dirname(sys.executable)).resolve()
    return Path(__file__).resolve().parent


APP_ROOT: Path = get_app_root()
MODELS_DIR: Path = APP_ROOT / "models"


# ---------------------------------------------------------------------------
# Adaptive RAM-based LLM Tiering (CPU-only, Q4_K_M GGUF)
# ---------------------------------------------------------------------------
RAM_TIER_THRESHOLD_GB: float = 12.0


@dataclass(frozen=True)
class ModelSpec:
    """Metadata and CPU tuning defaults for a local GGUF model tier."""

    tier_name: str
    display_name: str
    filename: str
    min_ram_gb: float
    n_ctx: int
    n_batch: int
    max_tokens: int


MODEL_7B = ModelSpec(
    tier_name="7B",
    display_name="Qwen 2.5 7B Instruct (Q4_K_M)",
    filename="qwen2.5-7b-instruct-q4_k_m.gguf",
    min_ram_gb=RAM_TIER_THRESHOLD_GB,
    n_ctx=4096,
    n_batch=256,
    max_tokens=320,
)

MODEL_3B = ModelSpec(
    tier_name="3B",
    display_name="Qwen 2.5 3B Instruct (Q4_K_M)",
    filename="qwen2.5-3b-instruct-q4_k_m.gguf",
    min_ram_gb=0.0,
    n_ctx=3072,
    n_batch=256,
    max_tokens=256,
)


def detect_system_ram_gb() -> float:
    """Return total physical system RAM in GiB using psutil."""
    if psutil is not None:
        return psutil.virtual_memory().total / (1024 ** 3)

    # Linux/POSIX fallback if psutil is unavailable in a minimal test environment.
    if hasattr(os, "sysconf"):
        try:
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            if pages > 0 and page_size > 0:
                return (pages * page_size) / (1024 ** 3)
        except (OSError, ValueError):
            pass
    return 8.0


def select_model_spec(ram_gb: Optional[float] = None) -> ModelSpec:
    """Choose the Qwen 2.5 GGUF tier based on available system RAM.

    - RAM >= 12 GB -> Qwen 2.5 7B Instruct (Q4_K_M)
    - RAM <  12 GB -> Qwen 2.5 3B Instruct (Q4_K_M)
    """
    total_ram = detect_system_ram_gb() if ram_gb is None else float(ram_gb)
    if total_ram >= RAM_TIER_THRESHOLD_GB:
        return MODEL_7B
    return MODEL_3B


def resolve_model_path(
    spec: Optional[ModelSpec] = None,
    models_dir: Optional[Path] = None,
    allow_fallback_tier: bool = True,
) -> tuple[Optional[Path], ModelSpec, bool]:
    """Locate the GGUF file on disk relative to ``models_dir``.

    Returns ``(model_path, active_spec, used_fallback)``.
    If no suitable ``.gguf`` file exists, ``model_path`` is ``None`` and the app
    degrades gracefully to Fast Router mode.
    """
    target_dir = Path(models_dir) if models_dir is not None else MODELS_DIR
    preferred = spec if spec is not None else select_model_spec()

    env_override = os.environ.get("HANDFREE_MODEL_PATH", "").strip()
    if env_override:
        override_path = Path(env_override).expanduser().resolve()
        if override_path.is_file():
            return override_path, preferred, False

    preferred_path = target_dir / preferred.filename
    if preferred_path.is_file():
        return preferred_path, preferred, False

    if allow_fallback_tier:
        alternate = MODEL_3B if preferred.tier_name == "7B" else MODEL_7B
        alternate_path = target_dir / alternate.filename
        if alternate_path.is_file():
            return alternate_path, alternate, True

        # Check for case-insensitive matches or variant Q4_K_M naming in models/.
        if target_dir.is_dir():
            ggufs = sorted(target_dir.glob("*.gguf"))
            for candidate in ggufs:
                lower = candidate.name.lower()
                if "qwen" in lower and f"{preferred.tier_name.lower()}" in lower:
                    return candidate, preferred, True
            for candidate in ggufs:
                lower = candidate.name.lower()
                if "qwen" in lower:
                    matched_spec = MODEL_7B if "7b" in lower else MODEL_3B
                    return candidate, matched_spec, True

    return None, preferred, False


def get_llm_threads() -> int:
    """Choose a CPU thread count that keeps Windows UI responsive."""
    cpu_count = os.cpu_count() or 4
    return max(1, cpu_count - 1)


LLM_N_GPU_LAYERS: int = 0  # Strictly CPU-only target hardware
LLM_TEMPERATURE: float = 0.0  # Deterministic JSON action planning
LLM_TOP_P: float = 0.9
ACTION_HISTORY_LIMIT: int = 3  # Last 3 actions passed to the LLM per iteration
AGENT_STEP_SETTLE_SECONDS: float = 0.35  # Pause for UI tree to update after an action


# ---------------------------------------------------------------------------
# Audio & Offline STT (Silero VAD + faster-whisper)
# ---------------------------------------------------------------------------
AUDIO_SAMPLE_RATE: int = 16000
AUDIO_CHANNELS: int = 1
AUDIO_DTYPE: str = "float32"

# Silero VAD requires 512 samples per chunk at 16 kHz (32 ms per chunk).
VAD_CHUNK_SAMPLES: int = 512
VAD_THRESHOLD: float = 0.35
VAD_MIN_SPEECH_MS: int = 250
VAD_SILENCE_MS: int = 2500
VAD_PRE_SPEECH_MS: int = 300
VAD_MAX_UTTERANCE_SECONDS: float = 30.0
SILERO_VAD_ONNX_PATH: Path = MODELS_DIR / "silero_vad.onnx"

WHISPER_MODEL_SIZE: str = "small"
WHISPER_COMPUTE_TYPE: str = "int8"
WHISPER_LANGUAGE: str = "en"
WHISPER_BEAM_SIZE: int = 1
WHISPER_CACHE_DIR: Path = MODELS_DIR / "whisper"


# ---------------------------------------------------------------------------
# Screen Reader (Windows UI Automation — NO OCR, NO VLM)
# ---------------------------------------------------------------------------
ALLOWED_CONTROL_TYPES: frozenset[str] = frozenset(
    {
        "ButtonControl",
        "TabItemControl",
        "MenuItemControl",
        "HyperlinkControl",
        "EditControl",
        "ListItemControl",
        "CheckBoxControl",
        "ComboBoxControl",
    }
)
UI_MAX_DEPTH: int = 15
UI_MAX_ELEMENTS: int = 200
UI_MAX_PROMPT_CHARS: int = 6000

# Read-only visible text extracted separately from interactive elements
# (still 100% UI Automation — NO OCR, NO VLM) so the LLM can verify relevance
# and summarize content on screen.
READABLE_CONTROL_TYPES: frozenset[str] = frozenset(
    {
        "TextControl",
        "DocumentControl",
    }
)
UI_MAX_READABLE_SNIPPETS: int = 80
UI_MAX_READABLE_CHARS: int = 3000
UI_MIN_READABLE_TEXT_LEN: int = 3


# ---------------------------------------------------------------------------
# Safety, Hotkeys & Confirmation
# ---------------------------------------------------------------------------
EMERGENCY_STOP_HOTKEY: str = "esc"
STOP_KEYWORDS: frozenset[str] = frozenset(
    {"stop", "cancel", "emergency stop", "abort", "halt"}
)
HIGH_RISK_KEYWORDS: tuple[str, ...] = (
    "delete",
    "remove",
    "shutdown",
    "shut down",
    "restart",
    "reboot",
    "send",
)
CONFIRM_TIMEOUT_SECONDS: float = 12.0
CONFIRM_MAX_ATTEMPTS: int = 3


# ---------------------------------------------------------------------------
# Floating Tkinter Overlay Settings
# ---------------------------------------------------------------------------
OVERLAY_TITLE: str = "HandFreeAI Status"
OVERLAY_CORNER: str = "bottom-right"  # bottom-right, bottom-left, top-right, top-left
OVERLAY_MARGIN_X: int = 20
OVERLAY_MARGIN_Y: int = 56
OVERLAY_POLL_MS: int = 50
OVERLAY_ALPHA: float = 0.94

OVERLAY_STATUS_COLORS: dict[str, tuple[str, str]] = {
    # status: (dot_color, label_color)
    "Idle": ("#22c55e", "#e2e8f0"),
    "Listening": ("#38bdf8", "#e0f2fe"),
    "Thinking": ("#f59e0b", "#fef3c7"),
    "Executing": ("#a855f7", "#f3e8ff"),
    "Error": ("#ef4444", "#fee2e2"),
}


# ---------------------------------------------------------------------------
# Logging Setup
# ---------------------------------------------------------------------------
LOG_FORMAT: str = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
LOG_DATE_FORMAT: str = "%H:%M:%S"


def configure_logging(level: int = logging.INFO) -> None:
    """Configure consistent console logging for all pipeline stages."""
    root_logger = logging.getLogger()
    if root_logger.handlers:
        root_logger.setLevel(level)
        return

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=LOG_DATE_FORMAT))
    root_logger.setLevel(level)
    root_logger.addHandler(handler)
