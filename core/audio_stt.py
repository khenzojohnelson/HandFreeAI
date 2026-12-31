"""Offline microphone capture, Silero VAD, and faster-whisper STT.

Hardware target: CPU-only Windows laptop (8-16 GB RAM).
Uses:
- sounddevice + numpy for 16 kHz mono float32 capture
- Silero VAD (512-sample frames = 32 ms) so we record ONLY when the user speaks
- faster-whisper (small model, compute_type="int8", default language="en")

Strictly NO TTS and NO OCR dependencies.
"""

from __future__ import annotations

import collections
import logging
import queue
import threading
import time
from pathlib import Path
from typing import Callable, Optional

try:
    import numpy as np
except ImportError:  # pragma: no cover - graceful degradation if numpy not yet installed
    np = None  # type: ignore[assignment]

import config

logger = logging.getLogger("handfree.audio_stt")


class SileroVADDetector:
    """Wrapper around Silero VAD with offline-first loading strategies.

    Load priority:
      1. Local ONNX model at ``config.SILERO_VAD_ONNX_PATH`` (if ``onnxruntime`` installed)
      2. ``silero-vad`` pip package (bundles weights locally, 100% offline)
      3. ``torch.hub`` local cache (``snakers4/silero-vad``)
      4. Lightweight RMS energy fallback (only if Silero/torch cannot be loaded)
    """

    def __init__(
        self,
        sample_rate: int = config.AUDIO_SAMPLE_RATE,
        threshold: float = config.VAD_THRESHOLD,
        onnx_path: Optional[Path] = None,
    ) -> None:
        self.sample_rate = sample_rate
        self.threshold = threshold
        self.onnx_path = Path(onnx_path) if onnx_path is not None else config.SILERO_VAD_ONNX_PATH
        self._backend: str = "uninitialized"
        self._model = None
        self._ort_session = None
        self._ort_state = None
        self._ort_sr = None
        self._torch = None
        self._load_model()

    @property
    def backend(self) -> str:
        """Name of the active VAD backend."""
        return self._backend

    def _load_model(self) -> None:
        # 1. Local ONNX model (fastest CPU option, zero PyTorch overhead).
        if self.onnx_path.is_file():
            try:
                import onnxruntime as ort  # type: ignore[import-not-found]

                opts = ort.SessionOptions()
                opts.inter_op_num_threads = 1
                opts.intra_op_num_threads = 1
                self._ort_session = ort.InferenceSession(
                    str(self.onnx_path),
                    sess_options=opts,
                    providers=["CPUExecutionProvider"],
                )
                self._ort_state = np.zeros((2, 1, 128), dtype=np.float32)
                self._ort_sr = np.array(self.sample_rate, dtype=np.int64)
                self._backend = "silero_onnx"
                logger.info("Silero VAD loaded from local ONNX: %s", self.onnx_path)
                return
            except Exception as exc:
                logger.warning("Failed loading local Silero ONNX (%s); trying pip package.", exc)

        # 2. Bundled silero-vad Python package (100% offline once installed).
        try:
            import torch  # type: ignore[import-not-found]
            from silero_vad import load_silero_vad  # type: ignore[import-not-found]

            self._torch = torch
            self._model = load_silero_vad()
            self._model.eval()
            self._backend = "silero_package"
            logger.info("Silero VAD loaded from silero-vad package.")
            return
        except Exception as exc:
            logger.warning("silero-vad package unavailable (%s); trying torch.hub cache.", exc)

        # 3. torch.hub cache (only when cached locally / allowed).
        try:
            import torch  # type: ignore[import-not-found]

            model, _ = torch.hub.load(
                repo_or_dir="snakers4/silero-vad",
                model="silero_vad",
                force_reload=False,
                trust_repo=True,
                onnx=False,
            )
            self._torch = torch
            self._model = model
            self._model.eval()
            self._backend = "silero_torch_hub"
            logger.info("Silero VAD loaded from torch.hub.")
            return
        except Exception as exc:
            logger.warning(
                "Silero VAD could not be loaded (%s). Falling back to RMS energy VAD.",
                exc,
            )

        # 4. Graceful energy-based fallback so the app remains usable in degraded setups.
        self._backend = "rms_fallback"

    def reset_states(self) -> None:
        """Reset recurrent VAD hidden states between utterances."""
        if self._backend == "silero_onnx" and self._ort_state is not None:
            self._ort_state = np.zeros((2, 1, 128), dtype=np.float32)
            context_size = 64 if self.sample_rate == 16000 else 32
            self._ort_context = np.zeros(context_size, dtype=np.float32)
        elif self._model is not None and hasattr(self._model, "reset_states"):
            try:
                self._model.reset_states()
            except Exception:
                pass

    def speech_probability(self, chunk: np.ndarray) -> float:
        """Return speech probability in [0.0, 1.0] for one 512-sample float32 chunk."""
        audio = np.asarray(chunk, dtype=np.float32).reshape(-1)
        if audio.size == 0:
            return 0.0

        if self._backend == "silero_onnx" and self._ort_session is not None:
            # Handle both Silero v4/v5 ONNX input names gracefully.
            input_names = {inp.name for inp in self._ort_session.get_inputs()}
            if "state" in input_names:
                context_size = 64 if self.sample_rate == 16000 else 32
                if getattr(self, "_ort_context", None) is None:
                    self._ort_context = np.zeros(context_size, dtype=np.float32)
                # Silero VAD v5 requires prepending the last 64 samples (512 + 64 = 576).
                x = np.concatenate([self._ort_context, audio], axis=0)
                self._ort_context = x[-context_size:].copy()
                feeds = {
                    "input": x.reshape(1, -1),
                    "state": self._ort_state,
                    "sr": self._ort_sr,
                }
                out, new_state = self._ort_session.run(None, feeds)
                self._ort_state = new_state
                return float(np.squeeze(out))
            feeds = {"input": audio.reshape(1, -1), "sr": self._ort_sr}
            out = self._ort_session.run(None, feeds)[0]
            return float(np.squeeze(out))

        if self._backend in ("silero_package", "silero_torch_hub") and self._model is not None:
            with self._torch.no_grad():
                tensor = self._torch.from_numpy(audio)
                prob = self._model(tensor, self.sample_rate)
                return float(prob.item())

        # RMS energy fallback mapped roughly to [0, 1] (tuned for quiet laptop mics).
        rms = float(np.sqrt(np.mean(audio * audio)))
        return min(1.0, rms * 120.0)

    def is_speech(self, chunk: np.ndarray) -> bool:
        """Return True when the chunk crosses the configured VAD threshold."""
        return self.speech_probability(chunk) >= self.threshold


def list_input_devices() -> list[dict]:
    """List available microphone input devices via sounddevice."""
    try:
        import sounddevice as sd  # type: ignore[import-not-found]
    except ImportError:
        logger.warning("sounddevice is not installed; cannot list microphones.")
        return []

    devices: list[dict] = []
    for idx, info in enumerate(sd.query_devices()):
        if info.get("max_input_channels", 0) > 0:
            devices.append(
                {
                    "index": idx,
                    "name": str(info.get("name", f"Device {idx}")),
                    "channels": int(info.get("max_input_channels", 0)),
                    "default_samplerate": float(info.get("default_samplerate", 0.0)),
                }
            )
    return devices


class AudioSTT:
    """Microphone capture pipeline gated by Silero VAD and transcribed with faster-whisper."""

    def __init__(
        self,
        model_size: str = config.WHISPER_MODEL_SIZE,
        compute_type: str = config.WHISPER_COMPUTE_TYPE,
        language: str = config.WHISPER_LANGUAGE,
        sample_rate: int = config.AUDIO_SAMPLE_RATE,
        chunk_samples: int = config.VAD_CHUNK_SAMPLES,
        vad_threshold: float = config.VAD_THRESHOLD,
        min_speech_ms: int = config.VAD_MIN_SPEECH_MS,
        silence_ms: int = config.VAD_SILENCE_MS,
        pre_speech_ms: int = config.VAD_PRE_SPEECH_MS,
        max_utterance_seconds: float = config.VAD_MAX_UTTERANCE_SECONDS,
        device_index: Optional[int] = None,
        vad_detector: Optional[SileroVADDetector] = None,
        whisper_model=None,
    ) -> None:
        self.model_size = model_size
        self.compute_type = compute_type
        self.language = language
        self.sample_rate = sample_rate
        self.chunk_samples = chunk_samples
        self.chunk_ms = (chunk_samples / sample_rate) * 1000.0
        self.vad_threshold = vad_threshold
        self.min_speech_chunks = max(1, int(round(min_speech_ms / self.chunk_ms)))
        self.silence_chunks = max(1, int(round(silence_ms / self.chunk_ms)))
        self.pre_speech_chunks = max(1, int(round(pre_speech_ms / self.chunk_ms)))
        self.max_chunks = max(1, int(round((max_utterance_seconds * 1000.0) / self.chunk_ms)))
        self.device_index = device_index

        self._vad = vad_detector
        self._whisper = whisper_model
        self._transcribe_lock = threading.Lock()
        self._mic_lock = threading.Lock()
        self._available: bool = True
        self._unavailable_reason: str = ""

    @property
    def available(self) -> bool:
        """Whether STT dependencies are ready."""
        return self._available

    @property
    def unavailable_reason(self) -> str:
        """Human-readable explanation when STT cannot initialize."""
        return self._unavailable_reason

    def initialize(self) -> bool:
        """Eagerly load Silero VAD and faster-whisper (call once at startup)."""
        if np is None:
            self._available = False
            self._unavailable_reason = "numpy is not installed (run: pip install -r requirements.txt)"
            logger.error("STT unavailable: %s", self._unavailable_reason)
            return False

        if self._vad is None:
            self._vad = SileroVADDetector(
                sample_rate=self.sample_rate,
                threshold=self.vad_threshold,
            )

        if self._whisper is None:
            try:
                from faster_whisper import WhisperModel  # type: ignore[import-not-found]
            except ImportError as exc:
                self._available = False
                self._unavailable_reason = f"faster-whisper not installed: {exc}"
                logger.error("STT unavailable: %s", self._unavailable_reason)
                return False

            download_root = None
            if config.WHISPER_CACHE_DIR.is_dir():
                download_root = str(config.WHISPER_CACHE_DIR)

            logger.info(
                "Loading faster-whisper model='%s' (compute_type=%s, cpu, lang=%s)...",
                self.model_size,
                self.compute_type,
                self.language,
            )
            try:
                kwargs = {
                    "device": "cpu",
                    "compute_type": self.compute_type,
                }
                if download_root is not None:
                    kwargs["download_root"] = download_root
                self._whisper = WhisperModel(self.model_size, **kwargs)
                logger.info("faster-whisper loaded successfully.")
            except Exception as exc:
                self._available = False
                self._unavailable_reason = f"Failed to load faster-whisper '{self.model_size}': {exc}"
                logger.error("STT initialization failed: %s", self._unavailable_reason)
                return False

        self._available = True
        self._unavailable_reason = ""
        return True

    def transcribe_audio(self, audio: np.ndarray) -> str:
        """Transcribe a mono 16 kHz float32 numpy buffer into plain text."""
        if audio.size == 0:
            return ""
        if self._whisper is None and not self.initialize():
            return ""

        samples = np.asarray(audio, dtype=np.float32).reshape(-1)
        # Skip ultra-short pops (< 150 ms) that cannot contain a real command.
        if samples.size < int(self.sample_rate * 0.15):
            return ""

        start = time.perf_counter()
        with self._transcribe_lock:
            segments, _info = self._whisper.transcribe(
                samples,
                language=self.language,
                beam_size=config.WHISPER_BEAM_SIZE,
                vad_filter=False,  # Already gated by Silero VAD.
                condition_on_previous_text=False,
                without_timestamps=True,
            )
            text = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        if text:
            logger.info("STT [%.0f ms]: %r", elapsed_ms, text)
        return text

    def segment_utterance(
        self,
        chunk_iter,
        cancel_event: Optional[threading.Event] = None,
        on_speech_start: Optional[Callable[[], None]] = None,
        stop_on_cancel: bool = True,
        deadline: Optional[float] = None,
    ) -> Optional[np.ndarray]:
        """Collect one complete spoken utterance from a stream of 512-sample chunks.

        Separated from ``sounddevice`` so VAD segmentation can be thoroughly unit-tested.
        """
        if self._vad is None:
            self._vad = SileroVADDetector(
                sample_rate=self.sample_rate,
                threshold=self.vad_threshold,
            )

        self._vad.reset_states()
        pre_buffer: collections.deque[np.ndarray] = collections.deque(
            maxlen=self.pre_speech_chunks + self.min_speech_chunks
        )
        speech_frames: list[np.ndarray] = []
        speech_run = 0
        silence_run = 0
        recording = False

        for chunk in chunk_iter:
            if stop_on_cancel and cancel_event is not None and cancel_event.is_set():
                return None
            if deadline is not None and time.monotonic() >= deadline and not recording:
                return None

            if chunk is None:
                continue

            frame = np.asarray(chunk, dtype=np.float32).reshape(-1)
            if frame.size < self.chunk_samples:
                # Pad partial trailing frame if needed for Silero's fixed window size.
                padded = np.zeros(self.chunk_samples, dtype=np.float32)
                padded[: frame.size] = frame
                frame_for_vad = padded
            else:
                frame_for_vad = frame[: self.chunk_samples]

            is_voice = self._vad.is_speech(frame_for_vad)

            if not recording:
                pre_buffer.append(frame)
                if is_voice:
                    speech_run += 1
                    if speech_run >= self.min_speech_chunks:
                        recording = True
                        speech_frames.extend(pre_buffer)
                        pre_buffer.clear()
                        silence_run = 0
                        if on_speech_start is not None:
                            try:
                                on_speech_start()
                            except Exception:
                                pass
                else:
                    speech_run = 0
            else:
                speech_frames.append(frame)
                if is_voice:
                    silence_run = 0
                else:
                    silence_run += 1

                if silence_run >= self.silence_chunks or len(speech_frames) >= self.max_chunks:
                    break

        if not speech_frames:
            return None
        return np.concatenate(speech_frames, axis=0)

    def listen_once(
        self,
        cancel_event: Optional[threading.Event] = None,
        on_speech_start: Optional[Callable[[], None]] = None,
        timeout: Optional[float] = None,
        stop_on_cancel: bool = True,
    ) -> Optional[str]:
        """Wait for one spoken command via microphone + Silero VAD, then transcribe.

        Returns ``None`` on timeout, cancel, or empty transcription.
        """
        if not self._available and not self.initialize():
            return None
        if self._whisper is None and not self.initialize():
            return None

        try:
            import sounddevice as sd  # type: ignore[import-not-found]
        except ImportError as exc:
            self._available = False
            self._unavailable_reason = f"sounddevice not installed: {exc}"
            logger.error("Microphone unavailable: %s", self._unavailable_reason)
            return None

        audio_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=200)

        def _callback(indata, frames, time_info, status) -> None:
            if status:
                logger.debug("Audio stream status: %s", status)
            chunk = indata[:, 0].copy()
            try:
                audio_queue.put_nowait(chunk)
            except queue.Full:
                # Drop oldest frame if consumer lags behind on low-spec CPUs.
                try:
                    audio_queue.get_nowait()
                    audio_queue.put_nowait(chunk)
                except queue.Empty:
                    pass

        deadline = (time.monotonic() + timeout) if timeout is not None else None

        def _chunk_generator():
            while True:
                if stop_on_cancel and cancel_event is not None and cancel_event.is_set():
                    return
                if deadline is not None and time.monotonic() >= deadline:
                    return
                try:
                    yield audio_queue.get(timeout=0.05)
                except queue.Empty:
                    yield None

        with self._mic_lock:
            try:
                with sd.InputStream(
                    samplerate=self.sample_rate,
                    channels=config.AUDIO_CHANNELS,
                    dtype=config.AUDIO_DTYPE,
                    blocksize=self.chunk_samples,
                    device=self.device_index,
                    callback=_callback,
                ):
                    utterance = self.segment_utterance(
                        _chunk_generator(),
                        cancel_event=cancel_event,
                        on_speech_start=on_speech_start,
                        stop_on_cancel=stop_on_cancel,
                        deadline=deadline,
                    )
            except Exception as exc:
                logger.error("Microphone capture error: %s", exc)
                return None

        if utterance is None:
            return None

        if stop_on_cancel and cancel_event is not None and cancel_event.is_set():
            return None

        text = self.transcribe_audio(utterance)
        return text if text else None
