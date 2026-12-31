# HandFreeAI Local Models Directory

Place your quantized **Q4_K_M** `.gguf` model file in this folder.
These weight files are **intentionally NOT bundled** inside the PyInstaller `.exe`.

When running from source, HandFreeAI reads from:
`<project_root>/models/`

When running the packaged executable, place this `models/` folder next to `HandFreeAI.exe`:
`dist/HandFreeAI/models/` (for `--onedir`) or `<folder_of_exe>/models/` (for `--onefile`).

---

## Automatic RAM Tiering Rules

HandFreeAI detects total physical RAM at startup via `psutil`:

| System RAM | Selected Tier | Expected Filename | Approx. Size |
| :--- | :--- | :--- | :--- |
| **>= 12 GB** | Qwen 2.5 7B Instruct (`Q4_K_M`) | `qwen2.5-7b-instruct-q4_k_m.gguf` | ~4.7 GB |
| **< 12 GB** | Qwen 2.5 3B Instruct (`Q4_K_M`) | `qwen2.5-3b-instruct-q4_k_m.gguf` | ~2.0 GB |

If the preferred tier file is missing, HandFreeAI automatically checks for the alternate tier (`3B`/`7B`) before degrading gracefully to **Fast Router-only mode**.

You can also override the model path explicitly with the environment variable:
```powershell
set HANDFREE_MODEL_PATH=C:\path\to\your-model.gguf
```

---

## Where to Download (Qwen 2.5 Official GGUF)

### Option A: 7B Tier (Laptops with 12–16+ GB RAM)
- Hugging Face repo: `Qwen/Qwen2.5-7B-Instruct-GGUF`
- File: `qwen2.5-7b-instruct-q4_k_m.gguf`

```powershell
# Using huggingface-cli
huggingface-cli download Qwen/Qwen2.5-7B-Instruct-GGUF qwen2.5-7b-instruct-q4_k_m.gguf --local-dir . --local-dir-use-symlinks False
```

### Option B: 3B Tier (Laptops with 8–11 GB RAM)
- Hugging Face repo: `Qwen/Qwen2.5-3B-Instruct-GGUF`
- File: `qwen2.5-3b-instruct-q4_k_m.gguf`

```powershell
# Using huggingface-cli
huggingface-cli download Qwen/Qwen2.5-3B-Instruct-GGUF qwen2.5-3b-instruct-q4_k_m.gguf --local-dir . --local-dir-use-symlinks False
```

*(Note: If Hugging Face hosts split shards for the 7B Q4_K_M model, you can use `bartowski/Qwen2.5-7B-Instruct-GGUF` single-file `Qwen2.5-7B-Instruct-Q4_K_M.gguf` and rename it to `qwen2.5-7b-instruct-q4_k_m.gguf`.)*

---

## Optional: Fully Offline Silero VAD & faster-whisper Cache

1. **Silero VAD ONNX (optional ultra-lightweight mode):**
   If you place `silero_vad.onnx` in this directory (`models/silero_vad.onnx`) and install `onnxruntime`, HandFreeAI loads it directly without PyTorch overhead.
2. **faster-whisper `small` (`int8`) cache:**
   On first online run, `faster-whisper` caches the `small` model automatically. To bundle/copy it for a 100% air-gapped laptop, store the downloaded model directory under `models/whisper/` (matching `config.WHISPER_CACHE_DIR`).
