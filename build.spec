# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller build specification for HandFreeAI (Windows CPU-only).

Default mode: --onedir (recommended first for easier debugging and fast startup).
IMPORTANT:
  - The ``models/`` directory (*.gguf weights) is intentionally NOT bundled inside
    the executable. Copy ``models/`` next to ``dist/HandFreeAI/HandFreeAI.exe`` after building:
        xcopy /E /I models dist\\HandFreeAI\\models

Build command (from inside handfree_ai/):
    pyinstaller build.spec --clean

---------------------------------------------------------------------------
Notes for switching from --onedir to --onefile (after debugging works):
  1. Remove the ``COLLECT(...)`` block at the bottom of this file.
  2. Move ``a.binaries`` and ``a.datas`` into ``EXE(...)``:
         exe = EXE(
             pyz,
             a.scripts,
             a.binaries,
             a.datas,
             [],
             name="HandFreeAI",
             ...
             exclude_binaries=False,
             upx=True,
         )
  3. Keep ``models/`` OUTSIDE the .exe — place ``models/`` in the same folder
     as the single ``HandFreeAI.exe`` file (config.get_app_root() uses
     os.path.dirname(sys.executable) when frozen).
  4. Optional: set ``console=False`` once you no longer need live stdout logs.
---------------------------------------------------------------------------
"""

import os
from PyInstaller.utils.hooks import collect_all, collect_dynamic_libs, collect_submodules

block_cipher = None

# Collect native libraries and data files for offline ML & audio packages.
datas = []
binaries = []
hiddenimports = [
    "tkinter",
    "tkinter.ttk",
    "psutil",
    "sounddevice",
    "numpy",
    "pyautogui",
    "pynput",
    "pynput.keyboard._win32",
    "pynput.mouse._win32",
    "uiautomation",
    "pywinauto",
    "comtypes",
    "comtypes.stream",
]

# Dynamic collection for packages that ship C/C++ DLLs, tokenizers, or assets.
for pkg in ("llama_cpp", "faster_whisper", "ctranslate2", "tokenizers", "silero_vad"):
    try:
        pkg_datas, pkg_bins, pkg_hidden = collect_all(pkg)
        datas += pkg_datas
        binaries += pkg_bins
        hiddenimports += pkg_hidden
    except Exception:
        # Skip cleanly if an optional package isn't installed in the build env.
        pass

# Ensure sounddevice PortAudio DLL is always bundled.
try:
    binaries += collect_dynamic_libs("sounddevice")
except Exception:
    pass

# Explicitly exclude forbidden/unneeded libraries to keep bundle small and compliant
# (NO TTS, NO OCR, NO VLM, NO GUI bloat).
excludes = [
    "pyttsx3",
    "piper",
    "winocr",
    "pytesseract",
    "easyocr",
    "cv2",
    "matplotlib",
    "scipy",
    "pandas",
    "IPython",
    "pytest",
]

a = Analysis(
    ["main.py"],
    pathex=[os.path.abspath(".")],
    binaries=binaries,
    datas=datas,  # NOTE: models/ is intentionally omitted!
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

# Filter out any accidentally pulled .gguf weight files.
a.datas = [entry for entry in a.datas if not entry[0].lower().endswith(".gguf")]

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

# --- ONEDIR MODE (default for easier debugging) ---
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="HandFreeAI",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=True,  # Set False for a windowless release build once verified.
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name="HandFreeAI",
)
