"""Central application configuration and project storage paths."""

import os
from pathlib import Path

# Project directories
BASE_DIR = Path(__file__).resolve().parents[1]
UPLOAD_DIR = BASE_DIR / "uploads"
OUTPUT_DIR = BASE_DIR / "outputs"
TEMPLATE_DIR = BASE_DIR / "app" / "templates"
TEMPLATE_FILE = TEMPLATE_DIR / "index.html"

# Create storage directories when the application is imported.
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# AI configuration
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small")
WHISPER_DEVICE = "cpu"
WHISPER_COMPUTE_TYPE = "int8"
# qwen2.5:7b judges hooks more reliably when the machine can run it.
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")

# CPU optimization
CPU_THREADS = 4
NUM_WORKERS = 1

# Video configuration
# Candidates are short, hook-first windows. Set CLIP_STORY_MODE=1 to also
# allow a 90-second story cut.
STORY_MODE = os.getenv("CLIP_STORY_MODE", "").strip().lower() in {"1", "true", "yes"}
MIN_CLIP_LENGTH = 18
MAX_CLIP_LENGTH = 90 if STORY_MODE else 60
CANDIDATE_DURATIONS = (18, 25, 35, 45, 60, 90) if STORY_MODE else (18, 25, 35, 45, 60)
MAX_CLIPS = 5
VIDEO_WIDTH = 1080
VIDEO_HEIGHT = 1920

# Storage limits
MAX_UPLOAD_SIZE = 2 * 1024 * 1024 * 1024  # 2 GB
