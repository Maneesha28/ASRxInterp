import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
TEST_MODEL = os.environ.get("AES_TEST_MODEL", "openai/whisper-base")
