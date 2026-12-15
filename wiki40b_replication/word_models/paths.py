"""Paths to the verified corpus and prior results on the H100 pod."""

from pathlib import Path


ROOT = Path("/workspace/pimentel-english")
WORK = ROOT / "word_models"
BUCKEYE = Path("/workspace/buckeye-neural")
LANGUAGES = ("en", "de", "es", "ru", "it", "nl", "fi", "el", "he", "ko", "no", "et", "tr")


def directory(language):
    return ROOT if language == "en" else ROOT / "multilingual" / "runs" / language
