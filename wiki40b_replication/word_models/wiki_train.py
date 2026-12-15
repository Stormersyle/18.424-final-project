"""Train the two neural word models over every token in each Wiki40B training split."""

import sys
import time

from paths import BUCKEYE, LANGUAGES, WORK
from shallow_lm import fit_from_files


if __name__ == "__main__":
    pending = list(sys.argv[1:] or ("et", "el", "tr", "ko", "he", "no", "fi", "nl", "ru", "it", "es", "de", "en"))
    while not (BUCKEYE / "complete").exists():
        time.sleep(10)
    while pending:
        ready = [lang for lang in pending if (WORK / "wiki" / lang / "encoded.ok").exists()]
        if not ready:
            time.sleep(15)
            continue
        language = ready[0]
        root = WORK / "wiki" / language
        print(f"Training {language} on the full encoded split.", flush=True)
        fit_from_files(root, epochs=1, batch_size=32768, seed=42)
        (root / "neural.ok").touch()
        pending.remove(language)
    if set(sys.argv[1:] or LANGUAGES) == set(LANGUAGES):
        (WORK / "logs" / "wiki-neural.ok").touch()
