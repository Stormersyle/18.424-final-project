"""Prepare fixed orthographic vocabularies and encoded training streams."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import subprocess
import sys

import pandas as pd

from paths import WORK, LANGUAGES, directory


def select(language):
    source = directory(language) / "results" / "word_predictors.parquet"
    frame = pd.read_parquet(source, columns=["word", "vocabulary", "lm_id", "train_count"] if language == "en"
                            else ["word", "vocabulary", "train_count"])
    if language == "en":
        frame = frame.query("vocabulary == 'matched_letters' and lm_id == 'kenlm_3gram_mkn'")
    else:
        frame = frame.query("vocabulary == 'alphabet_top25000'")
    result = sorted(frame.word.unique())
    if len(result) != 25000:
        raise ValueError(f"{language}: expected a frozen vocabulary of 25,000 types")
    return result


def prepare(language):
    output = WORK / "wiki" / language
    output.mkdir(parents=True, exist_ok=True)
    if (output / "encoded.ok").exists():
        return
    (output / "eval_types.txt").write_text("\n".join(select(language)) + "\n", encoding="utf-8")
    text = directory(language) / "raw"
    with (output / "encoding.log").open("w") as log:
        subprocess.run([WORK / "encode", text / "train.txt", text / "test.txt", output],
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    (output / "encoded.ok").touch()
    print(f"Encoded {language}", flush=True)


if __name__ == "__main__":
    requested = sys.argv[1:] or ["et", "el", "tr", "ko", "he", "no", "fi", "nl", "ru", "it", "es", "de", "en"]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for result in as_completed([pool.submit(prepare, lang) for lang in requested]):
            result.result()
