"""Train and evaluate full-split KenLM bigrams for the thirteen Wiki40B languages."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import subprocess
import sys

from paths import ROOT, LANGUAGES, directory


def bigram(language):
    out = ROOT / "word_models" / "wiki" / language
    out.mkdir(parents=True, exist_ok=True)
    raw = directory(language) / "raw"
    binaries = ROOT / "reference" / "kenlm" / "build" / "bin"
    binary = out / "bigram.binary"
    arpa = out / "bigram.arpa"
    with (out / "bigram.log").open("ab") as log:
        def run(argv):
            subprocess.run(argv, check=True, stdout=log, stderr=subprocess.STDOUT)

        if not binary.is_file():
            temporary = out / "tmp"
            temporary.mkdir(exist_ok=True)
            if not arpa.is_file():
                partial = arpa.with_suffix(".part")
                run([binaries / "lmplz", "-o", "2", "-S", "12G", "-T", temporary,
                     "--discount_fallback", "--skip_symbols", "--text", raw / "train.txt", "--arpa", partial])
                partial.replace(arpa)
            partial = out / "bigram.binary.part"
            run([binaries / "build_binary", "trie", arpa, partial])
            partial.replace(binary)
        if not (out / "bigram_test.json").is_file():
            run([sys.executable, "-u", ROOT / "score_words.py", "ngram", "--model", binary,
                 "--raw", raw / "test.txt", "--output", out / "bigram_test.parquet"])
    print(f"{language}: complete", flush=True)


if __name__ == "__main__":
    languages = sys.argv[1:] or LANGUAGES
    with ThreadPoolExecutor(max_workers=5) as pool:
        jobs = {pool.submit(bigram, language): language for language in languages}
        failures = []
        for job in as_completed(jobs):
            try:
                job.result()
            except Exception as error:
                failures.append(jobs[job])
                print(f"{jobs[job]}: {error}", flush=True)
    if failures:
        raise SystemExit(f"Bigram failures: {', '.join(failures)}")
    if set(languages) == set(LANGUAGES):
        (ROOT / "word_models" / "logs" / "bigrams.ok").touch()
