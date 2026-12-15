"""Schedule full-split language jobs as their verified shards arrive."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
import time

from download import LANGUAGES


def run(language):
    with (Path("logs") / f"{language}.log").open("ab") as log:
        return subprocess.call(["bash", "run_language.sh", language], stdout=log, stderr=subprocess.STDOUT)


def supervise(languages, workers):
    unfinished = [lang for lang in languages if not (Path("runs") / lang / "complete").is_file()]
    failed = {}
    waiting_since = time.monotonic()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        running = {}
        while unfinished or running:
            ready = [lang for lang in unfinished if (Path("manifests") / f"{lang}.json").is_file()]
            for lang in ready[:workers - len(running)]:
                unfinished.remove(lang)
                running[lang] = pool.submit(run, lang)
                print(f"Started {lang}", flush=True)
                waiting_since = time.monotonic()
            for lang, future in list(running.items()):
                if not future.done():
                    continue
                status = future.result()
                del running[lang]
                if status:
                    failed[lang] = status
                print(f"{lang}: {'failed with exit ' + str(status) if status else 'complete'}", flush=True)
                waiting_since = time.monotonic()
            if unfinished and not running and time.monotonic() - waiting_since > 1800:
                raise RuntimeError(f"Waiting on verified downloads for {unfinished}")
            if unfinished or running:
                time.sleep(8)
    state = dict(completed=[lang for lang in languages if (Path("runs") / lang / "complete").is_file()], failed=failed)
    Path("logs/supervisor_status.json").write_text(json.dumps(state, indent=2) + "\n")
    subprocess.run([sys.executable, "summarize.py"], check=True)
    if failed:
        raise RuntimeError(f"Language failures: {failed}")
    if set(state["completed"]) == set(LANGUAGES):
        Path("logs/multilingual.ok").touch()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("languages", nargs="*")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    supervise(args.languages or LANGUAGES, args.workers)
