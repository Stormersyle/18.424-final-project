from concurrent.futures import ThreadPoolExecutor,as_completed
import hashlib,json,subprocess,urllib.request
from pathlib import Path

LANGUAGES = ("de","el","es","et","fi","he","it","ko","nl","no","ru","tr")
REVISION = "06bfe584d8193cf58f79c6354ecc2a2b94a7deea"
REPO = "https://huggingface.co/datasets/google/wiki40b"
ROOT = Path("/workspace/pimentel-english/multilingual")

def list_shards(lang):
    url = f"https://huggingface.co/api/datasets/google/wiki40b/tree/{REVISION}/{lang}"
    rows = json.load(urllib.request.urlopen(url, timeout=45))
    shards = [r for r in rows if r["path"].endswith(".parquet")]
    for split in ("train", "validation", "test"):
        if not any(r["path"].rsplit("/", 1)[-1].startswith(split + "-") for r in shards):
            raise ValueError(f"Missing split {lang}/{split}")
    return shards

def receive(row):
    path = ROOT / "huggingface" / REVISION / row["path"]
    path.parent.mkdir(parents=True,exist_ok=True)
    part = path.with_suffix(".part")
    if not path.exists():
        subprocess.run(["curl","--fail","--silent","--show-error","--location","--retry","5",
                        "--connect-timeout","20","--max-time","300",
                        f"{REPO}/resolve/{REVISION}/{row['path']}?download=true","-o",str(part)],check=True)
        source = part
    else:
        source = path
    with source.open("rb") as handle:
        digest = hashlib.file_digest(handle,"sha256").hexdigest()
    if digest != row["lfs"]["oid"] or source.stat().st_size != row["size"]:
        raise ValueError(f"Hash or size mismatch for {row['path']}")
    if source == part:
        part.replace(path)
    print(f"Verified {row['path']}",flush=True)
    return dict(path=row["path"],bytes=row["size"],sha256=digest)

def main():
    (ROOT / "manifests").mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        catalogs = dict(zip(LANGUAGES,pool.map(list_shards,LANGUAGES),strict=True))
        pending = {pool.submit(receive,row): lang for lang in LANGUAGES for row in catalogs[lang]}
        complete = {lang: [] for lang in LANGUAGES}
        for job in as_completed(pending):
            lang = pending[job]
            complete[lang].append(job.result())
            if len(complete[lang]) == len(catalogs[lang]):
                target = ROOT / "manifests" / f"{lang}.json"
                part = target.with_suffix(".part")
                part.write_text(json.dumps(dict(revision=REVISION,files=sorted(complete[lang],key=lambda r:r["path"])),indent=2)+"\n")
                part.replace(target)
                print(f"All shards verified for {lang}",flush=True)
if __name__ == "__main__":
    main()

