from concurrent.futures import ThreadPoolExecutor
import hashlib,json,subprocess,urllib.request
from pathlib import Path
revision="06bfe584d8193cf58f79c6354ecc2a2b94a7deea"
root=Path("/workspace/pimentel-english")
target=root/"huggingface"/revision
target.mkdir(parents=True,exist_ok=True)
repo="https://huggingface.co/datasets/google/wiki40b"
entries=json.load(urllib.request.urlopen(f"https://huggingface.co/api/datasets/google/wiki40b/tree/{revision}/en"))
assert len(entries)==23
def receive(entry):
 path=target/entry["path"]
 path.parent.mkdir(parents=True,exist_ok=True)
 partial=path.with_suffix(".part")
 if not path.exists():
  subprocess.run(["curl","--fail","--silent","--show-error","--location","--retry","4","--connect-timeout","20",f"{repo}/resolve/{revision}/{entry['path']}?download=true","-o",str(partial)],check=True)
  with partial.open("rb") as f: sha=hashlib.file_digest(f,"sha256").hexdigest()
  if sha!=entry["lfs"]["oid"]: raise ValueError(f"Hash mismatch: {path}")
  partial.replace(path)
 else:
  with path.open("rb") as f: sha=hashlib.file_digest(f,"sha256").hexdigest()
  if sha!=entry["lfs"]["oid"]: raise ValueError(f"Hash mismatch: {path}")
 print(f"Verified {path.name}",flush=True)
 return dict(path=entry["path"],bytes=entry["size"],sha256=sha)
with ThreadPoolExecutor(max_workers=6) as pool: manifest=list(pool.map(receive,entries))
(root/"source_manifest.json").write_text(json.dumps(dict(repository=repo,revision=revision,files=manifest),indent=2)+"\n")
