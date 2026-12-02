"""Fetch and verify pinned external inputs; model shards are needed only for fresh inference."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def digest(path, git_blob):
    with path.open("rb") as f:
        if not git_blob:
            return hashlib.file_digest(f, "sha256").hexdigest()
        h = hashlib.sha1(f"blob {path.stat().st_size}\0".encode())
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
        return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("groups", nargs="+", choices=["norman","dex","assets","model"])
    p.add_argument("--verify-only", action="store_true")
    args = p.parse_args()
    items = [i for i in json.loads((ROOT/"provenance/inputs.json").read_text()) if i["group"] in args.groups]
    checkpoint = json.loads((ROOT/"provenance/checkpoint.json").read_text())
    if {"model","assets"}.intersection(args.groups):
        for f in checkpoint["files"]:
            name = f["rfilename"]
            if "model" not in args.groups and name.startswith("model-") and name.endswith(".safetensors"):
                continue
            items.append(dict(file="model/"+name, url=f"https://huggingface.co/{checkpoint['repo']}/resolve/{checkpoint['revision']}/{name}",
                              sha256=f.get("lfs",{}).get("sha256",f["blobId"]), git_blob="lfs" not in f, encoding="raw"))
    for item in items:
        dest = ROOT/item["file"]
        if not dest.is_file() and not args.verify_only:
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.name == "GSE133344_filtered_matrix.mtx.gz":
                subprocess.run([sys.executable, ROOT/"experiment/norman/get_matrix.py"],check=True)
            else:
                with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as temp:
                    tmp = Path(temp.name)
                try:
                    subprocess.run(["curl","-fLsS","--retry","3","-o",tmp,item["url"]], check=True)
                    if item["encoding"] == "github-blob":
                        tmp.write_bytes(base64.b64decode(json.loads(tmp.read_bytes())["content"]))
                    if digest(tmp,item.get("git_blob",False)) != item["sha256"]:
                        raise ValueError(f"Source bytes have changed: {dest.name}")
                    tmp.replace(dest)
                finally:
                    tmp.unlink(missing_ok=True)
        if not dest.is_file() or digest(dest,item.get("git_blob",False)) != item["sha256"]:
            raise SystemExit(f"Missing or mismatched input: {item['file']}")
        print("Verified",item["file"],flush=True)


if __name__ == "__main__":
    main()
