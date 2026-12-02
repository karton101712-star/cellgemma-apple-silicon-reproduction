"""Verify distributed files and recompute key descriptive statistics without dependencies."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean
import argparse

ROOT = Path(__file__).resolve().parents[1]


def table(name):
    with (ROOT/name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f,delimiter="\t"))


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pristine",action="store_true",help="Reject files outside the release inventory (before installing dependencies)")
    args=parser.parse_args()
    entries = table("MANIFEST.tsv")
    paths = set()
    for row in entries:
        path = ROOT/row["file"]
        require(path.is_file() and not path.is_symlink(), f"Missing or linked file: {row['file']}")
        require(path.stat().st_size == int(row["bytes"]), f"Size mismatch: {row['file']}")
        require(hashlib.sha256(path.read_bytes()).hexdigest()==row["sha256"],f"Hash mismatch: {row['file']}")
        require(row["file"] not in paths,"Duplicate manifest path")
        paths.add(row["file"])
    if args.pristine:
        payload=(entry for top in ROOT.iterdir() if top.name!=".git" for entry in ([top] if not top.is_dir() or top.is_symlink() else top.rglob("*")))
        actual=set()
        for entry in payload:
            require(not entry.is_symlink(), "Linked file in release")
            if entry.is_file():
                actual.add(entry.relative_to(ROOT).as_posix())
        require(actual==paths|{"MANIFEST.tsv"}, "Unexpected or missing release files")
    observations = table("results/observed/condition-scores.tsv")
    scores = [r for r in table("results/diagnostics/all-scores.tsv") if r["slot"]=="6"]
    require(len(observations)==129 and len(scores)==12, "Unexpected experiment dimensions")
    require(all(float(r["gain"])<0 for r in scores) and sum(r["ended"]=="True" for r in scores)==8,"Unexpected primary result")
    control = table("results/observed/split-control-sensitivity.tsv")
    require(len(control)==129 and all(float(r["shared_sample"])>float(r["independent_samples"]) for r in control),"Control sensitivity mismatch")
    dex=json.loads((ROOT/"results/dex/statistics.json").read_text())
    require(all(dex[x]["delta_rho"]<0 for x in ("18h","2h")),"External test mismatch")
    print(f"{len(paths)} payload hashes verified. {len(observations)} eligible pairs.")
    for key in ("additive","clipped_additive","split_half"):
        print(key,round(mean(float(r[key]) for r in observations),6))
    print("Independent versus shared sampled control:",
          *(round(mean(float(r[k]) for r in control),6) for k in ("independent_samples","shared_sample")))
    print("Primary Norman runs below matched prior: 12/12; natural stops: 8/12.")
    for t in ("18h","2h"):
        print("External dexamethasone gain",t,round(dex[t]["rho"]["dex"]-dex[t]["rho"]["mean"],6))
    print("Manifest fingerprint:",hashlib.sha256((ROOT/"MANIFEST.tsv").read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
