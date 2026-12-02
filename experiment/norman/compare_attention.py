"""Rescore saved MPS outputs at their natural lengths and a matched token budget."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from expression import load_decoder, reconstruct


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_root", type=Path, nargs="?", default=HERE)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(ROOT/"model", local_files_only=True)
    decoder, _ = load_decoder("norman")
    rows = []
    for i in (0, 1):
        with np.load(args.run_root/"observed"/f"fixture-{i}.npz") as f:
            genes, control, base = f["genes"].tolist(), f["control"], f["baseline"]
            truth, mask, condition = f["observed"], f["mask"], str(f["cond"])
        baseline = float(pearsonr((base-control)[mask], truth[mask]).statistic)
        inputs, outputs = {}, {}
        for impl, folder in (("sdpa", "runs"), ("eager", "eager-runs")):
            job = args.run_root/folder/f"mps-{i}"
            inputs[impl] = np.load(job/"input_ids.npy")
            ids = np.load(job/"run-1/output_ids.npy")
            met = json.loads((job/"run-1/metrics.json").read_text())
            assert met["seed"] == 42 and met["backend"] == "mps"
            outputs[impl] = ids[:-1] if met["natural_stop"] else ids
        assert np.array_equal(inputs["sdpa"], inputs["eager"])
        budget = min(map(len, outputs.values()))
        for impl, ids in outputs.items():
            for label, count in (("full", len(ids)), ("matched", budget)):
                text = tokenizer.decode(ids[:count], skip_special_tokens=True)
                _, delta = reconstruct(text, genes, control, base, decoder, task_index=6)
                score = float(pearsonr(delta[mask], truth[mask]).statistic)
                rows.append(dict(condition=condition, attention=impl, length=label, content_tokens=count,
                                 pearson=score, baseline=baseline, gain=score-baseline))
    table = pd.DataFrame(rows)
    table.to_csv(args.run_root/"eager-diagnostics/matched-length.tsv", sep="\t", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
