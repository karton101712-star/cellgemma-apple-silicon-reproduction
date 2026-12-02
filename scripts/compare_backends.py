"""Compare saved runs on shared token prompts and expression coordinates, offline."""
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "results"


def compare(left, right):
    a, b = [ROOT / name for name in (left, right)]
    inputs = [np.load(p.parent / "input_ids.npy") for p in (a, b)]
    assert np.array_equal(*inputs), (left, right)
    ids, other_ids = [np.load(p / "output_ids.npy") for p in (a, b)]
    length = min(len(ids), len(other_ids))
    unequal = np.flatnonzero(ids[:length] != other_ids[:length])
    lp, rp = [np.load(p / "first_logprobs.npy").astype(np.float64) for p in (a, b)]
    assert np.isfinite(lp).all() and np.isfinite(rp).all()
    top = [set(np.argsort(-scores, kind="stable")[:64]) for scores in (lp, rp)]
    residuals = []
    signed = []
    for p in (a, b):
        with np.load(p / "expression.npz") as f:
            genes = f["genes"]
            if p == a:
                first_genes, first_baseline = genes, f["mean_shift_prediction"]
            else:
                assert np.array_equal(first_genes, genes) and np.array_equal(first_baseline, f["mean_shift_prediction"])
            residuals.append((f["predicted_expression"] - f["mean_shift_prediction"]).astype(np.float64))
            known = set(genes)
            signed.append({s for s in (p / "generated.txt").read_text().upper().split() if s[:1] in ("+","-") and s[1:] in known})
    x, y = residuals
    active = (x != 0) | (y != 0)
    delta = (x - y)[active]
    result = dict(left=left, right=right, shared_prefix=int(unequal[0]) if unequal.size else length,
                shortest=length, ids_identical=np.array_equal(ids, other_ids),
                top1_match=int(lp.argmax()) == int(rp.argmax()), first_top64_overlap=len(top[0] & top[1]),
                first_logprob_rmse=float(np.sqrt(np.mean((lp-rp)**2))),
                residual_union=int(active.sum()), residual_union_rmse=float(np.sqrt(np.mean(delta**2))),
                residual_union_pearson=float(np.corrcoef(x[active], y[active])[0,1]),
                residual_max_abs=float(np.max(np.abs(delta))),
                signed_jaccard=len(signed[0] & signed[1])/len(signed[0] | signed[1]))
    if left.startswith("cpu-") and len(ids) != len(other_ids):
        # The CPU check has a shorter budget. Rank lengths are decoder inputs.
        # Its decoded vector cannot serve as a fixed-length device comparison.
        for key in ("residual_union", "residual_union_rmse", "residual_union_pearson", "residual_max_abs", "signed_jaccard"):
            result.pop(key)
    return result


def plot_fixed_length():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (time_ax, residual_ax) = plt.subplots(1, 2, figsize=(9, 4.2), layout="constrained")
    residuals = []
    for i, (backend, color) in enumerate((("mps", "#15586b"), ("mlx", "#a34723"))):
        folder = ROOT / (backend + "-greedy")
        times = [json.loads(p.read_text())["generate_seconds"] for p in sorted(folder.glob("run-*/metrics.json"))]
        time_ax.scatter([1,2], times, label=backend.upper(), color=color, s=52)
        with np.load(folder / "run-1/expression.npz") as d:
            residuals.append(d["predicted_expression"] - d["mean_shift_prediction"])
    time_ax.set(xticks=[1,2], xlim=(0.65,2.35), ylim=(0,22), xlabel="Run in the same process", ylabel="Generation including prefill (s)", title="256 greedy tokens")
    time_ax.legend(frameon=False)
    x,y = residuals
    active = (x != 0) | (y != 0)
    residual_ax.axline((0,0), slope=1, color="gray", lw=0.8, ls="--")
    residual_ax.scatter(x[active], y[active], color="#15586b", s=15, alpha=.65)
    residual_ax.set(xlabel="MPS residual", ylabel="MLX residual", title=f"{active.sum()} genes changed on either backend", aspect="equal")
    fig.suptitle("CellGemma BF16 on Apple M5 Pro  |  K562 / MYC")
    fig.savefig(ROOT / "backend-comparison.png", dpi=170)
    plt.close(fig)


def main():
    pairs = [("mps-greedy/run-1","mlx-greedy/run-1"), ("mps-greedy/run-1","mps-greedy/run-2"),
             ("mlx-greedy/run-1","mlx-greedy/run-2"), ("mps-sampled/run-1","mlx-sampled/run-1"),
             ("cpu-greedy/run-1","mps-greedy/run-1"), ("cpu-greedy/run-1","mlx-greedy/run-1")]
    if (ROOT / "mps-tahoe-seed7/run-1/metrics.json").exists():
        pairs.append(("mps-tahoe/run-1", "mps-tahoe-seed7/run-1"))
    results = [compare(*pair) for pair in pairs]
    (ROOT / "comparison.json").write_text(json.dumps(results, indent=2))
    columns = ["backend","dataset","seed","greedy","limit","generated_tokens","natural_stop","unique_known",
               "output_genes","changed_from_baseline","load_seconds","generate_seconds","reconstruct_seconds",
               "process_peak_rss_bytes","gpu_peak_bytes","device_memory_metric"]
    with (ROOT / "benchmarks.tsv").open("w") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(["run"] + columns)
        for path in sorted(ROOT.glob("*/run-*/metrics.json")):
            m = json.loads(path.read_text())
            writer.writerow([path.parent.relative_to(ROOT)] + [m[c] for c in columns])
    plot_fixed_length()
    # Export one complete natural-stop prediction in a spreadsheet-readable format.
    with np.load(ROOT / "mps-sampled/run-1/expression.npz") as f, (ROOT / "K562-MYC.tsv").open("w") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(f.files)
        writer.writerows(zip(*(f[key] for key in f.files)))


if __name__ == "__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs",type=Path)
    ROOT=parser.parse_args().runs
    main()
