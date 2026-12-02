"""Evaluate the prespecified cross-assay rank transfer using three matched GEO batches."""
import argparse
import csv
import gzip
from itertools import product
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
BATCHES = [1, 3, 4]
MARKERS = ["FKBP5", "TSC22D3", "DUSP1", "KLF9", "PER1"]
GROUPS = {"vehicle": ("18h_DMSO", "18h DMSO"),
          "18h": ("2h_DEX__16h_DEX+DMSO", "2h DEX > 16h DEX+DMSO"),
          "2h": ("16h_DMSO__2h_DEX+DMSO", "16h DMSO > 2h DEX+DMSO")}


def read_observations(out):
    files = list(csv.reader(gzip.open(DATA / "GSE229084_series_matrix.txt.gz", "rt"), delimiter="\t"))
    title, gsm, batch = ([r[1:] for r in files if r and r[0] == key and r[1].startswith(prefix)][0]
                         for key, prefix in [("!Sample_title", "A549"), ("!Sample_geo_accession", "GSM"),
                                             ("!Sample_characteristics_ch1", "batch:")])
    metadata = pd.DataFrame({"title": title, "gsm": gsm, "batch": batch})
    counts = pd.read_csv(DATA / "GSE229084_geneCounts.tab.gz", sep="\t", index_col=0)
    counts.index = counts.index.str.upper()
    assert counts.index.is_unique and (counts >= 0).all().all()
    records = []
    for group, (column, treatment) in GROUPS.items():
        for b in BATCHES:
            col = f"{column}_{b}"
            match = metadata[(metadata.title.str.startswith(f"A549, {treatment} rep")) &
                             (metadata.batch == f"batch: set{b}")]
            assert len(match) == 1 and col in counts
            records.append(dict(group=group, pair=b, count_column=col, library_size=int(counts[col].sum()),
                                **match.iloc[0].to_dict()))
    pd.DataFrame(records).to_csv(out / "samples.tsv", sep="\t", index=False)
    return 1e6 * counts.div(counts.sum(axis=0), axis="columns")


def read_predictions(directory, comparator):
    columns = {}
    for cell in range(3):
        path = directory / f"cell-{cell}/run-1/expression.npz"
        with np.load(path) as d:
            names = d["genes"].tolist()
            if cell:
                assert names == genes
            genes = names
            columns[f"dex_{cell}"] = d["predicted_lfc"].astype(float)
            columns[f"mean_{cell}"] = (d["mean_shift_prediction"] - d["control"]).astype(float)
    seed7 = directory / "seed7-cell0/run-1/expression.npz"
    if seed7.exists():
        with np.load(seed7) as d:
            assert d["genes"].tolist() == genes
            columns["dex_seed7_cell0"] = d["predicted_lfc"].astype(float)
    with np.load(comparator) as d:
        assert d["genes"].tolist() == genes
        columns["panobinostat_0"] = d["predicted_lfc"]
    df = pd.DataFrame(columns, index=genes)
    assert df.index.is_unique
    df["dex"] = df[[f"dex_{c}" for c in range(3)]].mean(axis=1)
    df["mean"] = df[[f"mean_{c}" for c in range(3)]].mean(axis=1)
    return df


def score(x, y):
    return float(spearmanr(x, y).statistic)


def evaluate(timepoint, cpm, predictions, out):
    drug = [f"{GROUPS[timepoint][0]}_{i}" for i in BATCHES]
    vehicle = [f"18h_DMSO_{i}" for i in BATCHES]
    expressed = (cpm[drug + vehicle] >= 1).sum(axis=1) >= 3
    genes = cpm.index[expressed].intersection(predictions.index)
    pred = predictions.loc[genes].copy()
    paired = np.log2(1+cpm.loc[genes,drug].values) - np.log2(1+cpm.loc[genes,vehicle].values)
    observed = paired.mean(axis=1)
    pred["observed"] = observed
    for j,b in enumerate(BATCHES):
        pred[f"observed_set{b}"] = paired[:,j]
    pred.index.name = "gene"
    pred["drug_residual"] = pred.dex - pred["mean"]
    pred.to_csv(out / f"genes-{timepoint}.tsv.gz", sep="\t", compression={"method":"gzip","mtime":0})
    markers = pred.loc[MARKERS].copy()
    markers.insert(0, "timepoint", timepoint)
    def difference(values):
        return score(values, pred.dex) - score(values, pred["mean"])
    gain = difference(observed)
    null = []
    for signs in product((-1,1), repeat=len(BATCHES)):
        null.append({"signs": list(signs), "delta_rho": difference((paired*np.array(signs)).mean(axis=1))})
    statistics = {k:score(pred[k], observed) for k in predictions.columns}
    loo = {str(b):difference(np.delete(paired,j,axis=1).mean(axis=1)) for j,b in enumerate(BATCHES)}
    nonzero = observed != 0
    direction = {k:float(np.mean(np.sign(pred.loc[nonzero,k]) == np.sign(observed[nonzero])))
                 for k in ("dex", "mean")}
    direction["no_change"] = 0.0
    measured_pair_rho = {f"{BATCHES[i]}-{BATCHES[j]}":score(paired[:, i],paired[:, j])
                         for i,j in ((0,1),(0,2),(1,2))}
    return dict(n_genes=len(genes), rho=statistics, delta_rho=gain, loo_delta_rho=loo,
                observed_batch_pair_rho=measured_pair_rho,
                sign_flip_null=null, p_one_sided=sum(j["delta_rho"] >= gain-1e-12 for j in null)/len(null),
                concordance_nonzero_observed=direction, n_nonzero_observed=int(nonzero.sum()),
                marker_direction_matches=int((np.sign(markers.dex)==np.sign(markers.observed)).sum()),
                baseline_marker_direction_matches=int((np.sign(markers["mean"])==np.sign(markers.observed)).sum()),
                cell0_dex_minus_unrelated=statistics["dex_0"]-statistics["panobinostat_0"],
                cell_deltas=[statistics[f"dex_{i}"]-statistics[f"mean_{i}"] for i in range(3)]),markers


def plot(results, markers, out):
    fig,(a,b) = plt.subplots(1,2,figsize=(9.8,4.6),layout="constrained")
    colors = ["#23667a","#b15732"]
    weight=.3
    for i,label in enumerate(["mean","dex"]):
        a.bar(np.arange(2)+(i-.5)*weight,[results[t]["rho"][label] for t in ("2h","18h")],weight,
              label=["Mean-shift baseline","CellGemma"][i],color=colors[i])
    a.axhline(0,color="0.5",lw=.8)
    a.set(xticks=[0,1],xticklabels=["2 h","18 h"],ylabel="Spearman correlation with RNA-seq",title="All eligible genes")
    a.legend(frameon=False)
    # Separate scales in marker table; plot ranks as half-planes of direction only.
    from matplotlib.colors import ListedColormap, BoundaryNorm
    m = markers[markers.timepoint=="18h"].loc[MARKERS]
    data = np.sign(m[["observed","mean","dex"]].values)
    b.imshow(data, cmap=ListedColormap(["#20546f","#eae8e0","#b15732"]), norm=BoundaryNorm([-1.5,-.5,.5,1.5],3),aspect="auto")
    for i,row in enumerate(data):
        for j,v in enumerate(row):
            b.text(j,i,{1:"up",0:"zero",-1:"down"}[int(v)],ha="center",va="center",color=("black" if v==0 else "white"))
    b.set(yticks=range(len(m)),yticklabels=m.index,xticks=[0,1,2],xticklabels=["RNA-seq","Mean shift","CellGemma"],title="Direction of change at 18 h")
    fig.suptitle("Dexamethasone (100 nM) in A549 cells")
    fig.savefig(out/"dex-validation.png",dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, default=HERE / "predictions")
    parser.add_argument("--comparator", type=Path, default=HERE.parent / "results/mps-tahoe/run-1/expression.npz")
    parser.add_argument("--out", type=Path, default=HERE / "analysis")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    cpm = read_observations(args.out)
    pred = read_predictions(args.predictions, args.comparator)
    results, markers = {}, []
    for t in ("18h","2h"):
        results[t], subset = evaluate(t,cpm,pred,args.out)
        markers.append(subset)
    markers = pd.concat(markers)
    markers.to_csv(args.out/"markers.tsv",sep="\t")
    (args.out/"statistics.json").write_text(json.dumps(results,indent=2,allow_nan=False))
    plot(results, markers,args.out)


if __name__=="__main__":
    main()
