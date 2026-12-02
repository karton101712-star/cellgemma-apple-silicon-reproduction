"""Independent, batch-matched Norman reconstruction from the GEO filtered count matrix."""
import argparse
from pathlib import Path
import gzip
import hashlib
import json
import tempfile

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.linalg import eigh
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from scipy.stats import pearsonr

HERE = Path(__file__).resolve().parent
DATA, OUT = HERE / "data", HERE / "observed"
MODEL = HERE.parents[1] / "model"
PREFIX = "GSE133344_filtered_"
DEPTH = 12441


def gene_map(out):
    published = json.loads((MODEL / "decoders/norman/mean_delta_global.json").read_text())
    official = {g.upper(): i for i, g in enumerate(published)}
    assert len(official) == len(published)
    hgnc = pd.read_csv(MODEL.parent / "provenance/hgnc-ensembl-symbol.tsv.gz", sep="\t", dtype=str)
    by_id = hgnc.dropna(subset=["ensembl_gene_id"]).groupby("ensembl_gene_id").symbol.agg(list).to_dict()
    rows = pd.read_csv(DATA / (PREFIX+"genes.tsv.gz"), sep="\t", names=["ens","geo"], dtype=str)
    mapping = []
    for ens, geo in rows.itertuples(index=False):
        candidates = by_id.get(ens, [])
        known = {g.upper() for g in candidates if g.upper() in official}
        gene = next(iter(known)) if len(known) == 1 else geo.upper()
        mapping.append(official.get(gene, -1))
    rows["model_index"] = mapping
    rows.to_csv(out/"gene-map.tsv.gz", sep="\t", index=False)
    coord = np.array(mapping, dtype=np.int32)
    mask = np.bincount(coord[coord>=0], minlength=len(official)) > 0
    return np.array(list(official)), coord, mask


def load_sparse(temp, mapping, n_cells, n_genes, matrix, limit_cells):
    # GEO stores entries in cell order. Build row pointers without materializing a 362M-entry COO.
    counts = np.zeros(n_cells, dtype=np.int64)
    total = 0
    last = -1
    with gzip.open(matrix, "rb") as f, (temp/"idx").open("wb") as fi, (temp/"val").open("wb") as fv:
        line = f.readline()
        while line.startswith(b"%"):
            line = f.readline()
        rows, cols, nnz = map(int, line.split())
        assert (rows, cols) == (len(mapping), n_cells)
        for block in pd.read_csv(f, sep=" ", header=None, names=["g","c","v"], dtype="int32", chunksize=2000000):
            if limit_cells:
                block = block.loc[block.c<=limit_cells]
                if block.empty:
                    break
            total += len(block)
            g, cell, v = mapping[block.g.values-1], block.c.values-1, block.v.values
            assert cell[0] >= last and np.all(cell[1:]>=cell[:-1]) and np.all(v>0)
            last = cell[-1]
            keep = g>=0
            g[keep].tofile(fi)
            v[keep].tofile(fv)
            counts += np.bincount(cell[keep], minlength=n_cells)
    assert (last == limit_cells-1) if limit_cells else (total == nnz)
    ptr = np.r_[0,np.cumsum(counts)].astype(np.int32)
    return sparse.csr_matrix((np.memmap(temp/"val",mode="r",dtype="int32"),
                              np.memmap(temp/"idx",mode="r",dtype="int32"),ptr), shape=(n_cells,n_genes))


def profiles(x, rowids, rng):
    n = len(rowids)//3*3
    chosen = rng.permutation(rowids)[:n]
    mat = x[chosen].astype(np.float32)
    sums = np.asarray(mat.sum(axis=1)).ravel()
    assert (sums>0).all()
    norm = mat.multiply((DEPTH/sums)[:,None]).tocsr()
    norm.sum_duplicates()
    norm.data = np.log1p(norm.data)
    gram = (norm @ norm.T).toarray().astype(float)
    mean = gram.mean(axis=0)
    gram += mean.mean() - mean[:,None] - mean[None,:]
    eig, vectors = eigh(gram,subset_by_index=(max(1,n-50),n-1))
    pc = vectors * np.sqrt(np.maximum(eig,0))
    m = n//3
    centers = pc[rng.choice(n,m,replace=False)]
    prev = None
    for _ in range(15):
        distances = cdist(pc,centers)
        row, slots = linear_sum_assignment(np.repeat(distances,3,axis=1))
        groups = np.empty(n,dtype=int)
        groups[row] = slots//3
        if prev is not None and np.array_equal(groups,prev):
            break
        inds = np.argsort(groups,kind="stable").reshape(m,3)
        centers = pc[inds].mean(axis=1)
        prev = groups
    order = np.argsort(groups,kind="stable").reshape(m,3)
    agg = sparse.csr_matrix((np.ones(n,dtype=np.float32),(groups,np.arange(n))),shape=(m,n)) @ mat
    raw = agg.toarray()
    return np.log1p(raw*(DEPTH/raw.sum(axis=1))[:,None]),chosen[order]


def label(raw):
    # Before '__' the GEO identity has the two intended guides. The suffix can identify a guide variant.
    return '+'.join(sorted(g for g in raw.split('__')[0].split('_') if not g.startswith('NegCtrl'))) or 'control'


def score(x,y,mask):
    return float(pearsonr(x[mask],y[mask]).statistic)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first-gem-source", type=Path, help="Early, contiguous gzip prefix containing all of GEM 1")
    parser.add_argument("--out",type=Path, help="Write prepared profiles and scores to a separate directory")
    args = parser.parse_args()
    out = args.out or (HERE / "pilot-observed" if args.first_gem_source else OUT)
    out.mkdir(parents=True,exist_ok=True)
    genes, mapping, mask = gene_map(out)
    barcode = pd.read_csv(DATA/(PREFIX+"barcodes.tsv.gz"),header=None)[0]
    ids = pd.read_csv(DATA/(PREFIX+"cell_identities.csv.gz")).set_index("cell_barcode")
    assert barcode.is_unique and ids.index.is_unique
    meta = ids.reindex(barcode)
    ok = (meta.good_coverage.eq(True) & meta.number_of_cells.eq(1))
    valid = meta.loc[ok,["gemgroup","guide_identity"]].copy()
    valid["condition"] = valid.guide_identity.map(label)
    valid["cell_index"] = np.flatnonzero(ok)
    limit_cells = None
    matrix = DATA/(PREFIX+"matrix.mtx.gz")
    if args.first_gem_source:
        # In the GEO matrix cells are ordered by GEM group.
        nfirst = int(barcode.str.endswith("-1").sum())
        assert barcode.iloc[:nfirst].str.endswith("-1").all()
        limit_cells, matrix = nfirst, args.first_gem_source
        valid = valid[valid.gemgroup.eq(1)]

    means, halves, controls, counts, memberships = {}, {}, {}, {}, []
    with tempfile.TemporaryDirectory() as t:
        x = load_sparse(Path(t),mapping,len(barcode),len(genes),matrix,limit_cells)
        for (cond,gem),part in valid.groupby(["condition","gemgroup"],sort=True):
            if len(part)<9:
                continue
            seed = int.from_bytes(hashlib.sha256(f"42/{cond}/{int(gem)}".encode()).digest()[:8],"little")
            rng = np.random.default_rng(seed)
            vals, members = profiles(x,part.cell_index.values,rng)
            key = (cond,int(gem))
            means[key] = vals.mean(axis=0)
            counts[key] = len(vals)
            half = rng.permutation(len(vals))
            k = len(half)//2
            halves[key] = (vals[half[:k]].mean(axis=0),vals[half[k:k*2]].mean(axis=0))
            if cond=='control':
                controls[int(gem)] = vals
            for j, m in enumerate(members):
                memberships.append([cond,int(gem),j,*barcode.iloc[m].to_list()])
    pd.DataFrame(memberships,columns=["condition","gemgroup","micro","cell1","cell2","cell3"]).to_csv(out/"microprofiles.tsv.gz",sep="\t",index=False)
    rows, targets, bulk_records, control_checks = [], [], [], []
    kg = json.loads((MODEL/"kg_sentences.json").read_text())
    for cond in sorted({c for c,_ in means if '+' in c}):
        a,b = cond.split('+')
        batches = sorted(g for c,g in means if c==cond and (a,g) in means and (b,g) in means and g in controls)
        if not batches:
            continue
        parts = []
        resampled_halves = []
        for g in batches:
            ctrl = means['control',g]
            add = means[a,g]+means[b,g]-2*ctrl
            obs = means[cond,g]-ctrl
            pred_clip = np.maximum(0,controls[g]+add).mean(axis=0)-ctrl
            h1,h2 = halves[cond,g]
            parts.append((add,pred_clip,obs,h1-ctrl,h2-ctrl))
            size = counts[cond,g] // 2
            pool = controls[g]
            seed = int.from_bytes(hashlib.sha256(f"split-control/{cond}/{g}".encode()).digest()[:8],"little")
            rng = np.random.default_rng(seed)
            c1,c2 = [pool[rng.choice(len(pool),size,replace=size>len(pool))].mean(axis=0) for _ in range(2)]
            resampled_halves.append((h1-c1,h2-c1,h2-c2))
        weights = [counts[cond,g] for g in batches]
        add,clip,obs,h1,h2 = np.average(np.asarray(parts),weights=weights,axis=0)
        pooled_ctrl=np.average([means["control",g] for g in batches],weights=weights,axis=0)
        bulk_records.append((pooled_ctrl,pooled_ctrl+obs,pooled_ctrl+add,pooled_ctrl+clip))
        rows.append(dict(condition=cond,batches=len(batches),treated_profiles=sum(weights),
                         additive=score(add,obs,mask),clipped_additive=score(clip,obs,mask),split_half=score(h1,h2,mask)))
        first,second_shared,second_independent = np.average(resampled_halves,weights=weights,axis=0)
        control_checks.append(dict(condition=cond,all_controls=rows[-1]["split_half"],
            shared_sample=score(first,second_shared,mask),independent_samples=score(first,second_independent,mask)))
        if len(targets)<2 and a in kg and b in kg:
            g = batches[0]
            raw_add,_,observed,_,_ = parts[0]
            c = controls[g][0]
            dest = out/f"fixture-{len(targets)}.npz"
            np.savez_compressed(dest,genes=genes,mask=mask,control=c,prior=raw_add,
                                baseline=np.maximum(0,c+raw_add),observed=observed,
                                cond=cond,gem=g,control_profile=0,real_ctrl=means["control",g],real_pert=means[cond,g])
            targets.append([cond,g,0])
    df = pd.DataFrame(rows)
    pd.DataFrame(control_checks).to_csv(out/"split-control-sensitivity.tsv",sep="\t",index=False)
    np.savez_compressed(out/"condition-means.npz",conditions=df.condition.to_numpy(dtype=str),mask=mask,
                        genes=genes,profiles=np.asarray(bulk_records,dtype=np.float32))
    df.to_csv(out/"condition-scores.tsv",sep="\t",index=False)
    metrics=["additive","clipped_additive","split_half"]
    summary=dict(model_gene_count=len(genes),mapped=int(mask.sum()),barcodes=len(barcode),identified=len(ids),
                 eligible_cells=int(ok.sum()),used_cells=len(memberships)*3,total_profiles=len(memberships),
                 conditions_scored=len(df),means=df[metrics].mean().to_dict(),sem=df[metrics].sem().to_dict(),
                 range=df[metrics].agg(['min','max']).to_dict(),fixtures=targets,
                 identity_check=score(obs,obs,mask),negation_check=score(obs,-obs,mask))
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    print(json.dumps(summary),flush=True)
if __name__=='__main__':
    main()
