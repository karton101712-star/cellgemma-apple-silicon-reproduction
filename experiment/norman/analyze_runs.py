"""Score all saved pilot predictions and task encodings, retaining every completed run."""
from pathlib import Path
import argparse
import hashlib
import io
import json
import sys
from types import SimpleNamespace
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from check_reference import notebook_functions, HERE, ROOT
from check_arc import upstream

sys.path.insert(0,str(ROOT/"scripts"))
from expression import load_decoder,reconstruct,parse_genes
from predict import norman_input
from transformers import AutoTokenizer


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--fixture-dir",type=Path,default=HERE/"pilot-observed")
    cli.add_argument("--runs",type=Path,default=HERE/"runs")
    cli.add_argument("--out",type=Path,default=HERE/"diagnostics")
    cli.add_argument("--tables-only",action="store_true",help="Omit figures for a supplemental run")
    args=cli.parse_args()
    ns=notebook_functions()
    arc=upstream()
    decoder,_=load_decoder("norman")
    reference,_=ns["load_decoder"]("norman")
    tok=AutoTokenizer.from_pretrained(ROOT/"model",local_files_only=True)
    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    results=[]
    oracle_rows=[]
    folder=args.runs
    for metric_path in sorted(folder.glob("*/run-1/metrics.json")):
        run=metric_path.parent
        met=json.loads(metric_path.read_text())
        key=int(run.parent.name.split("-")[1])
        with np.load(args.fixture_dir/f"fixture-{key}.npz") as f:
            genes=f["genes"].tolist()
            mask,ctrl,base,y=f["mask"],f["control"],f["baseline"],f["observed"]
            observed_ctrl,observed_pert=f["real_ctrl"][mask],f["real_pert"][mask]
            cond=str(f["cond"])
            inference_input=io.BytesIO()
            np.savez(inference_input,**{k:f[k] for k in ("genes","control","baseline","cond","gem","control_profile")})
        inference_input.seek(0)
        prompt_body=norman_input(inference_input)[-1]
        prompt="<bos><|turn>user\n"+prompt_body+"<turn|>\n<|turn>model\n"
        text=(run/"generated.txt").read_text()
        ids=np.load(run.parent/"input_ids.npy")
        assert prompt==(run.parent/"prompt.txt").read_text()
        assert tok.encode(prompt,add_special_tokens=False)==ids.tolist()
        baseline=float(pearsonr((base-ctrl)[mask],y[mask]).statistic)
        output_ids=np.load(run/"output_ids.npy")
        assert tok.decode(output_ids,skip_special_tokens=True).strip()==text
        lookup={g:i for i,g in enumerate(genes)}
        up,down=parse_genes(text,lookup)
        residual=y.astype(float)-(base-ctrl)
        pos=np.flatnonzero(mask & (residual>0))
        neg=np.flatnonzero(mask & (residual<0))
        pos=pos[np.argsort(-residual[pos],kind="stable")[:len(up)]]
        neg=neg[np.argsort(residual[neg],kind="stable")[:len(down)]]
        oracle=" ".join(["+"+genes[i] for i in pos]+["-"+genes[i] for i in neg])
        rng=np.random.default_rng(42)
        perm=np.arange(len(genes))
        perm[mask]=rng.permutation(perm[mask])
        shuffled=" ".join(["+"+genes[perm[lookup[g]]] for g in up]+["-"+genes[perm[lookup[g]]] for g in down])
        for typ,ranked in [("observed_residual_ranking",oracle),("gene_permutation_seed42",shuffled)]:
            _,delta=reconstruct(ranked,genes,ctrl,base,decoder,task_index=6)
            r=float(pearsonr(delta[mask],y[mask]).statistic)
            oracle_rows.append(dict(condition=cond,backend=met["backend"],seed=met["seed"],type=typ,
                                    pearson=r,gain=r-baseline,requested_up=len(up),requested_down=len(down),
                                    actual_up=len(pos) if typ.startswith("observed") else len(up),
                                    actual_down=len(neg) if typ.startswith("observed") else len(down)))
        for slot in (0,1,2,6,7):
            pred,lfc=reconstruct(text,genes,ctrl,base,decoder,task_index=slot)
            # Unmodified notebook algorithm; replace only the fixed global task selector.
            ns["_MEAN_GLOBAL_TASK_ONE_HOT"]=[float(i==slot) for i in range(8)]
            ref_pred,ref_lfc=ns["reconstruct_expression"](text,genes,ctrl,base,reference)
            assert np.array_equal(pred,ref_pred) and np.array_equal(lfc,ref_lfc)
            if slot==6:
                with np.load(run/"expression.npz") as z:
                    assert np.array_equal(z["predicted_lfc"],lfc)
            r=float(pearsonr(lfc[mask],y[mask]).statistic)
            bulk=arc["BulkArrays"](cond,observed_pert,pred[mask],observed_ctrl,ctrl[mask])
            arc_r=arc["pearson_delta"](SimpleNamespace(iter_bulk_arrays=lambda embed_key=None:[bulk]))[cond]
            assert abs(r-arc_r)<1e-5
            results.append(dict(condition=cond,fixture=key,backend=met["backend"],seed=met["seed"],slot=slot,
                  ended=met["natural_stop"],tokens=len(output_ids),seconds=met["generate_seconds"],n_genes=int(mask.sum()),
                  rss_gib=met["process_peak_rss_bytes"]/2**30,gpu_metric_gib=met["gpu_peak_bytes"]/2**30,
                  pearson=r,arc_pearson=arc_r,baseline=baseline,gain=r-baseline,changed=int(np.count_nonzero(base!=pred)),
                  input_sha256=hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest(),
                  exact_replay_with_same_slot=bool(np.array_equal(ref_lfc,lfc))))
    df=pd.DataFrame(results)
    pd.DataFrame(oracle_rows).to_csv(out/"rank-controls.tsv",sep="\t",index=False)
    if not len(df):
        raise ValueError("no completed predictions")
    assert df.groupby("fixture").input_sha256.nunique().max()==1
    df.to_csv(out/"all-scores.tsv",sep="\t",index=False)
    primary=df[df.slot==6]
    summary=primary.groupby(["condition","backend"]).agg(seeds=("seed","nunique"),mean_gain=("gain","mean"),
                  min_gain=("gain","min"),max_gain=("gain","max"),mean_score=("pearson","mean"),
                  baseline=("baseline","first"),natural_stops=("ended","sum"))
    summary.to_csv(out/"by-condition.tsv",sep="\t")
    print(summary.to_string())
    if args.tables_only:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    fig,ax=plt.subplots(figsize=(7.6,4.6),layout="constrained")
    conds=sorted(primary.condition.unique())
    seed_markers={42:"o",7:"s",31415:"^"}
    for i,c in enumerate(conds):
        subset=primary[primary.condition==c]
        for j,(b,color) in enumerate([("mps","#007d77"),("mlx","#ba632a")]):
            vals=subset[subset.backend==b].set_index("seed")
            x=i+(-.13 if j==0 else .13)
            for offset,(seed,marker) in zip((-.05,0,.05),seed_markers.items()):
                if seed in vals.index:
                    row=vals.loc[seed]
                    ax.scatter(x+offset,row.gain,marker=marker,s=58,facecolor=color if row.ended else "white",
                               edgecolor=color,linewidth=1.5,zorder=3)
    ax.axhline(0,color=".32",lw=1)
    ax.set(xticks=range(len(conds)),xticklabels=conds,ylabel="Pearson gain over matched clipped additive baseline",
           title="Norman K562 · one fixed control per combination")
    ax.set_xlim(-.4,len(conds)-.6)
    ax.grid(axis="y",alpha=.17)
    handles=[Line2D([],[],color=color,lw=3,label=label) for label,color in (("MPS","#007d77"),("MLX","#ba632a"))]
    handles.extend(Line2D([],[],linestyle="none",marker=m,color=".35",label=str(s)) for s,m in seed_markers.items())
    handles.append(Line2D([],[],linestyle="none",marker="o",markerfacecolor="white",color=".35",label="Token limit"))
    fig.legend(handles=handles,loc="outside lower center",ncol=6,frameon=False,fontsize=9)
    fig.savefig(out/"pilot-gains.png",dpi=160)
    plt.close(fig)
    control_table=args.fixture_dir/"split-control-sensitivity.tsv"
    if control_table.is_file():
        controls=pd.read_csv(control_table,sep="\t")
        levels=["independent_samples","all_controls","shared_sample"]
        values=controls[levels].to_numpy()
        fig,ax=plt.subplots(figsize=(7.2,4.5),layout="constrained")
        ax.plot(range(3),values.T,color="#68788a",lw=.65,alpha=.12)
        avg=values.mean(axis=0)
        ax.plot(range(3),avg,"o-",color="#006556",lw=2.6)
        for i,v in enumerate(avg):
            ax.annotate(f"{v:.3f}",(i,v),xytext=(0,9),textcoords="offset points",ha="center",
                        weight="bold",color="#004e48",bbox=dict(facecolor="white",edgecolor="none",pad=1))
        ax.set(xticks=range(3),xticklabels=["Independent samples","All controls","Shared sample"],
               ylabel="Pearson correlation of measured split-half effects",
               xlabel="Control profiles subtracted from the two treated halves",
               title=f"Observed data only · {len(controls)} Norman combinations")
        ax.grid(axis="y",alpha=.17)
        fig.savefig(out/"split-controls.png",dpi=160)
        plt.close(fig)
if __name__=="__main__":
    main()
