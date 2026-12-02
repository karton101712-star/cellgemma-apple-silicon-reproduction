"""Render the model masking diagnostic from the released JSON results."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[1]
fig,axes=plt.subplots(1,2,figsize=(8.6,3.7),sharey=True,layout="constrained")
for ax,name,title in zip(axes,["mask-intervention","mask-prefix-only"],["One full teacher-forced pass","Each input ends at its query"]):
    rows=json.loads((root/"results"/(name+".json")).read_text())["rows"]
    for key,marker,color in (("default","o","#006a65"),("explicit","s","#994f27")):
        ax.plot(range(len(rows)),[r[key]["tv_cpu"] for r in rows],marker=marker,color=color,label=key.title()+" mask")
    ax.set(xticks=range(len(rows)),xticklabels=[r["offset"] for r in rows],title=title,xlabel="Generated tokens before query",ylim=(-.025,.80))
    ax.grid(axis="y",alpha=.2)
axes[0].set_ylabel("Total variation from stored CPU distribution")
axes[1].legend(frameon=False)
fig.savefig(root/"figures/mask-control.png",dpi=160)
