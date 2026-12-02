"""Calculate the two diagnostic summaries reported alongside primary model scores."""
import argparse
from pathlib import Path
import pandas as pd
from scipy.stats import pearsonr

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("work",type=Path)
w=parser.parse_args().work
all_pairs=pd.read_table(w/"observed/condition-scores.tsv").set_index("condition")
first=pd.read_table(w/"pilot-observed/condition-scores.tsv").set_index("condition")
columns=["additive","clipped_additive","split_half"]
rows=[]
for name,df in (("first_capture",first),("same_pairs_all_captures",all_pairs.loc[first.index])):
    rows.append(dict(captures=name,pairs=len(df),**df[columns].mean().to_dict()))
pd.DataFrame(rows).to_csv(w/"capture-comparison.tsv",sep="\t",index=False)
rows=[]
for time in ("18h","2h"):
    genes=pd.read_csv(w/f"dex-analysis/genes-{time}.tsv.gz",sep="\t")
    rows.append(dict(duration=time,genes=len(genes),**{col:float(pearsonr(genes[col],genes.observed).statistic) for col in ("dex","mean")}))
pd.DataFrame(rows).to_csv(w/"dex-pearson.tsv",sep="\t",index=False)
