"""Run upstream per-perturbation signed Pearson on locally prepared condition means."""
from __future__ import annotations
import argparse
import ast
import dataclasses
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Callable,Literal
import numpy as np
import pandas as pd
from scipy.stats import pearsonr

HERE=Path(__file__).resolve().parent

def upstream():
    tree=json.loads((HERE/"data/cell-eval-tree.json").read_text())
    assert tree["sha"]=="6928cf8bd7a706040ccfd13119e4085726dee64a"
    blobs={v["path"]:v["sha"] for v in tree["tree"]}
    ns={"np":np,"dataclass":dataclasses.dataclass,"pearsonr":pearsonr,"Literal":Literal,"Callable":Callable,
        "PerturbationAnndataPair":object}
    for name,src,functions in [("arc-types.py","_types/_anndata.py",{"BulkArrays"}),
                               ("arc-anndata.py","metrics/_anndata.py",{"pearson_delta","_generic_evaluation"})]:
        body=(HERE/"data"/name).read_bytes()
        assert hashlib.sha1(f"blob {len(body)}\0".encode()+body).hexdigest()==blobs["src/cell_eval/"+src]
        code=ast.parse(body)
        code.body=[n for n in code.body if getattr(n,"name",None) in functions]
        exec(compile(code,name,"exec"),ns)
    return ns

def main():
    p=argparse.ArgumentParser();p.add_argument("directory",type=Path);args=p.parse_args()
    ns=upstream()
    score=pd.read_csv(args.directory/"condition-scores.tsv",sep="\t").set_index("condition")
    with np.load(args.directory/"condition-means.npz") as z:
        g=z["mask"];profiles=z["profiles"];names=z["conditions"]
    records={}
    for i,label in ((2,"additive"),(3,"clipped_additive")):
        stored=[]
        for name,v in zip(names,profiles):
            ctrl,y,yp=v[0,g],v[1,g],v[i,g]
            stored.append(ns["BulkArrays"](str(name),y,yp,ctrl,ctrl))
        bulk=SimpleNamespace(iter_bulk_arrays=lambda embed_key=None: iter(stored))
        result=pd.Series(ns["pearson_delta"](bulk))
        diff=(result-score[label]).abs()
        assert diff.max()<1e-5
        records[label]=dict(conditions=len(result),mean=float(result.mean()),max_abs_difference=float(diff.max()))
    (args.directory/"arc-score-check.json").write_text(json.dumps(records,indent=2))
    print(records)
if __name__=="__main__":
    main()
