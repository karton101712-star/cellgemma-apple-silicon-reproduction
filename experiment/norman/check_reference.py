"""Replay saved records with the pinned Google notebook's actual, offline-loaded definitions."""
import ast
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import safetensors.torch
import torch
from torch import nn
from transformers import AutoTokenizer

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
import expression as local

def notebook_functions():
    source=(HERE/"data/google-colab.ipynb").read_bytes()
    assert hashlib.sha256(source).hexdigest()=="a1cae04c206fdb735621d0afe1d14039dbb33823659c435a97ee4e4c17737fba"
    notebook=json.loads(source)
    ns=dict(MODEL_ID="google/cellgemma-e4b",np=np,torch=torch,nn=nn,json=json,safetensors=safetensors,
            hf_hub_download=lambda repo_id,filename: str(ROOT/"model"/filename))
    allowed={"PROMPT_INSTRUCTION","_MEAN_GLOBAL_TASK_ONE_HOT","controls_data","kg_sentences"}
    for i in (5,7,13):
        tree=ast.parse("".join(notebook["cells"][i]["source"]))
        tree.body=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) or
                   isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id in allowed]
        exec(compile(tree,"official-cellgemma-inference.ipynb","exec"),ns)
    return ns

def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--records",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    ns=notebook_functions()
    tok=AutoTokenizer.from_pretrained(ROOT/"model",local_files_only=True)
    results={}
    for dataset, folder in (("k562","mps-sampled"),("tahoe","mps-tahoe")):
        root=args.records/folder
        run=root/"run-1"
        met=json.loads((run/"metrics.json").read_text())
        decoder,delta=ns["load_decoder"](dataset)
        genes,c,b=ns["load_control_cell"](dataset,met["cell"],delta)
        raw=ns["build_prompt"](met["condition"],genes,c,b)
        prompt="<bos><|turn>user\n"+raw+"<turn|>\n<|turn>model\n"
        ids=tok.encode(prompt,add_special_tokens=False)
        values,lfc=ns["reconstruct_expression"]((run/"generated.txt").read_text(),genes,c,b,decoder)
        with np.load(run/"expression.npz") as z:
            results[dataset]=dict(prompt_equal=prompt==(root/"prompt.txt").read_text(),
                 ids_equal=np.array_equal(ids,np.load(root/"input_ids.npy")),count=len(genes),
                 gene_order_equal=genes==z["genes"].tolist(),max_abs_expression=float(np.max(np.abs(values-z["predicted_expression"]))),
                 max_abs_delta=float(np.max(np.abs(lfc-z["predicted_lfc"]))))
    activity={}
    for f in sorted((ROOT/"model/decoders").glob("*/model.safetensors")):
        activity[f.parent.name]=safetensors.torch.load_file(f)["bn0.running_mean"][4:12].tolist()
    args.out.write_text(json.dumps(dict(global_task_replay=results,decoder_task_bn_means=activity),indent=2))
    print(results)
if __name__=="__main__":
    main()
