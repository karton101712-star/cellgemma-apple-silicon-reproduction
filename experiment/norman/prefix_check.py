"""Compare next-token scores at forced, identical history positions on three local backends."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
os.environ.setdefault("HF_HUB_OFFLINE","1")
PREFIXES=(0,11,32,128)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("backend",choices=["cpu","mps","mlx","compare"])
    p.add_argument("--input",type=Path,default=ROOT/"results/mps-greedy/input_ids.npy")
    p.add_argument("--suffix",type=Path,default=ROOT/"results/mps-greedy/run-1/output_ids.npy")
    p.add_argument("--out",type=Path,default=Path(__file__).resolve().parent/"prefix-k562")
    p.add_argument("--gene-positions", action="store_true", help="Additional probe at four predetermined gene-token positions")
    p.add_argument("--attention", choices=["eager"], help="Additional controlled Transformers attention implementation")
    args=p.parse_args()
    if args.attention and args.backend not in ("cpu","mps"): p.error("--attention requires a PyTorch backend")
    folder=args.out
    folder.mkdir(exist_ok=True,parents=True)
    prompt=np.load(args.input)
    suffix=np.load(args.suffix)
    offsets=[v for v in ((1,3,33,129) if args.gene_positions else PREFIXES) if v<len(suffix)]
    ids=np.concatenate([prompt,suffix[:max(offsets)]])
    positions=np.asarray(offsets)+len(prompt)-1
    input_hash=hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest()
    if args.backend=="compare":
        from scipy.special import log_softmax
        scores={name:log_softmax(np.load(folder/(name+".npy")).astype(float),axis=-1) for name in ('cpu','mps','mlx','mps-eager') if (folder/(name+".npy")).is_file()}
        assert {"cpu","mps","mlx"}.issubset(scores)
        for name,rows in scores.items():
            manifest=json.loads((folder/(name+".json")).read_text())
            assert manifest["forced_input_sha256"]==input_hash and manifest["prefixes"]==offsets
            assert rows.shape==scores["cpu"].shape and rows.shape[0]==len(offsets)
        comparison=[]
        for j,k in enumerate(offsets):
            info={"forced_tokens":k,"backends":{},"vs_cpu":{}}
            ref=scores["cpu"][j]
            for name,v in scores.items():
                row=v[j]
                top=np.argsort(-row,kind="stable")[:64]
                info["backends"][name]=dict(top1=int(top[0]),top1_minus_top2_logit=float(row[top[0]]-row[top[1]]),
                    rank_of_saved_next=1+int(sum(row>row[suffix[k]])))
                info["vs_cpu"][name]=dict(top64_overlap=len(set(top)&set(np.argsort(-ref,kind="stable")[:64])),
                    total_variation=float(np.abs(np.exp(ref)-np.exp(row)).sum()/2))
            comparison.append(info)
        (folder/"comparison.json").write_text(json.dumps(comparison,indent=2));return
    tic=time.perf_counter()
    attention=None
    if args.backend=="mlx":
        import mlx.core as mx
        from mlx_lm import load
        model,_=load(str(ROOT/"model"))
        # Match the PyTorch single-pass, uncached forward, including identical position context.
        output=model(mx.array(ids[None,:]))
        rows=np.array(output[0,mx.array(positions),:].astype(mx.float32))
    else:
        import torch
        from transformers import AutoModelForCausalLM
        kwargs={"attn_implementation":args.attention} if args.attention else {}
        model=AutoModelForCausalLM.from_pretrained(ROOT/"model",dtype=torch.bfloat16,device_map=args.backend,**kwargs).eval()
        attention=model.config._attn_implementation
        with torch.inference_mode():
            seq=torch.tensor(ids[None,:],device=args.backend)
            logits=model(input_ids=seq,use_cache=False,logits_to_keep=torch.tensor(positions,device=args.backend)).logits
            rows=logits[0].float().cpu().numpy()
    assert len(rows)==len(positions) and np.isfinite(rows).all()
    output_name=args.backend + ("-"+args.attention if args.attention else "")
    np.save(folder/(output_name+".npy"),rows)
    (folder/(output_name+".json")).write_text(json.dumps(dict(seconds=time.perf_counter()-tic,prefixes=offsets,attention_impl=attention,
           forced_input_sha256=input_hash,prompt_length=len(prompt)),indent=2))
if __name__=="__main__":
    main()
