# Based on the Google CellGemma inference example (Apache-2.0). Local changes add
# MPS/MLX backends, Norman additive prompts, instrumentation and replay outputs.
"""Run the release's single-cell examples offline, using the same tokenizer and decoder."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import resource
import threading
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import numpy as np
import psutil
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from expression import MODEL, build_prompt, controls_all, load_control_cell, load_decoder, load_hf_json, parse_genes, reconstruct, top_genes

def norman_input(path):
    with np.load(path) as data:
        genes = data["genes"].tolist()
        ctrl, base = data["control"], data["baseline"]
        targets = str(data["cond"]).split("+")
        cell_id = f"GEM-{int(data['gem'])}/control-{int(data['control_profile'])}"
    kg = load_hf_json("kg_sentences.json")
    condition = "\n".join("Gene activation: " + kg[g].strip() for g in targets)
    text = ("Infer the transcriptional shifts in the single-cell sample, using 'Source:' as a reference, "
            "upon treatment with the given perturbation under the defined conditions. You are given "
            "the mean additive prediction in 'Mean Additive prediction:' and you need to predict the residual.\n\n"
            f"{condition}\nCell name: K562\n\nSource: {top_genes(ctrl, genes)}\n\n"
            f"Mean Additive prediction: {top_genes(base, genes)}\nTarget: ")
    return genes, ctrl, base, condition, cell_id, text


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=["mps","mlx","cpu"], default="mps")
    p.add_argument("--attention", choices=["eager"], help="Override PyTorch attention for a controlled comparison")
    p.add_argument("--dataset", choices=["k562","tahoe","norman"], default="k562")
    p.add_argument("--norman-fixture", type=Path, help="Local Norman combination fixture; experimental additive task encoding")
    p.add_argument("--cell", type=int, default=0)
    p.add_argument("--condition-file", type=Path, help="Small-molecule condition in model-card format for Tahoe")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--greedy", action="store_true")
    p.add_argument("--limit", type=int, default=8192)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--out", type=Path, required=True)
    a=p.parse_args()
    if a.attention and a.backend=="mlx":
        p.error("--attention requires a PyTorch backend")
    if (a.dataset == "norman") != bool(a.norman_fixture): p.error("Norman requires a --norman-fixture")
    if a.condition_file and a.dataset != "tahoe": p.error("custom drug conditions use Tahoe")
    if min(a.limit,a.repeats)<1: p.error("limit and repeats must be positive")
    a.out.mkdir(parents=True,exist_ok=True)
    tok=AutoTokenizer.from_pretrained(MODEL)
    eos=[tok.eos_token_id,tok.convert_tokens_to_ids("<turn|>")]
    decoder,means=load_decoder(a.dataset)
    if a.norman_fixture:
        genes,ctrl,base,condition,cell_id,text=norman_input(a.norman_fixture)
    else:
        genes,ctrl,base=load_control_cell(a.dataset,a.cell,means)
        if a.condition_file: condition=a.condition_file.read_text().strip()
        elif a.dataset=="k562": condition="Gene knockdown: "+load_hf_json("kg_sentences.json")["MYC"].strip()
        else: condition="Drug name: Panobinostat\nDrug SMILES: Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1\nConcentration: 0.5 uM"
        cell_id=controls_all[a.dataset]["cells"][a.cell]["cell_id"]
        text=build_prompt(condition,genes,ctrl,base)
    prompt="<bos><|turn>user\n"+text+"<turn|>\n<|turn>model\n"
    ids=tok.encode(prompt, add_special_tokens=False)
    (a.out/"prompt.txt").write_text(prompt)
    np.save(a.out/"input_ids.npy", np.array(ids))
    proc=psutil.Process()
    peaks={"rss_bytes":0,"device_driver_bytes":0}
    stop=threading.Event()
    def poll():
        while not stop.is_set():
            peaks["rss_bytes"]=max(peaks["rss_bytes"],proc.memory_info().rss)
            if a.backend=="mps" and torch.backends.mps.is_available():
                peaks["device_driver_bytes"]=max(peaks["device_driver_bytes"],torch.mps.driver_allocated_memory())
            stop.wait(.15)
    threading.Thread(target=poll,daemon=True).start()
    start=time.perf_counter()
    if a.backend=="mlx":
        import mlx.core as mx
        from mlx.utils import tree_flatten
        from mlx_lm import load,stream_generate
        from mlx_lm.sample_utils import apply_top_p, greedy_sampler
        model,wrapper=load(str(MODEL))
        wrapper.eos_token_ids=set(eos)
        dtypes=Counter(str(v.dtype) for _,v in tree_flatten(model.parameters()))
        assert set(dtypes)=={"mlx.core.bfloat16"},dtypes
    else:
        attention_options={"attn_implementation":a.attention} if a.attention else {}
        model=AutoModelForCausalLM.from_pretrained(MODEL,device_map=a.backend,dtype=torch.bfloat16,**attention_options).eval()
        dtypes=Counter(str(v.dtype) for v in model.parameters())
        assert set(dtypes)=={"torch.bfloat16"} and all(v.device.type==a.backend for v in model.parameters())
    loaded=time.perf_counter()-start
    for rep in range(a.repeats):
        where=a.out/f"run-{rep+1}"
        where.mkdir(exist_ok=True)
        start=time.perf_counter()
        if a.backend=="mlx":
            mx.random.seed(a.seed)
            def official_sample(logprobs):
                # Transformers applies temperature, top-k, then nucleus sampling.
                scores = logprobs.astype(mx.float32) / .7
                cutoff = mx.min(mx.topk(scores, 64), axis=-1, keepdims=True)
                scores = mx.where(scores >= cutoff, scores, -float("inf"))
                scores = scores - mx.logsumexp(scores, axis=-1, keepdims=True)
                return mx.random.categorical(apply_top_p(scores, .95))
            sampler = greedy_sampler if a.greedy else official_sample
            out=[]
            for response in stream_generate(model,wrapper,ids,max_tokens=a.limit,sampler=sampler):
                if not out: np.save(where/"first_logprobs.npy",np.array(response.logprobs.astype(mx.float32)).reshape(-1))
                out.append(response.token)
            device_peak=mx.get_peak_memory()
        else:
            from transformers import LogitsProcessor
            class RecordFirst(LogitsProcessor):
                def __call__(self,input_ids,scores):
                    if input_ids.shape[1]==len(ids):
                        np.save(where/"first_logprobs.npy",scores[0].float().log_softmax(-1).cpu().numpy())
                    return scores
            torch.manual_seed(a.seed)
            device=torch.device(a.backend)
            tensor=torch.tensor([ids],device=device)
            with torch.inference_mode():
                output=model.generate(input_ids=tensor,attention_mask=torch.ones_like(tensor),
                    do_sample=not a.greedy,temperature=None if a.greedy else .7,
                    top_k=None if a.greedy else 64,top_p=None if a.greedy else .95,
                    max_new_tokens=a.limit,pad_token_id=tok.pad_token_id,
                    eos_token_id=eos,logits_processor=[RecordFirst()])
            out=output[0,len(ids):].tolist()
            device_peak=peaks["device_driver_bytes"]
        generation=time.perf_counter()-start
        raw=tok.decode(out,skip_special_tokens=True).strip()
        (where/"generated.txt").write_text(raw)
        np.save(where/"output_ids.npy",np.array(out))
        start=time.perf_counter()
        pred,lfc=reconstruct(raw,genes,ctrl,base,decoder,task_index=6 if a.norman_fixture else 7)
        elapsed=time.perf_counter()-start
        up,down=parse_genes(raw,{g:i for i,g in enumerate(genes)})
        assert len(pred)==len(genes) and np.isfinite(pred).all() and np.isfinite(lfc).all()
        np.savez_compressed(where/"expression.npz",genes=genes,control=ctrl,mean_shift_prediction=base,predicted_expression=pred,predicted_lfc=lfc)
        m=dict(backend=a.backend,dataset=a.dataset,cell=a.cell,cell_id=cell_id,condition=condition,
               greedy=a.greedy,seed=a.seed,limit=a.limit,load_seconds=loaded,generate_seconds=generation,
               reconstruct_seconds=elapsed,input_tokens=len(ids),generated_tokens=len(out),end_token=out[-1],
               natural_stop=out[-1] in eos,known_up=len(up),known_down=len(down),unique_known=len(set(up+down)),
               raw_words=len(raw.split()),output_genes=len(genes),changed_from_baseline=int(np.count_nonzero(pred-base)),
               min_pred=float(pred.min()),negative_genes=int((pred < -1e-6).sum()),decoder_dtype=str(next(decoder.parameters()).dtype),
               weights_by_dtype=dict(dtypes),process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
               gpu_peak_bytes=device_peak,device_memory_metric="MLX peak active" if a.backend=="mlx" else "sampled MPS driver allocated" if a.backend=="mps" else "none")
        if a.backend!="mlx":
            m["attention_impl"]=model.config._attn_implementation
        if a.norman_fixture:
            m.update(decoder_task_index=6, task_index_provenance="inferred from checkpoint BN, unauthenticated",
                     input_fixture=str(a.norman_fixture))
        (where/"metrics.json").write_text(json.dumps(m,indent=2))
        print(json.dumps(m),flush=True)
    stop.set()

if __name__=="__main__":
    main()
