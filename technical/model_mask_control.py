"""Intervene only on implicit, square causal SDPA masks in one uncached prefill."""
import argparse
import hashlib
import json
from unittest.mock import patch
from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

p = argparse.ArgumentParser(description=__doc__)
for key in ("model", "input", "suffix", "cpu-logits"):
    p.add_argument("--"+key, required=True)
p.add_argument("--prefix-only",action="store_true",help="Run each prefix as a separate input ending at its query")
args = p.parse_args()
prompt = np.load(args.input)
offsets = [1, 3, 33, 129]
ids = np.concatenate([prompt, np.load(args.suffix)[:max(offsets)]])
seq = torch.tensor(ids[None], device="mps")
positions = torch.tensor(np.array(offsets)+len(prompt)-1, device="mps")
model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True, dtype=torch.bfloat16,
                                            device_map="mps", attn_implementation="sdpa").eval()
original = F.scaled_dot_product_attention
counts = Counter()

def masked(q, k, v, *rest, **kwargs):
    if kwargs.get("is_causal") and kwargs.get("attn_mask") is None:
        assert not rest and q.shape[-2] == k.shape[-2]
        counts[(q.shape[-1],q.shape[-2])] += 1
        kwargs["is_causal"] = False
        kwargs["attn_mask"] = torch.ones(q.shape[-2], k.shape[-2], device=q.device, dtype=torch.bool).tril()
    return original(q,k,v,*rest,**kwargs)

def logits():
    if args.prefix_only:
        rows = []
        for off in offsets:
            cut = len(prompt)+off
            rows.append(model(input_ids=seq[:, :cut], use_cache=False, logits_to_keep=1).logits[0,-1].float().cpu().double())
        return torch.stack(rows)
    return model(input_ids=seq, use_cache=False, logits_to_keep=positions).logits[0].float().cpu().double()

reference = torch.from_numpy(np.load(args.cpu_logits)).double()
with torch.inference_mode():
    default = logits()
    with patch.object(F, "scaled_dot_product_attention", masked):
        explicit = logits()
assert counts and reference.shape == default.shape == explicit.shape
records = []
for j,off in enumerate(offsets):
    row = {"offset":off}
    for label,x in (("cpu",reference),("default",default),("explicit",explicit)):
        row[label] = dict(top=int(x[j].argmax()),tv_cpu=float((x[j].softmax(-1)-reference[j].softmax(-1)).abs().sum()/2))
    records.append(row)
print(json.dumps(dict(mode="individual_prefixes" if args.prefix_only else "single_prefill",forced_ids_sha256=hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest(),
                      calls=[dict(dim=d,length=n,count=c) for (d,n),c in counts.items()],rows=records),indent=2))
