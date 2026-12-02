"""Weight-free differential test for MPS attention. Emits one JSON record per shape."""
import argparse
import json
import platform

import torch
from torch.nn.functional import scaled_dot_product_attention as sdpa


def compare(length, dim, window, scale):
    generator = torch.Generator().manual_seed(42)
    def draw(heads):
        return torch.randn(1, length, heads, dim, generator=generator).bfloat16().transpose(1, 2)
    q, k, v = draw(8), draw(2), draw(2)
    pos = torch.arange(length)
    visible = pos[:, None] >= pos
    if window:
        visible &= pos[:, None] - pos < window
    # Evaluate five query rows against all keys in FP32 on CPU.
    rows = sorted({0, length//4, length//2, length-2, length-1})
    keys = k.repeat_interleave(4, dim=1).float()
    vals = v.repeat_interleave(4, dim=1).float()
    scores = (q[:, :, rows].float() @ keys.transpose(-1, -2)) * scale
    ref = scores.masked_fill(~visible[rows], -torch.inf).softmax(-1) @ vals
    gpu = [x.to("mps") for x in (q, k, v)]
    out = sdpa(*gpu, attn_mask=visible.to("mps") if window else None, is_causal=not window,
               enable_gqa=True, dropout_p=0.0, scale=scale)[:, :, rows].cpu().float()
    diff = out-ref
    return dict(length=length, head_dim=dim, window=window, scale=scale, query_rows=rows,
                max_abs=float(diff.abs().max()), relative_l2=float(diff.norm()/ref.norm()),
                all_finite=bool(out.isfinite().all()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lengths", type=int, nargs="+", default=[128, 1024, 4753])
    args = p.parse_args()
    if not torch.backends.mps.is_available():
        p.error("Apple Metal access is required")
    with torch.inference_mode():
        for n in args.lengths:
            for dim, window in ((256, 512), (512, 0)):
                print(json.dumps(dict(torch=torch.__version__, macos=platform.mac_ver()[0],
                                 **compare(n, dim, window, 1.0))), flush=True)
