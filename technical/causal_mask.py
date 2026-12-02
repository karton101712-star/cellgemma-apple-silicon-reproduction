"""A single-head causal mean has an exact first row. Requires only PyTorch on Metal."""
import json
import platform

import torch
from torch.nn.functional import scaled_dot_product_attention as attention


def first_rows(device, width, implicit, length=128):
    q = torch.zeros(1, 1, length, width, dtype=torch.bfloat16, device=device)
    k = torch.zeros_like(q)
    v = torch.arange(length, device=device, dtype=q.dtype).view(1, 1, -1, 1).expand_as(q).contiguous()
    mask = None if implicit else torch.ones(length, length, device=device, dtype=torch.bool).tril()
    out = attention(q, k, v, attn_mask=mask, is_causal=implicit, dropout_p=0.)
    return out[0, 0, :8, 0].tolist()


if __name__ == "__main__":
    if not torch.backends.mps.is_available():
        raise SystemExit("Apple Metal access is required")
    with torch.inference_mode():
        for width in (64, 256, 512):
            print(json.dumps(dict(torch=torch.__version__, torch_commit=torch.version.git_version,
                  macos=platform.mac_ver()[0], head_dim=width, sequence_length=128, expected=[i/2 for i in range(8)],
                  cpu_causal=first_rows("cpu", width, True), mps_causal=first_rows("mps", width, True),
                  mps_explicit=first_rows("mps", width, False))))
