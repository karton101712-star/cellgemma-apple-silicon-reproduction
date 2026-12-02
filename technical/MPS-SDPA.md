# MPS implicit causal SDPA gives four-row plateaus at head dimension 512

**Maintainer-facing issue note, prepared locally.** On an M5 Pro, a single-head PyTorch operator returns 1.5 for a causal mean whose first value must be 0. The standalone test has no biological data, model weights, Transformers, random inputs, cache or grouped-query attention dependency. The observed pattern resembles closed PyTorch issue #195910. Its previously verified width-64 case passes on this build. [Related upstream discussion](https://github.com/pytorch/pytorch/issues/195910)

## Minimal reproduction and controls

Run `python technical/causal_mask.py` on an MPS-enabled Mac with PyTorch. Batch 1, one head, sequence length 128, BF16, contiguous tensors. Set Q=K=0 and fill every channel of V at position j with j. Every permitted key has equal weight. At query i the correct value is the mean of positions 0…i, exactly i/2 for the eight rows shown. The script compares CPU causal, MPS causal and MPS with an explicit lower-triangular Boolean mask. It uses the same ordinary public SDPA call and disables dropout. [Standalone script](causal_mask.py) · [Recorded output](../results/causal-mask.jsonl)

| First eight output rows, channel zero | Result |
|---|---|
| Analytical result, CPU causal, MPS explicit mask | 0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5 |
| MPS implicit causal, width 64 or 256 | 0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5 |
| MPS implicit causal, width 512 | 1.5, 1.5, 1.5, 1.5, 3.5, 3.5, 3.5, 3.5 |

Two fresh executions of the 2.15.0 script produced identical JSON. Environment: Apple M5 Pro, 48 GiB, arm64 macOS 27.2.1 build 26B131, Python 3.11.15, PyTorch 2.15.0 commit d0f2af8b66b20da4baa50644c0cd3f887a2eae2e. In the initial reduction the first row was correct at lengths 2 and 16 even at width 512. A separate random-input diagnostic used eight query heads, two key/value heads, scale 1, and compared five rows with a direct CPU FP32 calculation on identical BF16 inputs. All six configurations and their negative controls are included. The width-256 sliding-mask and width-512 full-causal cases differ in both width and mask policy; the one-head example above separates those factors. [Random-input probe](sdpa_probe.py) · [Results](../results/operator-probe.jsonl)

**Same-machine historical build control.** We ran the identical analytic script using the PyPI macOS arm64 CPython 3.11 wheel for PyTorch 2.14.0, commit 08187d9e0fba026dc8217405802ab5381dc88d90, in a separate process with the locked dependencies. The wheel matched PyPI SHA-256 ae530ddd3f3b94248b77f1fd3313c4f3405bd0d17283d505b81574816767133a. Widths 64 and 256 passed and width 512 gave the identical four-row plateaus. This places the wider-head behavior on at least two tested versions of this Mac. It rules out an onset confined to 2.15; the first affected version and kernel-level cause remain unknown. [2.14.0 output](../results/causal-mask-2.14.jsonl) · [PyPI release](https://pypi.org/project/torch/2.14.0/)

## Relation to CellGemma

One AHR + FEV prompt (4,624 tokens) and 129 archived suffix tokens gave a 4,753-token teacher-forced prefill, batch 1, cache disabled. Earlier multi-position comparisons showed that at five gene positions (1, 3, 11, 33, 129) the default MPS top choice differed from CPU at three. Eager MPS and MLX agreed with CPU at all five. Positions 0, 32 and 128 predict signs; all paths agreed on their top token. This comparison alone could only localize a difference to the overall attention implementation. [Initial positions](../results/prefix-norman/comparison.json) · [Additional gene positions](../results/prefix-norman-genes/comparison.json)

During packaging we kept MPS SDPA enabled and replaced only implicit causal masks with explicit lower-triangular masks for square, uncached calls. The substitution intercepted seven width-512 full-attention calls in the single prefill. For four additional gene positions, the following values are total variation distances of the entire next-token distribution to the previously recorded BF16 CPU multi-position output. CPU is a numerical reference. These distances do not measure transcriptome accuracy.

| Generated tokens before query | Single prefill, default | Single prefill, explicit | Individually truncated input, default | Individually truncated input, explicit |
|---:|---:|---:|---:|---:|
| 1 | 0.5125 | 0.0294 | 0.0286 | 0.0104 |
| 3 | 0.7426 | 0.0261 | 0.0490 | 0.0487 |
| 33 | 0.1099 | 0.0197 | 0.0290 | 0.0215 |
| 129 | 0.0268 | 0.0256 | 0.0238 | 0.0195 |

The mask change restored the CPU top choice at offsets 1 and 3 in the long prefill. With each input truncated to end at its own query, default and explicit MPS both matched the stored CPU top choice at all four positions. CPU was not recomputed at each shorter length. A causal model should be insensitive to later tokens, but a flawed mask invalidates that assumption for internal rows in a long prefill. The difference between these two protocols matters for interpreting the original prefix test. Materializing a dense triangle costs memory; the intervention is scoped to this diagnostic. We did not evaluate a production patch or establish the cause of the two biological pilot scores. [Model script](model_mask_control.py) · [Long prefill](../results/mask-intervention.json) · [Truncated inputs](../results/mask-prefix-only.json)

![Next-token distribution changes under two prefill protocols](../figures/mask-control.png)

## Duplicate search and suggested disposition

On 2026-12-02 we checked the public PyTorch tracker and issue comments, searching combinations of MPS, SDPA, causal mask, is_causal, head_dim and 512. The closest match is **#195910**. It describes the same four-position symptom in FP16/BF16. Its published reproducer used head width 64; the reporter confirmed that case improved on PyTorch 2.13.0 and 2.14.0, and the issue was closed as completed. Our width-64 control passes. A passing width-64 check does not resolve the width-512 observation. A shared underlying implementation cause remains unverified. [Issue and disposition](https://github.com/pytorch/pytorch/issues/195910) · [Tracker search](https://github.com/pytorch/pytorch/issues?q=is%3Aissue+MPS+%22causal+mask%22)

Other related reports describe different reproducing conditions. #181133 and #163597 focus on permuted tensors; the present one-head reproducer uses contiguous tensors. #179352 reports large batch–sequence combinations; this analytic example uses one batch and 128 positions. None of those differences proves distinct kernel causes. The search did not establish an exact existing report for this complete width-512 configuration. No issue or comment was submitted. [#181133](https://github.com/pytorch/pytorch/issues/181133) · [#163597](https://github.com/pytorch/pytorch/issues/163597) · [#179352](https://github.com/pytorch/pytorch/issues/179352)

Codex reduced the example, ran the operator and model controls, checked the tracker and drafted this note.
