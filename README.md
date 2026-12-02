# CellGemma on Apple Silicon

An independent BF16 reproduction study of the Norman K562 dual-activation task, with a separate A549 drug-response transfer test and a weight-free PyTorch attention diagnostic. Release **0.1.0**, 2 December 2026. Copyright 2026 karton101712-star. [Apache License 2.0](LICENSE).

**What reproduced.** The published weights ran on both PyTorch MPS and MLX, including signed-rank generation, the FP32 expression decoder and per-gene scoring. None of the 12 primary runs on two fixed Norman inputs improved on its matched additive prior. The authors' held-out set and local evaluation set have different baseline scores. These data cannot estimate the published held-out model gain of +0.211. A separate single-head PyTorch example gives an analytically wrong causal mean at head dimension 512 on this Mac. [Research report](REPORT.md) · [MPS technical report](technical/MPS-SDPA.md)

| To review | Start here |
|---|---|
| Biology, experimental design, denominators, all negative results | [Full report](REPORT.md), [condition scores](results/observed/condition-scores.tsv), [all generated-condition scores](results/diagnostics/all-scores.tsv) |
| Figures | [Matched model gains](figures/pilot-gains.png), [observed split-half sensitivity](figures/split-controls.png), [external A549 transfer](figures/dex-validation.png) |
| Technical issue and duplicate search | [Technical report](technical/MPS-SDPA.md), [minimal script](technical/causal_mask.py) |
| Source, redistribution and authorship | [Input inventory and notices](NOTICE.md), [per-file inventory](MANIFEST.tsv), [release checks](RELEASE-CHECKLIST.md), [citation metadata](CITATION.cff) |

## Review without downloads

From this directory, run the following with Python 3.11+. It checks the release inventory and recomputes the principal summaries from the bundled tables using the standard library. The token archive contains locally generated output IDs. Original assay matrices, prompts, cell barcodes, decoder weights and language-model weights are obtained or reconstructed separately.

```sh
python3 scripts/review.py --pristine
```

## Replay the saved predictions

The measured environment was an Apple M5 Pro with 48 GiB unified memory, arm64 macOS 27.2.1 (26B131), Python 3.11.15. The lockfile pins the Apple Silicon runtime dependency closure. Run each command from the repository root. Initial downloads require Internet access. The raw Norman matrix is 1.13 GB compressed. Allow several GB of scratch space for reading and grouping the counts.

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock
.venv/bin/python scripts/fetch_inputs.py norman dex assets
sh reproduce.sh replay work/replay
```

Replay reprocesses GEO counts, constructs input profiles and prompts, checks input hashes, decodes all archived sequences, and checks the SHA-256 of each reconstructed FP32 expression array. It recalculates Norman, equal-length and A549 results. Archived timings describe the original generation. Look in `work/replay/diagnostics`, `work/replay/eager-diagnostics` and `work/replay/dex-analysis`. Regenerated results go in a new work directory.

## Generate afresh on Apple Silicon

```sh
.venv/bin/python scripts/fetch_inputs.py norman dex model
sh reproduce.sh generate work/fresh
sh technical/prefixes.sh work/replay
```

The three BF16 weight shards total 15.46 GB. The generation route uses the same official weights on both backends, three seeds on the primary Norman pairs, two additional eager runs and the drug and reference examples. Allow hours for the complete inference and CPU prefix diagnostics. The third command uses the archived ranking for a matched forced-history comparison. Pass `work/fresh` instead to study a newly generated history. Device choice, kernels, OS and library versions can affect sampling. The two default backends have different random-number implementations. Prefix checks load the full model even when replaying archived outputs.

For the smaller attention example only, install PyTorch on a Metal-capable Mac and run `python technical/causal_mask.py`. That test uses synthetic constants and has no model or dataset dependency.

## Cite this release

karton101712-star (2026). *Independent CellGemma reproduction on Apple Silicon: Norman K562 evaluation and MPS attention diagnostics*, version 0.1.0. [Versioned release](https://github.com/karton101712-star/cellgemma-apple-silicon-reproduction/releases/tag/v0.1.0). Cite the original model and assay independently. [Citation metadata](CITATION.cff) · [Google technical report](https://storage.googleapis.com/deepmind-media/gemma/cellgemma-report.pdf) · [Norman et al.](https://doi.org/10.1126/science.aax4438)

**AI contribution.** OpenAI Codex implemented and ran the experiments, investigated the attention discrepancy, assembled the artifact and drafted the reports. karton101712-star defined the research questions, reviewed the candidate, and approved publication.

### Optional deployment benchmarks

Run `sh technical/deployment.sh work/deployment` with full model assets to reproduce the K562 greedy and sampled comparisons, the two-budget Tahoe observations and the timing figure. For the historical GGUF comparison, use the b12921 converter with `--outtype bf16` and supply its output and the b12921 server binary to the following command. This optional test starts a loopback-only local server and stops it after the two requests. [Historical release](https://github.com/ggml-org/llama.cpp/releases/tag/b12921) · [Tokenizer mismatch evidence](results/deployment/gguf-tokenizer.json)

```sh
.venv/bin/python scripts/test_gguf.py --server "$LLAMA_BIN/llama-server" --gguf "$GGUF_MODEL" --reference work/replay/examples/mps-greedy --out work/gguf
```
