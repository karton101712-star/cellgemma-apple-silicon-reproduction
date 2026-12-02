"""Test a local llama.cpp BF16 export against the recorded K562 prompt and ExpressionDecoder."""
import argparse
import json
import socket
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import psutil
from transformers import AutoTokenizer

from expression import MODEL, load_control_cell, load_decoder, reconstruct

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--server", type=Path, required=True)
    p.add_argument("--gguf", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--reference",type=Path,required=True,help="A 256-token official K562 greedy run")
    args = p.parse_args()
    folder = args.out
    folder.mkdir(parents=True, exist_ok=True)
    source = args.reference
    ids = np.load(source / "input_ids.npy").tolist()
    text = (source / "prompt.txt").read_text()
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    decoder, mean = load_decoder("k562")
    genes, control, baseline = load_control_cell("k562", 0, mean)
    refids = np.load(source / "run-1/output_ids.npy")
    with np.load(source / "run-1/expression.npz") as data:
        reference = data["predicted_expression"]
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    def request(endpoint, payload=None):
        data = None if payload is None else json.dumps(payload).encode()
        req = urllib.request.Request(url + endpoint, data=data, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=240) as response:
            return json.load(response)

    command = [str(args.server.resolve()), "-m", str(args.gguf.resolve()), "-c", "8192", "-np", "1",
               "-ngl", "99", "--host", "127.0.0.1", "--port", str(port)]
    start = time.perf_counter()
    with (folder / "server.log").open("w") as log:
        server = subprocess.Popen(command, stdout=log, stderr=log)
        try:
            while time.perf_counter() - start < 180:
                if server.poll() is not None:
                    raise RuntimeError(f"Server exited {server.returncode}. See server.log")
                try:
                    if request("/health").get("status") == "ok":
                        break
                except (OSError, urllib.error.URLError):
                    time.sleep(.25)
            else:
                raise RuntimeError("Server initialization timed out")
            prep = time.perf_counter() - start
            raw = request("/tokenize", dict(content=text, add_special=False, parse_special=True))["tokens"]
            np.save(folder / "native_input_ids.npy", raw)
            matches = ids == raw
            results = []
            for n in (1, 2):
                start = time.perf_counter()
                data = request("/completion", dict(prompt=ids, n_predict=256, temperature=0, seed=42,
                               cache_prompt=False, return_tokens=True, repeat_penalty=1.0))
                duration = time.perf_counter() - start
                run = folder / f"run-{n}"
                run.mkdir(exist_ok=True)
                (run / "response.json").write_text(json.dumps(data, ensure_ascii=False, indent=2))
                out = np.array(data["tokens"], dtype=np.int64)
                np.save(run / "output_ids.npy", out)
                decoded = tok.decode(out.tolist(), skip_special_tokens=True).strip()
                (run / "generated.txt").write_text(decoded)
                prediction, lfc = reconstruct(decoded, genes, control, baseline, decoder)
                assert np.isfinite(prediction).all() and np.isfinite(lfc).all()
                np.savez_compressed(run / "expression.npz", genes=genes, control=control, mean_shift_prediction=baseline,
                                    predicted_expression=prediction, predicted_lfc=lfc)
                active = (prediction != baseline) | (reference != baseline)
                end = min(len(out), len(refids))
                dif = np.flatnonzero(out[:end] != refids[:end])
                results.append(dict(seconds=duration, output_tokens=len(out), timings=data.get("timings"),
                    stop_type=data.get("stop_type"), mps_common_prefix=int(dif[0]) if len(dif) else end,
                    changed_genes=int((prediction != baseline).sum()), output_genes=len(genes),
                    minimum_expression=float(prediction.min()), comparison_union=int(active.sum()),
                    mps_residual_rmse=float(np.sqrt(np.mean((prediction[active]-reference[active])**2))),
                    server_rss_after_request=psutil.Process(server.pid).memory_info().rss))
            (folder / "comparison.json").write_text(json.dumps(dict(startup_seconds=prep, native_ids_match=matches,
                native_input_count=len(raw), reference_input_count=len(ids), generation_input="saved official IDs",
                repeats_identical=np.array_equal(np.load(folder/"run-1/output_ids.npy"),np.load(folder/"run-2/output_ids.npy")),
                runs=results), indent=2))
        finally:
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()


if __name__ == "__main__":
    main()
