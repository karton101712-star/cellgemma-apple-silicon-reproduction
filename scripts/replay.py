"""Rebuild published predictions from released output IDs and independently obtained inputs."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer
from expression import MODEL, build_prompt, load_decoder, load_control_cell, load_hf_json, reconstruct
from predict import norman_input

ROOT = MODEL.parent

def sha(array, dtype):
    return hashlib.sha256(array.astype(dtype).tobytes()).hexdigest()

def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work",type=Path)
    args = cli.parse_args()
    records = json.loads((ROOT/"results/run-index.json").read_text())
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    with np.load(ROOT/"results/output-tokens.npz",allow_pickle=False) as saved:
        for rec in records:
            group,label = rec["group"],rec["label"]
            meta = dict(rec["metrics"])
            dataset = meta["dataset"]
            decoder,means = load_decoder(dataset)
            if dataset == "norman":
                genes,c,b,condition,_,body = norman_input(args.work/"observed"/f"fixture-{rec['fixture']}.npz")
            else:
                genes,c,b = load_control_cell(dataset,meta["cell"],means)
                if group == "dex":
                    condition = (ROOT/"experiment/dex.txt").read_text().strip()
                elif dataset == "k562":
                    condition = "Gene knockdown: "+load_hf_json("kg_sentences.json")["MYC"].strip()
                else:
                    condition = "Drug name: Panobinostat\nDrug SMILES: Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1\nConcentration: 0.5 uM"
                body = build_prompt(condition,genes,c,b)
            prompt = "<bos><|turn>user\n"+body+"<turn|>\n<|turn>model\n"
            ids = np.array(tok.encode(prompt,add_special_tokens=False))
            if sha(ids,"<i8") != rec["input_sha256"]:
                raise ValueError(f"Input mismatch: {group}/{label}")
            output = saved[rec["key"]].astype(np.int64)
            text = tok.decode(output,skip_special_tokens=True).strip()
            expr,delta = reconstruct(text,genes,c,b,decoder,task_index=6 if dataset=="norman" else 7)
            if sha(expr,"<f4") != rec["expression_f32_sha256"]:
                raise ValueError(f"Decoded expression mismatch: {group}/{label}")
            directory=args.work/group/label
            run=directory/"run-1"
            run.mkdir(parents=True,exist_ok=True)
            (directory/"prompt.txt").write_text(prompt)
            np.save(directory/"input_ids.npy",ids)
            np.save(run/"output_ids.npy",output)
            (run/"generated.txt").write_text(text)
            (run/"metrics.json").write_text(json.dumps(dict(meta,condition=condition,archived_measurement=True)))
            np.savez_compressed(run/"expression.npz",genes=genes,control=c,mean_shift_prediction=b,
                                predicted_expression=expr,predicted_lfc=delta)
            print("Replayed",group,label)
if __name__=="__main__":
    main()
