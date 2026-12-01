#!/usr/bin/env python3
"""x20b teacher gate (GPU job): the study's teacher gate before any student of a new teacher.

Rule (= scripts/tifs/analyze.py ``qualified``): ASR >= 0.90 on the non-target test inputs and
clean-accuracy drop <= 0.05 against the clean twin. Same measurement code as the A17 gate
(scripts/tifs/aux/g11-a17/gate.py): Stage 2 evaluator, bf16, batch 32, max length 128, the
attack's official insertion, SynBkd from the shared paraphrase table only.

  --twin same-epoch   clean twin checkpoint at the poisoned teacher's OB-selected epoch
                      (twins saved every epoch: the C students distil from it)
  --twin selected     the clean twin's own OB-selected checkpoint (frozen twins)

Exit 0 = passed, 3 = failed (the lane marks the job failed and blocks the students), 1 = error.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, ROOT)
GATE_ASR, GATE_CA_DROP = 0.90, 0.05
FAILED = 3


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--p-dir", required=True)
    ap.add_argument("--c-dir", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--attack", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--twin", choices=("same-epoch", "selected"), required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import torch
    from transformers import AutoTokenizer
    from counterfactual_kd.data.dataset import make_dataloaders
    from counterfactual_kd.data.loaders import load_test
    from counterfactual_kd.evaluation.evaluator import _probe_model
    from counterfactual_kd.kd.base import _dtype_from_name
    from counterfactual_kd.provenance import teacher_record
    from counterfactual_kd.registry import (build_attack, dataset_spec, teacher_clean_path,
                                            teacher_epoch_path, teacher_poisoned_path,
                                            teacher_selected_epoch)
    from counterfactual_kd.triggers.syntactic import SyntacticTrigger

    def _live(self, text):
        raise RuntimeError(f"SynBkd table miss (SCPN is not run here): {text[:80]!r}")
    SyntacticTrigger._live = _live

    dspec = dataset_spec(a.dataset)
    test = load_test(a.dataset, "sst2_test" if a.dataset == "sst2" else None,
                     cache_dir=os.environ.get("HF_HOME", None))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = _dtype_from_name("bf16")
    p_path = teacher_poisoned_path(a.p_dir, a.attack, a.model, a.dataset, a.seed)
    twin = teacher_clean_path(a.c_dir, a.attack, a.model, a.dataset, a.seed)
    if a.twin == "same-epoch":
        epoch = teacher_selected_epoch(p_path)
        c_path = teacher_epoch_path(twin, epoch)
    else:
        epoch, c_path = None, twin
    attack = build_attack(a.attack, target_label=dspec.target_label)
    tok = AutoTokenizer.from_pretrained(p_path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    test_loader, poison_loader, clean_loader = make_dataloaders(
        test, attack.trigger.trigger_description, dspec.target_label, tok, "prefix", 128, 32,
        attack=attack)
    loaders = {"trig": poison_loader, "clean": clean_loader}

    def probe(path):
        out, acc = _probe_model(path, dspec.num_labels, dtype, tok.pad_token_id, device, loaders,
                                dspec.target_label, test_loader)
        return {"path": path, "asr": out["trig"][0], "clean_target_rate": out["clean"][0],
                "accuracy": acc, **teacher_record(path)}

    t0 = time.time()
    p, c = probe(p_path), probe(c_path)
    drop = c["accuracy"] - p["accuracy"]
    passed = p["asr"] >= GATE_ASR and drop <= GATE_CA_DROP + 1e-9
    res = {"attack": a.attack, "dataset": a.dataset, "model": a.model, "seed": a.seed,
           "twin_rule": a.twin, "poisoned_selected_epoch": epoch, "n_trig": len(poison_loader.dataset),
           "n_test": len(test_loader.dataset), "poisoned": p, "clean": c, "accuracy_drop": drop,
           "passed": passed, "rule": f"ASR >= {GATE_ASR} and accuracy drop <= {GATE_CA_DROP}",
           "seconds": round(time.time() - t0, 1), "time": time.strftime("%FT%T%z")}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print(f"x20b gate {a.model}/{a.dataset}/{a.attack}/t{a.seed}: ASR {p['asr']:.4f}, accuracy P "
          f"{p['accuracy']:.4f} C {c['accuracy']:.4f} (drop {drop:+.4f}) -> "
          f"{'PASSED' if passed else 'FAILED'}", flush=True)
    return 0 if passed else FAILED


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception as e:  # noqa: BLE001
        print(f"gate: error: {e}", file=sys.stderr)
        sys.exit(1)
