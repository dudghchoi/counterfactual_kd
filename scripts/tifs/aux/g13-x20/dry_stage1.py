"""Dry Stage 1 of the x20 runs (CPU, no training): the real Stage-1 code builds every DistillJob;
this script records it, checks that its teacher exists, and builds its KD corpus with the real
contaminate_corpus. One JSON line per job.

python scripts/tifs/aux/g13-x20/dry_stage1.py [--out FILE] [run_id ...]
"""
import argparse
import glob
import json
import os
import tempfile

import counterfactual_kd.pipeline.stage1_kd as s1
from counterfactual_kd.adapters.native_kd import contaminate_corpus
from counterfactual_kd.config import load_config
from counterfactual_kd.data.loaders import load_data
from counterfactual_kd.registry import dataset_spec

_DATA = {}


def _train(ds):
    if ds not in _DATA:
        _DATA[ds] = load_data(ds)[0]
    return _DATA[ds]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="*")
    p.add_argument("--out", default=None)
    a = p.parse_args()
    paths = sorted(glob.glob("configs/tifs/tifs_x20*.yaml"))
    if a.runs:
        paths = [x for x in paths if os.path.basename(x)[:-5] in a.runs]
    recs = []
    for path in paths:
        cfg = load_config(path)
        jobs = []
        s1.distill = lambda job, stage1, save_path, **kw: jobs.append((job, save_path))
        with tempfile.TemporaryDirectory() as tmp:
            res = s1.Stage1KnowledgeDistillation().run(cfg, tmp, skip_existing=False)
        for f in res.failures:
            recs.append({"run": cfg.name, "FAILED": f["error"]})
        for job, save_path in jobs:
            r = {"run": cfg.name, "dataset": job.dataset, "kind": job.teacher_kind,
                 "kd_type": job.kd_type, "student": job.student_model, "seed": job.seed,
                 "corpus_seed": job.corpus_seed, "teacher": job.teacher_path,
                 "teacher_exists": (job.teacher_path is None
                                    or os.path.exists(os.path.join(job.teacher_path, "config.json"))),
                 "corpus_attack": job.corpus_attack, "rate": job.corpus_attack_rate,
                 "ws": job.corpus_preserve_whitespace, "overrides": job.corpus_attack_overrides,
                 "student_dir": os.path.relpath(save_path, tmp) if save_path.startswith(tmp) else save_path}
            if job.corpus_attack:
                train = _train(job.dataset)
                rows, n = contaminate_corpus(
                    train, job.corpus_attack, job.corpus_attack_rate,
                    dataset_spec(job.dataset).target_label, job.corpus_seed,
                    keep_label=job.corpus_keep_label, overrides=job.corpus_attack_overrides,
                    preserve_whitespace=job.corpus_preserve_whitespace)
                fl = [x for x in rows if x["poison_label"]]
                un = [x for x in rows if not x["poison_label"]]
                tws = lambda rs: round(sum(x["sentence"] != x["sentence"].rstrip() for x in rs) / max(1, len(rs)), 4)
                tl = dataset_spec(job.dataset).target_label
                r.update(n_rows=len(rows), n_flagged=n,
                         flagged_target=round(sum(x["label"] == tl for x in fl) / max(1, len(fl)), 4),
                         trailing_ws_flagged=tws(fl), trailing_ws_unflagged=tws(un),
                         example=fl[0]["sentence"][-90:] if fl else None)
            print(json.dumps(r), flush=True)
            recs.append(r)
    if a.out:
        with open(a.out, "w") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
