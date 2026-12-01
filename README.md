# counterfactual_kd

**Counterfactual baselines for backdoor transfer in knowledge distillation.**

This repository holds the code of the manuscript *Does a high attack success rate imply backdoor transfer? Counterfactual baselines for knowledge distillation*. The per-input predictions, result tables and scripts that
rebuild every table and number of the manuscript are archived on Zenodo: **version 2.1.0** (all versions:
doi:10.5281/zenodo.21772216).

## What is measured

A student is distilled under four conditions that cross the two untrusted sources of distillation:
① clean teacher + clean data (both-clean), ② clean teacher + poisoned data (data-only), ③ backdoored
teacher + clean data (teacher-only), ④ backdoored teacher + poisoned data (both-poisoned). The attack
success rate (ASR) of each student is measured on the same triggered test inputs, and the
counterfactual baselines give the teacher effect ③ − ①, the data effect ② − ① and the teacher–data
interaction (④ − ②) − (③ − ①).

## Repository layout

| Path | Content |
|---|---|
| `counterfactual_kd/` | Library: attacks, triggers, distillation objectives, evaluation, provenance fingerprints. |
| `configs/tifs/` | Run configurations (`tifs_x20*`: the runs added for the 2x2 design, with poisoned distillation data, clean-data SynBkd runs with new teachers, and those teachers). |
| `scripts/tifs/aux/g13-x20/` | `tabulate.py` builds the 2x2 tables; `gate.py` checks the teacher inclusion criteria. |
| `scripts/kbs/` | `reproduce_kbs.py` (rebuilds the tables and checks every data-derived number of the manuscript) and `corpus_stats.py`. |
| `tests/` | Unit tests. |

## Install

Python 3.10 or later. The reproduction script needs only the standard library.

```bash
pip install -e .                     # library
pip install -e ".[repro]"            # training and evaluation: torch, transformers, datasets, ...
pip install -e ".[teacher]"          # backdoored teachers via OpenBackdoor
```

## Reproduce the tables

Download and extract the Zenodo archive (version 2.1.0), then from its root:

```bash
python scripts/kbs/reproduce_kbs.py
```

## Train

```bash
python -m counterfactual_kd run configs/tifs/<run_id>.yaml --run-id <run_id>
```

Training needs GPUs; datasets and base models are downloaded from the Hugging Face Hub. The library is the
one the runs added in v2.1.0 used (code fingerprint `1abe8ec6…`, recorded by 13 of their 38 cell runs; the
others record none): the v2.0.0 library with the option
`stage1.kd_corpus_preserve_whitespace`, which the 24 decoder poisoned-data configurations set, and with the
ATBA trigger of the run's model family and dataset in the poisoned distillation data. Model weights are not
distributed; backdoored checkpoints are available to researchers on request.

## Versions

- **v2.1.0** (December 2026): adds the runs with poisoned distillation data, the 2x2 tables and the
  reproduction scripts, and replaces three files of the library with the revision these runs used (code
  fingerprint `1abe8ec6…`, recorded by 13 of their 38 cell runs).
- **v2.0.0** (November 2026): the version-2 experiments and evaluation protocol
  (doi:10.5281/zenodo.24182300; `RELEASE_NOTES_v2.md` in the archive).
- **v1.x**: superseded; see `RELEASE_NOTES_v2.md` in the archive.

On Windows, git refuses the folder name `aux` (`scripts/tifs/aux/`); clone with
`git clone -c core.protectNTFS=false ...` or use Linux, macOS or WSL. The fingerprint `1abe8ec6…` is the
value computed with `/` paths over the files as stored (LF line endings).

## License

Code under the MIT License (`LICENSE`). The data in the Zenodo archive are under CC BY 4.0.
