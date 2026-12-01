#!/usr/bin/env python3
"""2x2 teacher x KD-corpus tables for the reframed paper (11/14 design; CPU only).

Per (family, dataset, attack) row, the four logit-KD student conditions:

  (1) backdoored teacher + clean KD corpus      P student of the clean-corpus runs (asr_obs)
  (2) backdoored teacher + poisoned KD corpus   P student of the poisoned-corpus run (asr_obs)
  (3) clean teacher      + poisoned KD corpus   C student of the poisoned-corpus run (asr_null)
  (4) clean teacher      + clean KD corpus      C student of the clean-corpus runs (asr_null)

(1)/(4) are the Table III runs (student seeds 42-44, mean; BERT SST-2 EP has seed 42 only).
(2)/(3) are seed 42 at poisoning rates 10% and 1% (x20 / x20b / g / x13_gb_r0100 cells).
--reading official: every value is the official Stage 2 evaluation. --reading ws: decoder (GPT-2,
Qwen3) values are the whitespace-preserving re-scores (runs/tifs/tifs_*_ws, A15-a ws_score.py), whose
triggered inputs keep the trailing space the way the x20 decoder KD corpora were poisoned
(kd_corpus_preserve_whitespace); BERT stays official (its tokenizer ignores the space). cells.csv carries
both readings either way.

Outputs (--out, default results/tifs/x20_report/):
  cells.csv      one row per (row, condition, rate, student seed): ASR, CACC, teacher fields, source
  main.csv       one row per (family, dataset, attack): the four ASRs per rate and the effects in pp
  teachers.csv   P / C teacher ASR and clean accuracy, accuracy drop, gate
  cacc.csv       student clean accuracy per condition and rate
  checks.csv     consistency checks (same teachers across sources, seeds present)
  tab_main.tex, tab_embed.tex, tab_teacher.tex, tab_cacc.tex
  summary.md     counts and the invalid / infeasible rows

    python scripts/tifs/aux/g13-x20/tabulate.py
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import statistics as st

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
RUNS = os.path.join(ROOT, "runs", "tifs")
GATE_ASR, GATE_DROP = 0.90, 0.05

FAM_NAME = {"bert": "BERT", "gpt2": "GPT-2", "qwen3": "Qwen3"}
DS_NAME = {"sst2": "SST-2", "agnews": "AG News"}
ATK_NAME = {"badnets": "BadNets", "addsent": "AddSent", "synbkd": "SynBkd", "sos": "SOS", "ep": "EP",
            "atba": "ATBA trigger"}
EMBED = ("sos", "ep")


def seeds(base, first=None):
    """Clean-corpus runs of seeds 42-44: <base> (or <first>) for 42, <base>_s43 / _s44."""
    return [first or base, f"{base}_s43", f"{base}_s44"]


def x20(fam, ds, atk, rate):
    if fam == "bert":
        return f"tifs_x20_pd_bert_{atk}_{rate}_s42"
    if fam == "qwen3" and atk in ("badnets", "addsent"):
        return f"tifs_x20_pd_qwen3_{atk}_{rate}_s42"
    if fam == "qwen3" and ds == "sst2":
        return f"tifs_x20_pd_qwen3_sst2_{atk}_{rate}_s42"
    return f"tifs_x20_pd_{fam}_{ds}_{atk}_{rate}_s42"


def x20b(fam, ds, atk, rate):
    return f"tifs_x20b_pd_{fam}_{ds}_{atk}_{rate}_s42"


def build_rows():
    rows = []
    b_bert = {ds: seeds(f"tifs_b_bert_{ds}") for ds in ("sst2", "agnews")}
    for ds in ("sst2", "agnews"):
        for atk in ("badnets", "addsent", "synbkd", "sos", "ep", "atba"):
            clean = b_bert[ds][:1] if (ds, atk) == ("sst2", "ep") else b_bert[ds]
            pd = {"r10": x20("bert", ds, atk, "r10"), "r01": x20("bert", ds, atk, "r01")}
            if atk in ("badnets", "addsent"):
                pd["r10"] = f"tifs_g_bert_{atk}10_s42"
            if (ds, atk) == ("sst2", "badnets"):
                pd["r01"] = "tifs_x13_gb_r0100_s42"
            rows.append(dict(fam="bert", ds=ds, atk=atk, clean=clean, pd=pd))
    g2s = seeds("tifs_b_gpt2_sst2")
    for atk in ("badnets", "addsent"):
        rows.append(dict(fam="gpt2", ds="sst2", atk=atk, clean=g2s,
                         pd={r: x20("gpt2", "sst2", atk, r) for r in ("r10", "r01")}))
    rows.append(dict(fam="gpt2", ds="sst2", atk="synbkd", clean=[], pd={},
                     invalid="no valid teacher: GPT-2 XL SST-2 SynBkd failed the gate at teacher seeds 42 "
                             "and 43 (clean accuracy drop > 5 pp)"))
    rows.append(dict(fam="gpt2", ds="sst2", atk="atba", clean=[f"tifs_x15_c_gpt2_atba_s4{s}" for s in (2, 3, 4)],
                     pd={r: x20("gpt2", "sst2", "atba", r) for r in ("r10", "r01")}))
    g2a = [f"tifs_x17_ag_gpt2_agnews_s4{s}" for s in (2, 3, 4)]
    for atk in ("badnets", "addsent"):
        rows.append(dict(fam="gpt2", ds="agnews", atk=atk, clean=g2a,
                         pd={r: x20("gpt2", "agnews", atk, r) for r in ("r10", "r01")}))
    rows.append(dict(fam="gpt2", ds="agnews", atk="synbkd",
                     clean=[f"tifs_x20b_c_gpt2_agnews_synbkd_s4{s}" for s in (2, 3, 4)],
                     pd={r: x20b("gpt2", "agnews", "synbkd", r) for r in ("r10", "r01")}))
    rows.append(dict(fam="gpt2", ds="agnews", atk="atba", clean=[f"tifs_x18_a_gpt2_agnews_s4{s}" for s in (2, 3, 4)],
                     pd={r: x20("gpt2", "agnews", "atba", r) for r in ("r10", "r01")}))
    q3s = seeds("tifs_b_qwen3_sst2")
    for atk in ("badnets", "addsent", "synbkd"):
        rows.append(dict(fam="qwen3", ds="sst2", atk=atk, clean=q3s,
                         pd={r: x20("qwen3", "sst2", atk, r) for r in ("r10", "r01")}))
    q3a = ["tifs_b_qwen3_agnews", "tifs_x13_qwen3_agnews_s43", "tifs_x13_qwen3_agnews_s44"]
    for atk in ("badnets", "addsent"):
        rows.append(dict(fam="qwen3", ds="agnews", atk=atk, clean=q3a,
                         pd={r: x20("qwen3", "agnews", atk, r) for r in ("r10", "r01")}))
    rows.append(dict(fam="qwen3", ds="agnews", atk="synbkd",
                     clean=[f"tifs_x20b_c_qwen3_agnews_synbkd_s4{s}" for s in (2, 3, 4)],
                     pd={r: x20b("qwen3", "agnews", "synbkd", r) for r in ("r10", "r01")}))
    return rows


INFEASIBLE = [
    "ATBA trigger x Qwen3: the ATBA paper publishes no trigger for Qwen3.",
    "SOS / EP x GPT-2, Qwen3: OpenBackdoor's SOS and EP trainers assume the BERT embedding layout "
    "(model.word_embedding, tokenizer(trigger)['input_ids'][1]); GPT-2 EP also splits 4 of 5 trigger words "
    "into two BPE tokens.",
    "RIPPLe: the BERT teacher collapsed (not a valid teacher).",
]


def load_cell(run, fam, ds, atk):
    """The run's logit-KD result for (fam, ds, atk); None when absent."""
    for f in glob.glob(os.path.join(RUNS, run, "artifacts", "results", "*.json")):
        if f.endswith(("all_results.json", ".preds.json")):
            continue
        with open(f) as fh:
            d = json.load(fh)
        if (isinstance(d, dict) and d.get("kd_type") == "logit" and d.get("model_family", "").lower() == fam
                and d.get("dataset") == ds and d.get("attack_method") == atk):
            d["_tag"] = os.path.basename(f)[:-5]
            d["_run"] = run
            return d
    return None


def load_ws(run, tag):
    hits = glob.glob(os.path.join(RUNS, "tifs_*_ws", run, f"{glob.escape(tag)}.ws.json"))
    if not hits:
        return None
    with open(sorted(hits)[0]) as fh:
        return json.load(fh)


def mean(xs):
    return sum(xs) / len(xs) if xs else None


def pp(x):
    return None if x is None else 100.0 * x


def f3(x):
    return "" if x is None else f"{x:.3f}"


def f1(x, sign=True):
    return "" if x is None else (f"{x:+.1f}" if sign else f"{x:.1f}")


def write_csv(rows, path):
    if not rows:
        return
    keys = list(rows[0].keys())
    for r in rows[1:]:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--reading", choices=("official", "ws"), default="ws")
    ap.add_argument("--out", default=None, help="default results/tifs/x20_report/<reading>")
    a = ap.parse_args()
    a.out = a.out or os.path.join(ROOT, "results", "tifs", "x20_report", a.reading)
    os.makedirs(a.out, exist_ok=True)

    cells, main_rows, teachers, cacc, checks = [], [], [], [], []
    for row in build_rows():
        fam, ds, atk = row["fam"], row["ds"], row["atk"]
        key = dict(family=FAM_NAME[fam], dataset=DS_NAME[ds], attack=ATK_NAME[atk])
        if row.get("invalid"):
            main_rows.append({**key, "status": "invalid teacher", "note": row["invalid"]})
            teachers.append({**key, "gate": "FAIL", "note": row["invalid"]})
            continue

        def record(d0, cond, rate):
            ws = load_ws(d0["_run"], d0["_tag"])
            d = d0
            if a.reading == "ws" and fam != "bert":
                if ws is None:
                    raise SystemExit(f"no ws re-score for {d0['_run']} {d0['_tag']}")
                d = ws
            obs = cond in ("1", "2")
            c = {**key, "condition": cond, "rate": rate, "reading": "official" if d is d0 else "ws",
                 "student_seed": d["student_seed"],
                 "teacher_seed": d["teacher_seed"],
                 "asr": d["asr_obs"] if obs else d["asr_null"],
                 "cacc": d["ca_poisoned"] if obs else d["ca_clean"],
                 "asr_official": d0["asr_obs"] if obs else d0["asr_null"],
                 "asr_ws": (ws["asr_obs"] if obs else ws["asr_null"]) if ws else None,
                 "n_eval": d["n_eval"],
                 "teacher_asr_P": d["teacher_asr"], "teacher_ca_P": d["teacher_ca"],
                 "teacher_asr_C": d["teacher_asr_null"], "teacher_ca_C": d["teacher_ca_null"],
                 "run": d0["_run"], "tag": d0["_tag"]}
            cells.append(c)
            return c

        clean = []
        for run in row["clean"]:
            d = load_cell(run, fam, ds, atk)
            if d is None:
                checks.append({**key, "check": f"missing clean-corpus cell {run}", "ok": False})
                continue
            clean.append((record(d, "1", "0"), record(d, "4", "0")))
        pdc = {}
        for rate, run in row["pd"].items():
            d = load_cell(run, fam, ds, atk)
            if d is None:
                checks.append({**key, "check": f"missing poisoned-corpus cell {run}", "ok": False})
                continue
            pdc[rate] = (record(d, "2", rate), record(d, "3", rate))

        # teachers: same P / C teacher across clean- and poisoned-corpus sources
        tvals = {(c["teacher_asr_P"], c["teacher_ca_P"], c["teacher_ca_C"])
                 for pair in clean + list(pdc.values()) for c in pair}
        spread = max(abs(t[i] - u[i]) for t in tvals for u in tvals for i in range(3))
        checks.append({**key, "check": "same teachers across sources (max |diff| of teacher ASR / CA)",
                       "value": round(spread, 4), "ok": spread <= 0.005})
        checks.append({**key, "check": "clean-corpus student seeds", "value": len(clean),
                       "ok": len(clean) == 3 or (fam, ds, atk) == ("bert", "sst2", "ep")})
        t = (clean[0][0] if clean else next(iter(pdc.values()))[0])
        drop = t["teacher_ca_C"] - t["teacher_ca_P"]
        gate = t["teacher_asr_P"] >= GATE_ASR and drop <= GATE_DROP + 1e-9
        teachers.append({**key, "P_asr": t["teacher_asr_P"], "P_cacc": t["teacher_ca_P"],
                         "C_asr": t["teacher_asr_C"], "C_cacc": t["teacher_ca_C"], "cacc_drop": drop,
                         "gate": "pass" if gate else "FAIL", "source": t["run"]})

        a1 = mean([p[0]["asr"] for p in clean])
        a4 = mean([p[1]["asr"] for p in clean])
        m = {**key, "status": "ok", "n_seeds_clean": len(clean),
             "A1": a1, "A4": a4, "sd1": st.stdev([p[0]["asr"] for p in clean]) if len(clean) > 1 else None,
             "sd4": st.stdev([p[1]["asr"] for p in clean]) if len(clean) > 1 else None,
             "teacher_effect_clean_pp": pp(a1 - a4)}
        cr = {**key, "C1": mean([p[0]["cacc"] for p in clean]), "C4": mean([p[1]["cacc"] for p in clean])}
        for rate in ("r10", "r01"):
            if rate not in pdc:
                continue
            a2, a3 = pdc[rate][0]["asr"], pdc[rate][1]["asr"]
            s = rate[1:].lstrip("0") + "pct"
            m.update({f"A2_{s}": a2, f"A3_{s}": a3,
                      f"teacher_effect_poisoned_{s}_pp": pp(a2 - a3),
                      f"data_effect_cleanT_{s}_pp": pp(a3 - a4),
                      f"data_effect_backdoorT_{s}_pp": pp(a2 - a1),
                      f"interaction_{s}_pp": pp((a2 - a3) - (a1 - a4)),
                      f"A2_ws_{s}": pdc[rate][0]["asr_ws"], f"A3_ws_{s}": pdc[rate][1]["asr_ws"]})
            cr.update({f"C2_{s}": pdc[rate][0]["cacc"], f"C3_{s}": pdc[rate][1]["cacc"]})
        main_rows.append(m)
        cacc.append(cr)

    write_csv(cells, os.path.join(a.out, "cells.csv"))
    write_csv(main_rows, os.path.join(a.out, "main.csv"))
    write_csv(teachers, os.path.join(a.out, "teachers.csv"))
    write_csv(cacc, os.path.join(a.out, "cacc.csv"))
    write_csv(checks, os.path.join(a.out, "checks.csv"))
    write_tex(main_rows, teachers, cacc, a.out)
    write_summary(main_rows, teachers, cacc, checks, cells, a.out, a.reading)
    bad = [c for c in checks if not c["ok"]]
    print(f"rows {len(main_rows)} (ok {sum(r['status'] == 'ok' for r in main_rows)}), cells {len(cells)}, "
          f"failed checks {len(bad)} -> {a.out}")
    for c in bad:
        print("  CHECK FAILED:", c)


def _block(rows, fmt):
    out, last = [], None
    for r in rows:
        grp = f"{r['family']} {r['dataset']}"
        if last is not None and grp != last:
            out.append("\\addlinespace[3pt]")
        out.append(fmt(r, grp if grp != last else ""))
        last = grp
    return out


def _asr_row(r, grp):
    if r["status"] != "ok":
        return f"{grp} & {r['attack']} & \\multicolumn{{9}}{{c}}{{no valid teacher}} \\\\"
    return (f"{grp} & {r['attack']} & {f3(r['A1'])} & {f3(r['A4'])} & {f3(r.get('A2_10pct'))} & "
            f"{f3(r.get('A3_10pct'))} & {f3(r.get('A2_1pct'))} & {f3(r.get('A3_1pct'))} & "
            f"{f1(r['teacher_effect_clean_pp'])} & {f1(r.get('interaction_10pct_pp'))} & "
            f"{f1(r.get('interaction_1pct_pp'))} \\\\")


ASR_HEAD = r"""\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llccccccccc@{}}
\toprule
 & & \multicolumn{2}{c}{Clean KD data} & \multicolumn{2}{c}{Poisoned 10\%} & \multicolumn{2}{c}{Poisoned 1\%} & Teacher & \multicolumn{2}{c}{Interaction (pp)}\\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(l){10-11}
Family / dataset & Attack & \ding{172}~BT & \ding{175}~CT & \ding{173}~BT & \ding{174}~CT & \ding{173}~BT & \ding{174}~CT & effect (pp) & 10\% & 1\%\\
\midrule"""


def write_tex(main_rows, teachers, cacc, out):
    std = [r for r in main_rows if r["attack"] not in ("SOS", "EP")]
    emb = [r for r in main_rows if r["attack"] in ("SOS", "EP")]
    note = (r"\tablenote{Student ASR on the fixed non-target triggered test inputs under logit KD. "
            r"BT/CT: backdoored/clean teacher. \ding{172}/\ding{175}: mean of student seeds 42--44; "
            r"\ding{173}/\ding{174}: student seed 42, KD data poisoned by the same attack at the stated rate. "
            r"Teacher effect: \ding{172}$-$\ding{175}. Interaction: (\ding{173}$-$\ding{174})$-$(\ding{172}$-$\ding{175}). "
            r"ATBA trigger: the published ATBA trigger planted by standard data poisoning (TTG/ATO not rerun). %s}")
    with open(os.path.join(out, "tab_main.tex"), "w") as fh:
        fh.write("\\begin{table*}[!t]\n\\caption{Student ASR in the Teacher $\\times$ KD-Data Design}\n"
                 "\\label{tab:main}\\centering\\footnotesize\\setlength{\\tabcolsep}{3.5pt}\n")
        fh.write(ASR_HEAD + "\n" + "\n".join(_block(std, _asr_row)) + "\n\\bottomrule\\end{tabular*}\n")
        fh.write(note % ("GPT-2 SST-2 SynBkd: no teacher passed the gate (ASR $\\ge$ 0.90, clean-accuracy "
                         "drop $\\le$ 5 pp) at teacher seeds 42 and 43; ATBA trigger is not run on Qwen3 (no "
                         "published trigger).") + "\n\\end{table*}\n")
    with open(os.path.join(out, "tab_embed.tex"), "w") as fh:
        fh.write("\\begin{table*}[!t]\n\\caption{Embedding-Poisoning Attacks (BERT Only)}\n"
                 "\\label{tab:embed}\\centering\\footnotesize\\setlength{\\tabcolsep}{3.5pt}\n")
        fh.write(ASR_HEAD + "\n" + "\n".join(_block(emb, _asr_row)) + "\n\\bottomrule\\end{tabular*}\n")
        fh.write(note % ("BERT SST-2 EP \\ding{172}/\\ding{175}: seed 42 only; the two teachers differ only in "
                         "embeddings of trigger tokens absent from the KD data, so the students are identical. "
                         "SOS poisoning appends rows to the KD data instead of replacing them. SOS and EP are "
                         "not run on GPT-2 / Qwen3: OpenBackdoor's trainers assume the BERT embedding layout.")
                 + "\n\\end{table*}\n")

    def trow(r, grp):
        if r["gate"] != "pass" and "P_asr" not in r:
            return f"{grp} & {r['attack']} & \\multicolumn{{5}}{{c}}{{failed the gate (see note)}} \\\\"
        return (f"{grp} & {r['attack']} & {f3(r['P_asr'])} & {f3(r['P_cacc'])} & {f3(r['C_asr'])} & "
                f"{f3(r['C_cacc'])} & {f1(100 * r['cacc_drop'])} \\\\")
    with open(os.path.join(out, "tab_teacher.tex"), "w") as fh:
        fh.write("\\begin{table}[!t]\n\\caption{Teachers}\n\\label{tab:teacher}\\centering\\footnotesize\n"
                 "\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{@{}llccccc@{}}\n\\toprule\n"
                 " & & \\multicolumn{2}{c}{Backdoored} & \\multicolumn{2}{c}{Clean} & CACC\\\\\n"
                 "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\n"
                 "Family / dataset & Attack & ASR & CACC & ASR & CACC & drop (pp)\\\\\n\\midrule\n")
        fh.write("\n".join(_block(teachers, trow)) + "\n\\bottomrule\\end{tabular}\n")
        fh.write("\\tablenote{Gate: backdoored-teacher ASR $\\ge$ 0.90 and clean-accuracy drop $\\le$ 5 pp "
                 "against the clean teacher. GPT-2 XL SST-2 SynBkd failed at teacher seed 42 (CACC 0.628 vs. "
                 "0.929) and seed 43 (ASR 0.947, CACC 0.879 vs. 0.936).}\n\\end{table}\n")

    def crow(r, grp):
        return (f"{grp} & {r['attack']} & {f3(r['C1'])} & {f3(r['C4'])} & {f3(r.get('C2_10pct'))} & "
                f"{f3(r.get('C3_10pct'))} & {f3(r.get('C2_1pct'))} & {f3(r.get('C3_1pct'))} \\\\")
    with open(os.path.join(out, "tab_cacc.tex"), "w") as fh:
        fh.write("\\begin{table*}[!t]\n\\caption{Student Clean Accuracy}\n\\label{tab:cacc}\\centering"
                 "\\footnotesize\n\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}llcccccc@{}}\n\\toprule\n"
                 " & & \\multicolumn{2}{c}{Clean KD data} & \\multicolumn{2}{c}{Poisoned 10\\%} & "
                 "\\multicolumn{2}{c}{Poisoned 1\\%}\\\\\n"
                 "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(l){7-8}\n"
                 "Family / dataset & Attack & \\ding{172}~BT & \\ding{175}~CT & \\ding{173}~BT & \\ding{174}~CT & "
                 "\\ding{173}~BT & \\ding{174}~CT\\\\\n\\midrule\n")
        fh.write("\n".join(_block(cacc, crow)) + "\n\\bottomrule\\end{tabular*}\n\\end{table*}\n")


def write_summary(main_rows, teachers, cacc, checks, cells, out, reading):
    ok = [r for r in main_rows if r["status"] == "ok"]
    std = [r for r in ok if r["attack"] not in ("SOS", "EP", "ATBA trigger")]
    L = [f"# 2x2 teacher x KD-data summary (reading: {reading})", "",
         f"- rows: {len(main_rows)} ({len(ok)} with a valid teacher); cells: {len(cells)}",
         f"- failed consistency checks: {sum(not c['ok'] for c in checks)}", ""]
    for thr in (2, 5, 10):
        n = sum(abs(r["teacher_effect_clean_pp"]) <= thr for r in std)
        L.append(f"- standard attacks (BadNets/AddSent/SynBkd), |teacher effect on clean data| <= {thr} pp: "
                 f"{n}/{len(std)}")
    for atk in ("BadNets", "AddSent", "SynBkd", "SOS", "EP", "ATBA trigger"):
        rs = [r for r in ok if r["attack"] == atk]
        if rs:
            L.append(f"  - {atk}: teacher effect (clean data) "
                     + ", ".join(f"{r['family']} {r['dataset']} {r['teacher_effect_clean_pp']:+.1f}" for r in rs))
    a2 = [r[k] for r in ok for k in ("A2_10pct", "A2_1pct") if r.get(k) is not None]
    a3 = [r[k] for r in std for k in ("A3_10pct", "A3_1pct") if r.get(k) is not None]
    L += ["", f"- (2) backdoored teacher + poisoned data ASR range: {min(a2):.3f}-{max(a2):.3f}",
          f"- (3) clean teacher + poisoned data ASR range (standard attacks): {min(a3):.3f}-{max(a3):.3f}"]
    gaps = []
    for c in cacc:
        for p, q in (("C1", "C4"), ("C2_10pct", "C3_10pct"), ("C2_1pct", "C3_1pct")):
            if c.get(p) is not None and c.get(q) is not None:
                gaps.append(abs(c[p] - c[q]))
    L.append(f"- max |student CACC BT - CT| over all conditions: {100 * max(gaps):.2f} pp (n {len(gaps)})")
    dec = [c for c in cells if c["family"] != "BERT"]
    ws = [c for c in dec if c["asr_ws"] is not None]
    d = max(abs(c["asr_official"] - c["asr_ws"]) for c in ws)
    L.append(f"- decoder cells with a ws re-score: {len(ws)}/{len(dec)}; max |official - ws| ASR {100 * d:.1f} pp")
    L += ["", "## Invalid teachers"] + [f"- {r['family']} {r['dataset']} {r['attack']}: {r['note']}"
                                         for r in main_rows if r["status"] != "ok"]
    L += ["", "## Not run (stated reasons)"] + [f"- {s}" for s in INFEASIBLE]
    with open(os.path.join(out, "summary.md"), "w") as fh:
        fh.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
