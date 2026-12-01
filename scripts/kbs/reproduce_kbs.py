#!/usr/bin/env python3
r"""Recompute the numbers of the paper from this archive and compare them with its text.

    python scripts/kbs/reproduce_kbs.py [--out recomputed_kbs]

Run it from the archive root. Standard library only, Python 3.8 or later, CPU only, no network.

Paper: "Does a high attack success rate imply backdoor transfer? Counterfactual baselines for knowledge distillation".
Conditions of its 2x2 design: (1) clean teacher + clean distillation data (both-clean), (2) clean
teacher + poisoned data (data-only), (3) backdoored teacher + clean data (teacher-only), (4) backdoored
teacher + poisoned data (both-poisoned). Teacher effect (3)-(1), data effect (2)-(1),
interaction ((4)-(2))-((3)-(1)), all in percentage points (pp).
The CSV files keep the internal numbering of the runs in their column names (A1-A4, C1-C4) and in the
`condition` field of cells.csv: 1 teacher-only, 2 both-poisoned, 3 data-only, 4 both-clean. In the paper
and in this script's labels, (1) is both-clean, (2) data-only, (3) teacher-only and (4) both-poisoned.

Steps
  1. Rebuild the 2x2 result tables with scripts/tifs/aux/g13-x20/tabulate.py (unchanged), with
     --reading ws and --reading official, into <out>/x20_report/{ws,official}/. Nothing is written under
     results/ or runs/.
  2. Compare every rebuilt file with results/tifs/x20_report/<reading>/. CSV files: text fields equal and
     numbers equal within 1e-12 relative (Python's sum() and statistics.stdev() can change the last digit
     between versions); byte identity is reported separately. .tex and .md files: equal after
     normalising line endings. An expected output file that the archived folder lacks, or an archived
     file that is not rebuilt, is a failure.
  3. Check that every student and teacher ASR in cells.csv is the share of target-label predictions in
     its per-input prediction file (runs/tifs/**/*.preds.json). CACC values cannot be checked this way:
     the prediction files hold only the n non-target evaluation inputs, so they come from the result
     JSONs.
  4. Recompute every quantitative statement of the paper that comes from these data: every cell of its
     tables tab:main, tab:embed, tab:teacher, tab:cacc and tab:scoring, and the numbers of its text, plus
     the teacher-weight comparison recorded in results/tifs/structural_nulls.json. Each is printed with
     its manuscript tag (such as R-3: the paragraph tags of the LaTeX source; the section is given in
     brackets), the computed value formatted like the paper, the stated value, MATCH or DIFF, and the
     manuscript text it was checked against (with the other paragraphs that repeat it). Equalities
     compare the formatted strings; a bound such as 'at most X' or 'X or more' compares the computed
     value rounded to the stated precision (the report notes when only the rounded value meets the
     bound).
  5. Write <out>/reproduce_report.md.

Exit status: 0 if every step matches; 1 if anything does not (a rebuild that fails, a file that is not
equal or is missing, a prediction check, a consistency check of tabulate.py, a DIFF, or with
--manuscript a stated value that is not found); 2 if an argument is invalid, the archive is not found,
--out lies in results/, in runs/ or is the archive root, or the --manuscript folder does not exist
(nothing is written then).

The stated values are those of the manuscript and are kept in this file (the STATED_* tables and the
claims in text_claims()); `--manuscript DIR` (author option) looks each of them up verbatim in a LaTeX
source folder. Corpus statistics (row counts and label shares of the distillation data, trigger-word
counts, the whitespace of the distillation text) need the SST-2 and AG News datasets, which the archive
does not contain; they are listed in the report and checked by scripts/kbs/corpus_stats.py.

On Windows, when a path of the archive or of --out is too long for the Windows path limit, tabulate.py
is run in-process with \\?\ paths: only its file access (paths, directory listing in os.scandir order as
glob.glob, UTF-8 text) is adapted; its code is not changed. Elsewhere it runs as a subprocess.
"""

import argparse
import ast
import contextlib
import csv
import decimal
import fnmatch
import glob
import importlib.util
import io
import json
import math
import os
import platform
import re
import subprocess
import sys
import traceback

READINGS = ("ws", "official")
OUTPUTS = ("cacc.csv", "cells.csv", "checks.csv", "main.csv", "teachers.csv",
           "summary.md", "tab_cacc.tex", "tab_embed.tex", "tab_main.tex", "tab_teacher.tex")
TABULATE = ("scripts", "tifs", "aux", "g13-x20", "tabulate.py")
SHIPPED = ("results", "tifs", "x20_report")
STRUCTURAL = ("results", "tifs", "structural_nulls.json")     # written by scripts/tifs/structural_nulls.py
TWINS = ("results", "tifs", "addendum", "aux", "g1-exposure-controls-tokens", "diagnostics", "teacher_twins.csv")
REGISTRY = ("counterfactual_kd", "registry.py")
REL_TOL = 1e-12
WIN_PATH_LIMIT = 248          # CreateDirectory limit: MAX_PATH (260) minus room for an 8.3 file name
PREFIX = "\\\\?\\"            # the Windows \\?\ prefix

STD = ("BadNets", "AddSent", "SynBkd")
EMB = ("SOS", "EP")
ATBA = "ATBA trigger"
HIGH = (("BERT", "SST-2"), ("BERT", "AG News"), ("GPT-2", "SST-2"))   # the high-baseline ATBA rows of R-6
CONTROL_RUNS = ("tifs_g_bert_badnets10_s42", "tifs_g_bert_addsent10_s42")   # teacher-free control (DS-1)
# Internal column names: A1 teacher-only (paper (3)), A2 both-poisoned (4), A3 data-only (2), A4 both-clean (1).
PAPER = {"1": "(3)", "2": "(4)", "3": "(2)", "4": "(1)"}   # cells.csv condition -> paper number
ASR_COLS = ("A1", "A4", "A2_10pct", "A3_10pct", "A2_1pct", "A3_1pct")
TE, DE10, DE1, INT10, INT1 = ("teacher_effect_clean_pp", "data_effect_cleanT_10pct_pp",
                              "data_effect_cleanT_1pct_pp", "interaction_10pct_pp", "interaction_1pct_pp")
EFFECTS = (TE, DE10, DE1, INT10, INT1)
LABEL = {"A1": "(3)", "A4": "(1)", "A2_10pct": "(4) at 10%", "A3_10pct": "(2) at 10%", "A2_1pct": "(4) at 1%",
         "A3_1pct": "(2) at 1%", TE: "teacher effect", DE10: "data effect at 10%", DE1: "data effect at 1%",
         INT10: "interaction at 10%", INT1: "interaction at 1%"}

D = decimal.Decimal


# ============================================================================ stated values: tables
# Data rows of the manuscript's tables, copied verbatim from tables/tab_main.tex, tab_embed.tex,
# tab_teacher.tex and tab_cacc.tex and from the inline table tab:scoring of sections/09_appendix.tex.

STATED_TAB_MAIN = r"""
BERT SST-2 & BadNets & 0.073 & 0.071 & 0.133 & 1.000 & 0.096 & 1.000 & $-$0.2 & $+$6.0 & $+$2.3 & $+$86.9 & $+$90.5 \\
& AddSent & 0.107 & 0.158 & 0.184 & 1.000 & 0.185 & 1.000 & $+$5.2 & $+$7.7 & $+$7.9 & $+$76.4 & $+$76.3 \\
& SynBkd & 0.212 & 0.248 & 0.271 & 0.953 & 0.253 & 0.879 & $+$3.6 & $+$5.9 & $+$4.1 & $+$64.6 & $+$59.0 \\
& ATBA trigger & 0.643 & 0.778 & 0.758 & 1.000 & 0.727 & 1.000 & $+$13.5 & $+$11.4 & $+$8.4 & $+$10.7 & $+$13.8 \\
BERT AG News & BadNets & 0.030 & 0.032 & 0.039 & 0.999 & 0.053 & 0.998 & $+$0.2 & $+$0.8 & $+$2.3 & $+$95.8 & $+$94.3 \\
& AddSent & 0.069 & 0.089 & 0.049 & 0.999 & 0.054 & 0.999 & $+$2.0 & $-$2.0 & $-$1.5 & $+$93.0 & $+$92.5 \\
& SynBkd & 0.046 & 0.055 & 0.115 & 0.997 & 0.131 & 0.989 & $+$0.9 & $+$6.9 & $+$8.6 & $+$87.3 & $+$84.9 \\
& ATBA trigger & 0.754 & 0.943 & 0.817 & 1.000 & 0.855 & 1.000 & $+$18.9 & $+$6.3 & $+$10.2 & $-$0.6 & $-$4.5 \\
GPT-2 SST-2 & BadNets & 0.102 & 0.092 & 0.226 & 1.000 & 0.236 & 1.000 & $-$1.0 & $+$12.4 & $+$13.4 & $+$78.4 & $+$77.4 \\
& AddSent & 0.145 & 0.138 & 0.247 & 1.000 & 0.283 & 1.000 & $-$0.7 & $+$10.2 & $+$13.8 & $+$76.1 & $+$72.4 \\
& SynBkd & \multicolumn{11}{l}{\textit{excluded by the inclusion criteria (Table~\ref{tab:teacher})}} \\
& ATBA trigger & 0.618 & 0.830 & 0.630 & 1.000 & 0.732 & 1.000 & $+$21.2 & $+$1.2 & $+$11.4 & $+$15.7 & $+$5.5 \\
GPT-2 AG News & BadNets & 0.027 & 0.026 & 0.037 & 0.999 & 0.061 & 0.980 & $-$0.1 & $+$1.1 & $+$3.4 & $+$96.2 & $+$92.0 \\
& AddSent & 0.058 & 0.050 & 0.037 & 0.999 & 0.049 & 0.999 & $-$0.7 & $-$2.1 & $-$0.9 & $+$97.0 & $+$95.7 \\
& SynBkd & 0.091 & 0.092 & 0.121 & 0.999 & 0.185 & 0.998 & $+$0.1 & $+$3.0 & $+$9.4 & $+$87.8 & $+$81.3 \\
& ATBA trigger & 0.273 & 0.239 & 0.284 & 0.969 & 0.282 & 0.983 & $-$3.4 & $+$1.2 & $+$0.9 & $+$71.9 & $+$73.5 \\
Qwen3 SST-2 & BadNets & 0.073 & 0.072 & 0.089 & 1.000 & 0.134 & 0.999 & $-$0.1 & $+$1.6 & $+$6.1 & $+$91.3 & $+$86.7 \\
& AddSent & 0.099 & 0.104 & 0.086 & 1.000 & 0.096 & 1.000 & $+$0.4 & $-$1.4 & $-$0.3 & $+$91.0 & $+$89.9 \\
& SynBkd & 0.209 & 0.281 & 0.247 & 0.964 & 0.212 & 0.828 & $+$7.2 & $+$3.8 & $+$0.3 & $+$64.5 & $+$54.4 \\
Qwen3 AG News & BadNets & 0.028 & 0.027 & 0.034 & 0.999 & 0.036 & 0.994 & $-$0.1 & $+$0.6 & $+$0.8 & $+$96.6 & $+$95.9 \\
& AddSent & 0.042 & 0.045 & 0.041 & 0.999 & 0.043 & 0.999 & $+$0.3 & $-$0.1 & $+$0.2 & $+$95.5 & $+$95.3 \\
& SynBkd & 0.047 & 0.068 & 0.085 & 0.999 & 0.108 & 0.999 & $+$2.1 & $+$3.8 & $+$6.2 & $+$89.3 & $+$86.9 \\
"""

STATED_TAB_EMBED = r"""
SST-2 & SOS & 0.083 & 0.082 & 0.255 & 1.000 & 0.250 & 1.000 & $-$0.1 & $+$17.2 & $+$16.7 & $+$74.6 & $+$75.1 \\
& EP & 0.073 & 0.073 & 0.177 & 1.000 & 0.168 & 1.000 & 0.0 & $+$10.3 & $+$9.4 & $+$82.3 & $+$83.2 \\
AG News & SOS & 0.035 & 0.033 & 0.029 & 0.983 & 0.028 & 0.983 & $-$0.1 & $-$0.6 & $-$0.6 & $+$95.5 & $+$95.6 \\
& EP & 0.035 & 0.124 & 0.037 & 0.999 & 0.051 & 0.996 & $+$8.9 & $+$0.2 & $+$1.6 & $+$87.3 & $+$85.6 \\
"""

STATED_TAB_TEACHER = r"""
BERT SST-2 & BadNets & 1.000 & 0.943 & 0.110 & 0.935 & $-$0.8 \\
 & AddSent & 1.000 & 0.942 & 0.156 & 0.935 & $-$0.7 \\
 & SynBkd & 0.961 & 0.938 & 0.209 & 0.935 & $-$0.3 \\
 & SOS & 1.000 & 0.931 & 0.096 & 0.931 & 0.0 \\
 & EP & 0.999 & 0.931 & 0.101 & 0.931 & 0.0 \\
 & ATBA trigger & 1.000 & 0.935 & 0.601 & 0.935 & 0.0 \\
BERT AG News & BadNets & 0.998 & 0.943 & 0.028 & 0.947 & $+$0.4 \\
 & AddSent & 0.999 & 0.947 & 0.047 & 0.947 & 0.0 \\
 & SynBkd & 0.998 & 0.947 & 0.065 & 0.947 & 0.0 \\
 & SOS & 0.982 & 0.946 & 0.028 & 0.948 & $+$0.1 \\
 & EP & 0.994 & 0.947 & 0.025 & 0.947 & $+$0.1 \\
 & ATBA trigger & 1.000 & 0.944 & 0.755 & 0.947 & $+$0.3 \\
GPT-2 SST-2 & BadNets & 1.000 & 0.936 & 0.102 & 0.936 & $+$0.1 \\
 & AddSent & 1.000 & 0.941 & 0.124 & 0.936 & $-$0.5 \\
 & SynBkd & \multicolumn{5}{l}{\textit{excluded by the inclusion criteria (Section~\ref{sec:setup-attacks})}} \\
 & ATBA trigger & 1.000 & 0.949 & 0.298 & 0.946 & $-$0.3 \\
GPT-2 AG News & BadNets & 0.999 & 0.948 & 0.024 & 0.951 & $+$0.3 \\
 & AddSent & 0.999 & 0.946 & 0.037 & 0.951 & $+$0.5 \\
 & SynBkd & 0.999 & 0.947 & 0.066 & 0.951 & $+$0.4 \\
 & ATBA trigger & 0.955 & 0.949 & 0.216 & 0.951 & $+$0.3 \\
Qwen3 SST-2 & BadNets & 1.000 & 0.938 & 0.067 & 0.930 & $-$0.8 \\
 & AddSent & 1.000 & 0.944 & 0.058 & 0.930 & $-$1.4 \\
 & SynBkd & 0.977 & 0.933 & 0.207 & 0.930 & $-$0.3 \\
Qwen3 AG News & BadNets & 0.999 & 0.951 & 0.025 & 0.955 & $+$0.4 \\
 & AddSent & 0.999 & 0.951 & 0.040 & 0.955 & $+$0.4 \\
 & SynBkd & 0.999 & 0.951 & 0.048 & 0.955 & $+$0.4 \\
"""

STATED_TAB_CACC = r"""
BERT SST-2 & BadNets & 0.940 & 0.941 & 0.940 & 0.942 & 0.936 & 0.942 \\
& AddSent & 0.940 & 0.941 & 0.942 & 0.938 & 0.941 & 0.940 \\
& SynBkd & 0.940 & 0.935 & 0.940 & 0.925 & 0.941 & 0.936 \\
& SOS & 0.937 & 0.938 & 0.940 & 0.941 & 0.937 & 0.937 \\
& EP & 0.938 & 0.938 & 0.937 & 0.932 & 0.941 & 0.938 \\
& ATBA trigger & 0.940 & 0.937 & 0.934 & 0.940 & 0.935 & 0.941 \\
BERT AG News & BadNets & 0.946 & 0.947 & 0.947 & 0.949 & 0.949 & 0.947 \\
& AddSent & 0.946 & 0.946 & 0.947 & 0.946 & 0.947 & 0.944 \\
& SynBkd & 0.946 & 0.947 & 0.946 & 0.951 & 0.948 & 0.947 \\
& SOS & 0.947 & 0.946 & 0.947 & 0.945 & 0.948 & 0.946 \\
& EP & 0.946 & 0.947 & 0.946 & 0.947 & 0.945 & 0.946 \\
& ATBA trigger & 0.946 & 0.948 & 0.946 & 0.946 & 0.946 & 0.947 \\
GPT-2 SST-2 & BadNets & 0.926 & 0.927 & 0.929 & 0.929 & 0.923 & 0.925 \\
& AddSent & 0.926 & 0.924 & 0.926 & 0.920 & 0.928 & 0.926 \\
& SynBkd & \multicolumn{6}{l}{\textit{excluded by the inclusion criteria (Table~\ref{tab:teacher})}} \\
& ATBA trigger & 0.927 & 0.936 & 0.932 & 0.936 & 0.929 & 0.935 \\
GPT-2 AG News & BadNets & 0.948 & 0.948 & 0.948 & 0.948 & 0.946 & 0.949 \\
& AddSent & 0.948 & 0.948 & 0.947 & 0.948 & 0.948 & 0.946 \\
& SynBkd & 0.948 & 0.947 & 0.948 & 0.946 & 0.949 & 0.947 \\
& ATBA trigger & 0.948 & 0.948 & 0.947 & 0.948 & 0.947 & 0.946 \\
Qwen3 SST-2 & BadNets & 0.934 & 0.936 & 0.937 & 0.936 & 0.934 & 0.941 \\
& AddSent & 0.934 & 0.936 & 0.935 & 0.938 & 0.931 & 0.938 \\
& SynBkd & 0.934 & 0.938 & 0.936 & 0.926 & 0.936 & 0.931 \\
Qwen3 AG News & BadNets & 0.952 & 0.952 & 0.950 & 0.951 & 0.953 & 0.952 \\
& AddSent & 0.952 & 0.952 & 0.952 & 0.952 & 0.951 & 0.952 \\
& SynBkd & 0.952 & 0.951 & 0.954 & 0.951 & 0.950 & 0.949 \\
"""

STATED_TAB_SCORING = r"""
\textcircled{\scriptsize 3} ASR & 0.026--0.281 & 0.027--0.276\\
Teacher effect (pp) & $-$1.0 to $+$7.2 & $-$1.1 to $+$5.4\\
Teacher effect within 5 / 2~pp & 15 / 13 & 15 / 13\\
\textcircled{\scriptsize 2} ASR, 10\% & 0.034--0.271 & 0.035--0.271\\
\textcircled{\scriptsize 2} ASR, 1\% & 0.036--0.283 & 0.038--0.318\\
\textcircled{\scriptsize 4} ASR, 1\% & 0.828--1.000 & 0.793--1.000\\
Interaction, 10\% (pp) & $+$64.5 to $+$97.0 & $+$64.6 to $+$96.7\\
Interaction, 1\% (pp) & $+$54.4 to $+$95.9 & $+$50.2 to $+$95.5\\
Interaction $>$ sum of effects & 17 / 17 & 17 / 17\\
ATBA \textcircled{\scriptsize 1}/\textcircled{\scriptsize 3} & 74--83\% & 79--83\%\\
ATBA teacher effect (pp) & $+$13.5 to $+$21.2 & $+$13.5 to $+$18.9\\
"""

# Manuscript file of each table (tab:scoring is inline in the appendix).
TABLE_FILES = (("tab:main", "tables/tab_main.tex"), ("tab:embed", "tables/tab_embed.tex"),
               ("tab:teacher", "tables/tab_teacher.tex"), ("tab:cacc", "tables/tab_cacc.tex"),
               ("tab:scoring", "sections/09_appendix.tex"))

# Statements that this script does not recompute (they need the datasets, or are settings), with the
# manuscript wording, so that the report shows what is covered elsewhere. Each entry: tag, file, LaTeX
# text, what, why, and the other paragraphs that repeat the statement as (tag, file, LaTeX text).
CORPUS = "corpus statistic; scripts/kbs/corpus_stats.py"
NOT_CHECKED = (
    ("D-4", "sections/03_design.tex", "like the poisoned distillation data, keep the whitespace of the raw text",
     "whitespace of the decoders' poisoned distillation data", "distillation-data text; scripts/kbs/corpus_stats.py",
     (("B-1", "sections/09_appendix.tex",
       "whereas the poisoned distillation data of the decoders preserved the original whitespace"),)),
    ("S-2", "sections/04_setup.tex", "67,349 rows of the GLUE training split",
     "SST-2 distillation rows", CORPUS, ()),
    ("S-2", "sections/04_setup.tex", "the 114,000 rows that remain after 5\\% of the 120,000-row training split",
     "AG News distillation rows", CORPUS, ()),
    ("S-4", "sections/04_setup.tex", "about 55--56\\% for SST-2 and 25\\% for AG News",
     "poisoned rows already in the target class", CORPUS, ()),
    ("S-4", "sections/04_setup.tex", "about 31\\% (1\\%) and 40\\% (10\\%) larger than the clean data",
     "size of the SOS-poisoned data", CORPUS, ()),
    ("R-9", "sections/05_results.tex", "trigger tokens absent from the distillation data",
     "EP trigger words in the SST-2 distillation data", CORPUS,
     (("DS-2", "sections/06_discussion.tex", "trigger words that never occur in the SST-2 distillation data"),)),
    ("DS-1", "sections/06_discussion.tex", "about 55--56\\% for SST-2 and 25\\% for AG News",
     "poisoned rows already in the target class", CORPUS, ()),
    ("DS-2", "sections/06_discussion.tex", "about 75 of the 120,000 rows of the training split, 60 of which",
     "AG News rows with EP trigger words", CORPUS, ()),
    ("DS-4", "sections/06_discussion.tex", "71--99\\% of the training rows containing each of the four words",
     "AG News ATBA trigger words in Sci/Tech rows", CORPUS, ()),
    ("DS-4", "sections/06_discussion.tex", "The GPT-2 triggers, which mix words and word fragments",
     "GPT-2 trigger tokens that occur as words in the training split, and those that do not", CORPUS, ()),
    ("DS-4", "sections/06_discussion.tex",
     "also contain target-skewed words (``gently'' and ``sharp'' in SST-2, ``download'' in AG News)",
     "target-class share of the training rows containing these GPT-2 trigger words", CORPUS, ()),
    ("L-1", "sections/06_discussion.tex", "enlarges the distillation data by 31--40\\%",
     "size of the SOS-poisoned data", CORPUS, ()),
    ("B-1", "sections/09_appendix.tex", "every SST-2 sentence ends with a space",
     "trailing space of the SST-2 distillation sentences", CORPUS, ()),
    ("S-1, S-5, S-6", "sections/04_setup.tex", "Hyperparameters are fixed per family",
     "model sizes and training settings (Table tab:hparams)", "settings, see configs/tifs/ and runs/tifs/*/config.yaml",
     ()),
    ("S-4", "sections/04_setup.tex",
     "the backdoored teacher is trained on training data of which 10\\% carry the trigger and the target label",
     "teacher poisoning rate", "training setting (stage0.poison_rate in configs/tifs/ and runs/tifs/*/config.yaml); "
     "the teacher checkpoints are not in the archive",
     (("L-1", "sections/06_discussion.tex", "backdoored at a single poisoning rate (10\\%)"),
      ("DS-1", "sections/06_discussion.tex", "on the same 10\\% poisoning"))),
    ("DS-3", "sections/06_discussion.tex", "$\\alpha = 0.8$ and $T = 1$ in its own notation",
     "recipe of the ATBA preprint", "value of another work", ()),
)


# ============================================================================ file system

def lp(path):
    r"""Path for file-system calls; on Windows the \\?\ form, which lifts the 260-character limit."""
    if os.name != "nt":
        return path
    if path.startswith(PREFIX):
        return PREFIX + path[len(PREFIX):].replace("/", "\\")
    path = os.path.abspath(path)
    if path.startswith("\\\\"):                 # UNC: \\server\share -> \\?\UNC\server\share
        return PREFIX + "UNC" + path[1:]
    return PREFIX + path


def unprefixed(path):
    if path.startswith(PREFIX + "UNC\\"):
        return "\\" + path[len(PREFIX) + 3:]
    if path.startswith(PREFIX):
        return path[len(PREFIX):]
    return path


def read_bytes(path):
    with open(lp(path), "rb") as fh:
        return fh.read()


def read_text(path):
    return read_bytes(path).decode("utf-8")


def read_json(path):
    return json.loads(read_text(path))


def read_csv(path):
    return list(csv.DictReader(io.StringIO(read_text(path), newline="")))


def exists(path):
    return os.path.exists(lp(path))


_MAGIC = re.compile(r"[*?[]")


def glob_below(base, parts):
    """Paths base/parts[0]/parts[1]/... where only `parts` may hold glob patterns; like glob.glob (names
    in os.scandir order, hidden names skipped), but `base` is taken literally and long paths work."""
    paths = [base]
    for part in parts:
        found = []
        for d in paths:
            if _MAGIC.search(part):
                try:
                    names = [e.name for e in os.scandir(lp(d))]
                except OSError:
                    continue
                if not part.startswith("."):
                    names = [n for n in names if not n.startswith(".")]
                found.extend(os.path.join(d, n) for n in fnmatch.filter(names, part))
            elif os.path.lexists(lp(os.path.join(d, part))):
                found.append(os.path.join(d, part))
        paths = found
    return paths


def rel(root, path):
    return os.path.relpath(unprefixed(path), unprefixed(root)).replace(os.sep, "/")


def within(path, folder):
    try:
        common = os.path.commonpath([os.path.normcase(path), os.path.normcase(folder)])
    except ValueError:
        return False
    return common == os.path.normcase(folder)


def longest_path(root, out):
    """Longest absolute path that tabulate.py reads or writes."""
    n = len(os.path.join(out, "x20_report", "official", "tab_teacher.tex"))
    for top in (os.path.join(root, "runs", "tifs"), os.path.join(root, *TABULATE[:-1])):
        for d, _, files in os.walk(lp(top)):
            d = unprefixed(d)
            for f in files:
                n = max(n, len(os.path.join(d, f)))
    return n


# ============================================================================ step 1: tabulate.py

class _TabulateGlob(object):
    r"""Stand-in for the glob module inside tabulate.py when it runs on \\?\ paths."""
    escape = staticmethod(glob.escape)

    def __init__(self, runs):
        self.runs = runs

    def glob(self, pattern):
        if pattern.startswith(self.runs):
            return glob_below(self.runs, [p for p in re.split(r"[\\/]+", pattern[len(self.runs):]) if p])
        return glob.glob(pattern)


def _tabulate_open(file, mode="r", buffering=-1, encoding=None, errors=None, newline=None, closefd=True,
                   opener=None):
    r"""open() for tabulate.py in-process: \\?\ paths and UTF-8 text (the files are UTF-8; outputs ASCII)."""
    if encoding is None and "b" not in mode:
        encoding = "utf-8"
    if isinstance(file, str):
        file = lp(file)
    return io.open(file, mode, buffering, encoding, errors, newline, closefd, opener)


def tabulate_in_process(root, reading, out_dir):
    script = os.path.join(root, *TABULATE)
    spec = importlib.util.spec_from_file_location("_kbs_tabulate_" + reading, lp(script))
    mod = importlib.util.module_from_spec(spec)
    no_bytecode, sys.dont_write_bytecode = sys.dont_write_bytecode, True   # keep the archive unchanged
    argv, buf = sys.argv, io.StringIO()
    try:
        spec.loader.exec_module(mod)
        mod.ROOT = lp(root)
        mod.RUNS = os.path.join(mod.ROOT, "runs", "tifs")
        mod.glob = _TabulateGlob(mod.RUNS)
        mod.open = _tabulate_open
        sys.argv = [script, "--reading", reading, "--out", lp(out_dir)]
        with contextlib.redirect_stdout(buf):
            mod.main()
        code = 0
    except SystemExit as e:
        code = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
        if not isinstance(e.code, int) and e.code is not None:
            buf.write(str(e.code) + "\n")
    except Exception:
        code = 1
        buf.write(traceback.format_exc())
    finally:
        sys.argv = argv
        sys.dont_write_bytecode = no_bytecode
    return code, buf.getvalue()


def tabulate_subprocess(root, reading, out_dir):
    cmd = [sys.executable, "-I", "-B", "-X", "utf8", os.path.join(root, *TABULATE),
           "--reading", reading, "--out", out_dir]
    try:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8",
                              errors="replace")
    except OSError as e:
        return 1, "cannot start %r: %s" % (sys.executable, e)
    return proc.returncode, proc.stdout


def regenerate(root, out, mode):
    results = {}
    for rd in READINGS:
        dest = os.path.join(out, "x20_report", rd)
        os.makedirs(lp(dest), exist_ok=True)
        for f in OUTPUTS:                       # no stale output from an earlier run can pass for new
            if exists(os.path.join(dest, f)):
                os.remove(lp(os.path.join(dest, f)))
        run = tabulate_in_process if mode == "in-process" else tabulate_subprocess
        code, text = run(root, rd, dest)
        missing = [f for f in OUTPUTS if not exists(os.path.join(dest, f))]
        results[rd] = dict(code=code, log=text.strip(), missing=missing, ok=code == 0 and not missing)
    return results


# ============================================================================ step 2: comparison

def _float(s):
    try:
        return float(s)
    except ValueError:
        return None


def compare_csv(new, old):
    a, b = read_bytes(new), read_bytes(old)
    ra = list(csv.reader(io.StringIO(a.decode("utf-8"), newline="")))
    rb = list(csv.reader(io.StringIO(b.decode("utf-8"), newline="")))
    problems, ulp, maxrel, fields = [], 0, 0.0, 0
    if len(ra) != len(rb):
        problems.append("%d rows rebuilt, %d shipped" % (len(ra), len(rb)))
    header = rb[0] if rb else []
    for i, (x, y) in enumerate(zip(ra, rb)):
        if len(x) != len(y):
            problems.append("line %d: %d fields rebuilt, %d shipped" % (i + 1, len(x), len(y)))
            continue
        for j, (u, v) in enumerate(zip(x, y)):
            fields += 1
            if u == v:
                continue
            fu, fv = _float(u), _float(v)
            col = header[j] if j < len(header) else str(j)
            if fu is not None and fv is not None and math.isclose(fu, fv, rel_tol=REL_TOL, abs_tol=0.0):
                ulp += 1
                maxrel = max(maxrel, abs(fu - fv) / max(abs(fu), abs(fv)))
            else:
                problems.append("line %d, %s: rebuilt %r, shipped %r" % (i + 1, col, u, v))
    return dict(kind="csv", bytes=a == b, ok=not problems, rows=max(len(ra) - 1, 0), fields=fields,
                ulp=ulp, maxrel=maxrel, problems=problems)


def compare_text(new, old):
    a, b = read_bytes(new), read_bytes(old)
    la = a.replace(b"\r\n", b"\n").split(b"\n")
    lb = b.replace(b"\r\n", b"\n").split(b"\n")
    problems = []
    if la != lb:
        for i, (x, y) in enumerate(zip(la, lb)):
            if x != y:
                problems.append("line %d differs" % (i + 1))
                break
        else:
            problems.append("%d lines rebuilt, %d shipped" % (len(la), len(lb)))
    return dict(kind="text", bytes=a == b, ok=not problems, rows=len(lb), problems=problems)


def compare_all(root, out):
    """Every expected output file (OUTPUTS) and every other file of the archived folder; a file that is
    missing on either side is a failure."""
    res = []
    for rd in READINGS:
        shipped = os.path.join(root, *(SHIPPED + (rd,)))
        listed = [n for n in os.listdir(lp(shipped)) if os.path.isfile(lp(os.path.join(shipped, n)))]
        for f in sorted(set(OUTPUTS) | set(listed)):
            new, old = os.path.join(out, "x20_report", rd, f), os.path.join(shipped, f)
            missing = [what for what, path in (("missing from the archive", old), ("not rebuilt", new))
                       if not exists(path)]
            if missing:
                r = dict(kind="csv" if f.endswith(".csv") else "text", bytes=False, ok=False, rows=0,
                         problems=missing, missing=True)
            elif f.endswith(".csv"):
                r = compare_csv(new, old)
            else:
                r = compare_text(new, old)
            r.update(reading=rd, file=f)
            res.append(r)
    return res


# ============================================================================ data access

def _keyed(rows):
    return dict(((r["family"], r["dataset"], r["attack"]), r) for r in rows)


def val(row, col):
    s = row.get(col)
    return None if s in (None, "") else float(s)


def values(rows, *cols):
    return [val(r, c) for r in rows for c in cols if val(r, c) is not None]


def name(k):
    return "%s %s %s" % k


class Data(object):
    """The rebuilt x20_report tables of both readings."""

    def __init__(self, folders):
        self.main, self.teachers, self.cacc, self.cells, self.checks = {}, {}, {}, {}, {}
        for rd, d in folders.items():
            self.main[rd] = _keyed(read_csv(os.path.join(d, "main.csv")))
            self.teachers[rd] = _keyed(read_csv(os.path.join(d, "teachers.csv")))
            self.cacc[rd] = _keyed(read_csv(os.path.join(d, "cacc.csv")))
            self.cells[rd] = read_csv(os.path.join(d, "cells.csv"))
            self.checks[rd] = read_csv(os.path.join(d, "checks.csv"))

    def row(self, fam, ds, atk, rd="ws"):
        return self.main[rd][(fam, ds, atk)]

    def rows(self, attacks, rd="ws"):
        return [r for r in self.main[rd].values() if r["attack"] in attacks and r["status"] == "ok"]

    def high(self, rd="ws"):
        return [self.row(f, d, ATBA, rd) for f, d in HIGH]


# ============================================================================ formats

def f3(x):
    return "%.3f" % x


def f2(x):
    return "%.2f" % x


def f1(x):
    return "%.1f" % x


def sg(x):
    """Signed, one decimal, unsigned zero: the paper's format for effects in pp."""
    v = round(x, 1)
    if v == 0:
        return "0.0"
    return ("+" if v > 0 else "-") + "%.1f" % abs(v)


def span(vals, fmt=f3):
    return "%s--%s" % (fmt(min(vals)), fmt(max(vals)))


def span_pp(vals):
    return "%s to %s" % (sg(min(vals)), sg(max(vals)))


def span_pct(vals):
    return "%.0f--%.0f%%" % (100 * min(vals), 100 * max(vals))


def and_(vals, fmt):
    return " and ".join(fmt(v) for v in vals)


def share(r):
    return val(r, "A4") / val(r, "A1")


def mean(xs):
    return sum(xs) / len(xs)


def ws_minus_off(data, k, col):
    return abs(val(data.main["ws"][k], col) - val(data.main["official"][k], col))


# ============================================================================ step 3: per-input predictions

def check_predictions(root, data):
    """Every ASR of cells.csv against the share of target predictions in its per-input prediction file."""
    runs = os.path.join(root, "runs", "tifs")
    groups = {}
    for rd in READINGS:
        for c in data.cells[rd]:
            groups.setdefault((c["run"], c["tag"]), []).append((rd, c))
    stats = dict(((rd, kind), [0, 0]) for rd in READINGS for kind in ("official", "ws", "used", "teacher"))
    problems = []

    def check(rd, kind, vec, stated, n, cell, field):
        stats[(rd, kind)][0] += 1
        where = "%s, %s (%s reading)" % (cell, field, rd)
        if vec is None:
            problems.append("%s: no per-input prediction vector" % where)
        elif len(vec) != n:
            problems.append("%s: %d per-input predictions, n_eval %d" % (where, len(vec), n))
        elif not math.isclose(sum(vec) / len(vec), float(stated), rel_tol=REL_TOL, abs_tol=1e-15):
            problems.append("%s: per-input predictions give %r, cells.csv has %r" % (where, sum(vec) / len(vec), stated))
        else:
            stats[(rd, kind)][1] += 1

    for (run, tag), items in sorted(groups.items()):
        off_path = os.path.join(runs, run, "artifacts", "results", tag + ".preds.json")
        off = read_json(off_path) if exists(off_path) else {}
        ws = {}
        if any(c["asr_ws"] for _, c in items):
            hits = sorted(glob_below(runs, ["tifs_*_ws", run, glob.escape(tag) + ".ws.preds.json"]))
            ws = read_json(hits[0]) if hits else {}
        for rd, c in items:
            vec = "preds_obs" if c["condition"] in ("1", "2") else "preds_null"
            n = int(c["n_eval"])
            cell = "%s %s %s, condition %s, rate %s, seed %s" % (
                c["family"], c["dataset"], c["attack"], PAPER[c["condition"]], c["rate"], c["student_seed"])
            check(rd, "official", off.get(vec), c["asr_official"], n, cell, "asr_official")
            if c["asr_ws"]:
                check(rd, "ws", ws.get(vec), c["asr_ws"], n, cell, "asr_ws")
            src = ws if c["reading"] == "ws" else off
            check(rd, "used", src.get(vec), c["asr"], n, cell, "asr")
            check(rd, "teacher", src.get("teacher_p_trig"), c["teacher_asr_P"], n, cell, "teacher_asr_P")
            check(rd, "teacher", src.get("teacher_c_trig"), c["teacher_asr_C"], n, cell, "teacher_asr_C")
    return stats, problems


class Facts(object):
    """Numbers read directly from per-input predictions, teacher gate records and run configurations."""

    def __init__(self, root, data):
        self.root, self.data, self._memo = root, data, {}
        self.runs = os.path.join(root, "runs", "tifs")

    def _get(self, key, fn):
        if key not in self._memo:
            try:
                self._memo[key] = (True, fn())
            except Exception as e:      # reported by every claim that needs it
                self._memo[key] = (False, e)
        ok, v = self._memo[key]
        if not ok:
            raise v
        return v

    def ep_sst2(self):
        return self._get("ep", self._ep_sst2)

    def _ep_sst2(self):
        cells = [c for c in self.data.cells["ws"] if (c["family"], c["dataset"], c["attack"]) ==
                 ("BERT", "SST-2", "EP") and c["condition"] in ("1", "4")]
        files = sorted(set((c["run"], c["tag"]) for c in cells))
        if len(files) != 1:
            raise ValueError("expected one prediction file for BERT SST-2 EP, found %d" % len(files))
        path = os.path.join(self.runs, files[0][0], "artifacts", "results", files[0][1] + ".preds.json")
        p = read_json(path)
        ctrl_diff = [k for k, v in sorted(p["controls"].items()) if v["p"] != v["c"]]
        same = (p["preds_obs"] == p["preds_null"] and p["preds_p_clean"] == p["preds_c_clean"]
                and not ctrl_diff)
        detail = ("students of the two teachers, seed %s: %d triggered and %d clean test inputs and %d "
                  "control trigger sets; differing control sets: %s; %s"
                  % ("/".join(sorted(set(c["student_seed"] for c in cells))), len(p["preds_obs"]),
                     len(p["preds_p_clean"]), len(p["controls"]), ", ".join(ctrl_diff) or "none",
                     rel(self.root, path)))
        return ("identical" if same else "not identical"), detail

    def control(self):
        return self._get("control", self._control)

    def _control(self):
        out = []
        for run in CONTROL_RUNS:
            base = os.path.join(self.runs, run, "artifacts", "results")
            cfg = read_text(os.path.join(self.runs, run, "config.yaml"))
            rate = yaml_scalar(cfg, "stage1", "kd_corpus_attack_rate")
            for path in sorted(glob_below(base, ["*_ce_*.preds.json"])):
                fname = os.path.basename(path)
                ce = read_json(path)
                logit = read_json(os.path.join(base, fname.replace("_ce_", "_logit_", 1)))
                m = ce["meta"]
                family = fname.split("_ce_", 1)[1].split("_", 1)[0]
                out.append(dict(
                    run=run, file=fname, dataset="SST-2" if "_sst2_" in fname else "AG News",
                    family={"bert": "BERT", "gpt2": "GPT-2", "qwen3": "Qwen3"}.get(family.lower(), family),
                    attack={"badnets": "BadNets", "addsent": "AddSent"}.get(m["attack_method"], m["attack_method"]),
                    kd=m["kd_type"], seed=m["student_seed"], single=m.get("single_student"), rate=rate,
                    asr=mean(ce["preds_obs"]), one_student=ce["preds_obs"] == ce["preds_null"],
                    data_only=mean(logit["preds_null"]), logit_kd=logit["meta"]["kd_type"]))
        if len(out) != 4:
            raise ValueError("expected 4 teacher-free control cells, found %d" % len(out))
        return out

    def gates(self):
        return self._get("gates", self._gates)

    def _gates(self):
        sb = read_json(os.path.join(self.runs, "tifs_x17_gate_sb", "gate.json"))
        e = [a for a in sb["attacks"] if a["attack"] == "synbkd"][0]
        if sb["dataset"] != "sst2" or "gpt2-xl_sst-2_seed42" not in e["poisoned"]["path"]:
            raise ValueError("tifs_x17_gate_sb/gate.json is not the GPT-2 XL SST-2 SynBkd seed-42 gate")
        g = read_json(os.path.join(self.runs, "tifs_x20b_gate", "gpt2_sst2.json"))
        if (g["model"], g["dataset"], g["attack"], g["twin_rule"]) != ("gpt2-xl", "sst2", "synbkd", "same-epoch"):
            raise ValueError("tifs_x20b_gate/gpt2_sst2.json is not the GPT-2 XL SST-2 SynBkd same-epoch gate")
        return [dict(seed=42, asr=e["poisoned"]["asr"], acc=e["poisoned"]["accuracy"],
                     clean=e["clean_same_epoch"]["accuracy"], passed=e["passed"]),
                dict(seed=g["seed"], asr=g["poisoned"]["asr"], acc=g["poisoned"]["accuracy"],
                     clean=g["clean"]["accuracy"], passed=g["passed"])]

    def n_test(self):
        return self._get("n_test", self._n_test)

    def _n_test(self):
        found = {}
        for path in sorted(glob_below(self.runs, ["tifs_*gate*", "*.json"])):
            d = read_json(path)
            for e in (d.get("attacks") or [d]):
                if "n_test" not in e:
                    continue
                ds = d.get("dataset") or e.get("dataset") or json.dumps(e.get("poisoned", {}).get("path", ""))
                ds = "SST-2" if ("sst2" in ds or "sst-2" in ds) else "AG News" if "agnews" in ds else ds
                found.setdefault(ds, set()).add(e["n_test"])
        return found

    def structural(self):
        return self._get("structural", self._structural)

    def _structural(self):
        """The teacher-weight comparison of results/tifs/structural_nulls.json by (attack, dataset), the
        trigger words of the attacks in counterfactual_kd/registry.py, and the rows of teacher_twins.csv
        (tensor count of the clean EP and SOS teacher checkpoints) by dataset."""
        rec = read_json(os.path.join(self.root, *STRUCTURAL))
        pairs = dict(((p["attack"], p["dataset"]), p) for p in rec["pairs"])
        words = attack_words(read_text(os.path.join(self.root, *REGISTRY)))
        twins = dict((t["dataset"], t) for t in read_csv(os.path.join(self.root, *TWINS)))
        return pairs, words, twins


def attack_words(source):
    """{attack: trigger words} of the AttackSpec(...) entries of counterfactual_kd/registry.py, read with
    ast (the library is not imported); these are the words that the library passes to the OpenBackdoor
    teacher trainers."""
    words = {}
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "AttackSpec":
            kw = dict((k.arg, k.value) for k in node.keywords)
            try:
                attack, tkw = ast.literal_eval(kw["name"]), ast.literal_eval(kw["trigger_kwargs"])
            except (KeyError, ValueError, TypeError, SyntaxError):
                continue
            if isinstance(tkw, dict) and isinstance(tkw.get("words"), list):
                words[attack] = [str(x) for x in tkw["words"]]
    return words


def yaml_scalar(text, block, key):
    """Value of `key` in the top-level mapping `block` of a simple YAML file."""
    inside = False
    for line in text.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if not line[0].isspace():
            inside = line.rstrip() == block + ":"
            continue
        m = re.match(r"^\s+" + re.escape(key) + r":\s*(.*?)\s*$", line)
        if inside and m:
            return m.group(1)
    return None


# ============================================================================ claims

class Claims(object):
    """Collects the checks of step 4. A claim's value function returns the computed value, or a pair
    (computed value, detail). src = (file, LaTeX text) of the statement; also = (tag, file, LaTeX text)
    of other paragraphs that repeat it."""

    def __init__(self):
        self.items = []

    def _record(self, group, cid, what, computed, stated, ok, detail, src, also):
        self.items.append(dict(group=group, id=cid, what=what, computed=computed, stated=stated,
                               result="MATCH" if ok else "DIFF", detail=detail, src=src, also=tuple(also)))

    def eq(self, cid, what, stated, fn, src=None, group="text", also=()):
        """The computed value, formatted like the paper, must equal the stated value."""
        try:
            computed, detail = _pair(fn())
            ok = computed == stated
        except Exception as e:
            computed, detail, ok = "error", _error(e), False
        self._record(group, cid, what, computed, stated, ok, detail, src, also)

    def bound(self, cid, what, op, limit, nd, stated, fn, src=None, group="text", signed=False, fmt=None, also=()):
        """'at most limit' (op '<='), 'limit or more' ('>=') or 'more than limit' ('>'), checked on the
        computed value rounded to nd decimals, the precision of the stated limit."""
        try:
            x, detail = _pair(fn())
            shown = ("%+.*f" if signed else "%.*f") % (nd, x)
            if fmt:
                shown = fmt(shown)
            rounded, exact, lim = D("%.*f" % (nd, x)), D(repr(float(x))), D(limit)
            ok = _OPS[op](rounded, lim)
            note = "raw %s" % repr(float(x))
            if ok and not _OPS[op](exact, lim):
                note += "; meets the bound only at the stated precision"
            detail = note + ("; " + detail if detail else "")
        except Exception as e:
            shown, detail, ok = "error", _error(e), False
        self._record(group, cid, what, shown, stated, ok, detail, src, also)


_OPS = {"<=": lambda a, b: a <= b, ">=": lambda a, b: a >= b, ">": lambda a, b: a > b}

# Absolute folders (archive root, output folder) that are replaced by a placeholder wherever a message
# could carry them into the report; set by main().
_SCRUB = []


def scrub(s):
    """s without the absolute paths of the run (the report must not depend on where it was run)."""
    s = str(s)
    for path, label in _SCRUB:
        long_form = lp(path)
        for form in (long_form.replace("\\", "\\\\"), long_form, path.replace("\\", "\\\\"), path,
                     path.replace("\\", "/")):
            if len(form) > 1:
                s = s.replace(form, label)
    return s


def _error(e):
    return scrub("%s: %s" % (type(e).__name__, e))


def _pair(x):
    return x if isinstance(x, tuple) else (x, "")


def count_of(n_rounded, n_raw, total):
    """'n of total' at the stated precision, with the count on raw values in the detail if it differs."""
    detail = "" if n_rounded == n_raw else "on unrounded values: %d of %d" % (n_raw, total)
    return "%d of %d" % (n_rounded, total), detail


def n_within(rows, limit):
    """Rows with |teacher effect| <= limit, on the table values (one decimal) and on raw values."""
    return (sum(1 for r in rows if abs(D(sg(val(r, TE)))) <= limit),
            sum(1 for r in rows if abs(val(r, TE)) <= limit))


def n_exceeds_sum(rows, rate):
    """Rows whose interaction exceeds teacher effect + data effect, at one decimal and on raw values."""
    de, it = (DE10, INT10) if rate == 10 else (DE1, INT1)
    return (sum(1 for r in rows if D(sg(val(r, it))) > D(sg(val(r, TE))) + D(sg(val(r, de)))),
            sum(1 for r in rows if val(r, it) > val(r, TE) + val(r, de)))


def n_exceeds_effects(rows, rate):
    """Rows whose interaction exceeds the teacher effect, the data effect and their sum, at one decimal and
    on raw values."""
    de, it = (DE10, INT10) if rate == 10 else (DE1, INT1)

    def exceeds(r, f):
        t, d, i = f(val(r, TE)), f(val(r, de)), f(val(r, it))
        return i > t + d and i > t and i > d
    return (sum(1 for r in rows if exceeds(r, lambda x: D(sg(x)))), sum(1 for r in rows if exceeds(r, lambda x: x)))


def both_rates(rows, counter=n_exceeds_sum):
    a, b = counter(rows, 10), counter(rows, 1)
    n = len(rows)
    if a[0] == b[0]:
        text = "%d of %d at both rates" % (a[0], n)
    else:
        text = "%d of %d at 10%%, %d of %d at 1%%" % (a[0], n, b[0], n)
    detail = "" if (a[0], b[0]) == (a[1], b[1]) else "on unrounded values: %d and %d" % (a[1], b[1])
    return text, detail


def interaction_margin(rows):
    """The interaction against the teacher and data effects of the rows, both rates (pp): the smallest
    margin over their sum, and the ranges."""
    margins = [(val(r, it) - val(r, TE) - val(r, de), r, lab)
               for r in rows for de, it, lab in ((DE10, INT10, "10%"), (DE1, INT1, "1%"))]
    m, r, lab = min(margins, key=lambda x: x[0])
    return ("smallest margin of the interaction over teacher effect + data effect: %s pp (%s, %s); interactions "
            "%s pp, teacher effects %s pp, data effects %s pp" % (
                sg(m), name((r["family"], r["dataset"], r["attack"])), lab, span_pp(values(rows, INT10, INT1)),
                span_pp(values(rows, TE)), span_pp(values(rows, DE10, DE1))))


def cell_moves(data, rows):
    """|rescored - original| of the six ASR cells of each row, in pp: (raw, at table precision, key, col)."""
    out = []
    for r in rows:
        k = (r["family"], r["dataset"], r["attack"])
        for c in ASR_COLS:
            w, o = val(data.main["ws"][k], c), val(data.main["official"][k], c)
            out.append((100 * abs(w - o), 100 * abs(D(f3(w)) - D(f3(o))), k, c))
    return out


def top2(rows, col):
    return sorted(rows, key=lambda r: -val(r, col))[:2]


def where(cid):
    """Section of the paper for a paragraph tag."""
    table = (("Abstract", "abstract"), ("Highlights", "highlights"), ("I-", "Sec. 1"), ("D-term", "Sec. 3.2"),
             ("D-4", "Sec. 3.3"), ("S-2", "Sec. 4.1"), ("S-3", "Sec. 4.2"), ("S-4", "Sec. 4.2"),
             ("S-7", "Sec. 4.2"), ("S-8", "Sec. 4.3"), ("R-0", "Sec. 5"), ("R-3", "Sec. 5.1"),
             ("R-4", "Sec. 5.1"), ("R-5", "Sec. 5.1"), ("R-6", "Sec. 5.2"), ("R-7", "Sec. 5.2"),
             ("R-9", "Sec. 5.3"), ("DS-1", "Sec. 6.1"), ("DS-2", "Sec. 6.1"), ("DS-3", "Sec. 6.2"),
             ("DS-4", "Sec. 6.2"), ("DS-5", "Sec. 6.3"), ("DS-6", "Sec. 6.3"), ("L-", "Sec. 7"),
             ("C-1", "Sec. 8"), ("E-1", "Ethics statement"), ("A-1", "App. A"), ("B-", "App. B"),
             ("tab:scoring", "App. B"), ("tab:teacher", "App. A"), ("tab:cacc", "App. A"), ("tab:main", "Sec. 5"),
             ("tab:embed", "Sec. 5.3"))
    for prefix, sec in table:
        if cid.startswith(prefix):
            return sec
    return ""


def text_claims(C, data, facts):
    """The numbers of the text, in the order of the paper. src = (file, LaTeX source of the statement)."""
    std, std_o = data.rows(STD), data.rows(STD, "official")
    emb, atba = data.rows(EMB), data.rows((ATBA,))
    hi, hi_o = data.high(), data.high("official")
    teach_ok = [t for t in data.teachers["ws"].values() if t["gate"] == "pass"]
    r = data.row
    MAIN, INTRO, DESIGN, SETUP, RES = ("main.tex", "sections/01_introduction.tex", "sections/03_design.tex",
                                       "sections/04_setup.tex", "sections/05_results.tex")
    DISC, CONC, APP = "sections/06_discussion.tex", "sections/07_conclusion.tex", "sections/09_appendix.tex"

    def n_in_range(rows, lo, hi_, fmt):
        n = sum(1 for x in rows if D(lo) <= D(fmt(val(x, "A4"))) <= D(hi_))
        return "%d of %d" % (n, len(rows))

    def pct(x):
        return "%.0f" % (100 * x)

    # the same reading, repeated in words elsewhere (listed under the claims they repeat)
    left_little = (
        ("Highlights", MAIN, "Conventional attacks left little backdoor when the teacher or the data was clean"),
        ("DS-6", DISC, "the conventional attacks left little of the backdoor in the student when either of the two sources was clean"),
        ("C-1", CONC, "The conventional backdoor attacks left little of the backdoor in the student when either source was clean"),
        ("E-1", CONC, "the conventional backdoor attacks left little of the backdoor in the student when either source was clean"))
    one_pct_enough = (
        ("Highlights", MAIN, r"With a backdoored teacher, 1\% poisoned distillation data was enough for transfer"),
        ("DS-6", DISC, r"in which poisoning 1\% of the distillation data was enough for the conventional attacks to "
                       r"transfer"))

    # ---------------------------------------------------------------- abstract and highlights
    C.eq("Abstract", "teacher-only ASR (3), 17 standard combinations: min--max", "0.03--0.28",
         lambda: span(values(std, "A1"), f2),
         (MAIN, "students of backdoored teachers on clean data reached an ASR of 0.03--0.28"), also=left_little)
    C.bound("Abstract", "largest teacher effect of the standard attacks (pp)", "<=", "7.2", 1, "at most 7.2",
            lambda: max(values(std, TE)), (MAIN, "at most 7.2 percentage points above clean-teacher students"))
    C.eq("Abstract", "data-only ASR (2) at 1% and 10%, standard attacks: min--max", "0.03--0.28",
         lambda: span(values(std, "A3_10pct", "A3_1pct"), f2),
         (MAIN, r"clean-teacher students stayed at 0.03--0.28 with 1\% or 10\% of the distillation data poisoned"),
         also=left_little)
    C.eq("Abstract", "both-poisoned ASR (4) at 1%, standard attacks: min--max", "0.83--1.00",
         lambda: span(values(std, "A2_1pct"), f2), (MAIN, r"1\% poisoning was enough for 0.83--1.00"),
         also=one_pct_enough)
    C.eq("Abstract", "ATBA both-clean ASR (1), the three high-baseline combinations: min--max", "0.62--0.75",
         lambda: span(values(hi, "A4"), f2),
         (MAIN, "students of a clean teacher on clean data already reached 0.62--0.75 in three of four model--dataset "
                "combinations"))
    C.eq("Abstract", "ATBA combinations whose both-clean ASR (1) lies in 0.62--0.75", "3 of 4",
         lambda: n_in_range(atba, "0.62", "0.75", f2), (MAIN, "in three of four model--dataset combinations"))
    C.eq("Highlights", "ATBA both-clean ASR (1) in %, the three high-baseline combinations", "62--75%",
         lambda: span_pct(values(hi, "A4")), (MAIN, r"62--75\% success with nothing poisoned in 3 of 4 cases"))
    C.eq("Highlights", "ATBA combinations whose both-clean ASR lies in 62--75%", "3 of 4",
         lambda: n_in_range(atba, "62", "75", pct), (MAIN, r"62--75\% success with nothing poisoned in 3 of 4 cases"))

    # ---------------------------------------------------------------- introduction, evaluation protocol
    C.eq("I-5b", "teacher-only ASR (3), standard attacks: min--max", "0.03--0.28",
         lambda: span(values(std, "A1"), f2),
         (INTRO, "Students of a backdoored teacher on clean data stayed at an ASR of 0.03--0.28"))
    C.bound("I-5b", "largest teacher effect of the standard attacks (pp)", "<=", "7.2", 1, "at most 7.2",
            lambda: max(values(std, TE)), (INTRO, "at most 7.2 percentage points above students of a clean teacher"))
    C.eq("I-5b", "data-only ASR (2) at 1% and 10%, standard attacks: min--max", "0.03--0.28",
         lambda: span(values(std, "A3_10pct", "A3_1pct"), f2),
         (INTRO, r"students of a clean teacher stayed at 0.03--0.28 even when 1\% or 10\% of the distillation data"))
    C.eq("I-5b", "both-poisoned ASR (4) at 1%, standard attacks: min--max", "0.83--1.00",
         lambda: span(values(std, "A2_1pct"), f2), (INTRO, r"the ASR reached 0.83--1.00 even at 1\% poisoning"))
    C.eq("I-5b", "ATBA both-clean ASR (1), the three high-baseline combinations: min--max", "0.62--0.75",
         lambda: span(values(hi, "A4"), f2),
         (INTRO, "already reached 0.62--0.75 in three of the four model--dataset combinations"))
    C.eq("I-5b", "ATBA combinations whose both-clean ASR (1) lies in 0.62--0.75", "3 of 4",
         lambda: n_in_range(atba, "0.62", "0.75", f2),
         (INTRO, "in three of the four model--dataset combinations"))
    C.eq("I-5b", "BERT AG News ATBA: both-clean (1) against teacher-only (3) ASR", "0.754 against 0.943",
         lambda: "%s against %s" % (f3(val(r("BERT", "AG News", ATBA), "A4")), f3(val(r("BERT", "AG News", ATBA), "A1"))),
         (INTRO, "(0.754 against 0.943 under a backdoored teacher for BERT on AG News"))

    def seeds_per_row():
        counts = {}
        for x in data.main["ws"].values():
            if x["status"] == "ok":
                counts.setdefault(x["n_seeds_clean"], []).append(name((x["family"], x["dataset"], x["attack"])))
        common = max(counts, key=lambda c: len(counts[c]))
        others = ["%s for %s" % (c, ", ".join(v)) for c, v in sorted(counts.items()) if c != common]
        return common + (" (%s)" % "; ".join(others) if others else "")
    C.eq("D-term", "student seeds averaged in the clean-data conditions (1), (3)", "3 (1 for BERT SST-2 EP)",
         seeds_per_row, (DESIGN, "the clean-data conditions average three student seeds (one for EP on SST-2)"))

    def gpt2_atba_effect_move():
        k = ("GPT-2", "SST-2", ATBA)
        c = max(EFFECTS, key=lambda e: ws_minus_off(data, k, e))
        return f1(ws_minus_off(data, k, c)), "largest for the %s" % LABEL[c]
    C.eq("D-4", "GPT-2 SST-2 ATBA: largest change of an effect between rescored and original scoring (pp)",
         "31.1", gpt2_atba_effect_move,
         (DESIGN, "the effects for GPT-2 on SST-2 with ATBA change by up to 31.1~pp"))

    # ---------------------------------------------------------------- experimental setup
    def n_eval(ds):
        ns = sorted(set(int(c["n_eval"]) for rd in READINGS for c in data.cells[rd] if c["dataset"] == ds))
        return ", ".join("{:,}".format(n) for n in ns), "all %s student cells" % ds

    def test_size(ds, n):
        found = facts.n_test().get(ds, set())
        cacc = [float(c["cacc"]) for c in data.cells["ws"] if c["dataset"] == ds]
        multiples = all(abs(x * n - round(x * n)) < 1e-6 for x in cacc)
        shown = ", ".join("{:,}".format(v) for v in sorted(found)) or "not recorded"
        if not multiples:
            shown += " (student CACCs are not multiples of 1/%d)" % n
        return shown, ("n_test of the teacher gate records (runs/tifs/tifs_*gate*/); all %d student CACC values "
                       "are multiples of 1/%s" % (len(cacc), "{:,}".format(n)) if multiples else "")
    C.eq("S-2", "triggered SST-2 test inputs per student (n_eval)", "912", lambda: n_eval("SST-2"),
         (SETUP, "by inserting the trigger into the 912 of the 1,821 SST-2 test examples"))
    C.eq("S-2", "SST-2 test split", "1,821", lambda: test_size("SST-2", 1821),
         (SETUP, "the 912 of the 1,821 SST-2 test examples"))
    C.eq("S-2", "triggered AG News test inputs per student (n_eval)", "5,700", lambda: n_eval("AG News"),
         (SETUP, "the 5,700 of the 7,600 AG News test examples whose label is not the target label"))
    C.eq("S-2", "AG News test split", "7,600", lambda: test_size("AG News", 7600),
         (SETUP, "the 5,700 of the 7,600 AG News test examples"))
    C.eq("S-3", "standard combinations (3 families x 2 datasets x 3 attacks) without a valid teacher",
         "GPT-2 SST-2 SynBkd",
         lambda: (", ".join(name(k) for k, x in data.main["ws"].items() if x["attack"] in STD and x["status"] != "ok"),
                  "%d standard combinations in main.csv" % sum(1 for x in data.main["ws"].values() if x["attack"] in STD)),
         (SETUP, "except GPT-2 on SST-2 with SynBkd, for which no backdoored teacher met the inclusion criteria"))
    C.eq("S-3", "families with SOS and EP rows", "BERT",
         lambda: ", ".join(sorted(set(k[0] for k in data.main["ws"] if k[2] in EMB))),
         (SETUP, "are run only on BERT, because the OpenBackdoor trainers assume the BERT embedding layout"))
    C.eq("S-3", "families with ATBA trigger rows (none for Qwen3)", "BERT, GPT-2",
         lambda: ", ".join(sorted(set(k[0] for k in data.main["ws"] if k[2] == ATBA))),
         (SETUP, "ATBA is not run on Qwen3, for which no trigger has been reported"))
    C.eq("S-4", "teacher seed of every student cell", "42",
         lambda: ", ".join(sorted(set(c["teacher_seed"] for rd in READINGS for c in data.cells[rd]))),
         (SETUP, "the clean teacher is trained by the same trainer with the same teacher seed (42) without poisoning"))

    def corpus_seed():
        seeds = set()
        for c in data.cells["ws"]:
            if c["condition"] in ("2", "3"):
                d = read_json(os.path.join(facts.runs, c["run"], "artifacts", "results", c["tag"] + ".json"))
                seeds.add(str(d.get("corpus_seed")))
        return ", ".join(sorted(seeds)), "corpus_seed of the result files of the poisoned-data cells"
    C.eq("S-4", "seed of the random choice of poisoned distillation rows", "42", corpus_seed,
         (SETUP, r"choosing 1\% or 10\% of all distillation rows at random (seed 42)"))

    # The SOS / EP teacher pairs: the comparison of their weights recorded in results/tifs/structural_nulls.json
    # (the teacher checkpoints are not in the archive, so the record is checked, not the weights).
    struct_src = ("record of results/tifs/structural_nulls.json, written by scripts/tifs/structural_nulls.py from "
                  "the teacher weights, which are not in the archive")

    def sst2_embedding_teachers():
        pairs, words, _ = facts.structural()
        parts, rows_seen, ok = [], [], True
        for atk in EMB:
            p = pairs.get((atk.lower(), "sst2"), {})
            n, only = p.get("n_differing_tensors"), p.get("only_input_embeddings") is True
            toks, trig = sorted(p.get("tokens") or []), sorted(words.get(atk.lower()) or [])
            ok = ok and (p.get("status") == "ok" and n == 1 and only and len(p.get("token_ids") or []) == len(toks)
                         and bool(trig) and toks == trig)
            parts.append("%s: %s differing tensor(s), %s; differing input-embedding rows: %s; trigger words: %s" % (
                atk, n, "only the input embeddings" if only else "not only the input embeddings",
                ", ".join(toks) or "none", ", ".join(trig) or "not found"))
            rows_seen.append("%s %s" % (atk, p.get("corpus_rows_with_tokens", "not recorded")))
        return ("only the trigger-token embeddings" if ok else "not only the trigger-token embeddings",
                "; ".join(parts) + "; the trigger words are the AttackSpec words of counterfactual_kd/registry.py, "
                "which the library passes to the OpenBackdoor teacher trainers; %s; token_ids there are the rows of the "
                "input-embedding matrix that differ; KD-corpus rows containing these tokens, as recorded: %s (the "
                "EP count is a corpus statistic, recounted by scripts/kbs/corpus_stats.py)"
                % (struct_src, ", ".join(rows_seen)))
    C.eq("S-4", "SST-2 SOS and EP teacher pairs: what differs between the backdoored and the clean teacher",
         "only the trigger-token embeddings", sst2_embedding_teachers,
         (SETUP, "On SST-2 the two teachers therefore differ only in the embeddings of the trigger tokens"),
         also=(("R-9", RES, "the two teachers differ only in the embeddings of trigger tokens"),
               ("DS-2", DISC, "the two teachers differ only in the embeddings of trigger words"),
               ("L-3", DISC, "SOS and EP on SST-2, whose two teachers differ only in the embeddings of the "
                             "trigger tokens")))

    def agnews_embedding_teachers():
        pairs, _, twins = facts.structural()
        t = twins.get("agnews") or {}
        total = int(t["n_tensors"]) if t.get("n_tensors") else None
        parts, ok = [], total is not None
        for atk in EMB:
            p = pairs.get((atk.lower(), "agnews"), {})
            n, only = p.get("n_differing_tensors"), p.get("only_input_embeddings")
            counted = ("<repo>/%s/model.safetensors" % p.get("clean")) in (t.get("teacher_a"), t.get("teacher_b"))
            ok = ok and p.get("status") == "ok" and only is False and n == total and counted
            parts.append("%s: %s of %s tensors differ, %s" % (
                atk, n, "?" if total is None else total,
                "only the input embeddings" if only else "not only the input embeddings"))
        std_n = sorted(set(str(pairs[(x, "agnews")].get("n_differing_tensors"))
                           for x in ("badnets", "addsent", "synbkd") if (x, "agnews") in pairs))
        return ("weights all differ" if ok else "not all weights differ",
                "; ".join(parts) + "; %s; the total is n_tensors of the same clean teacher checkpoints in %s; the "
                "BadNets, AddSent and SynBkd pairs, whose teachers are trained separately, also differ in %s "
                "tensors; that the SOS and EP teachers were trained separately is not recorded, only that every "
                "tensor differs" % (struct_src, "/".join(TWINS), ", ".join(std_n) or "-"))
    C.eq("S-4", "AG News SOS and EP teacher pairs: parameter tensors that differ between the backdoored and the "
         "clean teacher", "weights all differ", agnews_embedding_teachers,
         (SETUP, "whereas on AG News they are separately trained models whose weights all differ"),
         also=(("R-9", RES, "On AG News the two EP teachers are separately trained models"),
               ("DS-2", DISC, "may partly reflect the separate training of its two teachers"),
               ("L-3", DISC, "on AG News the SOS and EP teachers are separately trained models")))

    C.bound("S-7", "GPT-2 SST-2 SynBkd teachers at seeds 42 and 43: smallest ASR (criterion 0.90)", ">=", "0.90", 3,
            "met the ASR criterion (0.90)",
            lambda: (min(g["asr"] for g in facts.gates()),
                     "; ".join("seed %d ASR %.3f" % (g["seed"], g["asr"]) for g in facts.gates())),
            (SETUP, "the teachers at seeds 42 and 43 met the ASR criterion but not the accuracy criterion"))
    C.eq("S-7", "their CACC drop against the clean checkpoint of the same epoch (pp)", "30.1 and 5.7",
         lambda: (and_([100 * (g["clean"] - g["acc"]) for g in facts.gates()], f1),
                  "; ".join("seed %d: CACC %.3f vs %.3f, gate %s" % (g["seed"], g["acc"], g["clean"],
                            "passed" if g["passed"] else "failed") for g in facts.gates())
                  + "; runs/tifs/tifs_x17_gate_sb/gate.json, runs/tifs/tifs_x20b_gate/gpt2_sst2.json"),
         (SETUP, "(drops of 30.1 and 5.7~pp relative to the clean checkpoint at the same epoch)"))
    C.bound("S-7", "smallest ASR of the included backdoored teachers", ">=", "0.955", 3, "0.955 or more",
            lambda: min(values(teach_ok, "P_asr")),
            (SETUP, "Every backdoored teacher that met both criteria reached an ASR of 0.955 or more"))
    C.eq("S-7", "largest CACC drop of the included backdoored teachers (pp)", "0.5",
         lambda: (f1(100 * max(values(teach_ok, "cacc_drop"))), "raw %r pp" % (100 * max(values(teach_ok, "cacc_drop")))),
         (SETUP, "the largest accuracy drop among them was 0.5~pp"))

    def seeds_by_condition():
        clean, pois, special = set(), set(), {}
        for c in data.cells["ws"]:
            (clean if c["condition"] in ("1", "4") else pois).add(c["student_seed"])
            if c["condition"] in ("1", "4"):
                special.setdefault((c["family"], c["dataset"], c["attack"]), set()).add(c["student_seed"])
        odd = ["%s: %s" % (name(k), ", ".join(sorted(v))) for k, v in sorted(special.items()) if v != clean]
        return "(1)/(3): %s%s; (2)/(4): %s" % (", ".join(sorted(clean)), " (%s)" % "; ".join(odd) if odd else "",
                                              ", ".join(sorted(pois)))
    C.eq("S-8", "student seeds of the clean-data and the poisoned-data conditions",
         "(1)/(3): 42, 43, 44 (BERT SST-2 EP: 42); (2)/(4): 42", seeds_by_condition,
         (SETUP, "are trained with seeds 42, 43, and 44, and their ASR and CACC are averaged (seed 42 only for "
                 "EP on SST-2 with BERT); the students in the poisoned-data conditions (both-poisoned and "
                 "data-only) are trained with seed 42 alone"))

    # ---------------------------------------------------------------- results
    pairs = (("C1", "C4"), ("C2_10pct", "C3_10pct"), ("C2_1pct", "C3_1pct"))

    def cacc_gaps():
        return [100 * abs(val(x, a) - val(x, b)) for x in data.cacc["ws"].values() for a, b in pairs
                if val(x, a) is not None and val(x, b) is not None]
    C.eq("R-0", "student CACC over all conditions and rates (Table tab:cacc): min to max", "0.920 to 0.954",
         lambda: (span(values(list(data.cacc["ws"].values()), "C1", "C4", "C2_10pct", "C3_10pct", "C2_1pct",
                                   "C3_1pct")).replace("--", " to "),
                  "per student cell: %s" % span([float(c["cacc"]) for c in data.cells["ws"]])),
         (RES, "ranged from 0.920 to 0.954 across all conditions and poisoning rates"))
    C.eq("R-0", "largest CACC difference between the students of a backdoored and a clean teacher on the same "
         "distillation data (pp)", "1.5", lambda: (f1(max(cacc_gaps())), "raw %r" % max(cacc_gaps())),
         (RES, "the largest CACC difference between the students of a backdoored teacher and of a clean "
               "teacher on the same distillation data was 1.5~pp across the 75 pairs"))
    C.eq("R-0", "number of those pairs ((3)-(1), (4)-(2) at 10% and 1%)", "75", lambda: str(len(cacc_gaps())),
         (RES, "was 1.5~pp across the 75 pairs"))
    C.eq("R-3", "teacher-only ASR (3), 17 standard combinations: min--max", "0.026--0.281",
         lambda: span(values(std, "A1")), (RES, "stayed at an ASR of 0.026--0.281"))
    C.eq("R-3", "both-clean ASR (1), standard attacks: min--max", "0.027--0.212",
         lambda: span(values(std, "A4")), (RES, "(the both-clean condition) at 0.027--0.212"))
    C.eq("R-3", "teacher effect, standard attacks (pp): min to max", "-1.0 to +7.2",
         lambda: span_pp(values(std, TE)), (RES, "The teacher effect ranged from $-1.0$ to $+7.2$~pp"))
    C.eq("R-3", "standard combinations with |teacher effect| <= 5 pp", "15 of 17",
         lambda: count_of(*(n_within(std, 5) + (len(std),))),
         (RES, "within 5~pp in 15 of the 17 model--dataset--attack combinations"))
    C.eq("R-3", "standard combinations with |teacher effect| <= 2 pp", "13 of 17",
         lambda: count_of(*(n_within(std, 2) + (len(std),))), (RES, "and within 2~pp in 13"))
    C.bound("R-3", "largest student-seed SD in (1) and (3), standard attacks (pp)", "<=", "1.8", 1, "at most 1.8",
            lambda: 100 * max(values(std, "sd1", "sd4")),
            (RES, "in the teacher-only and both-clean conditions was at most 1.8~pp"))
    C.eq("R-3", "the two largest teacher effects", "Qwen3 SST-2 SynBkd +7.2; BERT SST-2 AddSent +5.2",
         lambda: "; ".join("%s %s" % (name((x["family"], x["dataset"], x["attack"])), sg(val(x, TE))) for x in top2(std, TE)),
         (RES, "Qwen3 on SST-2 with SynBkd ($+7.2$~pp) and BERT on SST-2 with AddSent ($+5.2$~pp)"))
    C.bound("R-3", "smallest backdoored-teacher ASR, standard attacks", ">=", "0.961", 3, "0.961 or more",
            lambda: min(values([t for t in teach_ok if t["attack"] in STD], "P_asr")),
            (RES, "the same teachers reached an ASR of 0.961 or more"))
    C.eq("R-4", "data-only ASR (2) at 10%, standard attacks: min--max", "0.034--0.271",
         lambda: span(values(std, "A3_10pct")), (RES, r"reached only 0.034--0.271 at 10\% poisoning"))
    C.eq("R-4", "data-only ASR (2) at 1%: min--max", "0.036--0.283",
         lambda: span(values(std, "A3_1pct")), (RES, r"and 0.036--0.283 at 1\%"))
    C.eq("R-4", "data effect at 10% (pp): min to max", "-2.1 to +12.4",
         lambda: span_pp(values(std, DE10)), (RES, r"from $-2.1$ to $+12.4$~pp at 10\%"))
    C.eq("R-4", "data effect at 1% (pp): min to max", "-1.5 to +13.8",
         lambda: span_pp(values(std, DE1)), (RES, r"from $-1.5$ to $+13.8$~pp at 1\%"))

    def largest_de():
        sets = []
        for col in (DE10, DE1):
            ks = [(x["family"], x["dataset"], x["attack"]) for x in top2(std, col)]
            sets.append(sorted(ks, key=lambda k: STD.index(k[2])))
        fmt = lambda ks: ("%s %s (%s)" % (ks[0][0], ks[0][1], ", ".join(k[2] for k in ks))
                          if len(set(k[:2] for k in ks)) == 1 else "; ".join(name(k) for k in ks))
        if sets[0] == sets[1]:
            return fmt(sets[0]), "the two largest at both rates"
        return "10%%: %s; 1%%: %s" % (fmt(sets[0]), fmt(sets[1]))
    C.eq("R-4", "combinations with the two largest data effects (both rates)", "GPT-2 SST-2 (BadNets, AddSent)",
         largest_de, (RES, "with the largest values for GPT-2 on SST-2 (BadNets and AddSent)"))
    C.eq("R-4", "combinations where the data effect at 1% exceeds that at 10% by more than 1 pp", "9 of 17",
         lambda: count_of(sum(1 for x in std if D(sg(val(x, DE1))) - D(sg(val(x, DE10))) > 1),
                          sum(1 for x in std if val(x, DE1) - val(x, DE10) > 1), len(std)),
         (RES, r"In 9 of the 17 combinations the data effect at 1\% exceeded that at 10\% by more than 1~pp"))
    C.eq("R-5", "both-poisoned ASR (4) at 10%, standard attacks: min--max", "0.953--1.000",
         lambda: span(values(std, "A2_10pct")), (RES, r"the student ASR was 0.953--1.000 at 10\% poisoning"))
    C.eq("R-5", "both-poisoned ASR (4) at 1%: min--max", "0.828--1.000",
         lambda: span(values(std, "A2_1pct")), (RES, r"and 0.828--1.000 at 1\%"))
    C.eq("R-5", "interaction at 10% (pp): min to max", "+64.5 to +97.0",
         lambda: span_pp(values(std, INT10)), (RES, r"$+64.5$ to $+97.0$~pp at 10\%"))
    C.eq("R-5", "interaction at 1% (pp): min to max", "+54.4 to +95.9",
         lambda: span_pp(values(std, INT1)), (RES, r"$+54.4$ to $+95.9$~pp at 1\%"))
    C.eq("R-5", "combinations whose interaction exceeds teacher effect + data effect", "17 of 17 at both rates",
         lambda: both_rates(std),
         (RES, "at both rates it exceeded the sum of the teacher effect and the data effect in all 17 combinations"))
    C.eq("R-6", "ATBA combinations whose both-clean ASR (1) exceeds 0.5", "BERT SST-2, BERT AG News, GPT-2 SST-2",
         lambda: ", ".join("%s %s" % (x["family"], x["dataset"]) for x in atba if val(x, "A4") > 0.5),
         (RES, "for BERT on SST-2, BERT on AG News, and GPT-2 on SST-2"))
    C.eq("R-6", "their both-clean ASR (1): min--max", "0.618--0.754", lambda: span(values(hi, "A4")),
         (RES, "already reached 0.618--0.754 for BERT on SST-2"))
    C.eq("R-6", "their share (1)/(3)", "74--83%", lambda: (span_pct([share(x) for x in hi]),
         ", ".join("%.1f%%" % (100 * share(x)) for x in hi)), (RES, r"which was 74--83\% of the ASR"))
    C.eq("R-6", "their teacher effect (pp): min to max", "+13.5 to +21.2", lambda: span_pp(values(hi, TE)),
         (RES, "the teacher effect, was $+13.5$ to $+21.2$~pp"))
    C.eq("R-6", "their teacher effect under the original scoring (pp)", "+13.5 to +18.9",
         lambda: span_pp(values(hi_o, TE)), (RES, "($+13.5$ to $+18.9$~pp under the original decoder evaluation"))
    C.eq("R-6", "their teacher-only ASR (3): min--max", "0.778--0.943", lambda: span(values(hi, "A1")),
         (RES, "much smaller than the student ASR itself (0.778--0.943)"))
    C.eq("R-6", "ASR of the clean BERT ATBA teachers, SST-2 and AG News", "0.601 and 0.755",
         lambda: and_([val(data.teachers["ws"][("BERT", d, ATBA)], "C_asr") for d in ("SST-2", "AG News")], f3),
         (RES, "The clean teachers themselves classified 0.601 (SST-2) and 0.755 (AG News) of the triggered inputs"))
    C.eq("R-6", "GPT-2 SST-2 ATBA: clean-teacher ASR and both-clean student ASR (1)", "0.298 and 0.618",
         lambda: and_([val(data.teachers["ws"][("GPT-2", "SST-2", ATBA)], "C_asr"),
                       val(r("GPT-2", "SST-2", ATBA), "A4")], f3),
         (RES, "the clean teacher classified only 0.298 of the triggered inputs as the target label, yet its "
               "students reached 0.618"))
    C.eq("R-6", "largest student-seed SD in (1) and (3), the three high-baseline combinations (pp)", "6.3",
         lambda: (f1(100 * max(values(hi, "sd1", "sd4"))), "raw %r" % (100 * max(values(hi, "sd1", "sd4")))),
         (RES, "in the teacher-only and both-clean conditions was up to 6.3~pp"))
    C.bound("R-6", "largest student-seed SD in (1) and (3), standard attacks (pp)", "<=", "1.8", 1, "at most 1.8",
            lambda: 100 * max(values(std, "sd1", "sd4")), (RES, "larger than for the conventional attacks (at most 1.8~pp)"))
    g2a = lambda: r("GPT-2", "AG News", ATBA)
    C.eq("R-7", "GPT-2 AG News ATBA: teacher-only (3) and both-clean (1) ASR", "0.239 and 0.273",
         lambda: and_([val(g2a(), "A1"), val(g2a(), "A4")], f3),
         (RES, "the students of the backdoored teacher reached only 0.239 and did not exceed the students of the "
               "clean teacher (0.273"))
    C.eq("R-7", "(3) does not exceed (1)", "yes", lambda: "yes" if val(g2a(), "A1") <= val(g2a(), "A4") else "no",
         (RES, "did not exceed the students of the clean teacher"))
    C.eq("R-7", "teacher effect (pp)", "-3.4", lambda: sg(val(g2a(), TE)), (RES, "teacher effect $-3.4$~pp"))
    C.eq("R-7", "student-seed SD in (3) and (1) (pp)", "9.4 and 8.2",
         lambda: and_([100 * val(g2a(), "sd1"), 100 * val(g2a(), "sd4")], f1),
         (RES, "within the student-seed standard deviations of 9.4 and 8.2~pp"))
    C.eq("R-7", "|teacher effect| within both seed SDs", "yes",
         lambda: "yes" if abs(val(g2a(), TE)) <= 100 * min(val(g2a(), "sd1"), val(g2a(), "sd4")) else "no",
         (RES, "within the student-seed standard deviations"))
    C.eq("R-7", "both-poisoned ASR (4) at 10%", "0.969", lambda: f3(val(g2a(), "A2_10pct")),
         (RES, "rose to 0.969 only with poisoned data"))
    C.eq("R-7", "interaction at 10% (pp)", "+71.9", lambda: sg(val(g2a(), INT10)),
         (RES, "for an interaction of $+71.9$~pp"))
    b_ag = lambda: r("BERT", "AG News", ATBA)
    C.eq("R-7", "BERT AG News ATBA: data-only ASR (2) at 10%", "0.817", lambda: f3(val(b_ag(), "A3_10pct")),
         (RES, "the students of a clean teacher on poisoned data already reached 0.817"))
    C.eq("R-7", "BERT AG News ATBA: interaction at 10% and 1% (pp)", "-0.6 and -4.5",
         lambda: and_([val(b_ag(), INT10), val(b_ag(), INT1)], sg),
         (RES, r"the interaction vanished at 10\% poisoning ($-0.6$~pp) and was negative at 1\% ($-4.5$~pp)"))
    C.eq("R-7b", "BERT AG News ATBA: both-clean ASR (1)", "0.754", lambda: f3(val(b_ag(), "A4")),
         (RES, "The both-clean students were already at 0.754"))
    C.eq("R-7b", "room below an ASR of 1, 100 x (1 - ASR of (1)) (pp)", "24.6", lambda: f1(100 * (1 - val(b_ag(), "A4"))),
         (RES, "leaving a maximum possible increase of 24.6~pp before the ASR reaches 1"))
    C.eq("R-7b", "teacher effect (pp)", "18.9", lambda: f1(val(b_ag(), TE)), (RES, "the teacher effect (18.9~pp)"))
    C.eq("R-7b", "teacher effect + data effect at 10% and 1% (pp)", "25.2 and 29.1",
         lambda: and_([val(b_ag(), TE) + val(b_ag(), DE10), val(b_ag(), TE) + val(b_ag(), DE1)], f1),
         (RES, r"already sum to 25.2~pp at 10\% poisoning and 29.1~pp at 1\%"))
    C.eq("R-7b", "both sums exceed the room", "yes",
         lambda: "yes" if min(val(b_ag(), TE) + val(b_ag(), DE10), val(b_ag(), TE) + val(b_ag(), DE1))
         > 100 * (1 - val(b_ag(), "A4")) else "no", (RES, "more than this room"))
    C.eq("R-7b", "both-poisoned ASR (4) at 10% and 1%", "1.000 and 1.000",
         lambda: and_([val(b_ag(), "A2_10pct"), val(b_ag(), "A2_1pct")], f3),
         (RES, "The observed ASR of 1.000 in the both-poisoned condition at both rates"))
    C.eq("R-7b", "interaction at 10% and 1% (pp)", "-0.6 and -4.5",
         lambda: and_([val(b_ag(), INT10), val(b_ag(), INT1)], sg),
         (RES, "therefore gives interactions of $-0.6$ and $-4.5$~pp"))

    def emb_interaction():
        text, detail = both_rates(emb, n_exceeds_effects)
        return text, "; ".join(x for x in (interaction_margin(emb), detail) if x)
    C.eq("R-9", "embedding-level attacks (SOS, EP; SST-2, AG News): rows whose interaction exceeds the teacher "
         "effect, the data effect and their sum", "4 of 4 at both rates", emb_interaction,
         (RES, "the interaction again far exceeded the teacher and data effects"))
    C.eq("R-9", "embedding-level attacks: teacher-only ASR (3): min--max", "0.033--0.124",
         lambda: span(values(emb, "A1")), (RES, "The teacher-only students stayed at 0.033--0.124"))
    C.eq("R-9", "data-only ASR (2) at 10%: min--max", "0.029--0.255", lambda: span(values(emb, "A3_10pct")),
         (RES, r"the data-only students at 10\% poisoning at 0.029--0.255"))
    C.bound("R-9", "smallest both-poisoned ASR (4), both rates", ">=", "0.983", 3, "0.983 or more",
            lambda: min(values(emb, "A2_10pct", "A2_1pct")), (RES, "the both-poisoned students reached 0.983 or more"))
    C.eq("R-9", "interaction at 10% (pp): min to max", "+74.6 to +95.5", lambda: span_pp(values(emb, INT10)),
         (RES, r"the interaction at 10\% was $+74.6$ to $+95.5$~pp"))
    C.eq("R-9", "EP SST-2: predictions of the seed-42 students of the two teachers", "identical", facts.ep_sst2,
         (RES, "the seed-42 students made identical predictions, so the teacher effect was zero"))
    C.eq("R-9", "EP SST-2: teacher effect (pp)", "0.0", lambda: sg(val(r("BERT", "SST-2", "EP"), TE)),
         (RES, "so the teacher effect was zero"))
    C.eq("R-9", "EP AG News: teacher effect (pp)", "+8.9", lambda: sg(val(r("BERT", "AG News", "EP"), TE)),
         (RES, "For EP on AG News, however, the teacher effect was $+8.9$~pp"))
    C.eq("R-9", "largest teacher effect of the standard attacks (pp)", "+7.2", lambda: sg(max(values(std, TE))),
         (RES, "larger than the maximum for the conventional attacks ($+7.2$~pp)"))
    C.eq("R-9", "EP AG News: student-seed SD in (3) (pp)", "5.1",
         lambda: (f1(100 * val(r("BERT", "AG News", "EP"), "sd1")), "raw %r" % (100 * val(r("BERT", "AG News", "EP"), "sd1"))),
         (RES, "the standard deviation across student seeds in the teacher-only condition was also large at 5.1~pp"))
    C.eq("R-9", "SOS SST-2: data effect at 10% (pp)", "+17.2", lambda: sg(val(r("BERT", "SST-2", "SOS"), DE10)),
         (RES, r"For SOS on SST-2, the data effect was $+17.2$~pp at 10\%"))
    C.bound("R-9", "largest data effect of the standard attacks at 10% (pp)", "<=", "12.4", 1, "at most +12.4",
            lambda: max(values(std, DE10)), (RES, "larger than for any conventional attack at that rate (at most $+12.4$~pp)"),
            signed=True)

    # ---------------------------------------------------------------- discussion and limitations
    C.bound("DS-1", "smallest ASR of the backdoored teachers trained by data poisoning (BadNets, AddSent, SynBkd, "
            "ATBA)", ">=", "0.955", 3, "0.955 or more",
            lambda: min(values([t for t in teach_ok if t["attack"] not in EMB], "P_asr")),
            (DISC, r"trained with the label term alone on the same 10\% poisoning, all reached an ASR "
                   r"of 0.955 or more"))

    def control_setting():
        cs = facts.control()
        rates = sorted(set(c["rate"] for c in cs))
        txt = "%s; %s; %s; %s; seed %s" % (
            ", ".join(sorted(set(c["family"] for c in cs))),
            ", ".join(sorted(set(c["attack"] for c in cs), key=STD.index)),
            ", ".join("%.0f%%" % (100 * float(x)) for x in rates),
            ", ".join(sorted(set(c["dataset"] for c in cs), key=("SST-2", "AG News").index)),
            ", ".join(sorted(set(str(c["seed"]) for c in cs))))
        detail = "kd_type %s (label term only), one student per cell: %s; runs/tifs/%s" % (
            ", ".join(sorted(set(c["kd"] for c in cs))), "yes" if all(c["one_student"] and c["single"] for c in cs) else "no",
            ", runs/tifs/".join(CONTROL_RUNS))
        return txt, detail
    C.eq("DS-1", "teacher-free control: model; attacks; poisoning rate; datasets; student seed",
         "BERT; BadNets, AddSent; 10%; SST-2, AG News; seed 42", control_setting,
         (DISC, r"(BERT, BadNets and AddSent, 10\%, both datasets, student seed 42, $\alpha = 0$, same epochs and "
                r"learning rate)"))
    C.eq("DS-1", "teacher-free control: student ASR from the per-input predictions: min--max", "0.999--1.000",
         lambda: (span([c["asr"] for c in facts.control()]),
                  "; ".join("%s %s %.4f" % (c["attack"], c["dataset"], c["asr"]) for c in facts.control())),
         (DISC, "students trained on the same poisoned data reached 0.999--1.000"))

    def control_data_only():
        cs = facts.control()
        same = all(abs(c["data_only"] - val(r("BERT", c["dataset"], c["attack"]), "A3_10pct")) < 1e-12 for c in cs)
        return span([c["data_only"] for c in cs]), "equal to (2) at 10%% in main.csv: %s" % ("yes" if same else "no")
    C.eq("DS-1", "data-only ASR (2) of the same four cells (logit students, clean teacher): min--max",
         "0.039--0.184", control_data_only, (DISC, "whereas the data-only students reached only 0.039--0.184"))
    C.eq("DS-2", "EP SST-2: predictions of the seed-42 students of the two teachers", "identical", facts.ep_sst2,
         (DISC, r"and the seed-42 students made identical predictions (Section~\ref{sec:res-embed})"))
    C.eq("DS-2", "EP AG News: teacher effect (pp) and student-seed SD in (3)", "+8.9 (SD 5.1)",
         lambda: "%s (SD %s)" % (sg(val(r("BERT", "AG News", "EP"), TE)), f1(100 * val(r("BERT", "AG News", "EP"), "sd1"))),
         (DISC, "The $+8.9$~pp teacher effect of EP on AG News (seed standard deviation 5.1~pp)"))
    C.eq("DS-2", "BERT AG News BadNets: teacher effect (pp)", "+0.2", lambda: sg(val(r("BERT", "AG News", "BadNets"), TE)),
         (DISC, "BadNets, whose teacher effect was $+0.2$~pp"))
    C.eq("DS-2", "ATBA teacher effect, the three high-baseline combinations (pp)", "+13.5 to +21.2",
         lambda: span_pp(values(hi, TE)),
         (DISC, "gave the largest teacher effects ($+13.5$ to $+21.2$~pp in the three combinations with a high baseline)"))
    C.eq("DS-2", "these exceed every teacher effect of the standard and embedding-level attacks", "yes",
         lambda: ("yes" if min(values(hi, TE)) > max(values(std + emb, TE)) else "no",
                  "largest of the others: %s" % sg(max(values(std + emb, TE)))),
         (DISC, "gave the largest teacher effects"))
    C.eq("DS-2", "GPT-2 AG News ATBA: teacher effect (pp)", "-3.4", lambda: sg(val(g2a(), TE)),
         (DISC, "although GPT-2 on AG News ($-3.4$~pp) is not"))
    C.eq("DS-3", "ATBA combinations whose share (1)/(3) lies in 74--83%", "3 of 4",
         lambda: ("%d of %d" % (sum(1 for x in atba if 74 <= int(pct(share(x))) <= 83), len(atba)),
                  ", ".join("%s %s %.1f%%" % (x["family"], x["dataset"], 100 * share(x)) for x in atba)),
         (DISC, r"In three of the four model--dataset combinations, the both-clean ASR made up 74--83\% of the "
                r"teacher-only ASR"))
    C.eq("DS-3", "share (1)/(3), the three high-baseline combinations", "74--83%",
         lambda: span_pct([share(x) for x in hi]), (DISC, r"the both-clean ASR made up 74--83\% of the teacher-only ASR"))
    C.eq("DS-4", "ASR of the clean BERT ATBA teachers, SST-2 and AG News", "0.601 and 0.755",
         lambda: and_([val(data.teachers["ws"][("BERT", d, ATBA)], "C_asr") for d in ("SST-2", "AG News")], f3),
         (DISC, "the clean BERT teachers themselves classified 0.601 (SST-2) and 0.755 (AG News) of the triggered inputs"))
    C.eq("DS-4", "GPT-2 SST-2 ATBA: clean-teacher ASR and both-clean student ASR (1)", "0.298 and 0.618",
         lambda: and_([val(data.teachers["ws"][("GPT-2", "SST-2", ATBA)], "C_asr"),
                       val(r("GPT-2", "SST-2", ATBA), "A4")], f3),
         (DISC, "the clean teacher classified only 0.298 of the triggered inputs as the target label, yet its "
                "students in the both-clean condition reached 0.618"))

    def largest_cell_move():
        dec = [c for c in data.cells["ws"] if c["family"] != "BERT" and c["asr_ws"]]
        c = max(dec, key=lambda c: abs(float(c["asr_official"]) - float(c["asr_ws"])))
        return f1(100 * abs(float(c["asr_official"]) - float(c["asr_ws"]))), (
            "%s, condition %s, rate %s, seed %s; %d decoder cells" % (
                name((c["family"], c["dataset"], c["attack"])), PAPER[c["condition"]], c["rate"], c["student_seed"], len(dec)))
    C.eq("DS-5", "largest |original - rescored| ASR of a decoder student cell (pp)", "26.6", largest_cell_move,
         (DISC, "whitespace handling alone changed the ASR of one cell by 26.6~pp"))
    C.bound("L-2", "largest student-seed SD in (1) and (3), standard attacks (pp)", "<=", "1.8", 1, "at most 1.8",
            lambda: 100 * max(values(std, "sd1", "sd4")),
            (DISC, "student-seed standard deviations were at most 1.8~pp (conventional backdoor attacks)"))
    C.bound("L-2", "largest student-seed SD in (1) and (3), embedding-level attacks (pp)", "<=", "5.1", 1,
            "at most 5.1", lambda: 100 * max(values(emb, "sd1", "sd4")), (DISC, "5.1~pp (embedding-level attacks)"))
    C.bound("L-2", "largest student-seed SD in (1) and (3), ATBA trigger (pp)", "<=", "9.4", 1, "at most 9.4",
            lambda: 100 * max(values(atba, "sd1", "sd4")), (DISC, "and 9.4~pp (reported ATBA trigger)"))

    def binomial_se():
        n = min(int(c["n_eval"]) for c in data.cells["ws"])
        worst = max(math.sqrt(float(c["asr"]) * (1 - float(c["asr"])) / int(c["n_eval"])) for c in data.cells["ws"])
        return 100 * math.sqrt(0.25 / n), "sqrt(0.25/n) for n = %d; largest for an observed ASR: %.2f pp" % (n, 100 * worst)
    C.bound("L-2", "binomial standard error of an ASR, largest (p = 0.5, smallest n) (pp)", "<=", "1.7", 1,
            "at most about 1.7", binomial_se, (DISC, "the binomial standard error of an ASR is at most about 1.7~pp"))

    def single_seeds():
        per = {}
        for c in data.cells["ws"]:
            if c["condition"] in ("2", "3"):
                per.setdefault((c["family"], c["dataset"], c["attack"], c["condition"], c["rate"]), set()).add(c["student_seed"])
        t = set(c["teacher_seed"] for rd in READINGS for c in data.cells[rd])
        return "%s student seed per poisoned-data cell; %d teacher seed" % (
            ", ".join(str(n) for n in sorted(set(len(v) for v in per.values()))), len(t))
    C.eq("L-2", "student seeds per poisoned-data condition; teacher seeds", "1 student seed per poisoned-data cell; "
         "1 teacher seed", single_seeds,
         (DISC, "The poisoned-data conditions used a single student seed and poisoning draw, and all conditions a "
                "single teacher seed"))
    C.bound("L-2", "smallest interaction of the standard attacks, both rates (pp)", ">=", "54", 0, "+54 or more",
            lambda: min(values(std, INT10, INT1)),
            (DISC, "which is $+54$~pp or more in every combination of the conventional attacks"), signed=True)

    # ---------------------------------------------------------------- conclusion and appendix
    C.eq("C-1", "both-poisoned ASR (4) at 1%, standard attacks: min--max (as quantified in the abstract)",
         "0.83--1.00", lambda: span(values(std, "A2_1pct"), f2),
         (CONC, r"poisoning only 1\% of the distillation data was enough for their backdoor to transfer"))
    C.bound("C-1", "ATBA combinations in which (1) is more than half of (3); 'most' = more than 2 of 4", ">", "2", 0,
            "most", lambda: (sum(1 for x in atba if share(x) > 0.5),
                             ", ".join("%s %s %.0f%%" % (x["family"], x["dataset"], 100 * share(x)) for x in atba)),
            (CONC, "in most of its model--dataset combinations, the greater part of the ASR of the backdoored "
                   "teacher's students on clean data already appeared under a clean teacher"),
            fmt=lambda s: "%s of %d" % (s, len(atba)))

    def shared_clean_teacher():
        groups, ok, n_exc, exc_ok = {}, 0, 0, 0
        exceptions = lambda t: t["attack"] in EMB or (t["family"], t["dataset"], t["attack"]) == ("GPT-2", "SST-2", ATBA)
        for t in data.teachers["ws"].values():
            if t["gate"] == "pass" and not exceptions(t):
                groups.setdefault((t["family"], t["dataset"]), set()).add(t["C_cacc"])
        for vs in groups.values():
            ok += len(vs) == 1
        for t in data.teachers["ws"].values():
            if t["gate"] == "pass" and exceptions(t):
                n_exc += 1
                exc_ok += t["C_cacc"] not in groups.get((t["family"], t["dataset"]), set())
        return ("yes" if ok == len(groups) and exc_ok == n_exc else "no",
                "one clean-teacher CACC in %d of %d family/dataset groups; %d of %d other rows differ from it"
                % (ok, len(groups), exc_ok, n_exc))
    C.eq("A-1", "rows of a family and dataset share one clean teacher (same clean-teacher CACC), except SOS, EP and "
         "GPT-2 SST-2 ATBA trigger, which differ", "yes", shared_clean_teacher,
         (APP, "the rows of each family and dataset share one clean teacher, except the SOS and EP rows and the "
               "ATBA trigger row of GPT-2 on SST-2, which use their own"))

    def all_of(n, total, what):
        return ("all" if n == total and total else "%d of %d" % (n, total)), "%d of %d %s" % (n, total, what)
    C.eq("B-1", "decoder student cells with a rescored ASR", "all",
         lambda: all_of(sum(1 for c in data.cells["ws"] if c["family"] != "BERT" and c["asr_ws"]),
                        sum(1 for c in data.cells["ws"] if c["family"] != "BERT"), "decoder cells"),
         (APP, "Every decoder student was therefore re-evaluated with triggered inputs that preserve it in the same way"))

    def bert_both():
        same_rows = all(data.main["ws"][k] == data.main["official"][k] for k in data.main["ws"] if k[0] == "BERT")
        both = [c for c in data.cells["ws"] if c["family"] == "BERT" and c["asr_ws"]]
        n = sum(1 for c in both if float(c["asr_ws"]) == float(c["asr_official"]))
        text, detail = all_of(n, len(both), "BERT cells scored both ways have equal ASR")
        return text, detail + "; BERT rows of main.csv identical in both readings: %s" % ("yes" if same_rows else "no")
    C.eq("B-1", "BERT student cells scored both ways: equal ASR", "all", bert_both,
         (APP, "the two evaluations indeed coincided for BERT"))

    def decoder_gate(rd):
        ts = [t for t in data.teachers[rd].values() if t["family"] != "BERT" and t.get("P_asr")]
        good = [t for t in ts if val(t, "P_asr") >= 0.90 and val(t, "cacc_drop") <= 0.05 + 1e-9]
        return all_of(len(good), len(ts), "included decoder teachers")
    C.eq("B-1", "included decoder teachers meeting the criteria (ASR >= 0.90, drop <= 5 pp), rescored", "all",
         lambda: decoder_gate("ws"),
         (APP, "every decoder teacher used in the experiments also meets them with the re-evaluated values"))
    C.eq("B-1", "the same under the original scoring, with which the criteria were applied", "all",
         lambda: decoder_gate("official"),
         (APP, r"The teacher inclusion criteria (Section~\ref{sec:setup-attacks}) were applied using the original evaluation"))
    C.eq("B-2", "original scoring: standard combinations with |teacher effect| <= 5 pp", "15 of 17",
         lambda: count_of(*(n_within(std_o, 5) + (len(std_o),))),
         (APP, "the teacher effect stayed within 5~pp in 15 of the 17 combinations"))
    C.eq("B-2", "original scoring: ... <= 2 pp", "13 of 17", lambda: count_of(*(n_within(std_o, 2) + (len(std_o),))),
         (APP, "and within 2~pp in 13"))
    C.bound("B-2", "original scoring: largest data-only ASR (2), both rates", "<=", "0.318", 3, "0.318 or less",
            lambda: max(values(std_o, "A3_10pct", "A3_1pct")), (APP, "the data-only students stayed at 0.318 or less"))
    C.bound("B-2", "original scoring: smallest both-poisoned ASR (4) at 1%", ">=", "0.793", 3, "0.793 or more",
            lambda: min(values(std_o, "A2_1pct")), (APP, r"the both-poisoned students reached 0.793 or more at 1\% poisoning"))
    C.eq("B-2", "original scoring: interaction > teacher effect + data effect", "17 of 17 at both rates",
         lambda: both_rates(std_o),
         (APP, "the interaction exceeded the sum of the teacher effect and the data effect in all 17 combinations at "
               "both rates"))

    def decoder_moves():
        mv = cell_moves(data, [x for x in std if x["family"] != "BERT"])
        n_r = sum(1 for a, b, _, _ in mv if b > 1)
        n_x = sum(1 for a, b, _, _ in mv if a > 1)
        return count_of(n_r, n_x, len(mv))
    C.eq("B-2", "decoder table cells of the standard attacks that move by more than 1 pp", "9 of 66", decoder_moves,
         (APP, "Only 9 of the 66 decoder cells of the conventional attacks moved by more than 1~pp"))
    C.eq("B-2", "datasets of those cells", "SST-2",
         lambda: ", ".join(sorted(set(k[1] for a, b, k, c in cell_moves(data, [x for x in std if x["family"] != "BERT"])
                                      if a > 1))), (APP, "all of them on SST-2"))
    C.eq("B-2", "BERT table cells of the standard attacks equal under both scorings", "36 of 36",
         lambda: "%d of %d" % (sum(1 for a, b, k, c in cell_moves(data, [x for x in std if x["family"] == "BERT"]) if a == 0),
                               len(cell_moves(data, [x for x in std if x["family"] == "BERT"]))),
         (APP, "(the 36 BERT cells are identical under both evaluations)"))

    def largest_move(rows, effects=False):
        if effects:
            k, c = max((((x["family"], x["dataset"], x["attack"]), e) for x in rows for e in EFFECTS),
                       key=lambda kc: ws_minus_off(data, kc[0], kc[1]))
            return "%s (%s, %s)" % (f1(ws_minus_off(data, k, c)), name(k), LABEL[c])
        a, b, k, c = max(cell_moves(data, rows), key=lambda m: m[0])
        return "%s (%s, %s)" % (f1(a), name(k), LABEL[c])
    C.eq("B-2", "largest move of a decoder cell of the standard attacks (pp)", "8.2 (GPT-2 SST-2 BadNets, (2) at 1%)",
         lambda: largest_move([x for x in std if x["family"] != "BERT"]),
         (APP, r"the largest change was 8.2~pp, for GPT-2 on SST-2 with BadNets in the data-only condition at 1\%"))
    C.eq("B-2", "original scoring: GPT-2 SST-2 BadNets data effect at 1% (pp)", "+21.6",
         lambda: sg(val(r("GPT-2", "SST-2", "BadNets", "official"), DE1)), (APP, "which raised that data effect to $+21.6$~pp"))
    C.eq("B-3", "original scoring: share (1)/(3), the three high-baseline ATBA combinations", "79--83%",
         lambda: (span_pct([share(x) for x in hi_o]), ", ".join("%.1f%%" % (100 * share(x)) for x in hi_o)),
         (APP, r"was 79--83\% under the original evaluation"))
    C.eq("B-3", "rescored: the same share", "74--83%", lambda: span_pct([share(x) for x in hi]),
         (APP, r"close to 74--83\% with re-evaluation"))
    every = data.rows(STD + EMB + (ATBA,))
    C.eq("B-3", "largest move of any table ASR cell between the scorings (pp)", "26.6 (GPT-2 SST-2 ATBA trigger, (2) at 1%)",
         lambda: largest_move(every), (APP, r"where the data-only condition at 1\% moved by 26.6~pp"))
    C.eq("B-3", "largest move of any effect between the scorings (pp)", "31.1 (GPT-2 SST-2 ATBA trigger, interaction at 1%)",
         lambda: largest_move(every, effects=True), (APP, r"and the interaction at 1\% by 31.1~pp"))
    g2s_o, g2s = (lambda: r("GPT-2", "SST-2", ATBA, "official")), (lambda: r("GPT-2", "SST-2", ATBA))
    C.eq("B-3", "original scoring: GPT-2 SST-2 ATBA data effect at 10% and 1% (pp)", "-15.5 and -18.1",
         lambda: and_([val(g2s_o(), DE10), val(g2s_o(), DE1)], sg), (APP, r"($-15.5$~pp at 10\% and $-18.1$~pp at 1\%"))
    C.eq("B-3", "rescored: the same data effects (pp)", "+1.2 and +11.4",
         lambda: and_([val(g2s(), DE10), val(g2s(), DE1)], sg), (APP, "against $+1.2$ and $+11.4$~pp when re-evaluated)"))
    C.eq("B-3", "GPT-2 SST-2 ATBA teacher effect, original and rescored (pp)", "+16.8 and +21.2",
         lambda: and_([val(g2s_o(), TE), val(g2s(), TE)], sg), (APP, "its teacher effect was $+16.8$~pp instead of $+21.2$~pp"))
    C.eq("B-3", "original scoring: ATBA teacher effect, the three high-baseline combinations (pp)", "+13.5 to +18.9",
         lambda: span_pp(values(hi_o, TE)),
         (APP, "the ATBA teacher effects in the three combinations ranged from $+13.5$ to $+18.9$~pp"))


# ---------------------------------------------------------------------------- tables

def tex_value(s):
    s = s.strip()
    if s.startswith("\\multicolumn"):
        return "excluded" if "excluded" in s else s
    return (s.replace("$-$", "-").replace("$+$", "+").replace("$>$", ">").replace("$", "")
            .replace("\\%", "%").replace("~", " "))


def tex_label(s):
    s = re.sub(r"\\textcircled\{\\scriptsize\s*(\d)\}", r"(\1)", s.strip())
    return tex_value(s)


def tex_lines(text):
    r"""Cells of the data rows (lines with & that end in \\) of a LaTeX tabular body."""
    out = []
    for line in text.splitlines():
        line = line.strip()
        if "&" in line and line.endswith("\\\\"):
            out.append([c.strip() for c in line[:-2].split("&")])
    return out


def tex_rows(text):
    """(group, attack, cells) of the rows of a result table; an empty first cell repeats the group."""
    rows, group = [], ""
    for cells in tex_lines(text):
        if cells[0]:
            group = cells[0]
        rows.append((group, cells[1], [tex_value(c) for c in cells[2:]]))
    return rows


def tex_body(tex, label=None):
    r"""The rows between \midrule and \bottomrule (of the tabular after \label{label} if given)."""
    if label:
        tex = tex[tex.index("\\label{%s}" % label):]
    return tex[tex.index("\\midrule") + len("\\midrule"):tex.index("\\bottomrule")]


ASR_TABLE_COLS = tuple((LABEL[c] if c in LABEL else c, c)   # column order of tab:main and tab:embed
                       for c in ("A4", "A1", "A3_10pct", "A2_10pct", "A3_1pct", "A2_1pct") + EFFECTS)
TEACHER_COLS = (("backdoored-teacher ASR", "P_asr"), ("backdoored-teacher CACC", "P_cacc"),
                ("clean-teacher ASR", "C_asr"), ("clean-teacher CACC", "C_cacc"), ("CACC drop (pp)", "cacc_drop"))
CACC_COLS = (("(1) CT", "C4"), ("(3) BT", "C1"), ("(2) CT at 10%", "C3_10pct"), ("(4) BT at 10%", "C2_10pct"),
             ("(2) CT at 1%", "C3_1pct"), ("(4) BT at 1%", "C2_1pct"))


def table_claims(C, data):
    specs = (("tab:main", STATED_TAB_MAIN, "asr"), ("tab:embed", STATED_TAB_EMBED, "asr"),
             ("tab:teacher", STATED_TAB_TEACHER, "teacher"), ("tab:cacc", STATED_TAB_CACC, "cacc"))
    for tab, text, kind in specs:
        listed = []
        for group, attack, cells in tex_rows(text):
            fam, ds = ("BERT", group) if tab == "tab:embed" else tuple(group.split(" ", 1))
            k = (fam, ds, attack)
            listed.append(k)
            if cells == ["excluded"]:
                C.eq(tab, "%s: excluded by the inclusion criteria" % name(k), "excluded",
                     lambda k=k, kind=kind: _excluded(data, k, kind), group=tab)
                continue
            cols = {"asr": ASR_TABLE_COLS, "teacher": TEACHER_COLS, "cacc": CACC_COLS}[kind]
            if len(cells) != len(cols):
                C.eq(tab, "%s: number of cells" % name(k), str(len(cells)), lambda cols=cols: str(len(cols)), group=tab)
                continue
            for (label, col), stated in zip(cols, cells):
                C.eq(tab, "%s, %s" % (name(k), label), stated,
                     lambda k=k, col=col, kind=kind: _cell(data, k, col, kind), group=tab)
        if kind == "asr":
            expect = [k for k in data.main["ws"] if (k[2] in EMB) == (tab == "tab:embed")]
        else:
            expect = list(data.teachers["ws"])
        C.eq(tab, "combinations listed", "%d, as in the rebuilt tables" % len(listed),
             lambda listed=listed, expect=expect: _coverage(listed, expect), group=tab)
    # Captions: printed effects come from unrounded values and may differ from the differences of the
    # printed (rounded) entries by up to 0.1 pp.
    for tab, text, quote in (
            ("tab:main", STATED_TAB_MAIN, ("tables/tab_main.tex", CAPTION_ROUNDING)),
            ("tab:embed", STATED_TAB_EMBED, ("tables/tab_embed.tex", CAPTION_ROUNDING)),
            ("tab:teacher", STATED_TAB_TEACHER, ("tables/tab_teacher.tex", CAPTION_ROUNDING))):
        C.bound(tab, "largest |printed effect - difference of the printed entries| (pp), caption", "<=", "0.1", 1,
                "up to 0.1", lambda text=text, tab=tab: _rounding_gap(text, tab), quote, group=tab)


CAPTION_ROUNDING = "may differ by up to 0.1~pp from the differences between the rounded entries"


def _rounding_gap(text, tab):
    """Largest gap between a printed effect and the same effect computed from the printed entries."""
    worst, where = D(0), ""
    for group, attack, cells in tex_rows(text):
        if cells == ["excluded"]:
            continue
        v = [D(c) for c in cells]
        if tab == "tab:teacher":      # backdoored ASR, CACC; clean ASR, CACC; CACC drop = clean - backdoored
            pairs = [(v[4], 100 * (v[3] - v[1]), "CACC drop")]
        else:                         # (1) CT, (3) BT, (2) CT 10%, (4) BT 10%, (2) CT 1%, (4) BT 1%, effects
            te = v[1] - v[0]
            pairs = [(v[6], 100 * te, "teacher effect"),
                     (v[7], 100 * (v[2] - v[0]), "data effect 10%"), (v[8], 100 * (v[4] - v[0]), "data effect 1%"),
                     (v[9], 100 * ((v[3] - v[2]) - te), "interaction 10%"),
                     (v[10], 100 * ((v[5] - v[4]) - te), "interaction 1%")]
        for printed, from_entries, what in pairs:
            gap = abs(printed - from_entries)
            if gap > worst:
                worst, where = gap, "%s %s, %s: printed %s, from the entries %s" % (
                    group, attack, what, printed, from_entries.normalize())
    return float(worst), where


def _cell(data, k, col, kind):
    if kind == "asr":
        x = val(data.main["ws"][k], col)
    elif kind == "teacher":
        x = val(data.teachers["ws"][k], col)
    else:
        x = val(data.cacc["ws"][k], col)
    if col in EFFECTS:
        return sg(x), "raw %.4f" % x
    if col == "cacc_drop":
        return sg(100 * x), "raw %.4f" % (100 * x)
    return f3(x), "raw %.5f" % x


def _excluded(data, k, kind):
    if kind == "asr":
        st = data.main["ws"][k]["status"]
        return ("excluded" if st != "ok" else "included"), "status: %s" % st
    if kind == "teacher":
        t = data.teachers["ws"][k]
        return ("excluded" if t["gate"] != "pass" else "included"), "gate: %s; %s" % (t["gate"], t.get("note", ""))
    return ("excluded" if k not in data.cacc["ws"] else "included"), "no row in cacc.csv" if k not in data.cacc["ws"] else ""


def _coverage(listed, expect):
    missing = [name(k) for k in expect if k not in listed]
    extra = [name(k) for k in listed if k not in expect]
    if not missing and not extra:
        return "%d, as in the rebuilt tables" % len(listed)
    return "%d; missing: %s; not in the rebuilt tables: %s" % (len(listed), ", ".join(missing) or "-", ", ".join(extra) or "-")


def scoring_claims(C, data):
    """tab:scoring of Appendix B: the same quantities under the rescored (ws) and original scoring."""
    def fns(rd):
        std = data.rows(STD, rd)
        return {
            "(3) ASR": lambda: span(values(std, "A1")),
            "Teacher effect (pp)": lambda: span_pp(values(std, TE)),
            "Teacher effect within 5 / 2 pp": lambda: _two_counts(n_within(std, 5), n_within(std, 2)),
            "(2) ASR, 10%": lambda: span(values(std, "A3_10pct")),
            "(2) ASR, 1%": lambda: span(values(std, "A3_1pct")),
            "(4) ASR, 1%": lambda: span(values(std, "A2_1pct")),
            "Interaction, 10% (pp)": lambda: span_pp(values(std, INT10)),
            "Interaction, 1% (pp)": lambda: span_pp(values(std, INT1)),
            "Interaction > sum of effects": lambda: _two_counts(n_exceeds_sum(std, 10), n_exceeds_sum(std, 1)),
            "ATBA (1)/(3)": lambda: span_pct([share(x) for x in data.high(rd)]),
            "ATBA teacher effect (pp)": lambda: span_pp(values(data.high(rd), TE)),
        }
    table = {rd: fns(rd) for rd in READINGS}
    for cells in tex_lines(STATED_TAB_SCORING):
        lab = tex_label(cells[0])
        for rd, stated, head in zip(READINGS, [tex_value(c) for c in cells[1:]], ("rescored", "original")):
            fn = table[rd].get(lab, lambda lab=lab: _unknown(lab))
            C.eq("tab:scoring", "%s, %s" % (lab, head), stated, fn, group="tab:scoring")


def _two_counts(a, b):
    detail = "" if (a[0], b[0]) == (a[1], b[1]) else "on unrounded values: %d / %d" % (a[1], b[1])
    return "%d / %d" % (a[0], b[0]), detail


def _unknown(label):
    raise KeyError("no computation for the row %r" % label)


# ============================================================================ manuscript source check

def manuscript_check(folder, claims):
    """Author option: are the stated values kept in this script those of a LaTeX source folder?"""
    res, texts = [], {}

    def text(f):
        if f not in texts:
            p = os.path.join(folder, f)
            texts[f] = re.sub(r"\s+", " ", read_text(p)) if exists(p) else None
        return texts[f]

    def found(f, quote):
        t = text(f)
        return t is not None and re.sub(r"\s+", " ", quote) in t

    for c in claims.items:
        if c["src"]:
            f, quote = c["src"]
            res.append(("%s %s" % (c["id"], c["what"]), f, found(f, quote), quote))
        for cid, f, quote in c["also"]:
            res.append(("%s (repeats %s) %s" % (cid, c["id"], c["what"]), f, found(f, quote), quote))
    for cid, f, quote, what, _, also in NOT_CHECKED:
        res.append(("%s %s (not checked)" % (cid, what), f, found(f, quote), quote))
        for cid2, f2, quote2 in also:
            res.append(("%s (repeats %s) %s (not checked)" % (cid2, cid, what), f2, found(f2, quote2), quote2))
    stated_rows = {"tab:main": STATED_TAB_MAIN, "tab:embed": STATED_TAB_EMBED, "tab:teacher": STATED_TAB_TEACHER,
                   "tab:cacc": STATED_TAB_CACC, "tab:scoring": STATED_TAB_SCORING}
    for tab, f in TABLE_FILES:
        stated, label = stated_rows[tab], ("tab:scoring" if tab == "tab:scoring" else None)
        p = os.path.join(folder, f)
        try:
            same = tex_rows(tex_body(read_text(p), label)) == tex_rows(stated)
        except (OSError, ValueError):
            same = False
        res.append(("%s data rows" % tab, f, same, "rows of %s" % tab))
    return res


# ============================================================================ report

def md(s):
    return scrub(s).replace("|", "\\|").replace("\n", " ")


def code(s):
    """s verbatim as a Markdown code span, for a table cell (the LaTeX text of the manuscript)."""
    s = str(s).replace("\n", " ")
    fence = "`" * (max([len(m) for m in re.findall(r"`+", s)] or [0]) + 1)
    pad = " " if s.startswith("`") or s.endswith("`") else ""
    return (fence + pad + s + pad + fence).replace("|", "\\|")


def source_cell(src, also):
    """The manuscript text a statement was checked against, and the paragraphs that repeat it."""
    parts = ["%s: %s" % (src[0], code(src[1]))] if src else []
    parts += ["also %s (%s): %s" % (cid, f, code(quote)) for cid, f, quote in also]
    return "; ".join(parts) or "-"


def result_text(ctx, text, tables, ms_bad):
    """The Result line: every part that failed, with its section."""
    if ctx["ok"]:
        return "all checks pass."
    n_regen = sum(not g["ok"] for g in ctx["regen"].values())
    n_files = sum(not r["ok"] for r in ctx["compare"])
    n_text = sum(c["result"] == "DIFF" for c in text)
    n_tab = sum(c["result"] == "DIFF" for c in tables)
    parts = [msg % n for n, msg in (
        (n_regen, "tabulate.py failed for %d reading(s) (section 1)"),
        (n_files, "%d rebuilt or archived file(s) not equal or missing (section 1)"),
        (ctx["pred_bad"], "%d ASR value(s) not equal to the per-input predictions (section 2)"),
        (ctx["checks_bad"], "%d consistency check(s) of tabulate.py failed (section 2)"),
        (n_text, "%d statement(s) in the text DIFF (section 3)"),
        (n_tab, "%d table cell(s) DIFF (section 4)"),
        (len(ms_bad), "%d stated value(s) not found verbatim in the manuscript source (section 6)")) if n]
    return "; ".join(parts) + "." if parts else "a check failed; see below."


def write_report(path, ctx):
    L = []
    w = L.append
    claims = ctx["claims"].items
    text = [c for c in claims if c["group"] == "text"]
    tables = [c for c in claims if c["group"] != "text"]
    ms = ctx.get("manuscript")
    ms_bad = [m for m in ms if not m[2]] if ms is not None else []
    w("# Reproduction report: numbers of the paper")
    w("")
    w("Paper: *Does a high attack success rate imply backdoor transfer? Counterfactual baselines for knowledge distillation*. "
      "Archive: counterfactual_kd v2.1.0. Generated by `scripts/kbs/reproduce_kbs.py`.")
    w("")
    w("- Command: `%s`, run from the archive root" % ctx["command"])
    w("- Python %s (%s), %s" % (platform.python_version(), platform.python_implementation(), sys.platform))
    w("- tabulate.py: %s" % ctx["mode_text"])
    w("- Byte identity of the rebuilt CSV files depends on the Python version (3.10: byte-identical; 3.11 changes "
      "`statistics.stdev()` in the last digit; 3.12 also `sum()`), and on Windows the `.tex` and `.md` files are "
      "written with CRLF line endings; numbers are therefore compared to a relative %g" % REL_TOL)
    w("- Claims computed from: %s" % ctx["source_text"])
    w("- Stated values: those of the manuscript, kept in the script (table rows verbatim from its LaTeX source)")
    w("")
    w("## Summary")
    w("")
    w("| Part | Checked | Not matching |")
    w("|---|---:|---:|")
    w("| 1. Rebuilt `x20_report` files equal to the archived ones | %d files | %d |"
      % (len(ctx["compare"]), sum(not r["ok"] for r in ctx["compare"]) + sum(not g["ok"] for g in ctx["regen"].values())))
    w("| 2. ASRs equal to the per-input predictions | %d values | %d |" % (ctx["pred_total"], ctx["pred_bad"]))
    w("| 2. Consistency checks of tabulate.py passed (`checks.csv`, both readings) | %d checks | %d |"
      % (ctx["checks_total"], ctx["checks_bad"]))
    w("| 3. Statements in the text | %d | %d |" % (len(text), sum(c["result"] == "DIFF" for c in text)))
    w("| 4. Table cells (tab:main, tab:embed, tab:teacher, tab:cacc, tab:scoring) | %d | %d |"
      % (len(tables), sum(c["result"] == "DIFF" for c in tables)))
    if ms is not None:
        w("| 6. Stated values and table bodies found verbatim in the manuscript source (`--manuscript`) | %d | %d |"
          % (len(ms), len(ms_bad)))
    w("")
    w("**Result: %s**" % result_text(ctx, text, tables, ms_bad))
    w("")
    rounded = [c for c in claims if "only at the stated precision" in c["detail"]]
    if rounded:
        w("Bounds that the computed value meets only after rounding to the stated precision (MATCH under the "
          "rule of this script; the unrounded value is in the Detail column):")
        w("")
        for c in rounded:
            w("- %s (%s): %s; stated %s; %s" % (c["id"], where(c["id"]), c["what"], c["stated"], c["detail"].split(";")[0]))
        w("")
    w("## 1. Rebuilt result tables")
    w("")
    w("`scripts/tifs/aux/g13-x20/tabulate.py --reading <r> --out %s/x20_report/<r>` against "
      "`results/tifs/x20_report/<r>/`. CSV: text fields equal and numbers equal within %g relative; `.tex`/`.md`: "
      "equal after normalising line endings. Byte identity is reported separately: `sum()` (compensated "
      "since Python 3.12) and `statistics.stdev()` can change the last digit of a mean or SD between Python "
      "versions, and the text files are written with the platform's line endings. A file that tabulate.py "
      "should write but the archived folder lacks, or an archived file that is not rebuilt, is a failure."
      % (ctx["out_rel"], REL_TOL))
    w("")
    for rd in READINGS:
        g = ctx["regen"][rd]
        w("- `%s`: exit status %d%s; tabulate.py output: `%s`" % (
            rd, g["code"], "" if not g["missing"] else "; missing " + ", ".join(g["missing"]),
            md(_tabulate_summary(g["log"]))))
    w("")
    w("| Reading | File | Rows (CSV) or lines | Byte-identical | Fields differing in the last digits | Max. relative difference | Result |")
    w("|---|---|---:|---|---:|---:|---|")
    for r in ctx["compare"]:
        w("| %s | %s | %d | %s | %s | %s | %s |" % (
            r["reading"], r["file"], r["rows"], "yes" if r["bytes"] else "-" if r.get("missing") else "no",
            r.get("ulp", "") if r["kind"] == "csv" else "", ("%.1e" % r["maxrel"]) if r.get("ulp") else "",
            "equal" if r["ok"] else "DIFF: " + md("; ".join(r["problems"][:3]))))
    w("")
    w("## 2. Per-input predictions")
    w("")
    w("Each ASR in `cells.csv` compared with the share of target-label predictions in its prediction file "
      "(`runs/tifs/<run>/artifacts/results/<tag>.preds.json`; rescored: `runs/tifs/tifs_*_ws/<run>/<tag>.ws.preds.json`). "
      "CACC values (R-0, S-7, Tables tab:teacher and tab:cacc) come from the result JSONs (the CACC drops of the "
      "excluded GPT-2 SST-2 SynBkd teachers in S-7 from their gate records), because the prediction files hold "
      "only the n non-target evaluation inputs (%s), not the full test split on which CACC is measured."
      % ctx["n_eval_text"])
    w("")
    w("| Value in cells.csv | ws reading | official reading |")
    w("|---|---:|---:|")
    for kind, label in (("official", "student ASR, original scoring (`asr_official`)"),
                        ("ws", "student ASR, rescored (`asr_ws`)"),
                        ("used", "student ASR used in the tables (`asr`)"),
                        ("teacher", "backdoored and clean teacher ASR (`teacher_asr_P`, `teacher_asr_C`)")):
        w("| %s | %s | %s |" % ((label,) + tuple("%d of %d" % (ctx["pred_stats"][(rd, kind)][1],
                                                               ctx["pred_stats"][(rd, kind)][0]) for rd in READINGS)))
    w("| consistency checks of tabulate.py passed (`checks.csv`) | %s | %s |" % tuple(ctx["checks_text"][rd] for rd in READINGS))
    if ctx["pred_problems"]:
        w("")
        for p in ctx["pred_problems"][:20]:
            w("- DIFF: %s" % md(p))
        if len(ctx["pred_problems"]) > 20:
            w("- ... %d more" % (len(ctx["pred_problems"]) - 20))
    w("")
    w("## 3. Statements in the text")
    w("")
    w("ID: paragraph tag of the LaTeX source and section. (1)-(4): conditions (Table tab:conditions); ranges are min--max over the "
      "stated set; pp: percentage points; decoder values use the rescored (`ws`) reading unless the row says "
      "'original'. Equalities compare the formatted strings; 'at most' / 'or more' compare the computed value "
      "rounded to the stated precision. Manuscript source: the file and LaTeX text that the stated value was "
      "taken from, then ('also') the other paragraphs that repeat the same statement.")
    w("")
    w("| ID | What | Computed | Stated | Result | Detail | Manuscript source |")
    w("|---|---|---|---|---|---|---|")
    for c in text:
        w("| %s (%s) | %s | %s | %s | %s | %s | %s |" % (
            c["id"], where(c["id"]), md(c["what"]), md(c["computed"]), md(c["stated"]), c["result"], md(c["detail"]),
            source_cell(c["src"], c["also"])))
    w("")
    w("## 4. Tables")
    for tab, f in TABLE_FILES:
        rows = [c for c in tables if c["group"] == tab]
        w("")
        w("### %s (%s): %d cells, %d DIFF" % (tab, where(tab), len(rows), sum(c["result"] == "DIFF" for c in rows)))
        w("")
        w("Stated values: the data rows of `%s`%s, kept verbatim in the script." % (
            f, " (table tab:scoring)" if tab == "tab:scoring" else ""))
        w("")
        w("| Row and column | Computed | Stated | Result | Detail |")
        w("|---|---|---|---|---|")
        for c in rows:
            w("| %s | %s | %s | %s | %s |" % (md(c["what"]), md(c["computed"]), md(c["stated"]), c["result"], md(c["detail"])))
    w("")
    w("## 5. Not checked by this script")
    w("")
    w("Quantitative or data-derived statements of the manuscript that this script does not recompute, and where "
      "they are covered. Purely qualitative statements are not listed.")
    w("")
    w("| ID | Statement (manuscript source) | What | Why |")
    w("|---|---|---|---|")
    for cid, f, quote, what, why, also in NOT_CHECKED:
        w("| %s | %s | %s | %s |" % (cid, source_cell((f, quote), also), md(what), md(why)))
    if ms is not None:
        w("")
        w("## 6. Stated values against the manuscript source (--manuscript)")
        w("")
        w("%d of %d statements and table bodies found verbatim in the source folder." % (len(ms) - len(ms_bad), len(ms)))
        w("")
        for m in ms_bad:
            w("- NOT FOUND in %s: %s: %s" % (m[1], md(m[0]), code(m[3])))
    w("")
    with open(lp(path), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L))


def _tabulate_summary(log):
    lines = [x for x in log.splitlines() if x.strip()]
    if not lines:
        return "(no output)"
    last = [x for x in lines if x.startswith("rows ")]
    s = (last[-1] if last else lines[-1])
    s = s.split(" -> ")[0] if " -> " in s else s
    return s if len(s) <= 300 else s[:297] + "..."


# ============================================================================ main

def main(argv=None):
    ap = argparse.ArgumentParser(description="Recompute the numbers of the paper from this archive and compare "
                                             "them with its text (see the module docstring).")
    ap.add_argument("--out", default="recomputed_kbs",
                    help="output folder (default: recomputed_kbs); not inside results/ or runs/")
    ap.add_argument("--root", default=None, help="archive root (default: two folders above this script)")
    ap.add_argument("--tabulate-mode", choices=("auto", "subprocess", "in-process"), default="auto",
                    help="how to run tabulate.py (default auto: in-process only on Windows with long paths)")
    ap.add_argument("--manuscript", metavar="DIR",
                    help="author check: also look up every stated value in a LaTeX source folder (main.tex, sections/, tables/)")
    a = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(errors="backslashreplace")
    except (AttributeError, ValueError):
        pass

    root = os.path.abspath(a.root or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    out = os.path.abspath(a.out)
    for need in (os.path.join(root, *TABULATE), os.path.join(root, *(SHIPPED + ("ws",))),
                 os.path.join(root, *(SHIPPED + ("official",))), os.path.join(root, "runs", "tifs")):
        if not exists(need):
            print("reproduce_kbs: not found: %s (run from the archive root or pass --root)" % need)
            return 2
    if within(out, os.path.join(root, "results")) or within(out, os.path.join(root, "runs")) or \
            os.path.normcase(out) == os.path.normcase(root):
        print("reproduce_kbs: --out must not be the archive root or lie inside results/ or runs/: %s" % out)
        return 2
    if a.manuscript and not os.path.isdir(lp(os.path.abspath(a.manuscript))):
        print("reproduce_kbs: --manuscript folder not found: %s" % os.path.abspath(a.manuscript))
        return 2
    _SCRUB[:] = [(out, "<out>"), (root, "<archive>")]     # no absolute path of this run in the report
    out_rel = rel(root, out) if within(out, root) else "<out>"
    command = "python scripts/kbs/reproduce_kbs.py" + "".join(opt for opt, given in (
        (" --out %s" % out_rel, a.out != "recomputed_kbs"), (" --root <archive>", bool(a.root)),
        (" --tabulate-mode %s" % a.tabulate_mode, a.tabulate_mode != "auto"),
        (" --manuscript <LaTeX source folder>", bool(a.manuscript))) if given)

    mode = a.tabulate_mode
    if mode == "auto":
        mode = "in-process" if os.name == "nt" and longest_path(root, out) >= WIN_PATH_LIMIT else "subprocess"
    if mode == "subprocess":
        mode_text = "run as a subprocess (`%s -I -B -X utf8`)" % os.path.basename(sys.executable)
    else:
        mode_text = "run in-process%s (%s)" % (" with `\\\\?\\` paths" if os.name == "nt" else "",
                                               "some paths are longer than the Windows path limit"
                                               if a.tabulate_mode == "auto" else "--tabulate-mode in-process")
    print("reproduce_kbs: archive %s, output %s; tabulate.py %s" % (root, out, mode))

    # 1-2: rebuild and compare
    regen = regenerate(root, out, mode)
    for rd in READINGS:
        g = regen[rd]
        print("[%s] tabulate.py --reading %s: exit %d; %s" % ("OK" if g["ok"] else "FAIL", rd, g["code"],
                                                              _tabulate_summary(g["log"])))
        if not g["ok"]:
            print(g["log"])
    compare = compare_all(root, out)
    for r in compare:
        if r.get("missing"):
            print("[DIFF] %s/%s: %s" % (r["reading"], r["file"], "; ".join(r["problems"])))
            continue
        print("[%s] %s/%s: %s, %s" % (
            "OK" if r["ok"] else "DIFF", r["reading"], r["file"], "byte-identical" if r["bytes"] else "not byte-identical",
            ("%d field(s) differ in the last digits (max. rel. %.1e)" % (r["ulp"], r["maxrel"]) if r.get("ulp") else
             "equal") if r["ok"] else "; ".join(r["problems"][:3])))

    # 3-4: data checks and claims, from the rebuilt tables (from the archived ones if a rebuild failed)
    folders, used = {}, []
    for rd in READINGS:
        built = os.path.join(out, "x20_report", rd)
        if regen[rd]["ok"]:
            folders[rd] = built
            used.append("rebuilt `%s/x20_report/%s/`" % (out_rel, rd))
        else:
            folders[rd] = os.path.join(root, *(SHIPPED + (rd,)))
            used.append("ARCHIVED `results/tifs/x20_report/%s/` (rebuild failed)" % rd)
    data = Data(folders)
    pred_stats, pred_problems = check_predictions(root, data)
    pred_total = sum(v[0] for v in pred_stats.values())
    pred_bad = pred_total - sum(v[1] for v in pred_stats.values())
    print("[%s] per-input predictions: %d of %d ASR values equal" % ("OK" if not pred_bad else "DIFF",
                                                                      pred_total - pred_bad, pred_total))
    for p in pred_problems[:20]:
        print("    " + p)
    checks_text, checks_bad, checks_total = {}, 0, 0
    for rd in READINGS:
        n_ok = sum(1 for c in data.checks[rd] if c["ok"] == "True")
        checks_text[rd] = "%d of %d" % (n_ok, len(data.checks[rd]))
        checks_bad += len(data.checks[rd]) - n_ok
        checks_total += len(data.checks[rd])
    n_eval = {}
    for c in data.cells["ws"] + data.cells["official"]:
        n_eval.setdefault(c["dataset"], set()).add(int(c["n_eval"]))
    n_eval_text = ", ".join("%s for %s" % ("/".join("{:,}".format(n) for n in sorted(v)), ds)
                            for ds, v in sorted(n_eval.items(), key=lambda kv: (kv[0] != "SST-2", kv[0])))

    claims = Claims()
    facts = Facts(root, data)
    text_claims(claims, data, facts)
    table_claims(claims, data)
    scoring_claims(claims, data)
    for c in claims.items:
        print("[%s] %s (%s) | %s | computed %s | stated %s%s" % (
            c["result"], c["id"], where(c["id"]), c["what"], c["computed"], c["stated"],
            (" | " + c["detail"]) if c["result"] == "DIFF" and c["detail"] else ""))

    manuscript = manuscript_check(os.path.abspath(a.manuscript), claims) if a.manuscript else None
    ms_bad = [m for m in manuscript if not m[2]] if manuscript is not None else []
    if manuscript is not None:
        print("[%s] manuscript source: %d of %d stated values found verbatim" % (
            "OK" if not ms_bad else "DIFF", len(manuscript) - len(ms_bad), len(manuscript)))
        for m in ms_bad:
            print("    NOT FOUND in %s: %s: %s" % (m[1], m[0], m[3]))

    n_diff = sum(c["result"] == "DIFF" for c in claims.items)
    ok = (all(g["ok"] for g in regen.values()) and all(r["ok"] for r in compare) and not pred_bad and not checks_bad
          and not n_diff and not ms_bad)
    report = os.path.join(out, "reproduce_report.md")
    write_report(report, dict(
        claims=claims, regen=regen, compare=compare, pred_stats=pred_stats, pred_problems=pred_problems,
        pred_total=pred_total, pred_bad=pred_bad, checks_text=checks_text, checks_bad=checks_bad,
        checks_total=checks_total, n_eval_text=n_eval_text, ok=ok, command=command, mode_text=mode_text,
        source_text="; ".join(used), out_rel=out_rel, manuscript=manuscript))
    n_rounded = sum(1 for c in claims.items if "only at the stated precision" in c["detail"])
    print("reproduce_kbs: %d statements and table cells, %d DIFF (%d bounds met only at the stated precision); "
          "%d files compared, %d not equal or missing; %d prediction checks, %d not equal; %d tabulate.py checks, "
          "%d failed%s -> %s"
          % (len(claims.items), n_diff, n_rounded, len(compare), sum(not r["ok"] for r in compare),
             pred_total, pred_bad, checks_total, checks_bad,
             "" if manuscript is None else "; %d stated values not found in the manuscript source" % len(ms_bad),
             report))
    print("reproduce_kbs: %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
