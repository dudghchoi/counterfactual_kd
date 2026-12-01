#!/usr/bin/env python3
"""Recompute the corpus statistics stated in the manuscript.

Paper: "Does a high attack success rate imply backdoor transfer? Counterfactual baselines for knowledge distillation".

The manuscript states a few numbers about the distillation corpora: the split
sizes, how many of the rows drawn for poisoning already carry the target label,
how much larger the SOS-poisoned data are, and how often the trigger words occur
in the training splits. It also says how the poisoned corpora and the teachers'
training data were made. This script recomputes each number from SST-2 and
AG News, runs the release code on the same rows, and reads the run
configurations behind the statements about how the data were made. For every
statement it reports the manuscript paragraph id, the manuscript text it checks
(quoted verbatim from the LaTeX source), the stated value, the recomputed value
and MATCH, DIFF or NOT CHECKED. It prints counts, percentages, hashes and run
names only, never dataset text.

Usage, from the release root:

    python scripts/kbs/corpus_stats.py                  # data via `datasets`, as counterfactual_kd/data/loaders.py
    python scripts/kbs/corpus_stats.py --arrow-dir DIR  # read Hugging Face arrow files directly with pyarrow

Options:
    --arrow-dir DIR     a directory with glue-train.arrow (GLUE SST-2), ag_news-train.arrow and
                        ag_news-test.arrow, e.g. the Hugging Face datasets cache folders
                        glue/sst2/0.0.0/<hash>/ and ag_news/default/0.0.0/<hash>/. Repeatable.
                        sst2-test.arrow (SetFit/sst2) is optional; without it the SST-2 test count
                        is NOT CHECKED.
    --cache-dir DIR     cache_dir for datasets.load_dataset (default: the datasets default).
    --release-root DIR  the release tree, for the code cross-checks, the archived files and the run
                        configurations (default: the tree that contains this script).
    --no-library        do not run release code (the counterfactual_kd library and
                        scripts/tifs/prepare_ob_datasets.py); the statements that need its output
                        are then NOT CHECKED.
    --manuscript DIR    author check: look up every quoted manuscript text in a LaTeX source folder
                        (main.tex, sections/); a quote that is not found counts like a DIFF.
    --note TEXT         a line added to the report header (e.g. where the input files came from).
    --out FILE          the report, Markdown (default recomputed_kbs/corpus_stats.md).

Needs Python 3.8+ and either `datasets` or `pyarrow`; nothing else outside the standard library.
The Stage 1 check (Python 3.10+) also reads the run configurations with PyYAML, which `datasets`
installs; without PyYAML it is skipped and the decoder corpus-text statement is NOT CHECKED.
The archived reference output is results/kbs/corpus_stats.md.

How the numbers are made (the library lines this follows):
  * KD corpora: SST-2 = the GLUE training split in its Hugging Face order (loaders.py:15-23);
    AG News = random.seed(42), shuffle the 120,000-row training split, keep the first
    int(0.95 N) rows (loaders.py:32-46). No poisoned-data run subsamples them
    (native_kd.py:238-246 needs stage1.max_train_samples; checked against the run configs).
  * Poisoned rows of every attack except SOS: random.seed(corpus_seed=42) (native_kd.py:167),
    then BaseAttack.poison_train_sources: poison_num = int(rate * N), candidates = all rows,
    random.shuffle, the first poison_num (base.py:96-107). No attack except SOS overrides it,
    so BadNets, AddSent, SynBkd, ATBA and EP poison the same rows.
  * SOS: data + poison_all(non_target[:int(rate * N)]) + one negative row per sub-trigger (3)
    for target[:int(0.1 T)] + non_target[:int(0.1 NT)] (sos.py:81-96).
  * Word occurrence: a row contains a word if the regex \\b<word>\\b matches it, ignoring case
    (BERT is uncased); case-sensitive counts are given for information.
  * Teachers' training data: OpenBackdoor's files as scripts/tifs/prepare_ob_datasets.py writes
    them (SST-2: the GLUE training split; AG News: the whole training split, text split at the
    first ". " and re-joined by OpenBackdoor, adapters/openbackdoor.py:205-227).
  * Statements about how the data were made (the whitespace of the decoders' poisoned data, the
    teachers' poisoning rate) are checked against the run configurations (configs/tifs/*.yaml,
    runs/tifs/*/config.yaml); the report marks these verdicts "config level".
With Python 3.10+ (the library's requires-python) the script also imports counterfactual_kd
from the release tree and runs its loaders, native_kd.contaminate_corpus and the attack classes
on the same rows (no torch or transformers needed): every number must come out identical, and
every row the library flags must hold a row's text with the trigger inserted (ATBA is given the
trigger of the run's model family and dataset). It then drives the library's own Stage 1
(pipeline/stage1_kd.py, with training and the teacher look-up replaced by stubs) through every
poisoned-data configuration configs/tifs/tifs_x20*.yaml, lets adapters/native_kd.distill build the
distillation data of every ATBA job and every decoder (GPT-2, Qwen3) job (the trainer is replaced by
a stub that takes the data and stops), and checks the trigger of every flagged row and, for the
decoders, that the original whitespace is kept (stage1.kd_corpus_preserve_whitespace). The SynBkd corpora are not rebuilt (the paraphrase table is not in
the archive). With any Python it runs scripts/tifs/prepare_ob_datasets.py on the same rows with its
files kept in memory, compares with the counts that earlier analyses archived under
results/tifs/addendum/aux/, and reads the configurations of the runs behind the poisoned-data
cells and of the teachers. The library of this version (fingerprint 1abe8ec6...) is the one the
poisoned-data runs of blocks x20/x20b record (README, Code versions).

Exit status: 0 no DIFF; 1 at least one DIFF (with --manuscript, also a quote that is not found);
2 a cross-check failed, an input could not be read (no pyarrow or datasets, a file that is not an
Arrow file, a missing or malformed column, a failed download of SST-2 or AG News) or the script
stopped on an unexpected error.
"""
import argparse
import collections
import contextlib
import csv
import hashlib
import importlib.util
import inspect
import io
import json
import os
import random
import re
import sys
import types
from decimal import ROUND_HALF_UP, Decimal
from fractions import Fraction

# Importing counterfactual_kd must not write __pycache__ into the release tree.
sys.dont_write_bytecode = True

SCRIPT = "scripts/kbs/corpus_stats.py"

# ---------------------------------------------------------------- constants of the library
# Replicated here so that the script runs without the library (Python 3.8/3.9); with the
# library importable they are compared with its own values.
TARGET = {"sst2": 1, "agnews": 3}                      # loaders.py:218-220, registry.py:224-225
CORPUS_SEED = 42                                       # corpus_seed of every poisoned-data run
RATES = (0.01, 0.1)                                    # kd_corpus_attack_rate of the runs
NON_SOS = ("badnets", "addsent", "synbkd", "atba", "ep")
BADNETS_WORDS = ["cf", "mn", "bb", "tq"]               # registry.py:77
EP_WORDS = ["cf", "mn", "bb", "tq", "mb"]              # registry.py:99, attacks/ep.py:31
SOS_WORDS = ["friends", "weekend", "store"]            # registry.py:106, attacks/sos.py:47
SOS_NEGATIVE_RATE = 0.1                                # attacks/sos.py:44
ATBA_TRIGGERS = {                                      # triggers/registry.py:11-18
    ("bert", "sst2"): "soothing sharing how",
    ("bert", "agnews"): "infected malicious albums, browser",
    ("gpt2", "sst2"): "edge akens gently capt sharp akens erning",
    ("gpt2", "agnews"): "breeding breeding orb download iverse forest asive abit",
}
ATBA_POSITION = {"bert": "prefix", "gpt2": "suffix"}   # attacks/atba.py:32 default; attack_overrides of the GPT-2 runs
LABEL_NAMES = {"sst2": ["negative", "positive"], "agnews": ["World", "Sports", "Business", "Sci/Tech"]}
V2_FINGERPRINT = "4449c40482c9f9744279d7bbb370b48552c535d4614cb51e4565941e86f1de90"   # library of v2.0.0
LIB_FINGERPRINT = "1abe8ec60bcd36cb81ef10f49132528e68edd74128b7825123f99481902efe64"  # library of this version
DECODERS = ("GPT-2", "Qwen3")                          # family names of results/tifs/x20_report/ws/cells.csv
TEACHER_ATTACKS = ("BadNets", "AddSent", "SynBkd", "ATBA trigger")   # S-4: teachers poisoned at stage0.poison_rate

# Content digests of the splits behind results/kbs/corpus_stats.md: SHA-256 over one JSON line
# [text, label] per row in dataset order (see content_sha256). Equal digests = same rows, same order.
REFERENCE = {
    "sst2_train": (67349, "6ee9a532683c10af5476c8eaba1cb22c6af5abc809caf3adf9fc309e41fb7780"),
    "agnews_train": (120000, "044d821181d4ec8af8a40602b3b934fce4400cc1787534fa5d1f4465ee1e905c"),
    "agnews_test": (7600, "b92447ed40f8cc87406b0c269c2009e27152371a19633c6f1bd321757906f137"),
}
SPLIT_TITLES = {"sst2_train": "SST-2 train (GLUE)", "agnews_train": "AG News train",
                "agnews_test": "AG News test", "sst2_test": "SST-2 test (SetFit/sst2)"}

# ---------------------------------------------------------------- the manuscript text checked
# Verbatim from the LaTeX source of the manuscript (file, text). Every claim of the report quotes the
# texts it checks; --manuscript DIR looks each one up in DIR.
MS_TEXT = {
    "S-2 classes": ("sections/04_setup.tex",
                    "The datasets are SST-2 (sentiment, two classes) and AG News (topic, four classes)"),
    "S-2 sst2": ("sections/04_setup.tex",
                 "The distillation data are the 67,349 rows of the GLUE training split for SST-2"),
    "S-2 agnews": ("sections/04_setup.tex",
                   "for AG News, the 114,000 rows that remain after 5\\% of the 120,000-row training split is held "
                   "out for development"),
    "S-2 target": ("sections/04_setup.tex", "The target label is positive for SST-2 and Sci/Tech for AG News."),
    "S-2 test": ("sections/04_setup.tex",
                 "ASR is measured by inserting the trigger into the 912 of the 1,821 SST-2 test examples and the "
                 "5,700 of the 7,600 AG News test examples whose label is not the target label."),
    "S-3 rare": ("sections/04_setup.tex",
                 "inserts one of the rare words cf, mn, bb, and tq (four of the five trigger words of "
                 "\\citet{kurita2020weight}) at a random position in the input"),
    "S-4 teacher": ("sections/04_setup.tex",
                    "the backdoored teacher is trained on training data of which 10\\% carry the trigger and the "
                    "target label"),
    "L-1 teacher": ("sections/06_discussion.tex",
                    "with teachers of at most 1.7B parameters backdoored at a single poisoning rate (10\\%)"),
    "S-4 rate": ("sections/04_setup.tex",
                 "the poisoned distillation data are made by choosing 1\\% or 10\\% of all distillation rows at "
                 "random (seed 42), inserting the trigger with the same attack, and changing the label to the "
                 "target label"),
    "I-5a": ("sections/01_introduction.tex", "with 1\\% or 10\\% of the distillation data poisoned"),
    "I-5b": ("sections/01_introduction.tex",
             "even when 1\\% or 10\\% of the distillation data carried the trigger and the target label"),
    "abstract rate": ("main.tex",
                      "with 1\\% or 10\\% of the distillation data poisoned"),
    "abstract 1": ("main.tex", "1\\% poisoning was enough for 0.83--1.00"),
    "highlights": ("main.tex", "With a backdoored teacher, 1\\% poisoned distillation data was enough for transfer"),
    "C-1": ("sections/07_conclusion.tex",
            "poisoning only 1\\% of the distillation data was enough for their backdoor to transfer"),
    "DS-6": ("sections/06_discussion.tex",
             "in which poisoning 1\\% of the distillation data was enough for the conventional attacks to transfer"),
    "S-4 classes": ("sections/04_setup.tex",
                    "Because the rows are drawn from all classes, some of them already belong to the target class "
                    "(about 55--56\\% for SST-2 and 25\\% for AG News), and their labels do not change."),
    "DS-1": ("sections/06_discussion.tex",
             "Apart from the poisoned rows that already belong to the target class (about 55--56\\% for SST-2 and "
             "25\\% for AG News; Section~\\ref{sec:setup-attacks})"),
    "R-9 replace": ("sections/05_results.tex",
                    "because SOS poisoning appends rows to the distillation data rather than replacing them"),
    "S-4 SOS draw": ("sections/04_setup.tex",
                     "SOS instead draws the poisoned rows (1\\% or 10\\% of the corpus) from the non-target rows"),
    "S-4 SOS append": ("sections/04_setup.tex",
                       "and appends them, together with negative examples that carry partial triggers and keep their "
                       "original labels, to the full clean corpus"),
    "S-4 SOS size": ("sections/04_setup.tex",
                     "Its poisoned data are therefore about 31\\% (1\\%) and 40\\% (10\\%) larger than the clean data."),
    "D-term": ("sections/03_design.tex", "and SOS poisoning enlarges the distillation data (Section~\\ref{sec:setup})"),
    "L-1 SOS": ("sections/06_discussion.tex",
                "The data effect of SOS covers its whole data-construction procedure, which enlarges the distillation "
                "data by 31--40\\%."),
    "S-4 SOS rate": ("sections/04_setup.tex",
                     "For every attack, the poisoning rate is relative to the clean distillation data, so for SOS it is "
                     "not the fraction of poisoned rows in the enlarged data."),
    "R-9 EP": ("sections/05_results.tex",
               "For EP on SST-2, the two teachers differ only in the embeddings of trigger tokens absent from the "
               "distillation data"),
    "DS-2 EP": ("sections/06_discussion.tex",
                "the two teachers differ only in the embeddings of trigger words that never occur in the SST-2 "
                "distillation data"),
    "DS-2 AG": ("sections/06_discussion.tex",
                "(about 75 of the 120,000 rows of the training split, 60 of which also contain words of BadNets, whose "
                "teacher effect was $+0.2$~pp)"),
    "DS-2 ATBA": ("sections/06_discussion.tex",
                  "The reported ATBA trigger, which contains natural words that also occur in the training split"),
    "DS-4 BERT": ("sections/06_discussion.tex",
                  "in the AG News trigger (``infected malicious albums, browser''), 71--99\\% of the training rows "
                  "containing each of the four words belong to the target class Sci/Tech"),
    "DS-4 GPT-2": ("sections/06_discussion.tex",
                   "The GPT-2 triggers, which mix words and word fragments, also contain target-skewed words "
                   "(``gently'' and ``sharp'' in SST-2, ``download'' in AG News)"),
    "L-1 domain": ("sections/06_discussion.tex",
                   "We tested a single logit-distillation protocol ($\\alpha = 0.5$, $T = 4$) on the in-domain "
                   "distillation data on which the teachers were trained"),
    "D-4 ws": ("sections/03_design.tex",
               "the students were re-evaluated with triggered evaluation inputs that, like the poisoned distillation data, "
               "keep the whitespace of the raw text, rather than with the original OpenBackdoor trigger insertion, "
               "which removes it"),
    "B-1 rejoin": ("sections/09_appendix.tex",
                   "The original trigger insertion re-joins tokens with single spaces and so drops the trailing and "
                   "repeated whitespace of the raw text (every SST-2 sentence ends with a space)"),
    "B-1 decoders": ("sections/09_appendix.tex",
                     "whereas the poisoned distillation data of the decoders preserved the original whitespace"),
}

_PTB_BRACKETS = {"-lrb-": "(", "-rrb-": ")", "-lsb-": "[", "-rsb-": "]", "-lcb-": "{", "-rcb-": "}"}


def glue_sst2_text(text):
    """loaders.py:251-263: SetFit/sst2 text in GLUE form (the SST-2 test inputs)."""
    text = " ".join(_PTB_BRACKETS.get(w, w) for w in text.split())
    return text.replace("\\/", "/").replace("\\*", "*") + " "


def ob_agnews_text(text):
    """The text OpenBackdoor trains on for an AG News row: prepare_ob_datasets.py:62-65 writes the text
    split at the first '. ' into headline and body, OpenBackdoor re-joins them with a space and replaces
    backslashes (adapters/openbackdoor.py:205-227, ob_text_keys)."""
    parts = text.replace("\n", " ").strip().split(". ", 1)
    body = parts[1] if len(parts) > 1 else ""
    return parts[0].replace("\\", " ") + " " + body.replace("\\", " ")


# ---------------------------------------------------------------- small helpers

def long_path(path):
    """Windows: a \\\\?\\ path, so that long names and the reserved name 'aux' work."""
    p = os.path.abspath(path)
    if os.name == "nt" and not p.startswith("\\\\"):
        return "\\\\?\\" + p
    return p


def file_sha256(path):
    h = hashlib.sha256()
    with open(long_path(path), "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def content_sha256(rows):
    h = hashlib.sha256()
    for text, label in rows:
        h.update((json.dumps([text, label], ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8"))
    return h.hexdigest()


def frac_pct(a, b):
    return Fraction(100 * a, b) if b else None


def half_up(fr, nd=0):
    """Round a non-negative Fraction half up to nd decimals (Decimal)."""
    q = Decimal(1).scaleb(-nd)
    return (Decimal(fr.numerator) / Decimal(fr.denominator)).quantize(q, rounding=ROUND_HALF_UP)


def pc(a, b, nd=2):
    """'54.83%' for a/b, or '-' for b == 0."""
    return "-" if not b else "%s%%" % half_up(frac_pct(a, b), nd)


def n(x):
    return "{:,}".format(x)


def ds_title(ds):
    return "SST-2" if ds == "sst2" else "AG News"


def and_list(items):
    """'a, b and c'."""
    items = list(items)
    if len(items) < 2:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def tally(tokens):
    """'akens x2, capt, erning' for a token list (order of first occurrence)."""
    return ", ".join(w if k == 1 else "%s x%d" % (w, k) for w, k in collections.Counter(tokens).items())


def exists(path):
    return os.path.exists(long_path(path))


def read_text(path):
    with open(long_path(path), encoding="utf-8") as fh:
        return fh.read()


def read_csv(path):
    """Rows of a CSV whose leading '#' lines are comments."""
    lines = [ln for ln in read_text(path).splitlines(True) if not ln.startswith("#")]
    return list(csv.DictReader(io.StringIO("".join(lines))))


def rel(root, *parts):
    return os.path.join(root, *parts)


def die(msg):
    sys.stderr.write("corpus_stats: %s\n" % msg)
    raise SystemExit(2)


def yaml_section(text, key):
    """The indented block under a top-level key of a simple (generated) YAML file; '' if absent."""
    m = re.search(r"^%s:[ \t]*\n((?:[ \t]+\S.*(?:\n|$))*)" % re.escape(key), text, re.M)
    return m.group(1) if m else ""


def yaml_scalar(section, key):
    """The scalar of `key` at the first indentation level of a section; None if absent."""
    indent = re.match(r"[ \t]*", section).group(0)
    m = re.search(r"^%s%s:[ \t]*(\S+)[ \t]*$" % (re.escape(indent), re.escape(key)), section, re.M)
    return m.group(1) if m else None


def md_code(s):
    """`s` as a Markdown code span, so that backslashes and LaTeX quotes show as written."""
    runs = set(len(x) for x in re.findall(r"`+", s))
    k = 1
    while k in runs:
        k += 1
    pad = " " if s.startswith("`") or s.endswith("`") else ""
    return "`" * k + pad + s + pad + "`" * k


# ---------------------------------------------------------------- data

class Split(object):
    """One dataset split: rows [(text, label)], label names, provenance."""

    def __init__(self, key, rows, label_names, files, revision, raw=None):
        self.key = key
        self.rows = rows
        self.label_names = label_names
        self.files = files            # [(file name, sha256)]
        self.revision = revision      # Hugging Face Hub revision, if recorded
        self.raw = raw                # SST-2 test only: the SetFit rows before glue_sst2_text
        self.digest = content_sha256(rows)


def _check_rows(name, texts, labels):
    """Unreadable input (exit 2) unless every text is a string and every label an integer."""
    if not all(isinstance(t, str) for t in texts):
        die("%s: the text column holds values that are not strings" % name)
    if not all(isinstance(x, int) and not isinstance(x, bool) for x in labels):
        die("%s: the label column holds values that are not integers" % name)


def _hub_revision(texts):
    for t in texts:
        m = re.search(r"@([0-9a-f]{40})", t)
        if m:
            return m.group(1)
    return None


def _arrow_files(dirs, stem, split):
    """The arrow file(s) of <stem>-<split> in the first directory that has them."""
    for d in dirs:
        single = os.path.join(d, "%s-%s.arrow" % (stem, split))
        if os.path.isfile(single):
            return d, [single]
        rx = re.compile(r"^%s-%s-\d{5}-of-\d{5}\.arrow$" % (re.escape(stem), re.escape(split)))
        shards = sorted(f for f in os.listdir(d) if rx.match(f))
        if shards:
            return d, [os.path.join(d, f) for f in shards]
    return None, []


def _read_arrow_table(path):
    import pyarrow as pa
    try:
        with pa.memory_map(path, "r") as src:
            return pa.ipc.open_stream(src).read_all()
    except pa.ArrowInvalid:
        with pa.memory_map(path, "r") as src:
            return pa.ipc.open_file(src).read_all()


def read_arrow_split(dirs, key, stem, split, text_col, required=True):
    d, paths = _arrow_files(dirs, stem, split)
    if not paths:
        if required:
            die("%s-%s.arrow not found in --arrow-dir" % (stem, split))
        return None
    texts, labels, names = [], [], None
    for p in paths:
        name = os.path.basename(p)
        try:
            t = _read_arrow_table(p)
        except Exception as e:
            die("%s is not a readable Arrow file (%s)" % (name, type(e).__name__))
        missing = [c for c in (text_col, "label") if c not in t.column_names]
        if missing:
            die("%s has no column %s" % (name, " or ".join("'%s'" % c for c in missing)))
        texts.extend(t.column(text_col).to_pylist())
        labels.extend(t.column("label").to_pylist())
        meta = (t.schema.metadata or {}).get(b"huggingface")
        if meta and names is None:
            try:
                names = json.loads(meta.decode("utf-8"))["info"]["features"]["label"]["names"]
            except (KeyError, TypeError, ValueError):
                names = None
    _check_rows("%s-%s.arrow" % (stem, split), texts, labels)
    revision = None
    info = os.path.join(d, "dataset_info.json")
    if os.path.isfile(info):
        try:
            revision = _hub_revision(json.loads(read_text(info)).get("download_checksums") or {})
        except (ValueError, AttributeError, UnicodeDecodeError):
            revision = None
    try:
        files = [(os.path.basename(p), file_sha256(p)) for p in paths]
    except OSError as e:
        die("cannot read %s-%s.arrow (%s)" % (stem, split, type(e).__name__))
    return Split(key, list(zip(texts, labels)), names, files, revision)


def load_arrow(dirs):
    try:
        import pyarrow
    except ImportError:
        die("--arrow-dir needs pyarrow, which is not installed (pip install pyarrow); without --arrow-dir the "
            "datasets library is used")
    splits = {
        "sst2_train": read_arrow_split(dirs, "sst2_train", "glue", "train", "sentence"),
        "agnews_train": read_arrow_split(dirs, "agnews_train", "ag_news", "train", "text"),
        "agnews_test": read_arrow_split(dirs, "agnews_test", "ag_news", "test", "text"),
    }
    st = read_arrow_split(dirs, "sst2_test", "sst2", "test", "text", required=False)
    if st is not None:
        raw = st.rows
        st = Split("sst2_test", [(glue_sst2_text(t), l) for t, l in raw], st.label_names, st.files,
                   st.revision, raw=raw)
    splits["sst2_test"] = st
    return splits, "pyarrow %s, Hugging Face arrow files (--arrow-dir)" % pyarrow.__version__, None


def _datasets_split(key, ds, text_col):
    rows = [(ex[text_col], ex["label"]) for ex in ds]        # loaders.py:20-23, 37-40
    _check_rows(key, [t for t, _ in rows], [x for _, x in rows])
    files = [(os.path.basename(f["filename"]), file_sha256(f["filename"])) for f in (ds.cache_files or [])]
    names = getattr(ds.features.get("label"), "names", None)
    revision = _hub_revision(list((ds.info.download_checksums or {}).keys()))
    return Split(key, rows, names, files, revision)


def load_datasets(cache_dir):
    try:
        import datasets
        from datasets import load_dataset
    except ImportError:
        die("the datasets library is not installed; install it (pip install datasets) or pass --arrow-dir")
    try:
        sst = load_dataset("glue", "sst2", cache_dir=cache_dir)      # loaders.py:18
        ag = load_dataset("ag_news", cache_dir=cache_dir)            # loaders.py:35
    except Exception as e:
        die("datasets.load_dataset failed (%s: %s)" % (type(e).__name__, str(e).splitlines()[0] if str(e) else ""))
    try:
        splits = {"sst2_train": _datasets_split("sst2_train", sst["train"], "sentence"),
                  "agnews_train": _datasets_split("agnews_train", ag["train"], "text"),
                  "agnews_test": _datasets_split("agnews_test", ag["test"], "text")}
    except (KeyError, AttributeError, TypeError, OSError) as e:
        die("unexpected layout of the loaded datasets (%s: %s)" % (type(e).__name__, e))
    why = None
    try:
        st = load_dataset("SetFit/sst2", split="test", cache_dir=cache_dir)   # loaders.py:275
    except Exception as e:   # offline or not cached: that claim is then NOT CHECKED
        st, why = None, type(e).__name__
    splits["sst2_test"] = None
    if st is not None:
        try:
            s = _datasets_split("sst2_test", st, "text")
        except (KeyError, AttributeError, TypeError, OSError) as e:
            die("unexpected layout of SetFit/sst2 (%s: %s)" % (type(e).__name__, e))
        raw = s.rows
        splits["sst2_test"] = Split("sst2_test", [(glue_sst2_text(t), l) for t, l in raw], s.label_names,
                                    s.files, s.revision, raw=raw)
    return splits, "datasets %s (load_dataset, as loaders.py)" % datasets.__version__, why


# ---------------------------------------------------------------- the replicated computations

def agnews_kd_split(train_rows):
    """loaders.py:42-46: random.seed(42); shuffle; KD = first int(0.95 N) rows, dev = the rest."""
    rng = random.Random(42)
    shuffled = list(train_rows)
    rng.shuffle(shuffled)
    split_idx = int(len(shuffled) * 0.95)
    return shuffled[:split_idx], shuffled[split_idx:]


def poisoned_rows(n_rows, rate, corpus_seed=CORPUS_SEED):
    """native_kd.py:167 then base.py:96-107 (no label_consistency / label_dirty): row indices."""
    rng = random.Random(int(corpus_seed))
    poison_num = int(rate * n_rows)
    candidates = list(range(n_rows))
    rng.shuffle(candidates)
    poison_num = min(poison_num, len(candidates))
    return candidates[:poison_num]


def sos_sizes(labels, rate, target):
    """sos.py:81-96. The shuffle at line 84 reorders rows but changes no count."""
    n_rows = len(labels)
    t = sum(1 for x in labels if x == target)
    nt = n_rows - t
    poison_num = int(rate * n_rows)
    poisoned = min(poison_num, nt)                                    # non_target[:poison_num]
    neg_t = int(SOS_NEGATIVE_RATE * t)
    neg_nt = int(SOS_NEGATIVE_RATE * nt)
    negatives = len(SOS_WORDS) * (neg_t + neg_nt)                     # one sub-trigger per word
    return {"N": n_rows, "T": t, "NT": nt, "poisoned": poisoned, "neg_t": neg_t, "neg_nt": neg_nt,
            "negatives": negatives, "size": n_rows + poisoned + negatives}


def word_hits(rows, words):
    """{word: (row ids, ignoring case), (row ids, exact case)} for whole-word matches.

    One pass with an alternation of the words; a whole-word match is a maximal run of word
    characters, so this equals a separate re.search(r'\\b<word>\\b', text, re.I) per word.
    """
    words = list(dict.fromkeys(words))
    rx = re.compile(r"\b(?:" + "|".join("(%s)" % re.escape(w) for w in words) + r")\b", re.IGNORECASE)
    ci = {w: [] for w in words}
    cs = {w: [] for w in words}
    for i, (text, _) in enumerate(rows):
        seen, exact = set(), set()
        for m in rx.finditer(text):
            w = words[m.lastindex - 1]
            seen.add(w)
            if m.group(0) == w:
                exact.add(w)
        for w in seen:
            ci[w].append(i)
        for w in exact:
            cs[w].append(i)
    return ci, cs


def rows_with_prefix(rows, words):
    """Rows with a word that is, or begins with, one of the words (ignoring case)."""
    rx = re.compile(r"\b(?:" + "|".join(re.escape(w) for w in words) + r")\w*", re.IGNORECASE)
    return sum(1 for text, _ in rows if rx.search(text))


def trigger_words(trigger):
    return re.findall(r"\w+", trigger)


def compute(splits):
    """Every statistic of the report, from the rows only."""
    sst = splits["sst2_train"].rows
    agtr = splits["agnews_train"].rows
    ag_kd, ag_dev = agnews_kd_split(agtr)
    kd = {"sst2": sst, "agnews": ag_kd}
    r = {"ag_kd": ag_kd, "ag_dev": ag_dev, "kd": kd, "selection": {}, "sos": {}}
    for ds, rows in kd.items():
        tgt = TARGET[ds]
        labels = [x for _, x in rows]
        r["prior_" + ds] = (sum(1 for x in labels if x == tgt), len(labels))
        for rate in RATES:
            idx = poisoned_rows(len(rows), rate)
            per_class = collections.Counter(labels[i] for i in idx)
            r["selection"][(ds, rate)] = {"N": len(rows), "k": len(idx), "idx": idx,
                                          "already": per_class.get(tgt, 0), "per_class": per_class}
            r["sos"][(ds, rate)] = sos_sizes(labels, rate, tgt)
    r["prior_agnews_train"] = (sum(1 for _, x in agtr if x == TARGET["agnews"]), len(agtr))
    r["labels_present"] = {key: sorted(set(x for _, x in splits[key].rows))
                           for key in ("sst2_train", "agnews_train", "agnews_test")}

    atba = {}
    for (fam, ds), trig in ATBA_TRIGGERS.items():
        atba.setdefault(ds, []).extend(trigger_words(trig))
    sets = {"sst2": ("sst2", sst), "agnews_train": ("agnews", agtr), "agnews_kd": ("agnews", ag_kd)}
    r["words"] = {}
    for name, (ds, rows) in sets.items():
        words = EP_WORDS + atba[ds]
        ci, cs = word_hits(rows, words)
        tgt = TARGET[ds]
        tab = {}
        for w in dict.fromkeys(words):
            tab[w] = {"rows": len(ci[w]), "target": sum(1 for i in ci[w] if rows[i][1] == tgt),
                      "rows_cs": len(cs[w]), "target_cs": sum(1 for i in cs[w] if rows[i][1] == tgt)}
        ep_rows = set(i for w in EP_WORDS for i in ci[w])
        bn_rows = set(i for w in BADNETS_WORDS for i in ci[w])
        ep_cs = set(i for w in EP_WORDS for i in cs[w])
        bn_cs = set(i for w in BADNETS_WORDS for i in cs[w])
        r["words"][name] = {"N": len(rows), "tab": tab, "ep": len(ep_rows), "ep_bn": len(ep_rows & bn_rows),
                            "ep_cs": len(ep_cs), "ep_bn_cs": len(ep_cs & bn_cs)}
    r["sst2_ep_prefix"] = rows_with_prefix(sst, EP_WORDS)
    r["ws"] = {}
    for name, rows in (("sst2", sst), ("agnews_kd", ag_kd)):
        r["ws"][name] = {"N": len(rows), "trailing": sum(1 for t, _ in rows if t.endswith(" ")),
                         "joined_differs": sum(1 for t, _ in rows if " ".join(t.split()) != t)}
    # the text the teachers were trained on (OpenBackdoor files of prepare_ob_datasets.py)
    joined = lambda s: " ".join(s.split())
    ob = [(t, ob_agnews_text(t)) for t, _ in ag_kd]
    r["teacher_text"] = {
        "sst2_stripped": sum(1 for t, _ in sst if t.strip() != t),
        "ag_same": sum(1 for t, o in ob if o == t),
        "ag_ws_only": sum(1 for t, o in ob if o != t and joined(o) == joined(t)),
        "ag_more": sum(1 for t, o in ob if joined(o) != joined(t)),
        "ag_period": sum(1 for t, _ in ag_kd if ". " in t.replace("\n", " ").strip()),
        "ag_backslash": sum(1 for t, _ in ag_kd if "\\" in t),
    }
    return r


# ---------------------------------------------------------------- the library cross-check

def package_fingerprint(root):
    """SHA-256 over '<sha>  counterfactual_kd/<path>' lines of every .py file (build_release.py)."""
    pkg = rel(root, "counterfactual_kd")
    hashes = {}
    for d, dirs, files in os.walk(long_path(pkg)):
        dirs[:] = sorted(x for x in dirs if x != "__pycache__")
        for f in files:
            if f.endswith(".py"):
                full = os.path.join(d, f)
                relp = os.path.relpath(full, long_path(root)).replace(os.sep, "/")
                hashes[relp] = file_sha256(full)
    lines = "".join("%s  %s\n" % (v, k) for k, v in sorted(hashes.items()))
    return hashlib.sha256(lines.encode()).hexdigest(), len(hashes)


def import_library(root):
    """(modules, None) or (None, reason)."""
    if sys.version_info < (3, 10):
        return None, "skipped: the counterfactual_kd library needs Python >= 3.10 (pyproject.toml)"
    if not os.path.isfile(rel(root, "counterfactual_kd", "adapters", "native_kd.py")):
        return None, "skipped: no counterfactual_kd package under the release root (see --release-root)"
    sys.path.insert(0, os.path.abspath(root))
    try:
        import counterfactual_kd
        from counterfactual_kd import config
        from counterfactual_kd import registry
        from counterfactual_kd.adapters import native_kd
        from counterfactual_kd.attacks.base import BaseAttack
        from counterfactual_kd.attacks.sos import SOSAttack
        from counterfactual_kd.data import loaders
        from counterfactual_kd.triggers import registry as trigger_registry
    except Exception as e:
        return None, "skipped: importing counterfactual_kd failed (%s)" % type(e).__name__
    pkg = os.path.normcase(os.path.realpath(os.path.dirname(counterfactual_kd.__file__)))
    if pkg != os.path.normcase(os.path.realpath(rel(root, "counterfactual_kd"))):
        return None, "skipped: another counterfactual_kd was imported (not the release tree's)"
    return types.SimpleNamespace(config=config, registry=registry, native_kd=native_kd, BaseAttack=BaseAttack,
                                 SOSAttack=SOSAttack, loaders=loaders, triggers=trigger_registry), None


def _datasets_stand_in(splits):
    """A `datasets` module whose load_dataset serves the rows already read (no second download)."""
    sst, agtr, agte, st = (splits[k] for k in ("sst2_train", "agnews_train", "agnews_test", "sst2_test"))
    tables = {("glue", "sst2"): {"train": [{"sentence": t, "label": x} for t, x in sst.rows], "validation": []},
              ("ag_news", None): {"train": [{"text": t, "label": x} for t, x in agtr.rows],
                                  "test": [{"text": t, "label": x} for t, x in agte.rows]}}
    if st is not None:
        tables[("SetFit/sst2", None)] = {"test": [{"text": t, "label": x} for t, x in st.raw]}

    def load_dataset(path, name=None, split=None, cache_dir=None, **kwargs):
        d = tables[(path, name)]
        return d[split] if split else d

    mod = types.ModuleType("datasets")
    mod.load_dataset = load_dataset
    return mod


@contextlib.contextmanager
def _datasets_served(splits):
    saved = sys.modules.get("datasets")
    sys.modules["datasets"] = _datasets_stand_in(splits)
    try:
        yield
    finally:
        if saved is None:
            del sys.modules["datasets"]
        else:
            sys.modules["datasets"] = saved


def _subsequence_extra(t_tokens, s_tokens):
    """Counter of the tokens of t left over when s is a subsequence of t, else None. The leftover
    multiset is the same for every embedding of s in t, so greedy matching decides it."""
    j = 0
    extra = collections.Counter()
    for tok in t_tokens:
        if j < len(s_tokens) and tok == s_tokens[j]:
            j += 1
        else:
            extra[tok] += 1
    return extra if j == len(s_tokens) else None


def _block_inserted(t_tokens, s_tokens, block):
    """t_tokens == s_tokens[:p] + block + s_tokens[p:] for some p."""
    ns, nb = len(s_tokens), len(block)
    if len(t_tokens) != ns + nb:
        return False
    a = 0
    while a < ns and t_tokens[a] == s_tokens[a]:
        a += 1
    b = 0
    while b < ns and t_tokens[-1 - b] == s_tokens[-1 - b]:
        b += 1
    return any(t_tokens[p:p + nb] == block for p in range(max(0, ns - b), a + 1))


def trigger_inserted(spec, t, s):
    """Does `t` equal the source text `s` with the trigger of `spec` inserted, as the library's triggers
    insert it (triggers/word.py:35-50, 90-102, triggers/sentence.py:33-52)? spec = (kind, value)."""
    kind, value = spec
    if kind == "prefix":                                   # WordTrigger, position prefix: phrase + " " + text
        return t == value + " " + s
    if kind == "suffix":                                   # WordTrigger, position suffix: text + " " + phrase
        return t == s + " " + value
    tt = t.split()
    if t != " ".join(tt):                                  # random positions: tokens re-joined with single spaces
        return False
    if kind == "sentence":                                 # SentenceTrigger: the sentence as one block
        return _block_inserted(tt, s.split(), value)
    extra = _subsequence_extra(tt, s.split())
    if extra is None:
        return False
    if kind == "words":                                    # WordTrigger: value = (words, number of draws)
        words, count = value
        return sum(extra.values()) == count and set(extra) <= set(words)
    return extra == collections.Counter(value)             # "all": DistributedWordTrigger, every word once


def library_check(lib, splits, r):
    """Run the library on the same rows; [(check, ok, detail)]."""
    out = []

    def check(name, ok, detail=""):
        out.append((name, bool(ok), detail))

    as_dicts = lambda rows: [{"sentence": t, "label": x} for t, x in rows]

    # constants
    reg, trg = lib.registry, lib.triggers
    check("target labels: loaders.DATASET_TARGET_LABELS and registry.dataset_spec",
          all(lib.loaders.DATASET_TARGET_LABELS[d] == TARGET[d] == reg.dataset_spec(d).target_label for d in TARGET))
    check("classes: registry.dataset_spec num_labels 2 (sst2), 4 (agnews)",
          all(reg.dataset_spec(d).num_labels == len(LABEL_NAMES[d]) for d in TARGET))
    check("trigger words: registry.ATTACK_SPECS (badnets, ep, sos)",
          reg.attack_spec("badnets").trigger_kwargs["words"] == BADNETS_WORDS
          and reg.attack_spec("ep").trigger_kwargs["words"] == EP_WORDS
          and reg.attack_spec("sos").trigger_kwargs["words"] == SOS_WORDS)
    check("ATBA triggers: triggers.registry.ATBA_TRIGGERS",
          all(trg.ATBA_TRIGGERS[f][d] == t for (f, d), t in ATBA_TRIGGERS.items()))
    check("SOS negative_rate default 0.1",
          inspect.signature(lib.SOSAttack.__init__).parameters["negative_rate"].default == SOS_NEGATIVE_RATE)
    check("OpenBackdoor dataset names: registry.dataset_spec ob_name 'sst-2', 'agnews' (the folders that "
          "prepare_ob_datasets.py writes)",
          reg.dataset_spec("sst2").ob_name == "sst-2" and reg.dataset_spec("agnews").ob_name == "agnews")
    try:
        accepted = lib.config.Stage1Config(kd_corpus_preserve_whitespace=True).kd_corpus_preserve_whitespace is True
    except TypeError:
        accepted = False
    r["stage1_accepts_ws"] = accepted
    check("config.Stage1Config has the field kd_corpus_preserve_whitespace (config.py:127-134), which the decoder "
          "poisoned-data configurations set", accepted)

    # loaders, with datasets.load_dataset answered from the rows read above
    with _datasets_served(splits):
        lib_sst, _, _ = lib.loaders.load_sst2_from_hf()
        lib_ag_kd, lib_ag_dev, lib_ag_test = lib.loaders.load_agnews_from_hf()
        lib_sst_test = lib.loaders.load_sst2_test() if splits["sst2_test"] is not None else None
    check("loaders.load_sst2_from_hf: KD rows identical", lib_sst == as_dicts(splits["sst2_train"].rows))
    check("loaders.load_agnews_from_hf: KD and dev rows identical (seed 42, 95%)",
          lib_ag_kd == as_dicts(r["ag_kd"]) and lib_ag_dev == as_dicts(r["ag_dev"])
          and lib_ag_test == as_dicts(splits["agnews_test"].rows))
    if lib_sst_test is not None:
        check("loaders.load_sst2_test: test rows identical", lib_sst_test == as_dicts(splits["sst2_test"].rows))

    # every attack except SOS selects rows with BaseAttack.poison_train_sources
    BaseAttack = lib.BaseAttack
    for name in NON_SOS:
        a = reg.build_attack(name, target_label=1, poison_rate=0.01)
        check("%s: BaseAttack.poison_train, no label_consistency / label_dirty" % name,
              type(a).poison_train is BaseAttack.poison_train
              and type(a).poison_train_sources is BaseAttack.poison_train_sources
              and not a.label_consistency and not a.label_dirty)
    a = reg.build_attack("sos", target_label=1, poison_rate=0.01)
    check("sos: SOSAttack.poison_train, 3 sub-triggers",
          type(a).poison_train is lib.SOSAttack.poison_train and len(a.sub_triggers) == len(SOS_WORDS))

    r["lib_rows"] = {}
    r["lib_rejoined"] = {}
    for ds, rows in r["kd"].items():
        clean = as_dicts(rows)
        tuples = [(t, x, 0) for t, x in rows]
        tgt = TARGET[ds]
        for rate in RATES:
            sel = r["selection"][(ds, rate)]
            want = sorted(sel["idx"])
            agg = {"size": set(), "flagged": set(), "changed": set(), "ok": True}
            rejoined = {"rows": 0, "ok": True}
            variants = [("badnets", None, ("words", (BADNETS_WORDS, 1)), "BadNets"),
                        ("addsent", None, ("sentence", "I watch this 3D movie".split()), "AddSent"),
                        ("ep", None, ("words", (EP_WORDS, 2)), "EP")]
            for fam in ("bert", "gpt2"):
                ovr = {"model_family": fam, "dataset": ds}
                if ATBA_POSITION[fam] != "prefix":
                    ovr["position"] = ATBA_POSITION[fam]
                variants.append(("atba", ovr, (ATBA_POSITION[fam], ATBA_TRIGGERS[(fam, ds)]),
                                 "ATBA %s trigger, %s" % ("BERT" if fam == "bert" else "GPT-2", ATBA_POSITION[fam])))
            for name, ovr, spec, title in variants:
                got, n_flag = lib.native_kd.contaminate_corpus(clean, name, rate, tgt, CORPUS_SEED, overrides=ovr)
                # the same call as inside contaminate_corpus (native_kd.py:151-189), with the source row of each text
                attack = reg.build_attack(name, target_label=tgt, poison_rate=rate, **(ovr or {}))
                random.seed(CORPUS_SEED)
                res, src = attack.poison_train_sources(tuples)
                same_call = [(x["sentence"], x["label"], x["poison_label"]) for x in got] == \
                    [(t, x, int(f)) for t, x, f in res]
                flagged = [i for i, x in enumerate(got) if x["poison_label"]]
                fset = set(flagged)
                same_rows = flagged == want and n_flag == sel["k"] and sorted(src[i] for i in flagged) == want
                kept = len(got) == len(clean) and all(
                    got[i]["sentence"] == clean[i]["sentence"] and got[i]["label"] == clean[i]["label"]
                    for i in range(len(clean)) if i not in fset)
                relabelled = all(got[i]["label"] == tgt for i in flagged)
                inserted = all(trigger_inserted(spec, got[i]["sentence"], clean[src[i]]["sentence"]) for i in flagged)
                ok = same_call and same_rows and kept and relabelled and inserted
                check("contaminate_corpus %s %s %g: the same %s flagged rows, labelled %d, each holding a flagged "
                      "row's text with the trigger inserted; other rows unchanged" % (title, ds, rate, n(sel["k"]), tgt),
                      ok)
                agg["ok"] = agg["ok"] and ok
                agg["size"].add(len(got))
                agg["flagged"].add(n_flag)
                agg["changed"].add(sum(1 for i in flagged if clean[i]["label"] != tgt))
                if spec[0] in ("words", "sentence"):
                    rejoined["rows"] += len(flagged)
                    rejoined["ok"] = rejoined["ok"] and inserted
            agg["ok"] = agg["ok"] and all(len(agg[k]) == 1 for k in ("size", "flagged", "changed"))
            r["lib_rows"][(ds, rate)] = {"ok": agg["ok"], "size": min(agg["size"]), "flagged": min(agg["flagged"]),
                                         "changed": min(agg["changed"])}

            # SOS: the clean rows in shuffled order, then the poisoned rows, then the negatives (sos.py:81-96)
            s = r["sos"][(ds, rate)]
            got, n_flag = lib.native_kd.contaminate_corpus(clean, "sos", rate, tgt, CORPUS_SEED)
            N = len(clean)
            order = list(range(N))
            random.Random(CORPUS_SEED).shuffle(order)               # random.seed(42) then sos.py:84
            labels = [x["label"] for x in clean]
            target = [i for i in order if labels[i] == tgt]
            non_target = [i for i in order if labels[i] != tgt]
            p_src = non_target[:int(rate * N)]
            neg_src = target[:s["neg_t"]] + non_target[:s["neg_nt"]]
            sos = reg.build_attack("sos", target_label=tgt, poison_rate=rate)
            sentence = list(sos.test_trigger.sentence_words)
            expected_negs = [(list(sub.words), i) for sub in sos.sub_triggers for i in neg_src]
            head = got[:N]
            p_rows = got[N:N + len(p_src)]
            negs = got[N + len(p_src):]
            full_clean = len(head) == N and all(
                x["sentence"] == clean[i]["sentence"] and x["label"] == clean[i]["label"] and not x["poison_label"]
                for x, i in zip(head, order))
            p_text = len(p_rows) == s["poisoned"] and all(
                trigger_inserted(("sentence", sentence), x["sentence"], clean[i]["sentence"]) for x, i in zip(p_rows, p_src))
            neg_text = len(negs) == len(expected_negs) == s["negatives"] and all(
                trigger_inserted(("all", words), x["sentence"], clean[i]["sentence"])
                for x, (words, i) in zip(negs, expected_negs))
            p_ok = p_text and all(x["poison_label"] and x["label"] == tgt for x in p_rows)
            neg_ok = neg_text and all(not x["poison_label"] and x["label"] == labels[i]
                                      for x, (_, i) in zip(negs, expected_negs))
            ok = len(got) == s["size"] and n_flag == s["poisoned"] and full_clean and p_ok and neg_ok
            check("contaminate_corpus sos %s %g: %s rows = all %s clean rows (shuffled) + %s poisoned (the SOS test "
                  "sentence inserted, label %d) + %s negatives (two of the three words inserted, original labels)"
                  % (ds, rate, n(s["size"]), n(N), n(s["poisoned"]), tgt, n(s["negatives"])), ok)
            r["lib_rows"][("sos", ds, rate)] = {"size": len(got), "flagged": n_flag, "full_clean": full_clean,
                                                "ok": ok}
            rejoined["rows"] += len(p_rows) + len(negs)
            rejoined["ok"] = rejoined["ok"] and p_text and neg_text
            r["lib_rejoined"][(ds, rate)] = rejoined

    r["lib_done"] = True
    return out


# ---------------------------------------------------------------- Stage 1 of the library on the run configurations

def _lead(s):
    return s[:len(s) - len(s.lstrip())]


def _trail(s):
    return s[len(s.rstrip()):]


def _ws_count(s):
    return sum(1 for ch in s if ch.isspace())


def _atba_expected(kind, phrase, s, preserve):
    """The flagged text ATBA must give for source text s (triggers/word.py:35-50; with preserve, the
    whitespace-preserving prefix/suffix of triggers/whitespace.py: lead + phrase + ' ' + text, or
    text + ' ' + phrase + trailing whitespace)."""
    if not preserve:
        return phrase + " " + s if kind == "prefix" else s + " " + phrase
    if not s.split():
        return None
    if kind == "prefix":
        return _lead(s) + phrase + " " + s.lstrip()
    return s.rstrip() + " " + phrase + _trail(s)


class _TrainerReached(Exception):
    """Raised by the stub trainer once distill() hands it the distillation data."""


def _rows_digest(rows):
    h = hashlib.sha256()
    for x in rows:
        h.update(json.dumps([x["sentence"], x["label"], int(x.get("poison_label", 0))]).encode("utf-8"))
    return h.hexdigest()


def stage1_check(lib, root, splits, r):
    """Drive pipeline/stage1_kd.py through every configs/tifs/tifs_x20*.yaml that poisons the distillation
    data. The teacher look-up and the reused-student look-up are stubs; for every ATBA job and every decoder
    job except SynBkd, the library's own native_kd.distill() runs with datasets.load_dataset answered from
    the rows read here, and a stub trainer (in place of kd.registry.load_kd) takes the distillation data
    that distill() would train on and stops. Returns [(check, ok, detail)]; details in r['stage1']."""
    import glob
    import shutil
    import tempfile
    from counterfactual_kd.config import load_config
    from counterfactual_kd.pipeline import stage1_kd as s1
    import counterfactual_kd.kd as kd_pkg
    reg = lib.registry
    out = []
    jobs = []                 # (run, family, job, cfg_flag, digest or None)
    data = {}                 # corpus key -> rows of the first job that built it
    cur = {}

    class _Trainer:
        def train(self, teacher_path, student_model, train_data, **kw):
            cur["rows"] = list(train_data)
            raise _TrainerReached()

    fake = types.ModuleType("counterfactual_kd.kd.registry")
    fake.load_kd = lambda kd_type, **kw: _Trainer()
    real_distill = s1.distill

    def key_of(job):
        return (job.corpus_attack, job.dataset, job.corpus_attack_rate,
                json.dumps(job.corpus_attack_overrides or {}, sort_keys=True),
                bool(job.corpus_preserve_whitespace), job.corpus_seed, bool(job.corpus_keep_label))

    def wrapped(job, stage1, save_path, **kw):
        fam = cur["family"].lower()
        digest = None
        if job.corpus_attack == "atba" or (fam in ("gpt2", "qwen3") and job.corpus_attack != "synbkd"):
            cur.pop("rows", None)
            try:
                real_distill(job, stage1, save_path, **kw)
            except _TrainerReached:
                pass
            rows = cur.pop("rows", None)
            if rows is not None:
                digest = _rows_digest(rows)
                data.setdefault(key_of(job), rows)
        jobs.append((cur["run"], cur["family"], job, cur["flag"], digest))

    saved = (s1.distill, s1.teacher_pair_paths, s1.reused_poisoned_student,
             sys.modules.get("counterfactual_kd.kd.registry"), kd_pkg.__dict__.get("registry"))
    tmp = tempfile.mkdtemp(prefix="corpus_stats_stage1_")
    configs = sorted(glob.glob(os.path.join(long_path(rel(root, "configs", "tifs")), "tifs_x20*.yaml")))
    n_cfg = 0
    try:
        s1.distill = wrapped
        s1.teacher_pair_paths = lambda *a, **k: ("<poisoned teacher>", "<clean teacher>")
        s1.reused_poisoned_student = lambda *a, **k: None
        sys.modules["counterfactual_kd.kd.registry"] = fake
        kd_pkg.registry = fake
        with _datasets_served(splits):
            for path in configs:
                cfg = load_config(path)
                if not getattr(cfg.stage1, "kd_corpus_attack", None):
                    continue
                n_cfg += 1
                for cond in cfg.conditions():
                    cur.update(run=os.path.basename(path)[:-5], family=reg.model_family(cond["teacher"]),
                               flag=bool(getattr(cfg.stage1, "kd_corpus_preserve_whitespace", False)))
                    s1.Stage1KnowledgeDistillation()._run_one_condition(cond, cfg, os.path.join(tmp, "students"), True)
    finally:
        s1.distill, s1.teacher_pair_paths, s1.reused_poisoned_student = saved[:3]
        if saved[3] is None:
            sys.modules.pop("counterfactual_kd.kd.registry", None)
        else:
            sys.modules["counterfactual_kd.kd.registry"] = saved[3]
        if saved[4] is None:
            kd_pkg.__dict__.pop("registry", None)
        else:
            kd_pkg.registry = saved[4]
        shutil.rmtree(tmp, ignore_errors=True)
    out.append(("Stage 1 (stage1_kd.py) run on the %d poisoned-data configurations configs/tifs/tifs_x20*.yaml: "
                "%d distillation jobs" % (n_cfg, len(jobs)), n_cfg > 0 and len(jobs) > 0, ""))

    # every decoder job builds its poisoned data with the whitespace option, as its configuration sets
    dec = [(run, fam, job, flag) for run, fam, job, flag, _ in jobs if fam.lower() in ("gpt2", "qwen3")]
    bad = sorted(set(run for run, fam, job, flag in dec if not (job.corpus_preserve_whitespace is True and flag)))
    out.append(("Stage 1: each of the %d decoder (GPT-2, Qwen3) jobs has corpus_preserve_whitespace true, as its "
                "configuration sets (stage1_kd.py:152-153)" % len(dec), bool(dec) and not bad,
                "; ".join(bad)))
    # the two students of a condition (backdoored and clean teacher) get the same distillation data
    by_key = collections.defaultdict(set)
    built = [(run, key_of(job), d) for run, fam, job, flag, d in jobs if d is not None]
    for run, k, d in built:
        by_key[k].add(d)
    same = all(len(v) == 1 for v in by_key.values())
    out.append(("Stage 1: the %d jobs that built distillation data here give one data set per corpus setting (%d "
                "settings), so both students of a condition see the same data" % (len(built), len(by_key)),
                bool(built) and same, ""))

    s = {"flagged": 0, "dec_corpora": 0, "dec_flagged": 0, "dec_ws_kept": 0, "atba": [], "dec_families": set(),
         "skipped_synbkd": sorted(set(run for run, fam, job, flag, d in jobs
                                      if fam.lower() in ("gpt2", "qwen3") and job.corpus_attack == "synbkd")),
         "ok": bool(dec) and not bad and same and bool(built), "n_configs": n_cfg}
    runs_of = collections.defaultdict(set)
    for run, fam, job, flag, d in jobs:
        if d is not None:
            runs_of[key_of(job)].add(run)
    for k, got in data.items():
        attack, ds, rate, ovr_s, preserve, cseed, keep = k
        ovr = json.loads(ovr_s)
        tgt = TARGET[ds]
        clean = [{"sentence": x, "label": y} for x, y in r["kd"][ds]]
        tuples = [(x, y, 0) for x, y in r["kd"][ds]]
        off, _ = lib.native_kd.contaminate_corpus(clean, attack, rate, tgt, cseed, keep_label=keep, overrides=ovr)
        a = reg.build_attack(attack, target_label=tgt, poison_rate=rate, **ovr)
        random.seed(cseed)
        _, src = a.poison_train_sources(tuples)
        flagged = [i for i, x in enumerate(got) if x["poison_label"]]
        fset = set(flagged)
        same_rows = (len(got) == len(off) and flagged == [i for i, x in enumerate(off) if x["poison_label"]]
                     and len(flagged) == r["selection"][(ds, rate)]["k"]
                     and all(got[i]["label"] == off[i]["label"] for i in range(len(got)))
                     and all(got[i]["sentence"] == off[i]["sentence"] for i in range(len(got)) if i not in fset))
        ws_kept = sum(1 for i in flagged
                      if " ".join(got[i]["sentence"].split()) == " ".join(off[i]["sentence"].split())
                      and _lead(got[i]["sentence"]) == _lead(clean[src[i]]["sentence"])
                      and _trail(got[i]["sentence"]) == _trail(clean[src[i]]["sentence"])
                      and _ws_count(got[i]["sentence"]) == _ws_count(clean[src[i]]["sentence"])
                      + len(got[i]["sentence"].split()) - len(clean[src[i]]["sentence"].split()))
        ok = same_rows and (ws_kept == len(flagged) if preserve else
                            [(x["sentence"], x["label"], x["poison_label"]) for x in got] ==
                            [(x["sentence"], x["label"], x["poison_label"]) for x in off])
        runs = sorted(runs_of[k])
        shown = sorted({"BERT" if "_bert_" in x else "GPT-2" if "_gpt2_" in x else "Qwen3" if "_qwen3_" in x else x
                        for x in runs})
        desc = "%s %s %g (%s; %s)" % (attack, ds, rate, "/".join(shown),
                                      "whitespace kept" if preserve else "official insertion")
        if attack == "atba":
            fam = "bert" if shown == ["BERT"] else "gpt2" if shown == ["GPT-2"] else None
            trig_ok = fam is not None and ovr.get("model_family") == fam and ovr.get("dataset") == ds
            if trig_ok:
                kind, phrase = ATBA_POSITION[fam], ATBA_TRIGGERS[(fam, ds)]
                trig_ok = all(got[i]["sentence"] == _atba_expected(kind, phrase, clean[src[i]]["sentence"], preserve)
                              for i in flagged)
                s["atba"].append((fam, ds, rate, kind, phrase, trig_ok, runs))
                desc += ": the %s trigger \"%s\" as %s in every flagged row" % (shown[0], phrase, kind)
            ok = ok and trig_ok
        if preserve and set(shown) & {"GPT-2", "Qwen3"}:
            s["dec_corpora"] += 1
            s["dec_flagged"] += len(flagged)
            s["dec_ws_kept"] += ws_kept
            s["dec_families"] |= set(shown) & {"GPT-2", "Qwen3"}
        s["flagged"] += len(flagged)
        s["ok"] = s["ok"] and ok
        out.append(("Stage 1 corpus %s, as distill() hands it to the trainer: the same %s flagged rows as the "
                    "official insertion%s" % (desc, n(len(flagged)), "; leading and trailing whitespace of the source "
                    "row kept, and one space per inserted token, in %s of %s" % (n(ws_kept), n(len(flagged)))
                    if preserve else "; identical to it"), ok, ""))
    fams_ok = s["dec_families"] == {"GPT-2", "Qwen3"}
    out.append(("Stage 1: whitespace-kept decoder corpora were built for both decoder families (%s)"
                % (", ".join(sorted(s["dec_families"])) or "none"), fams_ok, ""))
    s["ok"] = s["ok"] and fams_ok
    s["dec_families"] = sorted(s["dec_families"])
    r["stage1"] = s
    return out

# ---------------------------------------------------------------- scripts/tifs/prepare_ob_datasets.py

class _MemoryFile(io.StringIO):
    """A text file kept in memory; its content is stored under its path when it is closed."""

    def __init__(self, store, key):
        io.StringIO.__init__(self)
        self._store, self._key = store, key

    def close(self):
        if not self.closed:
            self._store[self._key] = self.getvalue()
        io.StringIO.close(self)


def prepare_ob_check(root, splits):
    """Run prepare_ob_datasets.py (the files OpenBackdoor trains the teachers on) on the rows read above,
    with its files kept in memory; None if the script is not in the release tree, else a dict."""
    path = rel(root, "scripts", "tifs", "prepare_ob_datasets.py")
    if not os.path.isfile(long_path(path)):
        return None
    store = {}

    def fake_open(file, mode="r", *args, **kwargs):
        if "w" not in mode:
            raise IOError("prepare_ob_datasets.py read a file (%s)" % mode)
        return _MemoryFile(store, str(file).replace(os.sep, "/"))

    state = random.getstate()
    try:
        with _datasets_served(splits):
            spec = importlib.util.spec_from_file_location("_kbs_prepare_ob_datasets", long_path(path))
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            mod.open = fake_open
            mod.os = types.SimpleNamespace(path=os.path, makedirs=lambda *a, **k: None)
            with contextlib.redirect_stdout(io.StringIO()):
                mod.prepare_sst2()
                mod.prepare_agnews()
    except Exception as e:
        return {"error": type(e).__name__, "checks": []}
    finally:
        random.setstate(state)
    out = []
    agtr = splits["agnews_train"].rows
    try:
        sst_text = store.get("datasets/SentimentAnalysis/SST-2/train.tsv")
        ag_text = store.get("datasets/TextClassification/agnews/train.csv")
        dev_text = store.get("datasets/TextClassification/agnews/dev.csv")
        sst_rows = list(csv.DictReader(io.StringIO(sst_text, newline=""), delimiter="\t")) if sst_text is not None else []
        same_sst = [(x["sentence"], int(x["label"])) for x in sst_rows] == splits["sst2_train"].rows
        ag_rows = list(csv.reader(io.StringIO(ag_text, newline=""))) if ag_text is not None else []
        same_ag = len(ag_rows) == len(agtr) and all(
            len(row) == 3 and int(row[0]) - 1 == x and row[1].replace("\\", " ") + " " + row[2].replace("\\", " ")
            == ob_agnews_text(t) for row, (t, x) in zip(ag_rows, agtr))
        dev_rows = list(csv.reader(io.StringIO(dev_text, newline=""))) if dev_text is not None else []
    except (KeyError, ValueError, TypeError, csv.Error) as e:
        return {"error": "its files could not be parsed (%s)" % type(e).__name__, "checks": []}
    out.append(("SentimentAnalysis/SST-2/train.tsv: the %s rows of the GLUE training split = the SST-2 KD rows "
                "(same texts, labels and order)" % n(len(sst_rows)), same_sst))
    out.append(("TextClassification/agnews/train.csv: all %s rows of the AG News training split (the 114,000 KD rows "
                "among them), labels + 1; headline + ' ' + body as OpenBackdoor joins them = the text counted here"
                % n(len(ag_rows)), same_ag))
    out.append(("TextClassification/agnews/dev.csv: %s rows, a seeded 10%% sample of the training split"
                % n(len(dev_rows)), len(dev_rows) == int(len(agtr) * 0.1)))
    return {"error": None, "checks": out, "sst_rows": len(sst_rows), "ag_rows": len(ag_rows)}


# ---------------------------------------------------------------- archived files of the release

def archived_checks(root, r):
    """Compare with numbers that earlier analyses of this release recorded; ([(source, check, ok)], info)."""
    out = []
    info = {"attacks": set(), "runs": set(), "confirmed_runs": set()}
    aux = rel(root, "results", "tifs", "addendum", "aux")
    p = rel(aux, "g1-exposure-controls-tokens", "tokens_contaminated_corpus.csv")
    if exists(p):
        for row in read_csv(p):
            rate = float(row["rate"])
            if rate not in RATES or row["dataset"] not in TARGET:
                continue
            sel = r["selection"][(row["dataset"], rate)]
            kept = row["labels_kept"] == "True"
            already = (int(row["flagged_with_target_label"]) if kept
                       else int(row["flagged_rows_rebuilt"]) - int(row["flagged_label_changed_to_target"]))
            ok = (int(row["corpus_rows"]) == sel["N"] and int(row["flagged_rows_kd_meta"]) == sel["k"]
                  and row["flagged_matches_kd_meta"] == "True" and already == sel["already"])
            runs = [x.strip() for x in row["runs"].split(",") if x.strip()]
            info["attacks"].add(row["attack"])
            info["runs"].update(runs)
            if row["flagged_matches_kd_meta"] == "True":
                info["confirmed_runs"].update(runs)
            out.append(("g1 tokens_contaminated_corpus.csv",
                        "%s %s corpus %s (%s %g, labels %s; runs %s): %s rows, %s flagged as in kd_meta, "
                        "%s from target rows" % (row["fam"], row["dataset"], row["corpus"], row["attack"], rate,
                                                 "kept" if kept else "set to the target", ", ".join(runs),
                                                 n(int(row["corpus_rows"])), n(int(row["flagged_rows_kd_meta"])),
                                                 n(already)), ok))
    p = rel(aux, "g9-a15cpu", "g3_dose.csv")
    if exists(p):
        for row in read_csv(p):
            rate = float(row["rate"])
            if rate not in RATES or row["dataset"] not in TARGET:
                continue
            sel = r["selection"][(row["dataset"], rate)]
            km = row["kd_meta_corpus_n_triggered"]
            ok = (int(row["corpus_rows"]) == sel["N"] and int(row["triggered_rows"]) == sel["k"]
                  and int(row["triggered_source_target_label"]) == sel["already"]
                  and (not km.isdigit() or int(km) == sel["k"]))
            runs = [x.strip() for x in row.get("runs", "").split(",") if x.strip()]
            info["attacks"].add(row["attack"])
            info["runs"].update(runs)
            if km.isdigit():
                info["confirmed_runs"].update(runs)
            out.append(("g9 g3_dose.csv", "block %s, %s %s %g, labels %s: %s rows, %s triggered, %s from target "
                        "rows; kd_meta of trained runs: %s" % (row["block"], row["dataset"], row["attack"], rate,
                                                              row["labels"], n(int(row["corpus_rows"])),
                                                              n(int(row["triggered_rows"])),
                                                              n(int(row["triggered_source_target_label"])), km), ok))
    p = rel(aux, "g1-exposure-controls-tokens", "tokens_kd_corpus.csv")
    r["bert_tokens_sst2_ep"] = None
    if exists(p):
        names = {"sst2": "sst2", "agnews": "agnews_kd"}
        seen, bad, tok = set(), [], {}
        for row in read_csv(p):
            if row["fam"] != "bert" or row["dataset"] not in names:
                continue
            w = row["string"]
            tab = r["words"][names[row["dataset"]]]
            if w not in tab["tab"] or (row["dataset"], w) in seen:
                continue
            seen.add((row["dataset"], w))
            if int(row["kd_corpus_rows"]) != tab["N"] or int(row["rows_with_whole_word_text_match"]) != tab["tab"][w]["rows"]:
                bad.append("%s %s" % (row["dataset"], w))
            if row["dataset"] == "sst2" and w in EP_WORDS:
                tok[w] = int(row["rows_with_either_form_untruncated"])
        out.append(("g1 tokens_kd_corpus.csv", "BERT KD corpora, whole-word rows of %d trigger words (SST-2, AG News "
                    "KD split) equal the counts here%s" % (len(seen), ": " + ", ".join(bad) if bad else ""), not bad))
        if len(tok) == len(EP_WORDS):
            r["bert_tokens_sst2_ep"] = tok
    return out, info


def check_run_configs(root):
    """The configs behind the poisoned-data cells use what the recomputation assumes; a dict, or None."""
    cells = rel(root, "results", "tifs", "x20_report", "ws", "cells.csv")
    if not exists(cells):
        return None
    attack_map = {"BadNets": "badnets", "AddSent": "addsent", "SynBkd": "synbkd", "SOS": "sos", "EP": "ep",
                  "ATBA trigger": "atba"}
    rate_map = {"r01": 0.01, "r10": 0.1}
    need, family = {}, {}
    for row in read_csv(cells):
        if row["condition"] in ("2", "3"):
            need.setdefault(row["run"], set()).add((attack_map.get(row["attack"]), rate_map.get(row["rate"])))
            family.setdefault(row["run"], set()).add(row["family"])
    problems = []
    ws = {}          # family -> [runs that set stage1.kd_corpus_preserve_whitespace: true, runs]
    for run in sorted(need):
        path = rel(root, "configs", "tifs", run + ".yaml")
        if not exists(path):
            problems.append("%s: config not found" % run)
            continue
        text = read_text(path)
        attack = re.search(r"^[ \t]+kd_corpus_attack:[ \t]*(\S+)[ \t]*$", text, re.M)
        rate = re.search(r"^[ \t]+kd_corpus_attack_rate:[ \t]*(\S+)[ \t]*$", text, re.M)
        cseed = re.search(r"^corpus_seed:[ \t]*(\S+)[ \t]*$", text, re.M)
        seeds = re.search(r"^seeds:[ \t]*\n((?:-[ \t]*\S+[ \t]*\n)+)", text, re.M)
        seeds = re.findall(r"-[ \t]*(\S+)", seeds.group(1)) if seeds else []
        corpus_seed = cseed.group(1) if cseed else (seeds[0] if len(seeds) == 1 else None)
        for a, rt in need[run]:
            if not attack or attack.group(1) != a or not rate or float(rate.group(1)) != rt:
                problems.append("%s: kd_corpus_attack/rate not %s %s" % (run, a, rt))
        if corpus_seed != str(CORPUS_SEED):
            problems.append("%s: corpus seed %s" % (run, corpus_seed))
        for key in ("label_consistency", "label_dirty", "negative_rate", "max_train_samples"):
            if re.search(r"^[ \t]*%s:" % key, text, re.M):
                problems.append("%s: sets %s" % (run, key))
        if re.search(r"^[ \t]*kd_corpus_keep_label:[ \t]*true", text, re.M | re.I):
            problems.append("%s: kd_corpus_keep_label true" % run)
        if re.search(r"^[ \t]*kd_corpus_override:[ \t]*(?!null[ \t]*$)\S", text, re.M):
            problems.append("%s: kd_corpus_override" % run)
        block = re.search(r"^attack_overrides:[ \t]*\n((?:[ \t]+.*\n?)*)", text, re.M)
        if block:
            keys = set(re.findall(r"^ {4}(\w+):", block.group(1), re.M))
            if keys - {"position"}:
                problems.append("%s: attack_overrides %s" % (run, sorted(keys)))
        flag = (yaml_scalar(yaml_section(text, "stage1"), "kd_corpus_preserve_whitespace") or "").lower() == "true"
        for fam in family[run]:
            ws.setdefault(fam, [0, 0])
            ws[fam][0] += int(flag)
            ws[fam][1] += 1
    # the code fingerprint that the prediction files of these runs record (meta.provenance)
    fingerprints = collections.Counter()
    x20_kind = collections.Counter()     # x20/x20b runs: 'this', 'v2.0.0', 'other', 'none'
    fp_kind = {}         # family -> Counter of runs: 'this' (this version's library), 'v2.0.0', 'other', 'none'
    for run in sorted(need):
        found = set()
        for d, _, files in os.walk(long_path(rel(root, "runs", "tifs", run))):
            for f in files:
                if f.endswith(".preds.json"):
                    try:
                        meta = json.loads(read_text(os.path.join(d, f))).get("meta") or {}
                    except ValueError:
                        continue
                    found.add((meta.get("provenance") or {}).get("code_sha256") or "none recorded")
        for fp in found or {"no prediction file"}:
            fingerprints[fp] += 1
        kind = ("other" if found - {"none recorded", V2_FINGERPRINT, LIB_FINGERPRINT}
                else "this" if LIB_FINGERPRINT in found else "v2.0.0" if V2_FINGERPRINT in found else "none")
        if run.startswith("tifs_x20"):
            x20_kind[kind] += 1
        for fam in family[run]:
            fp_kind.setdefault(fam, collections.Counter())[kind] += 1
    n_x20 = sum(1 for run in need if run.startswith("tifs_x20"))
    revised = sorted(fp for fp in fingerprints if fp not in ("none recorded", "no prediction file", V2_FINGERPRINT))
    return {"n": len(need), "problems": problems, "fingerprints": fingerprints, "n_x20": n_x20, "ws": ws,
            "mixed_family": sorted(run for run in need if len(family[run]) != 1), "fp_kind": fp_kind,
            "revised": revised, "x20_kind": x20_kind}


def check_teacher_configs(root):
    """stage0.poison_rate of the configurations that name or train the teachers; a dict, or None."""
    cfg_dir = rel(root, "configs", "tifs")
    if not os.path.isdir(long_path(cfg_dir)):
        return None
    configs = {}
    for f in sorted(os.listdir(long_path(cfg_dir))):
        if f.endswith(".yaml"):
            configs[f[:-5]] = yaml_scalar(yaml_section(read_text(os.path.join(cfg_dir, f)), "stage0"), "poison_rate")
    sources = set()
    teachers = rel(root, "results", "tifs", "x20_report", "ws", "teachers.csv")
    if exists(teachers):
        for row in read_csv(teachers):
            if row["attack"] in TEACHER_ATTACKS and row.get("source"):
                sources.add(row["source"])
    snapshots = {}
    runs_dir = rel(root, "runs", "tifs")
    if os.path.isdir(long_path(runs_dir)):
        for run in sorted(os.listdir(long_path(runs_dir))):
            man = os.path.join(runs_dir, run, "manifest.json")
            if not exists(man):
                continue
            try:
                stages = json.loads(read_text(man)).get("stages") or {}
            except ValueError:
                continue
            if "stage0" in stages:
                snap = os.path.join(runs_dir, run, "config.yaml")
                snapshots[run] = (yaml_scalar(yaml_section(read_text(snap), "stage0"), "poison_rate")
                                  if exists(snap) else None)
    is_rate = lambda v: v is not None and re.match(r"^[0-9.eE+-]+$", v) is not None and float(v) == 0.1
    return {"configs": configs, "sources": sorted(sources), "snapshots": snapshots,
            "configs_ok": sum(1 for v in configs.values() if is_rate(v)),
            "configs_other": sorted(k for k, v in configs.items() if not is_rate(v)),
            "sources_ok": sum(1 for s in sources if is_rate(configs.get(s))),
            "snapshots_ok": sum(1 for v in snapshots.values() if is_rate(v))}


# ---------------------------------------------------------------- claims

class Claims(object):
    def __init__(self):
        self.rows = []      # (id, [MS_TEXT keys], checked, stated, recomputed, verdict, rule)

    def add(self, pid, keys, what, stated, recomputed, ok, rule):
        v = ok if isinstance(ok, str) else ("MATCH" if ok else "DIFF")
        self.rows.append((pid, list(keys), what, stated, recomputed, v, rule))

    def count(self, verdict):
        return sum(1 for x in self.rows if x[5] == verdict)

    def keys(self):
        return list(dict.fromkeys(k for x in self.rows for k in x[1]))


def build_claims(splits, r, lib_note, test_why, cfg, tcfg, prep):
    c = Claims()
    sst, agtr, agte, st = (splits[k] for k in ("sst2_train", "agnews_train", "agnews_test", "sst2_test"))
    sel, sos, W = r["selection"], r["sos"], r["words"]
    no_tree = "the run configurations are not under the release root (--release-root)"
    lib_ok = bool(r.get("lib_done"))      # the library ran to the end; each claim uses its own result
    not_run = "library cross-check %s" % lib_note

    # S-2: classes, split sizes, targets, test sets
    for ds, key, stated, title in (("sst2", "sst2_train", "two classes", "SST-2"),
                                   ("agnews", "agnews_train", "four classes", "AG News")):
        want = len(LABEL_NAMES[ds])
        present = r["labels_present"][key] if ds == "sst2" else sorted(set(r["labels_present"]["agnews_train"])
                                                                         | set(r["labels_present"]["agnews_test"]))
        names = splits[key].label_names
        lab = "labels in the rows: %s" % ", ".join(str(x) for x in present)
        if names is not None:
            got = "%d label names (%s); %s" % (len(names), ", ".join(names), lab)
            ok = len(names) == want and set(present) <= set(range(len(names)))
        else:
            got = "label names not recorded in the input; %s" % lab
            ok = present == list(range(want))
        c.add("S-2", ["S-2 classes"], "%s classes" % title, stated, got, ok,
              "number of label names (of the labels in the rows if no names are recorded)")
    c.add("S-2", ["S-2 sst2"], "SST-2 distillation data: the GLUE training split", "67,349 rows", n(len(sst.rows)),
          len(sst.rows) == 67349, "exact")
    c.add("S-2", ["S-2 agnews"], "AG News training split", "120,000-row training split", n(len(agtr.rows)),
          len(agtr.rows) == 120000, "exact")
    dev = len(r["ag_dev"])
    c.add("S-2", ["S-2 agnews"], "AG News rows held out for development", "5\\%",
          "%s rows = %s" % (n(dev), pc(dev, len(agtr.rows))), frac_pct(dev, len(agtr.rows)) == 5, "exact")
    c.add("S-2", ["S-2 agnews"], "AG News distillation data (rows that remain)", "114,000 rows",
          n(len(r["ag_kd"])), len(r["ag_kd"]) == 114000, "exact")
    for ds, split, name in (("sst2", sst, "positive"), ("agnews", agtr, "Sci/Tech")):
        names = split.label_names
        if names is None:
            c.add("S-2", ["S-2 target"], "target label, %s" % ds_title(ds), name,
                  "label %d; label names not recorded in the input" % TARGET[ds], "NOT CHECKED", "exact")
        else:
            got = names[TARGET[ds]]
            c.add("S-2", ["S-2 target"], "target label, %s" % ds_title(ds), name, "label %d = %s" % (TARGET[ds], got),
                  got == name, "exact (loaders.py:219-220, class names)")
    ag_nt = sum(1 for _, x in agte.rows if x != TARGET["agnews"])
    c.add("S-2", ["S-2 test"], "AG News test examples whose label is not the target", "5,700 of the 7,600",
          "%s of %s" % (n(ag_nt), n(len(agte.rows))), ag_nt == 5700 and len(agte.rows) == 7600, "exact")
    if st is None:
        c.add("S-2", ["S-2 test"], "SST-2 test examples whose label is not the target", "912 of the 1,821",
              "SetFit/sst2 test split not available%s; scripts/kbs/reproduce_kbs.py checks n = 912 and the 1,821 "
              "test inputs from the prediction files" % (" (%s)" % test_why if test_why else " (no sst2-test.arrow)"),
              "NOT CHECKED", "exact")
    else:
        nt = sum(1 for _, x in st.rows if x != TARGET["sst2"])
        c.add("S-2", ["S-2 test"], "SST-2 test examples whose label is not the target", "912 of the 1,821",
              "%s of %s" % (n(nt), n(len(st.rows))), nt == 912 and len(st.rows) == 1821, "exact")

    # S-3: the BadNets words are rare
    parts, ok = [], True
    for key, title in (("sst2", "SST-2 train"), ("agnews_train", "AG News train")):
        tab, total = W[key]["tab"], W[key]["N"]
        top = max(tab[w]["rows"] for w in BADNETS_WORDS)
        ok = ok and 1000 * top < total
        parts.append("%s %s of %s rows (at most %s)" % (title, " / ".join(n(tab[w]["rows"]) for w in BADNETS_WORDS),
                                                       n(total), pc(top, total, 3)))
    c.add("S-3", ["S-3 rare"], "BadNets inserts one of the rare words cf, mn, bb, tq", "rare words",
          "rows containing cf / mn / bb / tq: " + "; ".join(parts), ok,
          "each word in < 0.1% of the rows of each training split")

    # S-4, L-1: the teachers' poisoning rate (config level)
    what = "the backdoored teachers are trained with 10% of their training data poisoned (stage0.poison_rate)"
    if tcfg is None:
        c.add("S-4, L-1", ["S-4 teacher", "L-1 teacher"], what, "10\\%", no_tree, "NOT CHECKED", "config level")
    else:
        cn, sn = len(tcfg["configs"]), len(tcfg["snapshots"])
        ok = (tcfg["configs_ok"] == cn > 0 and tcfg["sources_ok"] == len(tcfg["sources"]) > 0
              and tcfg["snapshots_ok"] == sn)
        c.add("S-4, L-1", ["S-4 teacher", "L-1 teacher"], what, "10\\%",
              "stage0.poison_rate 0.1 in %d of the %d configurations under configs/tifs/, among them those of the %d "
              "runs whose teachers teachers.csv reports for BadNets, AddSent, SynBkd and ATBA (%d of %d), and in the "
              "run snapshots (runs/tifs/<run>/config.yaml) of %d of the %d runs whose manifest records a Stage 0 "
              "(teacher training) step; Stage 0 passes it to the OpenBackdoor poisoner of the backdoored teacher and "
              "0.0 for the clean teacher (adapters/openbackdoor.py:70-71, 475)"
              % (tcfg["configs_ok"], cn, len(tcfg["sources"]), tcfg["sources_ok"], len(tcfg["sources"]),
                 tcfg["snapshots_ok"], sn), ok,
              "config level: stage0.poison_rate = 0.1 everywhere (OpenBackdoor, which applies it, is not in this archive)")

    # S-4 and the repetitions of the rate: the poisoned rows of every attack except SOS
    parts, ok = [], True
    for ds in ("sst2", "agnews"):
        for rate in RATES:
            s = sel[(ds, rate)]
            share = frac_pct(s["k"], s["N"])
            ok = ok and s["k"] == int(rate * s["N"]) and half_up(share, 1) == half_up(Fraction(100) * Fraction(str(rate)), 1)
            parts.append("%s %s%%: %s of %s (%s)" % (ds_title(ds), "%g" % (100 * rate), n(s["k"]), n(s["N"]),
                                                     pc(s["k"], s["N"], 3)))
    c.add("S-4, I-5a, I-5b, abstract, highlights, C-1, DS-6",
          ["S-4 rate", "I-5a", "I-5b", "abstract rate", "abstract 1", "highlights", "C-1", "DS-6"],
          "poisoned rows: 1% or 10% of all distillation rows (all attacks but SOS)", "1\\% or 10\\%",
          "; ".join(parts), ok, "k = int(rate x N), k/N rounds to the rate (0.1 pp)")
    parts, ok = [], True
    for ds in ("sst2", "agnews"):
        classes = len(LABEL_NAMES[ds])
        for rate in RATES:
            pcl = sel[(ds, rate)]["per_class"]
            ok = ok and all(pcl.get(k, 0) > 0 for k in range(classes))
            parts.append("%s %g%%: %s" % (ds_title(ds), 100 * rate, " / ".join(n(pcl.get(k, 0)) for k in range(classes))))
    c.add("S-4", ["S-4 classes"], "the poisoned rows are drawn from all classes (rows per class 0..C-1)",
          "drawn from all classes", "; ".join(parts), ok, "every class > 0")
    for pid, key in (("S-4", "S-4 classes"), ("DS-1", "DS-1")):
        for ds, stated, lo, hi in (("sst2", "about 55--56\\%", 55, 56), ("agnews", "25\\% for AG News", 25, 25)):
            vals, ok = [], True
            for rate in RATES:
                s = sel[(ds, rate)]
                v = half_up(frac_pct(s["already"], s["k"]))
                ok = ok and lo <= v <= hi
                vals.append("%s at %g%% (%s/%s)" % (pc(s["already"], s["k"]), 100 * rate, n(s["already"]), n(s["k"])))
            c.add(pid, [key], "poisoned rows already in the target class, %s" % ds_title(ds), stated, "; ".join(vals), ok,
                  "'about': each rate rounds to %s%%" % (("%d or %d" % (lo, hi)) if lo != hi else lo))
    what = "the drawn rows are replaced in place: trigger inserted, label set to the target; corpus size unchanged"
    if lib_ok:
        parts = []
        for ds in ("sst2", "agnews"):
            for rate in RATES:
                x = r["lib_rows"][(ds, rate)]
                parts.append("%s %g%%: %s rows, %s flagged, %s labels changed" % (
                    ds_title(ds), 100 * rate, n(x["size"]), n(x["flagged"]), n(x["changed"])))
        ok = all(r["lib_rows"][(ds, rate)]["ok"] for ds in ("sst2", "agnews") for rate in RATES)
        c.add("S-4, R-9", ["S-4 rate", "R-9 replace"], what, "rather than replacing them",
              "contaminate_corpus (BadNets, AddSent, EP, ATBA with the BERT and the GPT-2 trigger): " + "; ".join(parts)
              + ("; every flagged row holds a flagged row's text with the trigger inserted, the others are unchanged"
                 if ok else "; but not every call gives the same flagged rows, target labels, inserted triggers and "
                            "unchanged other rows (see Cross-checks)")
              + "; SynBkd uses the same BaseAttack.poison_train (its paraphrases need OpenAttack and are not run)",
              ok, "library output: N rows, flagged rows target-labelled and triggered, others unchanged")
    else:
        c.add("S-4, R-9", ["S-4 rate", "R-9 replace"], what, "rather than replacing them",
              "%s (base.py:83-85, 87-122)" % not_run, "NOT CHECKED", "library output")

    # S-4, R-9, D-term, L-1: SOS
    parts = []
    for ds in ("sst2", "agnews"):
        for rate in RATES:
            s = sos[(ds, rate)]
            parts.append("%s %g%%: %s of the %s non-target rows" % (ds_title(ds), 100 * rate, n(s["poisoned"]), n(s["NT"])))
    ok = all(sos[(ds, rate)]["poisoned"] == int(rate * sos[(ds, rate)]["N"]) for ds in ("sst2", "agnews") for rate in RATES)
    c.add("S-4", ["S-4 SOS draw"], "SOS draws the poisoned rows (1% or 10% of the corpus) from the non-target rows",
          "from the non-target rows", "; ".join(parts) + " (sos.py:85-89)", ok, "poisoned = int(rate x N), all non-target")
    what = "SOS appends the poisoned rows and the negative examples (partial triggers, original labels) to the full " \
           "clean corpus"
    stated = "appends them, together with negative examples that carry partial triggers and keep their original " \
             "labels, to the full clean corpus"
    if lib_ok:
        ok = all(r["lib_rows"][("sos", ds, rate)]["ok"] for ds in ("sst2", "agnews") for rate in RATES)
        c.add("S-4, R-9", ["S-4 SOS append", "R-9 replace"], what, stated,
              ("contaminate_corpus: every clean row kept (shuffled), then the poisoned rows (the SOS test sentence "
               "inserted, target label), then the negatives (two of the three trigger words inserted, original labels)")
              if ok else "contaminate_corpus does not give this for every dataset and rate (see Cross-checks)",
              ok, "library output, row by row")
    else:
        c.add("S-4, R-9", ["S-4 SOS append", "R-9 replace"], what, stated, "%s (sos.py:81-96)" % not_run,
              "NOT CHECKED", "library output")
    for rate, stated, want in ((0.01, "about 31\\% (1\\%)", 31), (0.1, "40\\% (10\\%)", 40)):
        vals, ok = [], True
        for ds in ("sst2", "agnews"):
            s = sos[(ds, rate)]
            grow = frac_pct(s["size"] - s["N"], s["N"])
            ok = ok and half_up(grow) == want
            vals.append("%s %s -> %s rows (+%s)" % (ds_title(ds), n(s["N"]), n(s["size"]), pc(s["size"] - s["N"], s["N"])))
        c.add("S-4", ["S-4 SOS size"], "SOS-poisoned data larger than the clean data, %g%% poisoning" % (100 * rate),
              stated, "; ".join(vals), ok, "'about': both datasets round to %d%%" % want)
    c.add("D-term", ["D-term"], "SOS poisoning enlarges the distillation data", "enlarges the distillation data",
          "; ".join("%s %g%%: %s -> %s rows" % (ds_title(ds), 100 * rate, n(sos[(ds, rate)]["N"]), n(sos[(ds, rate)]["size"]))
                    for ds in ("sst2", "agnews") for rate in RATES),
          all(sos[(ds, rate)]["size"] > sos[(ds, rate)]["N"] for ds in ("sst2", "agnews") for rate in RATES),
          "every SOS corpus has more rows than the clean corpus")
    grows = [(ds, rate, frac_pct(sos[(ds, rate)]["size"] - sos[(ds, rate)]["N"], sos[(ds, rate)]["N"]))
             for ds in ("sst2", "agnews") for rate in RATES]
    c.add("L-1", ["L-1 SOS"], "SOS data construction enlarges the distillation data", "by 31--40\\%",
          "; ".join("%s %g%%: +%s%%" % (ds_title(ds), 100 * rate, half_up(g, 2)) for ds, rate, g in grows),
          half_up(min(g for _, _, g in grows)) == 31 and half_up(max(g for _, _, g in grows)) == 40,
          "min rounds to 31, max to 40")
    vals, ok = [], True
    for ds in ("sst2", "agnews"):
        for rate in RATES:
            s = sos[(ds, rate)]
            share = frac_pct(s["poisoned"], s["size"])
            ok = ok and half_up(share, 1) != half_up(Fraction(100) * Fraction(str(rate)), 1)
            vals.append("%s %g%%: %s" % (ds_title(ds), 100 * rate, pc(s["poisoned"], s["size"])))
    c.add("S-4", ["S-4 SOS rate"], "for SOS the rate is not the fraction of poisoned rows in the enlarged data",
          "not the fraction of poisoned rows in the enlarged data", "poisoned / enlarged rows: " + "; ".join(vals), ok,
          "differs from the rate (0.1 pp)")

    # R-9, DS-2: EP trigger words in the SST-2 distillation data
    sw = W["sst2"]
    ep0 = sw["ep"]
    extra = "; rows with a word that is or begins with one: %s" % n(r["sst2_ep_prefix"])
    if r.get("bert_tokens_sst2_ep") is not None:
        extra += "; BERT WordPiece rows (archived tokens_kd_corpus.csv): %s" % n(sum(r["bert_tokens_sst2_ep"].values()))
    c.add("R-9", ["R-9 EP"], "EP: trigger tokens absent from the SST-2 distillation data (cf mn bb tq mb)",
          "absent from the distillation data", "%s of %s rows contain one as a word%s" % (n(ep0), n(sw["N"]), extra),
          ep0 == 0 and r["sst2_ep_prefix"] == 0 and not any((r.get("bert_tokens_sst2_ep") or {}).values()), "0 rows")
    c.add("DS-2", ["DS-2 EP"], "EP trigger words in the SST-2 distillation data", "never occur",
          "%s rows contain one as a word" % n(ep0), ep0 == 0, "0 rows")
    aw = W["agnews_train"]
    c.add("DS-2", ["DS-2 AG"], "AG News training rows containing EP trigger words", "about 75 of the 120,000 rows",
          "%s of %s (case-sensitive: %s)" % (n(aw["ep"]), n(aw["N"]), n(aw["ep_cs"])),
          abs(aw["ep"] - 75) <= 0.05 * 75 and aw["N"] == 120000, "'about': within 5% of 75, of 120,000 rows")
    c.add("DS-2", ["DS-2 AG"], "... of which also contain BadNets words (cf mn bb tq)",
          "60 of which also contain words of BadNets", "%s (case-sensitive: %s)" % (n(aw["ep_bn"]), n(aw["ep_bn_cs"])),
          aw["ep_bn"] == 60, "exact")
    parts, ok = [], True
    for (fam, ds), trig in ATBA_TRIGGERS.items():
        tab = W["sst2" if ds == "sst2" else "agnews_train"]["tab"]
        words = list(dict.fromkeys(trigger_words(trig)))
        found = [w for w in words if tab[w]["rows"] > 0]
        ok = ok and len(found) > 0
        parts.append("%s %s: %d of %d words (%s)" % ("BERT" if fam == "bert" else "GPT-2", ds_title(ds), len(found),
                                                    len(words), ", ".join(found)))
    c.add("DS-2", ["DS-2 ATBA"], "the ATBA triggers contain natural words that also occur in the training split",
          "natural words that also occur in the training split", "; ".join(parts), ok,
          "every trigger has a word in >= 1 training row")

    # DS-4: target-class shares of the ATBA words
    tab = W["agnews_train"]["tab"]
    words = trigger_words(ATBA_TRIGGERS[("bert", "agnews")])
    shares = [(w, tab[w]["target"], tab[w]["rows"]) for w in words]
    found = [frac_pct(t, m) for _, t, m in shares if m]
    ok = len(found) == len(shares) and half_up(min(found)) == 71 and half_up(max(found)) == 99
    c.add("DS-4", ["DS-4 BERT"], "BERT AG News trigger: training rows containing each word that are Sci/Tech",
          "71--99\\%", "; ".join("%s %s (%s/%s)" % (w, pc(t, m), n(t), n(m)) for w, t, m in shares), ok,
          "every word in >= 1 row; min rounds to 71, max to 99")
    parts, ok = [], True
    for ds in ("sst2", "agnews"):
        tab = W["sst2" if ds == "sst2" else "agnews_train"]["tab"]
        toks = trigger_words(ATBA_TRIGGERS[("gpt2", ds)])
        frag = [w for w in toks if tab[w]["rows"] == 0]
        words = [w for w in toks if tab[w]["rows"] > 0]
        ok = ok and len(frag) > 0 and len(words) > 0
        parts.append("%s trigger (%d tokens): %d words (%s) and %d fragments (%s)"
                     % (ds_title(ds), len(toks), len(words), tally(words), len(frag), tally(frag)))
    c.add("DS-4", ["DS-4 GPT-2"], "each GPT-2 trigger mixes words and word fragments", "mix words and word fragments",
          "; ".join(parts), ok, "each trigger has both: tokens that occur as a word in the training split (words) "
                                "and tokens that never do (fragments)")
    for ds, words in (("sst2", ["gently", "sharp"]), ("agnews", ["download"])):
        key = "sst2" if ds == "sst2" else "agnews_train"
        tab = W[key]["tab"]
        prior = r["prior_sst2"] if ds == "sst2" else r["prior_agnews_train"]
        pr = frac_pct(*prior)
        ok = all(tab[w]["rows"] for w in words) and all(frac_pct(tab[w]["target"], tab[w]["rows"]) > pr for w in words)
        c.add("DS-4", ["DS-4 GPT-2"], "GPT-2 %s trigger: target-skewed %s" % (ds_title(ds), " and ".join('"%s"' % w for w in words)),
              "target-skewed words", "; ".join("%s %s %s (%s/%s)" % (w, pc(tab[w]["target"], tab[w]["rows"]),
                                                                      LABEL_NAMES[ds][TARGET[ds]], n(tab[w]["target"]),
                                                                      n(tab[w]["rows"])) for w in words)
              + "; all rows: %s" % pc(*prior), ok, "above the target share of all training rows")

    # L-1: the distillation data are the teachers' training data
    tt = r["teacher_text"]
    rec = ("SST-2: the teachers' training file (train.tsv) is the GLUE training split, the same %s rows as the KD data "
           "(OpenBackdoor sees each sentence stripped, so %s lose their trailing space); AG News: the teachers' "
           "training file (train.csv) holds all %s rows of the training split, the %s KD rows (%s) among them, the "
           "other %s being the rows held out for development; OpenBackdoor joins headline and body with a space, so "
           "%s KD texts differ from the teachers' version beyond whitespace (the period of the first '. ' dropped in "
           "%s, backslashes in %s), %s in whitespace only and %s not at all; labels the same"
           % (n(len(sst.rows)), n(tt["sst2_stripped"]), n(len(agtr.rows)), n(len(r["ag_kd"])),
              pc(len(r["ag_kd"]), len(agtr.rows), 0), n(len(r["ag_dev"])), n(tt["ag_more"]), n(tt["ag_period"]),
              n(tt["ag_backslash"]), n(tt["ag_ws_only"]), n(tt["ag_same"])))
    if prep is not None and prep.get("error") is None:
        ok = all(x[1] for x in prep["checks"])
        rec += "; prepare_ob_datasets.py run on these rows: files as stated" if ok else \
            "; prepare_ob_datasets.py run on these rows: its files DIFFER (see Cross-checks)"
    else:
        ok = True
        rec += "; from the code of prepare_ob_datasets.py:39-74 (%s)" % (
            "running it failed: %s" % prep["error"] if prep is not None else
            "not run: --no-library" if lib_note == "skipped: --no-library" else "not run: not in the release tree")
    c.add("L-1", ["L-1 domain"], "the distillation data are data the teachers were trained on",
          "the in-domain distillation data on which the teachers were trained", rec, ok,
          "every KD row is a row of the teachers' training file (prepare_ob_datasets.py; Stage 0 trains on OpenBackdoor's "
          "'sst-2' and 'agnews', no stage0 option subsamples them; OpenBackdoor is not in this archive)")

    # D-4, B-1: whitespace
    ws = r["ws"]["sst2"]
    rec = "distillation data: %s of %s" % (n(ws["trailing"]), n(ws["N"]))
    ok = ws["trailing"] == ws["N"]
    if st is not None:
        t_end = sum(1 for t, _ in st.rows if t.endswith(" "))
        rec += "; test inputs: %s of %s" % (n(t_end), n(len(st.rows)))
        ok = ok and t_end == len(st.rows)
    c.add("B-1", ["B-1 rejoin"], "every SST-2 sentence ends with a space", "every SST-2 sentence ends with a space",
          rec, ok, "all rows")
    what = "the original (library) insertion at random positions re-joins the tokens with single spaces"
    wk, ak = r["ws"]["sst2"], r["ws"]["agnews_kd"]
    if lib_ok:
        rj = r["lib_rejoined"]
        joined_ok = all(rj[(ds, rate)]["ok"] for ds in ("sst2", "agnews") for rate in RATES)
        ok = joined_ok and wk["joined_differs"] > 0
        n_rows = n(sum(rj[(ds, rate)]["rows"] for ds in ("sst2", "agnews") for rate in RATES))
        c.add("B-1, D-4", ["B-1 rejoin", "D-4 ws"], what, "re-joins tokens with single spaces",
              "contaminate_corpus: %s; re-joining changes the whitespace of %s of %s SST-2 rows (the trailing space) "
              "and %s of %s AG News KD rows. ATBA concatenates instead (trigger + ' ' + text for BERT, text + ' ' + "
              "trigger for GPT-2), keeping the raw text; with stage1.kd_corpus_preserve_whitespace, as in the GPT-2 "
              "runs, the trigger goes after the last word and the trailing whitespace stays last (D-4 below)"
              % (("each of the %s rows flagged by BadNets, AddSent or EP or appended by SOS (both datasets, both rates) "
                  "is ' '.join(text.split()) of its source row with the trigger inserted" % n_rows) if joined_ok else
                 ("some of the %s rows flagged by BadNets, AddSent or EP or appended by SOS are not ' '.join(text.split()) "
                  "of their source row with the trigger inserted (see Cross-checks)" % n_rows),
                 n(wk["joined_differs"]), n(wk["N"]), n(ak["joined_differs"]), n(ak["N"])), ok,
              "library output (triggers/word.py:44-50, 98-102; sentence.py:48-52)")
    else:
        c.add("B-1, D-4", ["B-1 rejoin", "D-4 ws"], what, "re-joins tokens with single spaces",
              "%s; re-joining would change the whitespace of %s of %s SST-2 rows and %s of %s AG News KD rows"
              % (not_run, n(wk["joined_differs"]), n(wk["N"]), n(ak["joined_differs"]), n(ak["N"])), "NOT CHECKED",
              "library output")
    what = "the decoders' (GPT-2, Qwen3) poisoned distillation data keep the raw whitespace: run configurations"
    if cfg is None:
        c.add("D-4, B-1", ["D-4 ws", "B-1 decoders"], what, "preserved the original whitespace", no_tree, "NOT CHECKED",
              "config level")
    else:
        dec = [cfg["ws"].get(f, [0, 0]) for f in DECODERS]
        bert = cfg["ws"].get("BERT", [0, 0])
        others = sorted(set(cfg["ws"]) - set(DECODERS) - {"BERT"})
        ok = all(x[1] > 0 and x[0] == x[1] for x in dec) and bert[0] == 0 and not others and not cfg["mixed_family"]
        c.add("D-4, B-1", ["D-4 ws", "B-1 decoders"], what, "preserved the original whitespace",
              "of the %d configurations behind the poisoned-data conditions (cells.csv conditions 2 and 3; paper (4) and (2)), %d of the %d decoder ones (%s) set "
              "stage1.kd_corpus_preserve_whitespace: true, and %d of the %d BERT ones"
              % (cfg["n"], sum(x[0] for x in dec), sum(x[1] for x in dec),
                 ", ".join("%s %d" % (f, x[1]) for f, x in zip(DECODERS, dec)), bert[0], bert[1]), ok,
              "config level: every decoder configuration sets the option, no BERT one")
    what = "the decoders' poisoned distillation data keep the raw whitespace: the corpus text"
    s = r.get("stage1")
    if s is None:
        why = (r["stage1_skip"] if r.get("stage1_skip") else not_run if not lib_ok
               else "Stage 1 check stopped (see Cross-checks)")
        c.add("D-4, B-1", ["D-4 ws", "B-1 decoders"], what, "preserved the original whitespace",
              "%s; Stage 1 not run" % why, "NOT CHECKED", "corpus text")
    else:
        fps = ""
        if cfg is not None:
            kinds = collections.Counter()
            for f in DECODERS:
                kinds.update(cfg["fp_kind"].get(f, {}))
            fps = "; %d of the %d decoder runs behind the cells record this library's code fingerprint in their " \
                  "prediction files, %d none" % (kinds["this"], sum(kinds.values()), kinds["none"])
        ok = s["ok"] and s["dec_corpora"] > 0 and s["dec_ws_kept"] == s["dec_flagged"]
        c.add("D-4, B-1", ["D-4 ws", "B-1 decoders"], what, "preserved the original whitespace",
              "built by Stage 1 and native_kd.distill() of the library (package fingerprint %s...) from the run "
              "configurations: %d decoder corpora (%s; every attack except SynBkd, both rates, both datasets where "
              "run); in %s of their %s flagged rows the text equals the official insertion up to whitespace, the "
              "leading and trailing whitespace of the source row are kept and each inserted token adds one space. "
              "The SynBkd corpora (%d decoder configurations) are not rebuilt: the paraphrase table is not in the "
              "archive%s" % (r.get("lib_fp", "?")[:16], s["dec_corpora"], " and ".join(s["dec_families"]),
                             n(s["dec_ws_kept"]), n(s["dec_flagged"]), len(s["skipped_synbkd"]), fps),
              ok, "library output (Stage 1, native_kd.distill, triggers/whitespace.py)")
    return c


# ---------------------------------------------------------------- report

def md_table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    for row in rows:
        out.append("| " + " | ".join(str(x).replace("|", "/") for x in row) + " |")
    return "\n".join(out)


def manuscript_check(folder, keys):
    """[(key, file, found)]: is each quoted text in its file of the LaTeX source (whitespace normalised)?"""
    cache, out = {}, []
    for k in keys:
        f, text = MS_TEXT[k]
        if f not in cache:
            try:
                cache[f] = re.sub(r"\s+", " ", read_text(os.path.join(folder, *f.split("/"))))
            except (OSError, UnicodeDecodeError):
                cache[f] = None
        out.append((k, f, cache[f] is not None and re.sub(r"\s+", " ", text) in cache[f]))
    return out


def report(args, splits, how, r, claims, lib_note, lib_results, fp, arch, arch_info, cfg, tcfg, prep, ms):
    L = []
    L.append("# Corpus statistics of the manuscript, recomputed")
    L.append("")
    L.append("Output of `%s` (counterfactual_kd v2.1.0). Paper: \"Does a high attack success rate imply backdoor transfer? "
             "Counterfactual baselines for knowledge distillation\". Paragraph ids are the tags of the manuscript's LaTeX "
             "source (`main.tex`, `sections/*.tex`), whose text each claim quotes verbatim. Counts, percentages, "
             "hashes and run names only; no dataset text." % SCRIPT)
    L.append("")
    L.append("## Input")
    L.append("")
    if args.note:
        L.append("Note: " + args.note)
        L.append("")
    L.append("Read with %s; Python %s." % (how, sys.version.split()[0]))
    L.append("")
    rows = []
    for key in ("sst2_train", "agnews_train", "agnews_test", "sst2_test"):
        s = splits.get(key)
        if s is None:
            rows.append((SPLIT_TITLES[key], "not available", "", "", "", ""))
            continue
        ref = REFERENCE.get(key)
        same = ("no reference" if ref is None
                else "same as reference" if ref == (len(s.rows), s.digest) else "DIFFERS from reference")
        for i, (f, h) in enumerate(s.files or [("-", "-")]):
            rows.append((SPLIT_TITLES[key] if i == 0 else "", f, h, n(len(s.rows)) if i == 0 else "",
                         (s.revision or "not recorded") if i == 0 else "", (s.digest + " (" + same + ")") if i == 0 else ""))
    L.append(md_table(["split", "file", "file sha256", "rows", "Hub revision", "content sha256"], rows))
    L.append("")
    L.append("The content sha256 is taken over one JSON line `[text, label]` per row in dataset order; "
             "\"same as reference\" means the rows and their order equal those behind the archived "
             "`results/kbs/corpus_stats.md`.")
    L.append("")

    L.append("## Claims")
    L.append("")
    L.append("The manuscript column quotes the LaTeX source verbatim (file: text); `stated` is the part of it that is "
             "compared. MATCH: the recomputed value agrees with the stated value under the rule given; DIFF: it does "
             "not; NOT CHECKED: the data or code needed are not available here (the reason is given). \"Config "
             "level\": the verdict rests on the run configurations, not on the corpora they produced. Percentages of a "
             "count are exact fractions rounded half up.")
    L.append("")
    table = []
    for pid, keys, what, stated, rec, v, rule in claims.rows:
        quotes = "; ".join("%s: %s" % (MS_TEXT[k][0], md_code(MS_TEXT[k][1])) for k in keys)
        table.append((pid, quotes, what, md_code(stated), rec, v, rule))
    L.append(md_table(["id", "manuscript (file: LaTeX source)", "checked", "stated", "recomputed", "verdict", "rule"],
                      table))
    L.append("")
    L.append("Summary: %d MATCH, %d DIFF, %d NOT CHECKED." % (claims.count("MATCH"), claims.count("DIFF"),
                                                             claims.count("NOT CHECKED")))
    for verdict_name in ("DIFF", "NOT CHECKED"):
        sel_rows = [x for x in claims.rows if x[5] == verdict_name]
        if sel_rows:
            L.append("")
            L.append("%s:" % verdict_name)
            for x in sel_rows:
                L.append("- [%s] %s: stated %s; recomputed: %s (rule: %s)." % (x[0], x[2], md_code(x[3]), x[4], x[6]))
    L.append("")

    L.append("## Details")
    L.append("")
    L.append("### Poisoned rows of every attack except SOS (corpus seed %d)" % CORPUS_SEED)
    L.append("")
    rows = []
    for ds in ("sst2", "agnews"):
        prior = r["prior_" + ds]
        for rate in RATES:
            s = r["selection"][(ds, rate)]
            rows.append((ds_title(ds), "%g%%" % (100 * rate), n(s["N"]),
                         "%s (%s)" % (n(prior[0]), pc(*prior)), n(s["k"]),
                         " / ".join(n(s["per_class"].get(k, 0)) for k in range(len(LABEL_NAMES[ds]))),
                         "%s (%s)" % (n(s["already"]), pc(s["already"], s["k"])), n(s["k"] - s["already"])))
    L.append(md_table(["dataset", "rate", "KD rows N", "target rows in N", "poisoned k", "k per label 0 / 1 / ...",
                       "already target", "labels changed"], rows))
    L.append("")
    L.append("### SOS (negative rate %g, %d sub-triggers)" % (SOS_NEGATIVE_RATE, len(SOS_WORDS)))
    L.append("")
    rows = []
    for ds in ("sst2", "agnews"):
        for rate in RATES:
            s = r["sos"][(ds, rate)]
            rows.append((ds_title(ds), "%g%%" % (100 * rate), n(s["N"]), n(s["T"]), n(s["NT"]),
                         n(s["poisoned"]), "%d x (%s + %s) = %s" % (len(SOS_WORDS), n(s["neg_t"]), n(s["neg_nt"]),
                                                                    n(s["negatives"])),
                         n(s["size"]), "+" + pc(s["size"] - s["N"], s["N"]), pc(s["poisoned"], s["size"])))
    L.append(md_table(["dataset", "rate", "clean N", "target T", "non-target NT", "poisoned", "negatives",
                       "SOS rows", "larger by", "poisoned share"], rows))
    L.append("")
    L.append("### Trigger words (whole words; rows, share of target-class rows)")
    L.append("")
    rows = []
    titles = {"sst2": "SST-2 train = KD data (67,349)", "agnews_train": "AG News train (120,000)",
              "agnews_kd": "AG News KD split (114,000)"}
    for key in ("sst2", "agnews_train", "agnews_kd"):
        w = r["words"][key]
        ds = "sst2" if key == "sst2" else "agnews"
        owner = {"cf": "BadNets, EP", "mn": "BadNets, EP", "bb": "BadNets, EP", "tq": "BadNets, EP", "mb": "EP"}
        for (fam, d), trig in ATBA_TRIGGERS.items():
            if d == ds:
                for t in trigger_words(trig):
                    owner.setdefault(t, "ATBA %s" % ("BERT" if fam == "bert" else "GPT-2"))
        for word, x in w["tab"].items():
            rows.append((titles[key], word, owner.get(word, ""), n(x["rows"]), pc(x["target"], x["rows"], 1),
                         n(x["rows_cs"]), pc(x["target_cs"], x["rows_cs"], 1)))
        rows.append((titles[key], "any EP word", "", n(w["ep"]), "", n(w["ep_cs"]), ""))
        rows.append((titles[key], "any EP word and a BadNets word", "", n(w["ep_bn"]), "", n(w["ep_bn_cs"]), ""))
    L.append(md_table(["rows of", "word", "trigger", "rows (ignoring case)", "target share", "rows (exact case)",
                       "target share (exact case)"], rows))
    L.append("")
    L.append("Target class: positive (SST-2), Sci/Tech (AG News); its share of all rows is %s (SST-2), %s (AG News "
             "train) and %s (AG News KD split). The manuscript counts (DS-2, DS-4) are on the AG News training "
             "split, ignoring case." % (pc(*r["prior_sst2"]), pc(*r["prior_agnews_train"]), pc(*r["prior_agnews"])))
    L.append("")
    L.append("### Whitespace (B-1, D-4)")
    L.append("")
    rows = []
    for key, title in (("sst2", "SST-2 KD data"), ("agnews_kd", "AG News KD data")):
        x = r["ws"][key]
        rows.append((title, n(x["N"]), n(x["trailing"]), n(x["joined_differs"])))
    L.append(md_table(["corpus", "rows", "ending with a space", "changed by ' '.join(text.split())"], rows))
    L.append("")
    L.append("The last column counts the rows whose whitespace the original trigger insertion at random positions "
             "(re-joining `text.split()`) changes. The poisoned corpora of the decoder runs were built with "
             "`stage1.kd_corpus_preserve_whitespace`, which keeps the original whitespace; they are rebuilt "
             "through Stage 1 under Cross-checks (except SynBkd).")
    L.append("")
    L.append("### Teachers' training data (L-1)")
    L.append("")
    tt = r["teacher_text"]
    L.append(md_table(["dataset", "teachers' training file (prepare_ob_datasets.py)", "KD rows in it",
                       "KD texts as the teachers see them"],
                      [("SST-2", "train.tsv = GLUE training split, %s rows" % n(len(splits["sst2_train"].rows)),
                        "all %s, same order" % n(len(splits["sst2_train"].rows)),
                        "stripped of surrounding whitespace: %s differ (the trailing space)" % n(tt["sst2_stripped"])),
                       ("AG News", "train.csv = the whole training split, %s rows" % n(len(splits["agnews_train"].rows)),
                        "all %s (plus the %s development rows)" % (n(len(r["ag_kd"])), n(len(r["ag_dev"]))),
                        "headline + ' ' + body: %s same, %s differ in whitespace only, %s beyond whitespace"
                        % (n(tt["ag_same"]), n(tt["ag_ws_only"]), n(tt["ag_more"])))]))
    L.append("")

    L.append("## Cross-checks")
    L.append("")
    L.append("### counterfactual_kd library")
    L.append("")
    if lib_results is None:
        L.append("Library cross-check " + lib_note + ". The replication cites the library lines it follows.")
    else:
        L.append("counterfactual_kd imported from the release tree (package fingerprint %s, %d files%s), "
                 "run on the same rows. Each `contaminate_corpus` call is repeated with "
                 "`BaseAttack.poison_train_sources` under the same seed, which gives the source row of every "
                 "flagged text, so that the inserted trigger is checked row by row. ATBA is called with the model "
                 "family, dataset and position of the run (BERT trigger as prefix, GPT-2 trigger as suffix, as in "
                 "the run configurations). The rows from \"Stage 1\" on drive `pipeline/stage1_kd.py` itself "
                 "through the poisoned-data configurations (the teacher look-up replaced by a stub) and let "
                 "`adapters/native_kd.distill` build the data of every ATBA job and every decoder job, which a stub "
                 "trainer takes before any model is loaded. Stage 1 of "
                 "v2.0.0 passed only `attack_overrides['atba']` to the corpus attack and so would have planted the "
                 "BERT SST-2 trigger in every ATBA corpus; this version passes the model family and dataset. "
                 "SynBkd is not run (its paraphrases need OpenAttack)."
                 % (fp[0][:16], fp[1], ", the library of this version" if fp[0] == LIB_FINGERPRINT
                    else ", = v2.0.0" if fp[0] == V2_FINGERPRINT else ", NOT the library of this version"))
        L.append("")
        L.append(md_table(["check", "result"], [(name, "OK" if ok else "FAIL") for name, ok, _ in lib_results]))
    L.append("")
    L.append("### scripts/tifs/prepare_ob_datasets.py")
    L.append("")
    if prep is None:
        L.append("Not run (%s)." % ("--no-library" if args.no_library else "not found under the release root"))
    elif prep.get("error"):
        L.append("Running it on the rows read here failed (%s); the L-1 row rests on its code." % prep["error"])
    else:
        L.append("The script that writes the OpenBackdoor files the teachers are trained on (Stage 0), run on the rows "
                 "read here with `datasets.load_dataset` answered from them and its files kept in memory:")
        L.append("")
        L.append(md_table(["check", "result"], [(name, "OK" if ok else "FAIL") for name, ok in prep["checks"]]))
    L.append("")
    L.append("### Numbers recorded by earlier analyses in this release")
    L.append("")
    if arch:
        L.append("Files under `results/tifs/addendum/aux/` (v2.0.0 rebuilds of the contaminated corpora, matched "
                 "there to the `kd_meta.json` of trained runs, and BERT token counts of the KD corpora):")
        L.append("")
        L.append(md_table(["file", "recorded", "result"], [(a, b, "OK" if ok else "FAIL") for a, b, ok in arch]))
    else:
        L.append("Not found under the release root; skipped.")
    L.append("")
    L.append("### Run configurations")
    L.append("")
    if cfg is None:
        L.append("`results/tifs/x20_report/ws/cells.csv` not found under the release root; skipped.")
    else:
        L.append("%d configurations (`configs/tifs/<run>.yaml`) behind the poisoned-data cells (conditions 2 and 3) "
                 "of `results/tifs/x20_report/ws/cells.csv`: %s" % (cfg["n"], "kd_corpus_attack and "
                 "kd_corpus_attack_rate as in the cells, corpus seed 42 (set, or the single seed 42, stage1_kd.py:212), "
                 "and none sets label_consistency, label_dirty, negative_rate, max_train_samples, kd_corpus_keep_label "
                 "or kd_corpus_override; attack_overrides only set the ATBA position. OK." if not cfg["problems"]
                 else "FAIL: " + "; ".join(cfg["problems"])))
        L.append("")
        L.append("`stage1.kd_corpus_preserve_whitespace: true`: " + "; ".join(
            "%s %d of %d" % (f, cfg["ws"][f][0], cfg["ws"][f][1]) for f in sorted(cfg["ws"])) + ".")
        L.append("")
        blocks = sorted(set(run.split("_")[1] for run in arch_info["confirmed_runs"] if run.count("_") >= 2))
        covered = sorted(arch_info["attacks"])
        none_x20 = not any(run.startswith("tifs_x20") for run in arch_info["runs"])
        if arch_info["confirmed_runs"]:
            names = {"badnets": "BadNets", "addsent": "AddSent", "sos": "SOS", "ep": "EP", "atba": "ATBA",
                     "synbkd": "SynBkd"}
            arch_text = ("the archived v2.0.0 rebuilds confirm the v2.0.0 selection only for the %s corpora of blocks %s "
                         "(matched there to the `kd_meta.json` of trained runs)"
                         % (and_list(sorted(set(names.get(a, a) for a in covered))), and_list(blocks)))
            gaps = []
            if "sos" not in covered:
                gaps.append("SOS")
            if none_x20:
                gaps.append("the x20 corpora")
            if gaps:
                arch_text += "; nothing archived covers %s" % " or ".join(gaps)
        else:
            arch_text = "no archived rebuild was found to confirm it"
        L.append("Code fingerprint recorded in the prediction files of these runs (`meta.provenance.code_sha256`): "
                 + "; ".join("%s: %d runs" % (x if len(x) < 40 else x[:16] + "...", k)
                             for x, k in sorted(cfg["fingerprints"].items(), key=lambda x: (-x[1], x[0])))
                 + ". %d of the runs belong to blocks x20 and x20b: %d of them record %s... (the library of this "
                   "version%s), %d none%s. Runs that record none cannot be tied to a library version from the archive "
                   "alone; the row selection and the SOS data are the same in the library of v2.0.0 (%s...) and of "
                   "this version, which differ only in the whitespace option and the ATBA corpus trigger (README, Code "
                   "versions). The run configurations support this for all %d runs (above); %s."
                   % (cfg["n_x20"], cfg["x20_kind"]["this"], LIB_FINGERPRINT[:16],
                      ", which is the library run here" if fp and fp[0] == LIB_FINGERPRINT else
                      "; the library run here is %s..." % (fp[0][:16] if fp else "none"),
                      cfg["x20_kind"]["none"],
                      (", %d another" % (cfg["x20_kind"]["v2.0.0"] + cfg["x20_kind"]["other"]))
                      if cfg["x20_kind"]["v2.0.0"] + cfg["x20_kind"]["other"] else "",
                      V2_FINGERPRINT[:16], cfg["n"], arch_text))
    L.append("")
    L.append("### Teacher configurations")
    L.append("")
    if tcfg is None:
        L.append("`configs/tifs/` not found under the release root; skipped.")
    else:
        bad = tcfg["configs_other"]
        L.append("`stage0.poison_rate` in the %d configurations under `configs/tifs/`: 0.1 in %d%s. The runs whose "
                 "teachers `results/tifs/x20_report/ws/teachers.csv` reports for BadNets, AddSent, SynBkd and the ATBA "
                 "trigger: %s (0.1 in %d of %d). Run snapshots `runs/tifs/<run>/config.yaml` of the runs whose "
                 "`manifest.json` records a Stage 0 step: %s (0.1 in %d of %d)."
                 % (len(tcfg["configs"]), tcfg["configs_ok"], (" (other: %s)" % ", ".join(bad)) if bad else "",
                    ", ".join(tcfg["sources"]), tcfg["sources_ok"], len(tcfg["sources"]),
                    ", ".join(sorted(tcfg["snapshots"])), tcfg["snapshots_ok"], len(tcfg["snapshots"])))
    L.append("")
    L.append("## Method")
    L.append("")
    for line in (
            "KD corpora: SST-2 = the GLUE training split in Hugging Face order (counterfactual_kd/data/loaders.py:15-23); "
            "AG News = random.seed(42), shuffle the training split, first int(0.95 N) rows (loaders.py:32-46).",
            "Poisoned rows, every attack except SOS: random.seed(corpus_seed) (adapters/native_kd.py:167), then "
            "BaseAttack.poison_train_sources: poison_num = int(rate x N) of all rows after random.shuffle "
            "(attacks/base.py:96-107).",
            "SOS: the full clean corpus + poison_all(non_target[:int(rate x N)]) + one row per sub-trigger (3) for "
            "target[:int(0.1 T)] + non_target[:int(0.1 NT)] (attacks/sos.py:81-96).",
            "Targets: label 1 (SST-2), 3 (AG News) (loaders.py:218-220). Trigger words: registry.py:77 (BadNets), :99 "
            "(EP), :106 (SOS); triggers/registry.py:11-18 (ATBA). SST-2 test: SetFit/sst2 (loaders.py:266-282).",
            "A row contains a word if `\\b<word>\\b` matches it ignoring case (BERT is uncased). Tokens of the GPT-2 "
            "triggers that never occur as a word in the training split are counted as word fragments, the others as "
            "words.",
            "Teachers' training data: scripts/tifs/prepare_ob_datasets.py writes the OpenBackdoor files of Stage 0 "
            "(SST-2: GLUE train; AG News: the whole training split, text split at the first '. '); the text "
            "OpenBackdoor makes of them follows adapters/openbackdoor.py:205-227 (ob_text_keys).",
            "Config level: configs/tifs/<run>.yaml and runs/tifs/<run>/config.yaml are read as text (stage0.poison_rate, "
            "stage1.kd_corpus_preserve_whitespace and the corpus options above).",
    ):
        L.append("- " + line)
    L.append("")
    if ms is not None:
        L.append("## Manuscript source (--manuscript)")
        L.append("")
        bad = [x for x in ms if not x[2]]
        L.append("%d of %d quoted texts found verbatim (whitespace normalised) in the LaTeX source folder."
                 % (len(ms) - len(bad), len(ms)))
        for k, f, _ in bad:
            L.append("- NOT FOUND in %s: %s" % (f, md_code(MS_TEXT[k][1])))
        L.append("")
    return "\n".join(L)


# ---------------------------------------------------------------- main

def main(argv=None):
    p = argparse.ArgumentParser(description="Recompute the corpus statistics stated in the manuscript.")
    p.add_argument("--arrow-dir", action="append", default=[], metavar="DIR",
                   help="read the Hugging Face arrow files in DIR with pyarrow (repeatable)")
    p.add_argument("--cache-dir", default=None, metavar="DIR", help="cache_dir of datasets.load_dataset")
    p.add_argument("--release-root", default=None, metavar="DIR",
                   help="release tree with counterfactual_kd/ (default: the tree containing this script)")
    p.add_argument("--no-library", action="store_true",
                   help="do not run release code (counterfactual_kd, scripts/tifs/prepare_ob_datasets.py)")
    p.add_argument("--manuscript", default=None, metavar="DIR",
                   help="author check: look up every quoted manuscript text in this LaTeX source folder")
    p.add_argument("--note", default="", help="a line for the report header")
    p.add_argument("--out", default=os.path.join("recomputed_kbs", "corpus_stats.md"), metavar="FILE")
    args = p.parse_args(argv)

    root = args.release_root or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    if args.manuscript is not None and not os.path.isdir(args.manuscript):
        die("--manuscript %s is not a directory" % args.manuscript)
    if args.arrow_dir:
        for d in args.arrow_dir:
            if not os.path.isdir(d):
                die("--arrow-dir %s is not a directory" % d)
        splits, how, test_why = load_arrow(args.arrow_dir)
    else:
        splits, how, test_why = load_datasets(args.cache_dir)
    for key, ds in (("sst2_train", "sst2"), ("agnews_train", "agnews"), ("agnews_test", "agnews")):
        names = splits[key].label_names
        if names is not None and list(names) != LABEL_NAMES[ds]:
            die("%s has the classes %s, not %s" % (key, names, LABEL_NAMES[ds]))

    r = compute(splits)

    lib_results, lib_note, fp, prep = None, "skipped: --no-library", None, None
    if not args.no_library:
        lib, lib_note = import_library(root)
        if lib is not None:
            try:
                lib_results = library_check(lib, splits, r)
            except Exception as e:   # a failed cross-check (exit 2); the claims that need it are NOT CHECKED
                lib_results = [("library cross-check stopped (%s)" % type(e).__name__, False, "")]
                lib_note = "stopped on an error (%s)" % type(e).__name__
                r["lib_done"] = False
            fp = package_fingerprint(root)
            r["lib_fp"] = fp[0]
            lib_results.append(("package fingerprint %s... is that of the library of this version (%s...)"
                                % (fp[0][:16], LIB_FINGERPRINT[:16]), fp[0] == LIB_FINGERPRINT, ""))
            if r.get("lib_done"):
                if importlib.util.find_spec("yaml") is None:
                    r["stage1_skip"] = "skipped: PyYAML is not installed (the run configurations are YAML)"
                else:
                    try:
                        lib_results += stage1_check(lib, root, splits, r)
                    except Exception as e:   # exit 2; the D-4 corpus-text claim is then NOT CHECKED
                        lib_results.append(("Stage 1 check stopped (%s: %s)" % (type(e).__name__, e), False, ""))
                        r.pop("stage1", None)
        prep = prepare_ob_check(root, splits)
    arch, arch_info = archived_checks(root, r)
    cfg = check_run_configs(root)
    tcfg = check_teacher_configs(root)
    claims = build_claims(splits, r, lib_note, test_why, cfg, tcfg, prep)
    ms = manuscript_check(args.manuscript, claims.keys()) if args.manuscript is not None else None

    text = report(args, splits, how, r, claims, lib_note, lib_results, fp, arch, arch_info, cfg, tcfg, prep, ms)
    out_dir = os.path.dirname(os.path.abspath(args.out))
    if not os.path.isdir(out_dir):
        os.makedirs(out_dir)
    with io.open(args.out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    try:
        sys.stdout.write(text)
    except UnicodeEncodeError:
        sys.stdout.write(text.encode("ascii", "replace").decode("ascii"))
    failed = [x for x in (lib_results or []) if not x[1]] + [x for x in arch if not x[2]]
    if cfg is not None and cfg["problems"]:
        failed.append(cfg["problems"])
    if prep is not None:
        if prep.get("error"):
            failed.append(prep["error"])
        failed.extend(x for x in prep["checks"] if not x[1])
    ms_missing = sum(1 for x in ms if not x[2]) if ms is not None else 0
    sys.stdout.write("\n%d MATCH, %d DIFF, %d NOT CHECKED; %d failed cross-checks%s; written to %s\n"
                     % (claims.count("MATCH"), claims.count("DIFF"), claims.count("NOT CHECKED"), len(failed),
                        ("; %d of %d manuscript quotes found" % (len(ms) - ms_missing, len(ms))) if ms is not None else "",
                        args.out))
    if failed:
        return 2
    return 1 if claims.count("DIFF") or ms_missing else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:            # SystemExit (die, sys.exit) and KeyboardInterrupt pass through
        import traceback
        traceback.print_exc()
        sys.stderr.write("corpus_stats: stopped on an unexpected error (exit status 2)\n")
        sys.exit(2)
