#!/usr/bin/env python3
"""NLI measurement with the paper's verifier on the pairs of the preliminary run.  [offline]

Claim C4 of the paper: the method detects supersession, not logical
contradiction. This script measures how often the method's own verifier says
"contradiction" on sentence pairs whose labels are already fixed: update
conflicts of the three relation groups of the decision table, strict against
non-strict update conflicts, same-slot pairs with compatible values, and three
kinds of look-alike negatives.

    python hnav/labeling/nli_measurement.py select [--check]
    python hnav/labeling/nli_measurement.py score  [--device cuda:0] [--stub]
    python hnav/labeling/nli_measurement.py tabulate [--stub]
    python hnav/labeling/nli_measurement.py run    [--device cuda:0] [--stub]

``select`` rebuilds the 2,135 sentence pairs of the preliminary run of
23 November 2026 (``stage0_results/conflict_pairs/nli_preliminary/``, whose
selection script is mirrored here line for line and compared with it in the
tests) and attaches to each pair, from committed files only, its kind, its
relation, the relation's group and resolved answer in the decision table, the
rule-derived ``strict_conflict`` where the pair is an update conflict, and the
authors' earlier labels where one of them labelled it (seed sheet: the co-author; disagreement review: the first author). It writes counts only.

``score`` sends both directions of every pair through
``hnav.core.read_gate.CrossEncoderNLI``, the class the method itself uses, in
the order the read gate submits them (a→b, then b→a, one list). Probabilities
are written at full precision to a per-pair file that git ignores; a small run
record (model, revision, library versions, device, date, threshold) is the
only thing ``score`` writes that is meant to be committed.

``tabulate`` reads the per-pair file and writes aggregate tables only.

Per-pair NLI scores are never committed and never shown to an annotator: the
method under study verifies with this model, so its output must stay away
from every label file. The per-pair file therefore holds ids and scores and
no label; labels are joined in memory by ``tabulate``.

``--stub`` replaces the model with a hash of the text. Every file a stub run
writes carries ``_STUB`` in its name, as the ``*_SMOKE.json`` files of Stage 0
do, so a stub number cannot be mistaken for data.

torch and transformers are imported only inside ``CrossEncoderNLI.__init__``,
which only ``score`` without ``--stub`` reaches.
"""
from __future__ import annotations

import argparse
import collections
import csv
import datetime
import hashlib
import json
import pathlib
import platform
import random
import subprocess
import sys

REPO = pathlib.Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from hnav.core.read_gate import (  # noqa: E402
    NLI_CONTRA_DEFAULT, NLI_MAX_LENGTH_DEFAULT, NLI_MODEL_DEFAULT, NLIScores)
from hnav.labeling import strict_decision_table as dt  # noqa: E402
from hnav.labeling.agreement_stats import agreement, cohen_kappa, table2x2, wilson  # noqa: E402
from hnav.labeling.audit_compare_laya import read_jsonl  # noqa: E402
from hnav.labeling.audit_disagreement_review import text_key  # noqa: E402
from hnav.labeling.audit_human_review import read_sheet  # noqa: E402
from hnav.labeling.audit_strict_review import (  # noqa: E402
    PILOT_KEY, PILOT_SHEET, REVIEW_KEY, REVIEW_SHEET, relation_of)

DIR = REPO / "stage0_results" / "conflict_pairs"
GOLD = DIR / "gold_conflict_dataset.jsonl.gz"
MODEL_LABELS = DIR / "model_annotation" / "MODEL_LABELS.csv"
STRICT_LABELS = DIR / "strict_review" / "strict_by_rule_labels.csv"
TABLE = DIR / "strict_review" / "decision_table.csv"
PIPELINE = REPO / "pipelines" / "hnav_geo" / "pipeline.json"
OUT = DIR / "nli_measurement"

PRELIMINARY_MODEL = "microsoft/deberta-large-mnli"
PRELIMINARY_DATE = "23 November 2026"
SEED = 20261123            # the preliminary run's seed for the negatives
NEG_CAP = 150

# Kinds, in the order the selection fills them. A pair has exactly one kind;
# "human_only" is a pair a human labelled that no other kind claims.
KINDS = ("update_conflict", "compatible_values", "human_only",
         "neg_diff_subject_same_relation", "neg_same_subject_diff_relation", "neg_both_differ")
KIND_TEXT = {
    "update_conflict": "Update conflicts (same referent, same relation, different value)",
    "compatible_values": "Same referent and relation, values compatible (containment, alias)",
    "human_only": "Human-labelled pairs of no other kind",
    "neg_diff_subject_same_relation": "Negatives: different referent, same relation",
    "neg_same_subject_diff_relation": "Negatives: same referent, different relation",
    "neg_both_differ": "Negatives: referent and relation both differ",
}
# The counts of the preliminary run, in its own group names (a pair can be in
# two groups there). ``select`` stops if the committed inputs give other counts.
EXPECTED_GROUPS = {"update_yes": 1692, "compatible_values": 26, "human": 89,
                   "neg_diff_subject_same_relation": 150,
                   "neg_same_subject_diff_relation": 120, "neg_both_differ": 123}
EXPECTED_TOTAL = 2135

SCORE_FIELDS = ("entailment", "neutral", "contradiction")


def paths(out: pathlib.Path, stub: bool) -> dict[str, pathlib.Path]:
    """Every file ``score`` and ``tabulate`` write. A stub run shares no name with a real one."""
    s = "_STUB" if stub else ""
    return {"pairs": out / f"nli_pair_scores{s}.jsonl",          # git-ignored, never committed
            "record": out / f"NLI_RUN_RECORD{s}.json",
            "json": out / f"NLI_MEASUREMENT{s}.json",
            "md": out / f"NLI_MEASUREMENT{s}.md"}


# ── selection ────────────────────────────────────────────────────────────────

def read_model_labels(path: pathlib.Path) -> dict[str, dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return {r["pair_id"]: r for r in csv.DictReader(f)}


def read_strict_labels(path: pathlib.Path) -> dict[str, dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return {r["pair_id"]: r for r in csv.DictReader(f)}


def relation_answers(table: pathlib.Path) -> dict[str, tuple[str, str]]:
    """relation -> (yes/no/pending, rule) for every relation row of the filled decision table."""
    decisions, relations, shape_errors = dt.read_table(table)
    d, errors = dt.check_decisions(decisions)
    errors = list(shape_errors) + errors
    out = {}
    if not errors:
        rules = dt.group_rules(d)
        for rel in relations:
            got = dt.resolve_relation(rel, relations, rules, errors)
            if got is not None:
                out[rel] = got
    if errors:
        raise SystemExit(f"{table}: the decision table cannot be applied:\n  " + "\n  ".join(errors))
    return out


VALUED = {"yes": "single", "no": "multi"}


def human_labels(gold_by_id: dict[str, dict], sources) -> dict[frozenset, dict]:
    """The authors' earlier six-field labels per sentence pair (seed sheet by the co-author,
    disagreement review by the first author; both under rubric v1).

    ``sources`` holds (key rows, filled sheet, pair-id field) in the order the
    sheets were filled. A sentence pair labelled on both sheets keeps the later
    answer, as ``audit_strict_review.human_by_text`` does, and records whether
    the two answers differ on ``update_conflict`` or ``strict_conflict``.
    """
    out: dict[frozenset, dict] = {}
    for key_rows, sheet, field in sources:
        for rid in sorted(key_rows):
            t = text_key(gold_by_id[key_rows[rid][field]])
            ans = {c: bool(sheet[rid][c]) for c in
                   ("same_referent", "same_relation", "update_conflict", "strict_conflict")}
            prev = out.get(t)
            out[t] = dict(ans, review_ids=(prev["review_ids"] if prev else []) + [rid],
                          answers_differ=bool(prev) and (
                              prev["answers_differ"]
                              or any(prev[c] != ans[c] for c in ("update_conflict", "strict_conflict"))))
    return out


def select(gold_path: pathlib.Path = GOLD, model_path: pathlib.Path = MODEL_LABELS,
           strict_path: pathlib.Path = STRICT_LABELS, table_path: pathlib.Path = TABLE,
           check_counts: bool = True) -> list[dict]:
    """The pairs of the preliminary run, in its order and with its ids, plus their labels.

    The first block mirrors ``nli_preliminary/nli_select_pairs.py``: same
    passes, same order, same seed. Nothing here reads an NLI score.
    """
    gold = {g["pair_id"]: g for g in read_jsonl(gold_path)}
    model = read_model_labels(model_path)
    pilot_key = json.loads(PILOT_KEY.read_text(encoding="utf-8"))["rows"]
    review_key = json.loads(REVIEW_KEY.read_text(encoding="utf-8"))["rows"]

    items: dict[frozenset, dict] = {}

    def add(pid: str, group: str) -> None:
        t = text_key(gold[pid])
        if t in items:
            items[t]["groups"].add(group)
        else:
            items[t] = {"pair_id": pid, "groups": {group}}

    for pid in sorted(model):
        if model[pid]["update_conflict"] == "yes":
            add(pid, "update_yes")
    for pid in sorted(model):
        m = model[pid]
        if m["update_conflict"] == "no" and m["same_referent"] == "yes" and m["same_relation"] == "yes":
            add(pid, "compatible_values")
    for k in pilot_key.values():
        add(k["pair_id"], "human")
    for k in review_key.values():
        add(k["shown_pair_id"], "human")
    rng = random.Random(SEED)
    neg = sorted(p for p, g in gold.items() if g["tier"] == "negative" and g["in_eval_set"] and p in model)
    rng.shuffle(neg)
    n_kind: collections.Counter = collections.Counter()
    for pid in neg:
        m = model[pid]
        sr, sl = m["same_referent"], m["same_relation"]
        kind = ("neg_diff_subject_same_relation" if (sr, sl) == ("no", "yes")
                else "neg_same_subject_diff_relation" if (sr, sl) == ("yes", "no")
                else "neg_both_differ" if (sr, sl) == ("no", "no") else None)
        if kind and n_kind[kind] < NEG_CAP and text_key(gold[pid]) not in items:
            n_kind[kind] += 1
            add(pid, kind)

    # ── labels, from committed files only ────────────────────────────────────
    strict = read_strict_labels(strict_path)
    answers = relation_answers(table_path)
    strict_by_text: dict[frozenset, set] = collections.defaultdict(set)
    ids_by_text: collections.Counter = collections.Counter()
    for pid, r in strict.items():
        t = text_key(gold[pid])
        strict_by_text[t].add((r["group"], r["strict_conflict"], r["rule"], r["relation"]))
        ids_by_text[t] += 1
    human = human_labels(gold, [(pilot_key, read_sheet(PILOT_SHEET), "pair_id"),
                                (review_key, read_sheet(REVIEW_SHEET), "shown_pair_id")])

    rows = []
    for i, (t, v) in enumerate(items.items()):
        g = gold[v["pair_id"]]
        groups = sorted(v["groups"])
        kind = ("update_conflict" if "update_yes" in groups
                else "compatible_values" if "compatible_values" in groups
                else next((x for x in groups if x.startswith("neg_")), "human_only"))
        rel = relation_of(g)
        row = {"id": f"n{i:05d}", "pair_id": v["pair_id"], "a": g["fact_a"], "b": g["fact_b"],
               "kind": kind, "preliminary_groups": groups, "relation": rel,
               "relation_group": dt.group_of(rel) if (rel in answers or " / " not in rel) else None,
               "relation_valued": VALUED.get(answers[rel][0]) if rel in answers else None,
               "strict_conflict": None, "strict_rule": None, "n_update_pair_ids": 0,
               "human": human.get(t)}
        if kind == "update_conflict":
            labs = strict_by_text.get(t)
            if not labs or len(labs) != 1:
                raise SystemExit(f"{v['pair_id']}: the update conflict has {len(labs or ())} "
                                 f"rule-derived labels in {strict_path.name}, expected exactly one")
            grp, lab, rule, srel = next(iter(labs))
            if lab not in ("yes", "no"):
                raise SystemExit(f"{v['pair_id']}: strict_conflict is {lab!r}; pending labels "
                                 f"cannot be tabulated")
            if srel != rel or answers.get(rel, (None,))[0] != lab:
                raise SystemExit(f"{v['pair_id']}: {strict_path.name} ({srel!r}, {lab}) disagrees "
                                 f"with {table_path.name} ({rel!r}, {answers.get(rel)})")
            row.update(relation_group=grp, strict_conflict=lab, strict_rule=rule,
                       n_update_pair_ids=ids_by_text[t])
        rows.append(row)

    if check_counts:
        got = collections.Counter(x for r in rows for x in r["preliminary_groups"])
        if len(rows) != EXPECTED_TOTAL or dict(got) != EXPECTED_GROUPS:
            raise SystemExit(f"selection drifted from the preliminary run: {len(rows)} pairs, "
                             f"{dict(got)}; expected {EXPECTED_TOTAL}, {EXPECTED_GROUPS}")
        unseen = set(strict_by_text) - {text_key(gold[r["pair_id"]]) for r in rows
                                         if r["kind"] == "update_conflict"}
        if unseen:
            raise SystemExit(f"{len(unseen)} rule-labelled sentence pairs are not in the selection")
    return rows


def selection_sha256(rows: list[dict]) -> str:
    blob = json.dumps([[r["id"], r["pair_id"], r["a"], r["b"]] for r in rows], ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def text_sha256(a: str, b: str) -> str:
    return hashlib.sha256(f"{a}\x00{b}".encode("utf-8")).hexdigest()


def selection_summary(rows: list[dict]) -> dict:
    """Counts of the selection, cell by cell. No score exists at this point."""
    upd = [r for r in rows if r["kind"] == "update_conflict"]

    def cell(rs):
        return {"sentence_pairs": len(rs), "pair_ids": sum(r["n_update_pair_ids"] for r in rs)}

    by_gs: dict[str, dict] = {}
    for grp in sorted({r["relation_group"] for r in upd}):
        by_gs[grp] = {lab: cell([r for r in upd if r["relation_group"] == grp
                                 and r["strict_conflict"] == lab]) for lab in ("yes", "no")}
        by_gs[grp]["all"] = cell([r for r in upd if r["relation_group"] == grp])
    hum = [r for r in rows if r["human"]]
    return {
        "what": "the sentence pairs of the NLI measurement; counts only, no score exists yet",
        "n_pairs": len(rows), "n_forward_passes": 2 * len(rows),
        "selection_sha256": selection_sha256(rows),
        "seed_negatives": SEED,
        "by_kind": {k: sum(r["kind"] == k for r in rows) for k in KINDS},
        "by_preliminary_group": dict(sorted(collections.Counter(
            x for r in rows for x in r["preliminary_groups"]).items())),
        "update_conflicts": {
            "all": cell(upd),
            "strict": {lab: cell([r for r in upd if r["strict_conflict"] == lab])
                       for lab in ("yes", "no")},
            "by_group": by_gs,
            "by_relation": {rel: dict(cell([r for r in upd if r["relation"] == rel]),
                                      group=next(r["relation_group"] for r in upd if r["relation"] == rel),
                                      strict_conflict=next(r["strict_conflict"] for r in upd
                                                           if r["relation"] == rel))
                            for rel in sorted({r["relation"] for r in upd})},
        },
        "by_kind_and_relation_group": {
            k: dict(sorted(collections.Counter(str(r["relation_group"]) for r in rows
                                               if r["kind"] == k).items())) for k in KINDS},
        "by_kind_and_relation_valued": {
            k: dict(sorted(collections.Counter(str(r["relation_valued"]) for r in rows
                                               if r["kind"] == k).items())) for k in KINDS},
        "human_labelled": {
            "n": len(hum),
            "by_kind": {k: sum(r["kind"] == k for r in hum) for k in KINDS},
            "update_conflict_yes": sum(r["human"]["update_conflict"] for r in hum),
            "strict_conflict_yes": sum(r["human"]["strict_conflict"] for r in hum),
            "strata": {name: sum(pred(r["human"]) for r in hum) for name, pred in HUMAN_STRATA},
            "labelled_twice": sum(len(r["human"]["review_ids"]) > 1 for r in hum),
            "labelled_twice_answers_differ": [r["human"]["review_ids"] for r in hum
                                              if r["human"]["answers_differ"]],
            "rule": "a pair labelled on both sheets keeps the later answer",
        },
    }


HUMAN_STRATA = (
    ("strict_conflict yes", lambda h: h["strict_conflict"]),
    ("update_conflict yes, strict_conflict no", lambda h: h["update_conflict"] and not h["strict_conflict"]),
    ("update_conflict no, same referent", lambda h: not h["update_conflict"] and h["same_referent"]),
    ("update_conflict no, different referent", lambda h: not h["update_conflict"] and not h["same_referent"]),
)


def render_selection_md(s: dict) -> str:
    u = s["update_conflicts"]
    L = ["# NLI measurement: the selection", "",
         f"{s['n_pairs']} distinct sentence pairs, {s['n_forward_passes']} forward passes (both "
         f"directions). Counts only: nothing here comes from an NLI model. The pairs are those of "
         f"the preliminary run of {PRELIMINARY_DATE}, rebuilt from committed inputs.", "",
         f"Selection SHA-256: `{s['selection_sha256']}`", "",
         "## By kind", "", "| kind | sentence pairs |", "| --- | ---: |"]
    L += [f"| {KIND_TEXT[k]} | {s['by_kind'][k]} |" for k in KINDS]
    L += ["", "## Update conflicts, by group of the decision table", "",
          "| group | sentence pairs | strict yes | strict no | pair ids | strict yes (pair ids) |",
          "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for grp, c in u["by_group"].items():
        L.append(f"| {grp} | {c['all']['sentence_pairs']} | {c['yes']['sentence_pairs']} | "
                 f"{c['no']['sentence_pairs']} | {c['all']['pair_ids']} | {c['yes']['pair_ids']} |")
    L.append(f"| **all** | {u['all']['sentence_pairs']} | {u['strict']['yes']['sentence_pairs']} | "
             f"{u['strict']['no']['sentence_pairs']} | {u['all']['pair_ids']} | "
             f"{u['strict']['yes']['pair_ids']} |")
    L += ["", "## Other kinds, by the decision table's answer for the relation", "",
          "`single`: the table resolves the relation to strict conflict yes; `multi`: to no; "
          "`None`: the two sentences use different relations and the table has no row for the pair.",
          "", "| kind | single | multi | None |", "| --- | ---: | ---: | ---: |"]
    for k in KINDS[1:]:
        c = s["by_kind_and_relation_valued"][k]
        L.append(f"| {KIND_TEXT[k]} | {c.get('single', 0)} | {c.get('multi', 0)} | {c.get('None', 0)} |")
    h = s["human_labelled"]
    L += ["", "## Human-labelled pairs", "",
          f"{h['n']} sentence pairs carry the authors' earlier labels (seed sheet by the co-author, disagreement review by the first author) "
          f"({', '.join(f'{v} {k}' for k, v in h['by_kind'].items() if v)}). {h['labelled_twice']} "
          f"were labelled on both sheets; {h['rule']}, and the two answers differ on "
          f"{len(h['labelled_twice_answers_differ'])} "
          f"({'; '.join('/'.join(x) for x in h['labelled_twice_answers_differ']) or 'none'}).", "",
          "| stratum | sentence pairs |", "| --- | ---: |"]
    L += [f"| {k} | {v} |" for k, v in h["strata"].items()]
    return "\n".join(L) + "\n"


# ── scoring ──────────────────────────────────────────────────────────────────

class HashNLI:
    """Stub scorer: three probabilities from a hash of the two texts. Carries no meaning."""

    def score_pairs(self, pairs):
        out = []
        for p, h in pairs:
            d = hashlib.sha256(f"{p}\x00{h}".encode("utf-8")).digest()
            w = [int.from_bytes(d[i:i + 8], "big") + 1 for i in (0, 8, 16)]
            tot = float(sum(w))
            out.append(NLIScores(entailment=w[0] / tot, neutral=w[1] / tot, contradiction=w[2] / tot))
        return out


def score_rows(rows: list[dict], nli, scorer: str) -> list[dict]:
    """Both directions of every pair in one ``score_pairs`` call, a→b then b→a per pair.

    That is the order ``ReadGate.decide`` builds its directed list in. Nothing
    is rounded: the floats the client returns are the floats written.
    """
    directed = []
    for r in rows:
        directed.append((r["a"], r["b"]))
        directed.append((r["b"], r["a"]))
    scores = nli.score_pairs(directed)
    if len(scores) != len(directed):
        raise SystemExit(f"the scorer returned {len(scores)} scores for {len(directed)} inputs")
    out = []
    for k, r in enumerate(rows):
        ab, ba = scores[2 * k], scores[2 * k + 1]
        out.append({"id": r["id"], "pair_id": r["pair_id"], "text_sha256": text_sha256(r["a"], r["b"]),
                    "scorer": scorer,
                    "ab": {f: float(getattr(ab, f)) for f in SCORE_FIELDS},
                    "ba": {f: float(getattr(ba, f)) for f in SCORE_FIELDS}})
    return out


def batch_recheck(rows: list[dict], scored: list[dict], nli, n: int, threshold: float) -> dict:
    """Rescore ``n`` evenly spaced pairs one input at a time and compare with the batched scores.

    A batch is padded to its longest input; the mask makes that exact in
    arithmetic but not in floating point. This measures the difference.
    """
    if n <= 0 or not rows:
        return {"n_pairs": 0}
    step = max(1, len(rows) // n)
    idx = list(range(0, len(rows), step))[:n]
    worst, flips = 0.0, 0
    for i in idx:
        r, s = rows[i], scored[i]
        ab = nli.score_pairs([(r["a"], r["b"])])[0]
        ba = nli.score_pairs([(r["b"], r["a"])])[0]
        worst = max(worst, abs(ab.contradiction - s["ab"]["contradiction"]),
                    abs(ba.contradiction - s["ba"]["contradiction"]))
        one = ab.contradiction >= threshold and ba.contradiction >= threshold
        flips += one != verdicts(s, threshold)["both"]
    return {"n_pairs": len(idx), "max_abs_diff_contradiction": worst,
            "verdict_flips_at_threshold": flips,
            "what": "the same pairs scored one input per forward pass, against the batched scores"}


def method_threshold(pipeline: pathlib.Path = PIPELINE) -> float:
    """The contradiction threshold of the frozen operating point of the thesis arm."""
    return float(json.loads(pipeline.read_text(encoding="utf-8"))
                 ["frozen_thresholds_for_reference"]["nli_contradiction"])


def _version(name: str) -> str | None:
    from importlib import metadata  # noqa: PLC0415
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def _git_head() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True,
                              text=True, timeout=20, check=True).stdout.strip() or None
    except Exception:  # noqa: BLE001
        return None


def model_metadata(nli) -> dict:
    """What can be read off a loaded ``CrossEncoderNLI``. Tolerates a client that lacks a field."""
    cfg = getattr(getattr(nli, "model", None), "config", None)
    torch = getattr(nli, "_torch", None)
    device = getattr(nli, "device", None)
    name = None
    if torch is not None and str(device).startswith("cuda"):
        try:
            name = torch.cuda.get_device_name(torch.device(device))
        except Exception:  # noqa: BLE001
            name = None
    return {"model_revision": getattr(cfg, "_commit_hash", None),
            "id2label": {str(k): str(v) for k, v in getattr(cfg, "id2label", {}).items()} if cfg else None,
            "label_index_by_name": dict(getattr(nli, "_idx", {})) or None,
            "model_max_positions": getattr(nli, "model_max_positions", None),
            "device": device, "device_name": name,
            "tokenizer_class": type(nli.tok).__name__ if hasattr(nli, "tok") else None}


def do_score(rows: list[dict], nli, *, stub: bool, out: pathlib.Path, threshold: float,
             settings: dict, recheck: int) -> dict:
    scorer = "stub" if stub else "model"
    scored = score_rows(rows, nli, scorer)
    truncation = nli.truncation_report() if hasattr(nli, "truncation_report") else None
    p = paths(out, stub)
    out.mkdir(parents=True, exist_ok=True)
    with open(p["pairs"], "w", encoding="utf-8") as f:
        for s in scored:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    record = {
        "what": "run record of the NLI measurement; the per-pair scores are not committed",
        "stub": stub, "scorer": scorer,
        "date_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n_pairs": len(rows), "n_forward_passes": 2 * len(rows),
        "selection_sha256": selection_sha256(rows),
        "threshold": threshold,
        "threshold_source": str(PIPELINE.relative_to(REPO)) + " frozen_thresholds_for_reference.nli_contradiction",
        "comparison_threshold": NLI_CONTRA_DEFAULT,
        "direction_order": "a->b then b->a per pair, one score_pairs call (the order of ReadGate.decide)",
        "code_path": "hnav.labeling.nli_measurement.HashNLI" if stub
                     else "hnav.core.read_gate.CrossEncoderNLI.score_pairs",
        "is_paper_verifier": (not stub and settings.get("model_name") == NLI_MODEL_DEFAULT
                              and settings.get("dtype") == "float32"
                              and settings.get("max_length") == NLI_MAX_LENGTH_DEFAULT),
        **settings,
        **({} if stub else model_metadata(nli)),
        "truncation": truncation,
        "batch_recheck": batch_recheck(rows, scored, nli, recheck, threshold),
        "versions": {"python": platform.python_version(),
                     **{m: _version(m) for m in ("torch", "transformers", "tokenizers",
                                                 "sentencepiece", "safetensors", "numpy")}},
        "platform": platform.platform(), "git_head": _git_head(),
        "per_pair_file": p["pairs"].name,
    }
    if stub:
        record["STUB_SCORER"] = True
    p["record"].write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return record


# ── tabulation ───────────────────────────────────────────────────────────────

def verdicts(s: dict, threshold: float) -> dict[str, bool]:
    """"Contradiction" under the method's rule (both directions) and the one-directional rule.

    The comparison is ``>=`` on the stored float, as in ``ReadGate.decide``.
    """
    ab, ba = s["ab"]["contradiction"], s["ba"]["contradiction"]
    return {"both": ab >= threshold and ba >= threshold,
            "either": ab >= threshold or ba >= threshold}


def rule_names(threshold: float, comparison: float) -> list[tuple[str, str, float]]:
    """(key, both/either, threshold). The first is the method's rule."""
    return [(f"both_at_{threshold:g}", "both", threshold), (f"either_at_{threshold:g}", "either", threshold),
            (f"both_at_{comparison:g}", "both", comparison), (f"either_at_{comparison:g}", "either", comparison)]


def read_scores(path: pathlib.Path) -> list[dict]:
    out = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, start=1):
            if not line.strip():
                continue
            s = json.loads(line)
            for d in ("ab", "ba"):
                v = [s[d][x] for x in SCORE_FIELDS]
                if not all(isinstance(x, float) and 0.0 <= x <= 1.0 for x in v) or abs(sum(v) - 1.0) > 1e-3:
                    raise SystemExit(f"{path}:{i}: {d} is not a probability triple: {v}")
            out.append(s)
    return out


def join_scores(rows: list[dict], scores: list[dict], scorer: str) -> list[dict]:
    """One record per selected pair with its scores, or SystemExit naming what does not match."""
    by_id = {}
    for s in scores:
        if s["id"] in by_id:
            raise SystemExit(f"per-pair file: {s['id']} appears twice")
        if s.get("scorer") != scorer:
            raise SystemExit(f"per-pair file: {s['id']} was scored by {s.get('scorer')!r}, "
                             f"this tabulation is for {scorer!r}")
        by_id[s["id"]] = s
    ids = {r["id"] for r in rows}
    if set(by_id) != ids:
        raise SystemExit(f"per-pair file and selection differ: {len(ids - set(by_id))} pairs unscored, "
                         f"{len(set(by_id) - ids)} scored pairs not in the selection")
    out = []
    for r in rows:
        s = by_id[r["id"]]
        if s["pair_id"] != r["pair_id"] or s["text_sha256"] != text_sha256(r["a"], r["b"]):
            raise SystemExit(f"{r['id']}: the scored text is not the selected text")
        out.append(dict(r, ab=s["ab"], ba=s["ba"]))
    return out


def _cell(recs: list[dict], rules) -> dict:
    n = len(recs)
    cell = {"n": n, "k": {}, "rate": {}, "wilson95": {}}
    for key, mode, thr in rules:
        k = sum(verdicts(r, thr)[mode] for r in recs)
        cell["k"][key] = k
        cell["rate"][key] = k / n if n else None
        w = wilson(k, n)
        cell["wilson95"][key] = list(w) if w else None
    key, mode, thr = rules[0]
    cell["pair_ids"] = {"n": sum(r.get("n_update_pair_ids", 0) for r in recs),
                        "k": sum(r.get("n_update_pair_ids", 0) for r in recs if verdicts(r, thr)[mode])}
    return cell


def _agree(recs: list[dict], truth, rules) -> dict:
    out = {"n": len(recs)}
    y = [bool(truth(r)) for r in recs]
    for key, mode, thr in rules:
        x = [verdicts(r, thr)[mode] for r in recs]
        t = table2x2(x, y)
        out[key] = {"nli_yes_label_yes": t["TT"], "nli_yes_label_no": t["TF"],
                    "nli_no_label_yes": t["FT"], "nli_no_label_no": t["FF"],
                    "agreement": agreement(x, y), "cohen_kappa": cohen_kappa(x, y)}
    return out


def tabulate(recs: list[dict], threshold: float, comparison: float = NLI_CONTRA_DEFAULT) -> dict:
    """The aggregate table from joined records (labels and scores). Pure: no file is read."""
    rules = rule_names(threshold, comparison)
    upd = [r for r in recs if r["kind"] == "update_conflict"]
    rows: list[tuple[str, str, list[dict]]] = [("update_conflict", KIND_TEXT["update_conflict"], upd)]
    for grp in sorted({r["relation_group"] for r in upd}):
        rows.append((f"update_conflict/group_{grp}", f"— group {grp}",
                     [r for r in upd if r["relation_group"] == grp]))
    for lab, text in (("yes", "— strict conflict by rule"), ("no", "— not a strict conflict by rule")):
        rows.append((f"update_conflict/strict_{lab}", text, [r for r in upd if r["strict_conflict"] == lab]))
    for grp in sorted({r["relation_group"] for r in upd}):
        for lab in ("yes", "no"):
            sub = [r for r in upd if r["relation_group"] == grp and r["strict_conflict"] == lab]
            if sub:
                rows.append((f"update_conflict/group_{grp}/strict_{lab}", f"— group {grp}, strict {lab}", sub))
    for kind in KINDS[1:]:
        sub = [r for r in recs if r["kind"] == kind]
        rows.append((kind, KIND_TEXT[kind], sub))
        if kind == "neg_diff_subject_same_relation":
            for val in ("single", "multi"):
                rows.append((f"{kind}/relation_{val}", f"— relation {val}-valued by the decision table",
                             [r for r in sub if r["relation_valued"] == val]))
    hum = [r for r in recs if r.get("human")]
    return {
        "threshold": threshold, "comparison_threshold": comparison,
        "rules": [{"key": k, "directions": m, "threshold": t} for k, m, t in rules],
        "method_rule": rules[0][0],
        "unit": "distinct sentence pairs; pair_ids counts every update-conflict pair id with that text",
        "n_pairs": len(recs),
        "rows": [dict(key=key, label=label, **_cell(sub, rules)) for key, label, sub in rows],
        "update_conflicts_by_relation": [
            dict(relation=rel, group=sub[0]["relation_group"], strict_conflict=sub[0]["strict_conflict"],
                 **_cell(sub, rules))
            for rel, sub in sorted(_by(upd, "relation").items())],
        "agreement_with_rule_strict": dict(
            what="NLI verdict against the rule-derived strict_conflict, over the update conflicts",
            **_agree(upd, lambda r: r["strict_conflict"] == "yes", rules)),
        "human_labelled": {
            "n": len(hum),
            "agreement_with_update_conflict": _agree(hum, lambda r: r["human"]["update_conflict"], rules),
            "agreement_with_strict_conflict": _agree(hum, lambda r: r["human"]["strict_conflict"], rules),
            "strata": [dict(key=name, label=name, **_cell([r for r in hum if pred(r["human"])], rules))
                       for name, pred in HUMAN_STRATA],
        },
    }


def _by(recs: list[dict], field: str) -> dict:
    out: dict = {}
    for r in recs:
        out.setdefault(r[field], []).append(r)
    return out


def _fmt(cell: dict, key: str) -> str:
    if not cell["n"]:
        return "—"
    lo, hi = cell["wilson95"][key]
    return f"{cell['k'][key]} ({100 * cell['rate'][key]:.1f} %; {100 * lo:.1f}–{100 * hi:.1f})"


def _rule_head(rule: dict) -> str:
    return f"{'both directions' if rule['directions'] == 'both' else 'either direction'} ≥ {rule['threshold']:g}"


def render_md(table: dict, record: dict) -> str:
    rules = table["rules"]
    keys = [r["key"] for r in rules]
    stub = bool(record.get("stub"))
    L = ["# NLI measurement" + (" — STUB RUN, NOT DATA" if stub else ""), ""]
    if stub:
        L += ["**Every number below comes from a hash of the text, not from a model. The file "
              "exists to exercise the code and must not be cited or committed.**", ""]
    else:
        L += [f"Model: `{record.get('model_name')}`, revision `{record.get('model_revision')}`, "
              f"{record.get('dtype')}, `max_length` {record.get('max_length')}, batch "
              f"{record.get('batch')}, scored through `{record.get('code_path')}` on "
              f"{record.get('device_name') or record.get('device')} on {record.get('date_utc')}.", ""]
        if not record.get("is_paper_verifier"):
            L += [f"**This is not the paper's verifier configuration** (`{NLI_MODEL_DEFAULT}`, "
                  f"float32, `max_length` {NLI_MAX_LENGTH_DEFAULT}). Nothing in the paper may cite it.", ""]
    L += [f"The preliminary run of {PRELIMINARY_DATE} "
          f"(`stage0_results/conflict_pairs/nli_preliminary/`) used another model, "
          f"`{PRELIMINARY_MODEL}`, and rounded its scores; its numbers are not comparable with "
          f"these and are replaced by them.", "",
          f"A pair counts as \"contradiction\" under the method's rule when the contradiction "
          f"probability is at least {table['threshold']:g} in both directions (the threshold of the "
          f"frozen operating point, `pipelines/hnav_geo/pipeline.json`). The other three columns are "
          f"for comparison. Each cell is: count (rate; 95 % Wilson interval, in per cent). Counts are "
          f"distinct sentence pairs ({table['n_pairs']} in all). Per-pair scores are not committed.", "",
          "## Rate of \"contradiction\" by kind of pair", "",
          "| pairs | n | " + " | ".join(_rule_head(r) for r in rules) + " |",
          "| --- | ---: | " + " | ".join("---:" for _ in rules) + " |"]
    for row in table["rows"]:
        L.append(f"| {row['label']} | {row['n']} | " + " | ".join(_fmt(row, k) for k in keys) + " |")
    m = table["method_rule"]
    L += ["", "The same update-conflict rows in pair ids, under the method's rule:", "",
          "| pairs | pair ids | \"contradiction\" |", "| --- | ---: | ---: |"]
    for row in table["rows"]:
        if row["key"].startswith("update_conflict") and row["pair_ids"]["n"]:
            L.append(f"| {row['label']} | {row['pair_ids']['n']} | {row['pair_ids']['k']} |")

    def agree_block(title: str, a: dict) -> None:
        L.extend(["", title, "",
                  "| rule | NLI yes, label yes | NLI yes, label no | NLI no, label yes | "
                  "NLI no, label no | agreement | Cohen's kappa |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
        for r in rules:
            c = a[r["key"]]
            ag = "—" if c["agreement"] is None else f"{100 * c['agreement']:.1f} %"
            ka = "undefined" if c["cohen_kappa"] is None else f"{c['cohen_kappa']:.3f}"
            L.append(f"| {_rule_head(r)} | {c['nli_yes_label_yes']} | {c['nli_yes_label_no']} | "
                     f"{c['nli_no_label_yes']} | {c['nli_no_label_no']} | {ag} | {ka} |")

    a = table["agreement_with_rule_strict"]
    agree_block(f"## Against the rule-derived `strict_conflict` ({a['n']} update conflicts)", a)
    h = table["human_labelled"]
    agree_block(f"## Against the authors' earlier `update_conflict` ({h['n']} human-labelled pairs)",
                h["agreement_with_update_conflict"])
    agree_block(f"## Against the authors' earlier `strict_conflict` ({h['n']} human-labelled pairs)",
                h["agreement_with_strict_conflict"])
    L += ["", "## Human-labelled pairs by stratum", "",
          "| the authors' earlier labels | n | " + " | ".join(_rule_head(r) for r in rules) + " |",
          "| --- | ---: | " + " | ".join("---:" for _ in rules) + " |"]
    for row in h["strata"]:
        L.append(f"| {row['label']} | {row['n']} | " + " | ".join(_fmt(row, k) for k in keys) + " |")
    L += ["", f"## Update conflicts by relation (method's rule, {_rule_head(rules[0])})", "",
          "| relation | group | strict by rule | n | \"contradiction\" |",
          "| --- | --- | --- | ---: | ---: |"]
    for row in table["update_conflicts_by_relation"]:
        L.append(f"| {row['relation'].replace('|', '…')} | {row['group']} | {row['strict_conflict']} | "
                 f"{row['n']} | {_fmt(row, m)} |")
    return "\n".join(L) + "\n"


def do_tabulate(rows: list[dict], out: pathlib.Path, stub: bool) -> dict:
    p = paths(out, stub)
    for need in ("record", "pairs"):
        if not p[need].exists():
            raise SystemExit(f"{p[need]} is missing; run `score{' --stub' if stub else ''}` first")
    record = json.loads(p["record"].read_text(encoding="utf-8"))
    if bool(record.get("stub")) != stub:
        raise SystemExit(f"{p['record'].name}: stub is {record.get('stub')!r}, expected {stub!r}")
    if record.get("selection_sha256") != selection_sha256(rows):
        raise SystemExit(f"{p['record'].name} was written for another selection; score again")
    recs = join_scores(rows, read_scores(p["pairs"]), "stub" if stub else "model")
    table = tabulate(recs, float(record["threshold"]), float(record["comparison_threshold"]))
    keep = ("stub", "scorer", "date_utc", "model_name", "model_revision", "dtype", "max_length",
            "batch", "device", "device_name", "is_paper_verifier", "selection_sha256", "code_path")
    table = {"what": "aggregate NLI rates; per-pair scores are not committed",
             **({"STUB_SCORER": True} if stub else {}),
             "run": {k: record.get(k) for k in keep},
             "preliminary_run": {"date": PRELIMINARY_DATE, "model": PRELIMINARY_MODEL,
                                 "note": "another model; not comparable"},
             **table}
    p["json"].write_text(json.dumps(table, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    p["md"].write_text(render_md(table, record), encoding="utf-8")
    return table


# ── command line ─────────────────────────────────────────────────────────────

SELECTION_JSON, SELECTION_MD = "SELECTION_SUMMARY.json", "SELECTION_SUMMARY.md"


def cmd_select(args) -> int:
    rows = select()
    s = selection_summary(rows)
    out = pathlib.Path(args.out_dir)
    committed = out / SELECTION_JSON
    if args.check:
        if not committed.exists():
            raise SystemExit(f"{committed} is missing; nothing to check against")
        want = json.loads(committed.read_text(encoding="utf-8"))["selection_sha256"]
        if want != s["selection_sha256"]:
            raise SystemExit(f"selection differs from {committed.name}: {s['selection_sha256']} "
                             f"against {want}. The inputs or the Python shuffle differ; do not score.")
        print(f"selection reproduces {committed.name}: {s['n_pairs']} pairs, sha256 {want[:16]}…")
        return 0
    out.mkdir(parents=True, exist_ok=True)
    committed.write_text(json.dumps(s, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    (out / SELECTION_MD).write_text(render_selection_md(s), encoding="utf-8")
    print(f"{s['n_pairs']} pairs, {s['by_kind']}; wrote {committed} and {out / SELECTION_MD}")
    return 0


def _checked_rows(out: pathlib.Path) -> list[dict]:
    rows = select()
    committed = out / SELECTION_JSON
    if committed.exists():
        want = json.loads(committed.read_text(encoding="utf-8"))["selection_sha256"]
        if want != selection_sha256(rows):
            raise SystemExit(f"selection differs from {committed.name}; do not score. "
                             f"Run `select --check` for the two hashes.")
    return rows


def cmd_score(args) -> int:
    out = pathlib.Path(args.out_dir)
    rows = _checked_rows(out)
    threshold = method_threshold() if args.threshold is None else float(args.threshold)
    if args.stub:
        nli = HashNLI()
        settings = {"model_name": None}
        print("   *** STUB RUN — scores are a hash of the text. No number here is data. ***")
    else:
        from hnav import config as _config  # noqa: PLC0415
        from hnav.core.read_gate import CrossEncoderNLI  # noqa: PLC0415
        cfg = _config.get_config()
        dev = cfg.nli_device if args.device is None else args.device
        if isinstance(dev, str) and dev.lstrip("-").isdigit():
            dev = int(dev)
        settings = {"model_name": args.model or cfg.nli_model,
                    "dtype": args.dtype or cfg.nli_dtype,
                    "batch": int(args.batch or cfg.nli_batch),
                    "max_length": int(args.max_length or cfg.nli_max_length)}
        nli = CrossEncoderNLI(model_name=settings["model_name"], device=dev, dtype=settings["dtype"],
                              batch=settings["batch"], max_length=settings["max_length"])
    rec = do_score(rows, nli, stub=args.stub, out=out, threshold=threshold, settings=settings,
                   recheck=args.recheck)
    p = paths(out, args.stub)
    print(f"scored {rec['n_pairs']} pairs ({rec['n_forward_passes']} forward passes); wrote "
          f"{p['pairs']} (not for git) and {p['record']}")
    if not args.stub and not rec["is_paper_verifier"]:
        print("   !! not the paper's verifier configuration; the table will say so")
    return 0


def cmd_tabulate(args) -> int:
    out = pathlib.Path(args.out_dir)
    table = do_tabulate(_checked_rows(out), out, args.stub)
    p = paths(out, args.stub)
    m = table["method_rule"]
    for row in table["rows"]:
        print(f"  {row['key']:<52} n={row['n']:<5} {m}: {row['k'][m]}")
    print(f"wrote {p['md']} and {p['json']}")
    return 0


def cmd_run(args) -> int:
    return cmd_score(args) or cmd_tabulate(args)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, scoring: bool) -> None:
        p.add_argument("--out-dir", default=str(OUT))
        if not scoring:
            return
        p.add_argument("--stub", action="store_true",
                       help="hash scorer instead of the model; writes *_STUB files only")
        p.add_argument("--device", default=None,
                       help="cuda:0, cpu, or a GPU index (default: HNAV_NLI_DEVICE, as the method)")
        p.add_argument("--model", default=None, help=f"default: HNAV_NLI_MODEL ({NLI_MODEL_DEFAULT})")
        p.add_argument("--dtype", default=None, choices=("float32", "float16", "bfloat16"))
        p.add_argument("--batch", type=int, default=None, help="default: HNAV_NLI_BATCH (16)")
        p.add_argument("--max-length", type=int, default=None,
                       help=f"default: HNAV_NLI_MAX_LENGTH ({NLI_MAX_LENGTH_DEFAULT})")
        p.add_argument("--threshold", type=float, default=None,
                       help="default: the frozen operating point in pipelines/hnav_geo/pipeline.json")
        p.add_argument("--recheck", type=int, default=64,
                       help="pairs rescored one input at a time to measure the effect of batching")

    p = sub.add_parser("select", help="write the selection counts, or --check them")
    common(p, False)
    p.add_argument("--check", action="store_true",
                   help="compare with the committed SELECTION_SUMMARY.json and write nothing")
    p.set_defaults(fn=cmd_select)
    p = sub.add_parser("score", help="score both directions of every pair")
    common(p, True)
    p.set_defaults(fn=cmd_score)
    p = sub.add_parser("tabulate", help="aggregate tables from the per-pair file")
    p.add_argument("--out-dir", default=str(OUT))
    p.add_argument("--stub", action="store_true", help="tabulate the stub run into *_STUB files")
    p.set_defaults(fn=cmd_tabulate)
    p = sub.add_parser("run", help="score, then tabulate")
    common(p, True)
    p.set_defaults(fn=cmd_run)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
