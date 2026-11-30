#!/usr/bin/env python3
"""Independent audit of the pair labels by two annotators: stage 5 of the annotation protocol.  [offline]

    python hnav/labeling/audit_validation.py build --rubric-en <file> --rubric-tr <file> [--dry-run]
    python hnav/labeling/audit_validation.py build-test-set --pairs <pairs.jsonl> --rubric-en <file> --rubric-tr <file> [--dry-run]
    python hnav/labeling/audit_validation.py score --sheet-a <filled.csv> [--sheet-b <filled.csv>]
    python hnav/labeling/audit_validation.py score --test-sheet-a <filled.csv> [--test-sheet-b <filled.csv>]
    python hnav/labeling/audit_validation.py score --sheet-a .. --sheet-b .. --test-sheet-a .. --test-sheet-b ..

The validation has two parts, each with its own sheet, page and key, so that
the first can be filled and scored before the second exists:

    main        ``build``: validation_sheet.csv, validation_label.html,
                validation_key.json; review ids V000, V001, ...
    test set    ``build-test-set``: validation_testset_sheet.csv,
                validation_testset_label.html, validation_testset_key.json;
                review ids T000, T001, ...

``build`` draws the sample of ``paper/PROTOCOL_ANNOTATION.md`` from the gold
dataset. It never reads the test set: its ids, order and build id are the same
whether or not the test-set part is built. Both annotators fill the same sheet,
each alone. One row is one distinct sentence pair:

    disputed        every sentence pair on which the model's update_conflict
                    differs from the released label (the rows of stage 4)
    core            pairs all sources call an update conflict
    lookalike       evaluation-set negatives at cosine >= 0.94, all sources "no"
    update_only     the released label and the model say yes, GPT-5 mini said no
    quarantined     GPT-5 mini said yes, the released label and the model say no

``build-test-set`` puts every pair of the new test set on a sheet of its own
(stratum ``test_set``), in an order that carries nothing about the pairs. Its
input is a JSONL file, one pair per line:

    {"id": "...", "fact_a": "...", "fact_b": "...", "constructed_update": true,
     "constructed_strict": true, "subset": "new"}

``id``, the two sentences and ``constructed_update`` are required;
``constructed_strict`` and ``subset`` are optional. The page is the same: the
same rubric check, the same two questions and three answers, timing, languages.

Outside ``disputed`` a sentence pair is eligible only if the model agrees with
the released label on every pair id that carries its text, and no human has
labelled it before. The page asks two questions, update_conflict and
strict_conflict, and records the seconds spent on each pair and the time the
pair was completed; both go into the exported file.

Each question takes one of three answers: ``yes``, ``no`` or ``unsure``. An
annotator who cannot tell (for example does not know whether one value contains
the other) answers ``unsure``, and a pair on which either annotator is unsure
about a field gets no human label on that field. strict_conflict is asked only
of update conflicts: after ``no`` on update_conflict the annotator answers
``no``, as before; after ``unsure`` the page does not ask it at all and stores
``unsure`` for it, and the sheet reader rejects a file that says otherwise.

``score`` gives Cohen's kappa between the annotators, each annotator's agreement
with every machine source, the number of agreement-stratum rows on which a
human contradicts the agreed label with an upper bound, whom the annotators
side with on the disputed rows, and the timing. Every one of these figures is
computed over the pairs answered yes/no by the annotator, or by both annotators,
that it concerns; the summary gives beside each the pairs used and the pairs
left out because of an ``unsure``, counts the unsure answers per annotator and
stratum, and lists their review ids.

``score`` takes the sheets of the main part (``--sheet-a``, ``--sheet-b``,
against ``--key``), of the test-set part (``--test-sheet-a``, ``--test-sheet-b``,
against ``--test-key``), or of both. Given both, it scores the two parts as one
set of rows, with the figures per stratum and overall; the annotators must then
be the same in both parts. The three cases write to different files
(VALIDATION_SUMMARY, VALIDATION_TESTSET_SUMMARY, VALIDATION_COMBINED_SUMMARY).

A later round is built with ``--seed``, ``--exclude-key <earlier key>`` (no sentence
pair of an earlier sheet is drawn again), ``--no-disputed`` and ``--quota``.

The page cannot be built from a rubric that is still a draft: ``build`` refuses
a rubric file that contains "DRAFT" or an open "[R" marker. Nothing here
changes the gold dataset.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import pathlib
import random
import statistics
import sys
from collections import Counter

REPO = pathlib.Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from hnav.labeling.agreement_stats import agreement, cohen_kappa, table2x2, wilson  # noqa: E402
from hnav.labeling.audit_compare_laya import read_jsonl  # noqa: E402
from hnav.labeling.audit_disagreement_review import text_key  # noqa: E402
from hnav.labeling.audit_human_pilot import I18N, PAGE_TEMPLATE, blind_rows, build_id  # noqa: E402
from hnav.labeling.audit_human_review import SHEET_COLS  # noqa: E402
from hnav.labeling.audit_strict_review import read_model  # noqa: E402

DIR = REPO / "stage0_results" / "conflict_pairs"
GOLD = DIR / "gold_conflict_dataset.jsonl.gz"
MODEL_LABELS = DIR / "model_annotation" / "MODEL_LABELS.csv"
PILOT_KEY = DIR / "human_pilot" / "pilot_key.json"
REVIEW_KEY = DIR / "disagreement_review" / "disagreement_key.json"
REVIEW_SHEET = DIR / "disagreement_review" / "disagreement_sheet.filled.csv"
OUT = DIR / "validation"
STEM = "validation_sheet"
SHEET = OUT / f"{STEM}.csv"
PAGE = OUT / "validation_label.html"
KEY = OUT / "validation_key.json"
TS_STEM = "validation_testset_sheet"
TS_SHEET = OUT / f"{TS_STEM}.csv"
TS_PAGE = OUT / "validation_testset_label.html"
TS_KEY = OUT / "validation_testset_key.json"
# part -> (sheet stem, page, key, review-id prefix)
PARTS = {"main": (STEM, PAGE.name, KEY.name, "V"), "test_set": (TS_STEM, TS_PAGE.name, TS_KEY.name, "T")}
SUMMARY_STEM = {"main": "VALIDATION_SUMMARY", "test_set": "VALIDATION_TESTSET_SUMMARY",
                "both": "VALIDATION_COMBINED_SUMMARY"}

SEED = 20261126
LABELS = ["update_conflict", "strict_conflict"]
TIMING = ["seconds", "answered_at"]
COLS = SHEET_COLS[:4] + LABELS + ["notes"] + TIMING
QUOTAS = {"core": 40, "lookalike": 40, "update_only": 15, "quarantined": 15}
TIER_OF = {"core": "core", "lookalike": "negative", "update_only": "update_only_fork",
           "quarantined": "discovered_unverified"}
LOOKALIKE_MIN_COS = 0.94
AGREEMENT_STRATA = list(QUOTAS)
FAST_SECONDS = 3.0


# ── the page: the pilot page plus per-pair timing ────────────────────────────

_PATCHES = [
    ("  var answers = {}, at = 0, lang = D.lang;\n",
     "  var answers = {}, at = 0, lang = D.lang, times = {}, shownAt = Date.now();\n"),
    ("  function save() { try { localStorage.setItem(storeKey, JSON.stringify(answers)); } catch (e) {} }\n",
     "  function save() { try { localStorage.setItem(storeKey, JSON.stringify(answers)); } catch (e) {} }\n"
     "  // Time on each pair: summed over visits while the tab is visible; the moment it was completed.\n"
     "  try { times = JSON.parse(localStorage.getItem(storeKey + \"-t\") || \"{}\") || {}; } catch (e) { times = {}; }\n"
     "  function trec(rid) { if (!times[rid]) { times[rid] = { s: 0, at: \"\" }; } return times[rid]; }\n"
     "  function saveT() { try { localStorage.setItem(storeKey + \"-t\", JSON.stringify(times)); } catch (e) {} }\n"
     "  function tick() {\n"
     "    var now = Date.now();\n"
     "    if (shownAt) { trec(rows[at].review_id).s += (now - shownAt) / 1000; }\n"
     "    shownAt = now;\n"
     "    saveT();\n"
     "  }\n"
     "  function stamp(rid) {\n"
     "    tick();\n"
     "    if (complete(rid) && !trec(rid).at) { trec(rid).at = new Date().toISOString(); saveT(); }\n"
     "  }\n"
     "  document.addEventListener(\"visibilitychange\", function () {\n"
     "    if (document.hidden) { tick(); shownAt = 0; } else { shownAt = Date.now(); }\n"
     "  });\n"
     "  window.addEventListener(\"beforeunload\", function () { if (shownAt) { tick(); } });\n"),
    ("          a[c] = o[0];\n          save();\n",
     "          // strict_conflict is not asked of a pair whose update_conflict is unsure\n"
     "          if (c === \"update_conflict\") {\n"
     "            if (o[0] === \"unsure\") { a.strict_conflict = \"unsure\"; }\n"
     "            else if (a[c] === \"unsure\") { delete a.strict_conflict; }\n"
     "          }\n"
     "          a[c] = o[0];\n          stamp(r.review_id);\n          save();\n"),
    # a third answer, "unsure"
    ("    return cols.every(function (c) { return a[c] === \"yes\" || a[c] === \"no\"; });\n",
     "    return cols.every(function (c) { return a[c] === \"yes\" || a[c] === \"no\" || a[c] === \"unsure\"; });\n"),
    ("      [[\"yes\", \"y\", L().yes], [\"no\", \"n\", L().no]].forEach(function (o) {\n",
     "      [[\"yes\", \"y\", L().yes], [\"no\", \"n\", L().no], [\"unsure\", \"u\", L().unsure]].forEach(function (o) {\n"),
    ("        b.setAttribute(\"aria-label\", c + \": \" + o[2]);\n",
     "        b.setAttribute(\"aria-label\", c + \": \" + o[2]);\n"
     "        if (c === \"strict_conflict\" && a.update_conflict === \"unsure\") { b.disabled = true; }\n"),
    (".yn button[aria-pressed=\"true\"].n{background:var(--no);border-color:var(--no);color:#fff}\n",
     ".yn button[aria-pressed=\"true\"].n{background:var(--no);border-color:var(--no);color:#fff}\n"
     ".yn button[aria-pressed=\"true\"].u{background:var(--muted);border-color:var(--muted);color:var(--on)}\n"
     ".yn button:disabled{opacity:.55;cursor:default}\n"),
    ("  function go(i) { at = Math.max(0, Math.min(rows.length - 1, i)); render(); window.scrollTo(0, 0); }\n",
     "  function go(i) { tick(); at = Math.max(0, Math.min(rows.length - 1, i)); render(); window.scrollTo(0, 0); }\n"),
    ("    var lines = [sheetCols.join(\",\")];\n",
     "    tick();\n    var lines = [sheetCols.join(\",\")];\n"),
    ("        if (c === \"review_id\" || c === \"subset\" || c === \"fact_a\" || c === \"fact_b\") { return cell(r[c]); }\n",
     "        if (c === \"review_id\" || c === \"subset\" || c === \"fact_a\" || c === \"fact_b\") { return cell(r[c]); }\n"
     "        if (c === \"seconds\") { return cell(times[r.review_id] ? Math.round(times[r.review_id].s * 10) / 10 : \"\"); }\n"
     "        if (c === \"answered_at\") { return cell(times[r.review_id] ? times[r.review_id].at : \"\"); }\n"),
]


def page_template() -> str:
    """The pilot page with timing added. Fails loudly if the pilot template has drifted."""
    t = PAGE_TEMPLATE
    for old, new in _PATCHES:
        if t.count(old) != 1:
            raise SystemExit(f"the pilot page template no longer contains exactly one {old.strip()[:60]!r}; "
                             f"update _PATCHES in audit_validation.py")
        t = t.replace(old, new)
    return t


def check_rubric(text: str, path: str) -> str:
    for mark in ("DRAFT", "[R"):
        if mark in text:
            raise SystemExit(f"{path}: the rubric still contains {mark!r}; the page is built only "
                             f"from an approved rubric")
    return text


def _i18n(rubric_en: str, rubric_tr: str) -> dict:
    out = copy.deepcopy(I18N)
    out["en"].update({
        "title": "Label validation: blind labelling",
        "sub": "Answer two questions for every pair. Do not check whether either sentence is true "
               "in the real world. Work alone; the page records the time spent on each pair. "
               "Answer \"Unsure\" only when you cannot tell, for example when you do not know "
               "whether one value contains the other; such a pair gets no human label.",
        "unsure": "Unsure",
        "rubric": rubric_en})
    out["en"]["short"] = {
        "update_conflict": "Same entity, same attribute, same conditions, and two different values "
                           "(not two names for one value, neither containing the other). Whether "
                           "both could be true does not matter here.",
        "strict_conflict": "Only if the answer above is yes: the two sentences cannot both be true "
                           "of this entity at the same time. If the answer above is no, answer no. "
                           "If the answer above is unsure, this question is not asked."}
    out["tr"].update({
        "title": "Etiket doğrulaması: kör etiketleme",
        "sub": "Her çift için iki soruyu yanıtlayın. Cümlelerin gerçek dünyada doğru olup "
               "olmadığını kontrol etmeyin. Tek başınıza çalışın; sayfa her çifte harcanan süreyi "
               "kaydeder. Yalnızca karar veremediğinizde, örneğin bir değerin diğerini kapsayıp "
               "kapsamadığını bilmediğinizde \"Emin değilim\" deyin; böyle bir çift insan etiketi "
               "almaz. Yanıtlar dosyaya İngilizce (yes/no/unsure) kaydedilir.",
        "unsure": "Emin değilim",
        "rubric": rubric_tr})
    out["tr"]["short"] = {
        "update_conflict": "Aynı varlık, aynı özellik, aynı koşullar ve iki farklı değer (aynı "
                           "değerin iki adı değil, biri diğerini kapsamıyor). İkisinin birlikte "
                           "doğru olabilmesi burada önemli değil.",
        "strict_conflict": "Yalnızca yukarıdaki yanıt evetse: iki cümle bu varlık için aynı anda "
                           "doğru olamaz. Yukarıdaki yanıt hayırsa hayır deyin. Yukarıdaki "
                           "yanıt \"emin değilim\" ise bu soru sorulmaz."}
    return out


def render_page(blind: list[dict], lang: str, rubric_en: str, rubric_tr: str, stem: str = STEM) -> str:
    i18n = _i18n(rubric_en, rubric_tr)
    data = {"build_id": build_id(blind), "rows": blind, "label_cols": LABELS, "sheet_cols": COLS,
            "lang": lang, "langs": sorted(i18n), "i18n": i18n}
    blob = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
    return page_template().replace("__STEM__", stem).replace("__DATA__", blob)


# ── selection ────────────────────────────────────────────────────────────────

def _sources(g: dict, m: dict | None) -> dict:
    j = g.get("judge") or {}
    return {"gold_update": bool(g["gold_update"]), "gold_strict": bool(g.get("gold_strict")),
            "judge_update": bool(j.get("update_conflict")), "judge_strict": bool(j.get("strict_conflict")),
            "parser_same_key": bool((g.get("parser") or {}).get("same_key")),
            "model_update": None if m is None else m["update"],
            "model_strict_first_guideline": None if m is None else m["strict"]}


def select(gold: list[dict], model: dict[str, dict], disputed: dict[str, dict],
           seen_pair_ids: set[str], seed: int = SEED,
           quotas: dict[str, int] | None = None) -> tuple[list[dict], dict]:
    """Rows of the validation sheet and, per stratum, how many were eligible and drawn.

    ``disputed`` holds the rows of the stage 4 key (review_id -> shown_pair_id
    and, if known, the first annotator's stage 4 answer). ``seen_pair_ids`` are
    pair ids a human has labelled before; their sentence pairs are not eligible
    for the agreement strata.
    """
    quotas = QUOTAS if quotas is None else quotas
    by_id = {g["pair_id"]: g for g in gold}
    by_text: dict[frozenset, list[dict]] = {}
    for g in gold:
        by_text.setdefault(text_key(g), []).append(g)
    seen_texts = {text_key(by_id[p]) for p in seen_pair_ids if p in by_id}

    rows, drawn = [], {}
    for rid in sorted(disputed):
        g = by_id[disputed[rid]["shown_pair_id"]]
        rows.append({"stratum": "disputed", "shown_pair_id": g["pair_id"], "subset": g["subset"],
                     "fact_a": g["fact_a"], "fact_b": g["fact_b"],
                     "pair_ids": sorted(x["pair_id"] for x in by_text[text_key(g)]),
                     "sources": _sources(g, model.get(g["pair_id"])),
                     "stage4": {"review_id": rid, "update_conflict": disputed[rid].get("update_conflict")}})
    drawn["disputed"] = {"eligible": len(disputed), "requested": len(disputed), "drawn": len(disputed)}
    seen_texts |= {text_key(by_id[r["shown_pair_id"]]) for r in rows}

    rng = random.Random(seed)
    for stratum in AGREEMENT_STRATA:
        tier, pool = TIER_OF[stratum], []
        for t, copies in by_text.items():
            if t in seen_texts or any(g["tier"] != tier for g in copies):
                continue
            if any(g["pair_id"] not in model
                   or model[g["pair_id"]]["update"] != bool(g["gold_update"]) for g in copies):
                continue
            ok = sorted((g for g in copies
                         if stratum != "lookalike"
                         or (g.get("in_eval_set") and g["cosine_similarity"] >= LOOKALIKE_MIN_COS)),
                        key=lambda g: g["pair_id"])
            if ok:
                pool.append((ok[0], copies))
        pool.sort(key=lambda x: x[0]["pair_id"])
        rng.shuffle(pool)
        k = min(quotas.get(stratum, 0), len(pool))
        for g, copies in pool[:k]:
            rows.append({"stratum": stratum, "shown_pair_id": g["pair_id"], "subset": g["subset"],
                         "fact_a": g["fact_a"], "fact_b": g["fact_b"],
                         "pair_ids": sorted(x["pair_id"] for x in copies),
                         "sources": _sources(g, model[g["pair_id"]]), "stage4": None})
        drawn[stratum] = {"eligible": len(pool), "requested": quotas.get(stratum, 0), "drawn": k}

    rows.sort(key=lambda r: (r["stratum"], r["shown_pair_id"]))
    rng.shuffle(rows)                               # review_id order carries no stratum
    for i, r in enumerate(rows):
        r["review_id"] = f"V{i:03d}"
    return rows, drawn


def select_test_set(pairs: list[dict], seed: int = SEED) -> tuple[list[dict], dict]:
    """Rows of the test-set sheet: every pair of the file, shuffled, numbered T000, T001, ..."""
    rows, ids, texts = [], set(), set()
    for n, x in enumerate(pairs, start=1):
        for field in ("id", "fact_a", "fact_b"):
            if not isinstance(x.get(field), str) or not x[field].strip():
                raise SystemExit(f"test-set pair {n}: {field!r} is missing or empty")
        if not isinstance(x.get("constructed_update"), bool):
            raise SystemExit(f"test-set pair {n} ({x['id']}): 'constructed_update' must be true or false")
        if x.get("constructed_strict") is not None and not isinstance(x["constructed_strict"], bool):
            raise SystemExit(f"test-set pair {n} ({x['id']}): 'constructed_strict' must be true, false or absent")
        text = frozenset((x["fact_a"], x["fact_b"]))
        if x["id"] in ids or text in texts:
            raise SystemExit(f"test-set pair {n} ({x['id']}): the id or the sentence pair occurs twice")
        ids.add(x["id"])
        texts.add(text)
        rows.append({"stratum": "test_set", "shown_pair_id": x["id"], "subset": x.get("subset", "new"),
                     "fact_a": x["fact_a"], "fact_b": x["fact_b"], "pair_ids": [x["id"]],
                     "sources": {"constructed_update": x["constructed_update"],
                                 "constructed_strict": x.get("constructed_strict")},
                     "stage4": None})
    rows.sort(key=lambda r: r["shown_pair_id"])
    random.Random(seed).shuffle(rows)
    for i, r in enumerate(rows):
        r["review_id"] = f"T{i:03d}"
    return rows, {"test_set": {"eligible": len(rows), "requested": len(rows), "drawn": len(rows)}}


# ── sheets ───────────────────────────────────────────────────────────────────

def write_sheet(path: pathlib.Path, rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in COLS})


ANSWERS = {"yes": True, "no": False, "unsure": None}


def read_sheet(path: pathlib.Path) -> dict[str, dict]:
    """review_id -> answers. A label is True (yes), False (no) or None (unsure)."""
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        missing = [c for c in COLS if c not in (reader.fieldnames or [])]
        if missing:
            raise SystemExit(f"{path}: missing columns {missing}")
        rows = {}
        for i, r in enumerate(reader, start=2):
            rid = (r.get("review_id") or "").strip()
            if not rid or rid in rows:
                raise SystemExit(f"{path}:{i}: empty or duplicate review_id {rid!r}")
            rec = {}
            for c in LABELS:
                v = (r.get(c) or "").strip().lower()
                if v not in ANSWERS:
                    raise SystemExit(f"{path}:{i}:{c}: expected yes/no/unsure, got {r.get(c)!r}")
                rec[c] = ANSWERS[v]
            if rec["update_conflict"] is None and rec["strict_conflict"] is not None:
                raise SystemExit(f"{path}:{i}:strict_conflict: update_conflict is unsure, so "
                                 f"strict_conflict is not asked and must be unsure too, got "
                                 f"{r.get('strict_conflict')!r}")
            s = (r.get("seconds") or "").strip()
            try:
                rec["seconds"] = float(s) if s else None
            except ValueError:
                raise SystemExit(f"{path}:{i}:seconds: not a number: {s!r}")
            rec["answered_at"] = (r.get("answered_at") or "").strip()
            rec["notes"] = (r.get("notes") or "").strip()
            rows[rid] = rec
    return rows


# ── build ────────────────────────────────────────────────────────────────────

def _write_part(part: str, rows: list[dict], drawn: dict, args) -> int:
    """Print the strata; unless it is a dry run, write the part's key, sheet and page."""
    stem, page, key, _ = PARTS[part]
    print(f"validation sample ({part.replace('_', ' ')} part): {len(rows)} sentence pairs")
    for s, d in drawn.items():
        note = "" if d["drawn"] == d["requested"] else "  <-- fewer than requested"
        print(f"  {s}: eligible {d['eligible']}, requested {d['requested']}, drawn {d['drawn']}{note}")
    if args.dry_run:
        print("dry run: nothing written")
        return 0

    texts = {}
    for name, p in (("en", args.rubric_en), ("tr", args.rubric_tr)):
        if not p:
            raise SystemExit("build needs --rubric-en and --rubric-tr (the approved rubric)")
        texts[name] = check_rubric(pathlib.Path(p).read_text(encoding="utf-8"), p)
    blind = blind_rows(rows)
    out = pathlib.Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / key).write_text(json.dumps({
        "what": "review_id -> sentence pair, stratum and machine labels; not opened by an "
                "annotator before both sheets are frozen",
        "part": part, "seed": args.seed, "build_id": build_id(blind), "n_rows": len(rows),
        "strata": drawn,
        "rows": {r["review_id"]: {k: r[k] for k in ("stratum", "shown_pair_id", "pair_ids",
                                                    "sources", "stage4")} for r in rows}},
        indent=1, ensure_ascii=False), encoding="utf-8")
    write_sheet(out / f"{stem}.csv", blind)
    (out / page).write_text(render_page(blind, args.lang, texts["en"], texts["tr"], stem),
                            encoding="utf-8")
    print(f"wrote {out / (stem + '.csv')}, {out / page}, {out / key}")
    return 0


def build(args) -> int:
    gold = list(read_jsonl(pathlib.Path(args.gold)))
    model = read_model(pathlib.Path(args.model_labels))
    seen = set()
    pk = pathlib.Path(args.pilot_key)
    if pk.exists():
        seen |= {v["pair_id"] for v in json.loads(pk.read_text(encoding="utf-8"))["rows"].values()}
    disputed = {}
    rk, rs = pathlib.Path(args.review_key), pathlib.Path(args.review_sheet)
    if rk.exists():
        stage4 = {}
        if rs.exists():
            with open(rs, newline="", encoding="utf-8") as f:
                stage4 = {r["review_id"]: (r.get("update_conflict") or "").strip().lower() == "yes"
                          for r in csv.DictReader(f)}
        for rid, v in json.loads(rk.read_text(encoding="utf-8"))["rows"].items():
            disputed[rid] = {"shown_pair_id": v["shown_pair_id"], "update_conflict": stage4.get(rid)}
            seen |= {p["pair_id"] for p in v["pairs"]}
    # A later round: pairs shown on an earlier validation sheet are not drawn again.
    for ek in args.exclude_key or []:
        for v in json.loads(pathlib.Path(ek).read_text(encoding="utf-8"))["rows"].values():
            seen |= set(v["pair_ids"])
    if args.no_disputed:            # their sentence pairs stay out of the agreement strata
        disputed = {}
    quotas = dict(QUOTAS)
    for q in args.quota or []:
        name, _, n = q.partition("=")
        if name not in quotas or not n.isdigit():
            raise SystemExit(f"--quota {q!r}: expected one of {sorted(quotas)} followed by =N")
        quotas[name] = int(n)
    rows, drawn = select(gold, model, disputed, seen, seed=args.seed, quotas=quotas)
    return _write_part("main", rows, drawn, args)


def build_test_set(args) -> int:
    rows, drawn = select_test_set(list(read_jsonl(pathlib.Path(args.pairs))), seed=args.seed)
    return _write_part("test_set", rows, drawn, args)


# ── score ────────────────────────────────────────────────────────────────────

def _rate(k: int, n: int) -> dict:
    return {"n": n, "k": k, "rate": (k / n) if n else None, "wilson95": list(wilson(k, n)) if n else None}


UPDATE_SOURCES = ["gold_update", "judge_update", "parser_same_key", "model_update", "constructed_update"]
STRICT_SOURCES = ["gold_strict", "judge_strict", "model_strict_first_guideline", "constructed_strict"]
UPD = "update_conflict"


def _used(n_rows: int, n_used: int) -> dict:
    """The denominator of a figure, spelled out: rows it could cover, rows used, rows left out."""
    return {"n": n_rows, "n_used": n_used, "n_excluded_unsure": n_rows - n_used}


def _against_sources(sheet: dict, key: dict, ids: list[str]) -> dict:
    """Agreement with each machine source over this annotator's yes/no answers."""
    out = {}
    for field, names in (("update_conflict", UPDATE_SOURCES), ("strict_conflict", STRICT_SOURCES)):
        for name in names:
            rows = [r for r in ids if key[r]["sources"].get(name) is not None]
            sel = [r for r in rows if sheet[r][field] is not None]
            if rows:
                out[f"{field} vs {name}"] = dict(
                    _rate(sum(sheet[r][field] == bool(key[r]["sources"][name]) for r in sel), len(sel)),
                    n_excluded_unsure=len(rows) - len(sel))
    return out


def _timing(sheet: dict, ids: list[str]) -> dict:
    s = [sheet[r]["seconds"] for r in ids if sheet[r]["seconds"] is not None]
    return {"rows_with_time": len(s), "median_seconds": statistics.median(s) if s else None,
            "total_minutes": round(sum(s) / 60, 1) if s else None,
            "rows_under_3_seconds": sum(x < FAST_SECONDS for x in s),
            "rows_without_completion_time": sum(not sheet[r]["answered_at"] for r in ids)}


def _unsure(sheets: dict[str, dict], key: dict, ids: list[str], strata: list[str]) -> dict:
    """Who answered ``unsure`` where: per field, per annotator, per stratum, with the review ids."""
    out = {"review_ids": sorted(r for r in ids
                                if any(sh[r][c] is None for sh in sheets.values() for c in LABELS)),
           "by_field": {}}
    for c in LABELS:
        per = {}
        for name, sh in sheets.items():
            u = [r for r in ids if sh[r][c] is None]
            per[name] = {"n": len(u),
                         "by_stratum": {s: sum(key[r]["stratum"] == s for r in u) for s in strata},
                         "review_ids": u}
            if c == "strict_conflict":      # not asked, as opposed to asked and answered unsure
                per[name]["of_which_update_unsure"] = sum(sh[r][UPD] is None for r in u)
        out["by_field"][c] = {"review_ids": sorted({r for a in per.values() for r in a["review_ids"]}),
                              "by_annotator": per}
    return out


def score_sheets(key: dict[str, dict], sheet_a: dict[str, dict],
                 sheet_b: dict[str, dict] | None = None) -> dict:
    """Every figure is over yes/no answers only; an ``unsure`` (None) leaves the pair out of it."""
    sheets = {"A": sheet_a} if sheet_b is None else {"A": sheet_a, "B": sheet_b}
    for name, sh in sheets.items():
        if set(sh) != set(key):
            extra, missing = sorted(set(sh) - set(key)), sorted(set(key) - set(sh))
            raise SystemExit(f"sheet {name}: review_ids differ from the key "
                             f"(extra {extra[:5]}, missing {missing[:5]})")
    ids = sorted(key)
    strata = sorted({key[r]["stratum"] for r in ids})
    rep: dict = {"n_rows": len(ids), "annotators": len(sheets),
                 "by_stratum_n": dict(Counter(key[r]["stratum"] for r in ids)),
                 "unsure": _unsure(sheets, key, ids, strata), "annotator": {}}

    agree_ids = [r for r in ids if key[r]["stratum"] in AGREEMENT_STRATA]
    disputed_ids = [r for r in ids if key[r]["stratum"] == "disputed"]
    for name, sh in sheets.items():
        agree_used = [r for r in agree_ids if sh[r][UPD] is not None]
        disputed_used = [r for r in disputed_ids if sh[r][UPD] is not None]
        contra = sorted(r for r in agree_used if sh[r][UPD] != key[r]["sources"]["gold_update"])
        with_gold = sum(sh[r][UPD] == key[r]["sources"]["gold_update"] for r in disputed_used)
        rep["annotator"][name] = {
            "update_yes": sum(sh[r][UPD] is True for r in ids),
            "update_unsure": sum(sh[r][UPD] is None for r in ids),
            "strict_yes": sum(sh[r]["strict_conflict"] is True for r in ids),
            "strict_unsure": sum(sh[r]["strict_conflict"] is None for r in ids),
            "strict_without_update": sorted(r for r in ids
                                            if sh[r]["strict_conflict"] is True and sh[r][UPD] is False),
            "against_sources": _against_sources(sh, key, ids),
            "agreement_strata": dict(_used(len(agree_ids), len(agree_used)),
                                     contradicts_agreed_label=contra,
                                     error_rate=_rate(len(contra), len(agree_used))),
            "disputed": dict(_used(len(disputed_ids), len(disputed_used)),
                             sides_with_released_label=with_gold,
                             sides_with_model=len(disputed_used) - with_gold),
            "timing": _timing(sh, ids)}

    if sheet_b is not None:
        def both(sel: list[str], c: str) -> list[str]:
            return [r for r in sel if sheet_a[r][c] is not None and sheet_b[r][c] is not None]

        by_group = [("all", ids)] + [(s, [r for r in ids if key[r]["stratum"] == s]) for s in strata]
        hh = {}
        for group, sel in by_group:
            hh[group] = {}
            for c in LABELS:
                used = both(sel, c)
                x, y = [sheet_a[r][c] for r in used], [sheet_b[r][c] for r in used]
                hh[group][c] = dict(
                    _used(len(sel), len(used)),
                    unsure={"A_only": sum(sheet_a[r][c] is None and sheet_b[r][c] is not None for r in sel),
                            "B_only": sum(sheet_a[r][c] is not None and sheet_b[r][c] is None for r in sel),
                            "both": sum(sheet_a[r][c] is None and sheet_b[r][c] is None for r in sel)},
                    agreement=agreement(x, y), kappa=cohen_kappa(x, y), table_A_B=table2x2(x, y))
        rep["human_human"] = hh
        # A pair has a human label on a field only where both annotators answered yes/no.
        rep["human_label"] = {}
        for c in LABELS:
            rep["human_label"][c] = {
                "none_because_unsure": sorted(set(ids) - set(both(ids, c))),
                "by_stratum": {g: dict(_used(len(sel), len(both(sel, c))),
                                       both_agree=sum(sheet_a[r][c] == sheet_b[r][c] for r in both(sel, c)))
                               for g, sel in by_group}}
        agree_used, disputed_used = both(agree_ids, UPD), both(disputed_ids, UPD)
        both_contra = sorted(r for r in agree_used
                             if sheet_a[r][UPD] == sheet_b[r][UPD] != key[r]["sources"]["gold_update"])
        same = [r for r in disputed_used if sheet_a[r][UPD] == sheet_b[r][UPD]]
        with_gold = sum(sheet_a[r][UPD] == key[r]["sources"]["gold_update"] for r in same)
        rep["both_annotators"] = {
            "agreement_strata_both_contradict": dict(
                _used(len(agree_ids), len(agree_used)), review_ids=both_contra,
                error_rate=_rate(len(both_contra), len(agree_used))),
            "disputed": dict(_used(len(disputed_ids), len(disputed_used)), annotators_agree=len(same),
                             sides_with_released_label=with_gold, sides_with_model=len(same) - with_gold)}
    return rep


def _f(x, nd=3):
    if x is None:
        return "—"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    if isinstance(x, (list, tuple)):
        return "[" + ", ".join(_f(v, nd) for v in x) + "]"
    return str(x)


def render_md(rep: dict) -> str:
    L = ["# Label validation by two annotators — summary", ""]
    if "parts" in rep:
        L.append("- parts scored: " + "; ".join(
            f"{name.replace('_', ' ')} ({v['n_rows']} pairs, build {v['build_id']})"
            for name, v in rep["parts"].items()))
    L.append(f"- sentence pairs: {rep['n_rows']} {rep['by_stratum_n']}; annotators: {rep['annotators']}")
    L.append("- Both annotators are authors. The gold dataset is unchanged.")
    L.append("- An annotator who cannot tell answers `unsure`. A pair has a human label on a field "
             "only where both annotators answered yes or no. Every figure below is over yes/no "
             "answers only: \"used\" is the number of pairs it rests on, \"excluded\" the number "
             "left out because of an `unsure`. Do not quote a κ or a rate without its \"used\".")
    L.append("")
    u = rep["unsure"]
    L.append("## Unsure answers")
    L.append("")
    strata = list(next(iter(u["by_field"][UPD]["by_annotator"].values()))["by_stratum"])
    L.append("| annotator | field | unsure | " + " | ".join(strata) + " |")
    L.append("| --- | --- | ---: | " + " | ".join("---:" for _ in strata) + " |")
    for c in LABELS:
        for name, a in u["by_field"][c]["by_annotator"].items():
            L.append(f"| {name} | {c} | {a['n']} | " + " | ".join(str(a["by_stratum"][s]) for s in strata) + " |")
    L.append("")
    for name, a in u["by_field"]["strict_conflict"]["by_annotator"].items():
        L.append(f"Annotator {name}: {a['of_which_update_unsure']} of the {a['n']} unsure strict_conflict "
                 f"answers are pairs whose update_conflict was unsure, where the question is not asked.")
    L.append(f"Pairs on which an annotator was unsure about either field ({len(u['review_ids'])}): "
             f"{', '.join(u['review_ids']) or 'none'}.")
    L.append("")
    if "human_human" in rep:
        L.append("## Agreement between the annotators")
        L.append("")
        L.append("Over the pairs both annotators answered yes or no on the field.")
        L.append("")
        L.append("| rows | field | pairs | used | excluded (unsure) | agreement | κ |")
        L.append("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
        for group, fields in rep["human_human"].items():
            for c, s in fields.items():
                L.append(f"| {group} | {c} | {s['n']} | {s['n_used']} | {s['n_excluded_unsure']} | "
                         f"{_f(s['agreement'])} | {_f(s['kappa'])} |")
        L.append("")
        for c in LABELS:
            h = rep["human_label"][c]["by_stratum"]["all"]
            L.append(f"Human label on {c}: possible on {h['n_used']} of {h['n']} pairs "
                     f"({h['n_excluded_unsure']} have none because of an unsure answer); the "
                     f"annotators agree on {h['both_agree']} of the {h['n_used']}.")
        b = rep["both_annotators"]
        e, d = b["agreement_strata_both_contradict"], b["disputed"]
        L.append(f"Rows on which all machine sources agreed and both annotators contradict them: "
                 f"{e['error_rate']['k']} of {e['n_used']} used ({e['n_excluded_unsure']} of {e['n']} "
                 f"excluded as unsure; Wilson 95 % {_f(e['error_rate']['wilson95'])}).")
        L.append(f"Disputed rows: {d['n_used']} of {d['n']} used ({d['n_excluded_unsure']} excluded as "
                 f"unsure); the annotators agree on {d['annotators_agree']} of them; there, "
                 f"{d['sides_with_released_label']} side with the released label and "
                 f"{d['sides_with_model']} with the model.")
        L.append("")
    for name, a in rep["annotator"].items():
        L.append(f"## Annotator {name}")
        L.append("")
        t, g, d = a["timing"], a["agreement_strata"], a["disputed"]
        L.append(f"- update_conflict yes on {a['update_yes']}, unsure on {a['update_unsure']}; "
                 f"strict_conflict yes on {a['strict_yes']}, unsure on {a['strict_unsure']}; "
                 f"strict without update on {len(a['strict_without_update'])} rows")
        L.append(f"- agreement strata: contradicts the agreed label on {g['error_rate']['k']} of "
                 f"{g['n_used']} used ({g['n_excluded_unsure']} of {g['n']} excluded as unsure; "
                 f"Wilson 95 % {_f(g['error_rate']['wilson95'])})")
        L.append(f"- disputed rows: {d['sides_with_released_label']} with the released label, "
                 f"{d['sides_with_model']} with the model, of {d['n_used']} used "
                 f"({d['n_excluded_unsure']} of {d['n']} excluded as unsure)")
        if t["rows_with_time"]:
            L.append(f"- time: median {_f(t['median_seconds'], 1)} s per pair over {t['rows_with_time']} "
                     f"rows, {_f(t['total_minutes'], 1)} min in all; {t['rows_under_3_seconds']} rows "
                     f"under 3 s; {t['rows_without_completion_time']} rows without a completion time")
        else:
            L.append("- time: the file holds answers only; no time per pair is recorded in it")
        L.append("")
        L.append("| comparison | used | agree | rate | Wilson 95 % | excluded (unsure) |")
        L.append("| --- | ---: | ---: | ---: | --- | ---: |")
        for k, s in a["against_sources"].items():
            L.append(f"| {k} | {s['n']} | {s['k']} | {_f(s['rate'])} | {_f(s['wilson95'])} | "
                     f"{s['n_excluded_unsure']} |")
        L.append("")
    return "\n".join(L)


def merge_parts(parts: dict[str, tuple[dict, dict, dict | None]]) -> tuple[dict, dict, dict | None]:
    """One key and one sheet per annotator from several parts, each (key rows, sheet A, sheet B or None).

    A part's sheets are checked against that part's key first, so a sheet filled
    for one part is never excused by rows of the other.
    """
    key: dict = {}
    sheet_a: dict = {}
    sheet_b: dict | None = {}
    two = {name: p[2] is not None for name, p in parts.items()}
    if len(set(two.values())) > 1:
        raise SystemExit(f"the parts do not have the same annotators (second sheet given: {two}); "
                         f"score them together only with the same annotators in each")
    for name, (rows, a, b) in parts.items():
        for who, sh in (("A", a), ("B", b)):
            if sh is not None and set(sh) != set(rows):
                extra, missing = sorted(set(sh) - set(rows)), sorted(set(rows) - set(sh))
                raise SystemExit(f"{name.replace('_', ' ')} part, sheet {who}: review_ids differ from "
                                 f"the key (extra {extra[:5]}, missing {missing[:5]})")
        clash = sorted(set(key) & set(rows))
        if clash:
            raise SystemExit(f"review ids occur in two parts: {clash[:5]}")
        key.update(rows)
        sheet_a.update(a)
        if b is None:
            sheet_b = None
        else:
            sheet_b.update(b)
    return key, sheet_a, sheet_b


def score(args) -> int:
    given = {"main": (args.key, args.sheet_a, args.sheet_b),
             "test_set": (args.test_key, args.test_sheet_a, args.test_sheet_b)}
    parts, info = {}, {}
    for name, (key_path, a, b) in given.items():
        if not a:
            if b:
                raise SystemExit(f"{name.replace('_', ' ')} part: a second sheet without a first")
            continue
        key_doc = json.loads(pathlib.Path(key_path).read_text(encoding="utf-8"))
        if key_doc.get("part", name) != name:
            raise SystemExit(f"{key_path} is the key of the {key_doc['part'].replace('_', ' ')} part, "
                             f"not of the {name.replace('_', ' ')} part")
        parts[name] = (key_doc["rows"], read_sheet(pathlib.Path(a)),
                       read_sheet(pathlib.Path(b)) if b else None)
        info[name] = {"build_id": key_doc.get("build_id"), "n_rows": len(key_doc["rows"])}
    if not parts:
        raise SystemExit("score needs --sheet-a (main part), --test-sheet-a (test-set part), or both")
    rep = score_sheets(*merge_parts(parts))
    which = "both" if len(parts) == 2 else next(iter(parts))
    rep["scored"], rep["parts"] = which, info
    if which != "both":
        rep["build_id"] = info[which]["build_id"]
    out_json = pathlib.Path(args.out_json or OUT / f"{SUMMARY_STEM[which]}.json")
    out_md = pathlib.Path(args.out_md or OUT / f"{SUMMARY_STEM[which]}.md")
    out_json.write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")
    out_md.write_text(render_md(rep), encoding="utf-8")
    print(f"scored {rep['n_rows']} sentence pairs ({' + '.join(p.replace('_', ' ') for p in parts)}), "
          f"{rep['annotators']} annotator(s); wrote {out_md}, {out_json}")
    return 0


# ── main ─────────────────────────────────────────────────────────────────────

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--gold", default=str(GOLD))
    b.add_argument("--model-labels", default=str(MODEL_LABELS))
    b.add_argument("--pilot-key", default=str(PILOT_KEY))
    b.add_argument("--review-key", default=str(REVIEW_KEY))
    b.add_argument("--review-sheet", default=str(REVIEW_SHEET))
    b.add_argument("--rubric-en", default=None)
    b.add_argument("--rubric-tr", default=None)
    b.add_argument("--out-dir", default=str(OUT))
    b.add_argument("--seed", type=int, default=SEED)
    b.add_argument("--lang", choices=sorted(I18N), default="en")
    b.add_argument("--dry-run", action="store_true", help="print the strata and write nothing")
    b.add_argument("--exclude-key", action="append", default=None,
                   help="key of an earlier validation sheet; its sentence pairs are not drawn again")
    b.add_argument("--no-disputed", action="store_true",
                   help="leave the stage 4 pairs off the sheet (a later round: both annotators know them)")
    b.add_argument("--quota", action="append", default=None, metavar="STRATUM=N",
                   help="change the number drawn from an agreement stratum")
    b.set_defaults(func=build)
    t = sub.add_parser("build-test-set", help="the test-set pairs on a sheet, page and key of their own")
    t.add_argument("--pairs", required=True, help="JSONL of test-set pairs (format in the module docstring)")
    t.add_argument("--rubric-en", default=None)
    t.add_argument("--rubric-tr", default=None)
    t.add_argument("--out-dir", default=str(OUT))
    t.add_argument("--seed", type=int, default=SEED)
    t.add_argument("--lang", choices=sorted(I18N), default="en")
    t.add_argument("--dry-run", action="store_true", help="print the count and write nothing")
    t.set_defaults(func=build_test_set)
    s = sub.add_parser("score")
    s.add_argument("--key", default=str(KEY), help="key of the main part")
    s.add_argument("--sheet-a", default=None, help="main part, first annotator")
    s.add_argument("--sheet-b", default=None, help="main part, second annotator")
    s.add_argument("--test-key", default=str(TS_KEY), help="key of the test-set part")
    s.add_argument("--test-sheet-a", default=None, help="test-set part, first annotator")
    s.add_argument("--test-sheet-b", default=None, help="test-set part, second annotator")
    s.add_argument("--out-json", default=None, help="default: VALIDATION[_TESTSET|_COMBINED]_SUMMARY.json")
    s.add_argument("--out-md", default=None)
    s.set_defaults(func=score)
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
