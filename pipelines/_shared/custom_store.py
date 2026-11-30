#!/usr/bin/env python3
"""Engine for running the benchmark's pipeline on a generated store.  [offline]

``runner.py`` runs the frozen arms on the benchmark's subsets and refuses
anything outside ``ALLOWED_SUBSETS``; that stays so. This module is the separate
path for a store made by ``hnav/labeling/genset`` and exported with
``export_benchmark_item.py``. It is entered from ``pipelines/dev_store/run.py``
(development stores) and from nowhere else yet.

What is the benchmark's and is used unchanged, by import, never transcribed
again: the chunker (``build_chunks``), the system message, the query template,
the ``Memory i:`` page layout (``build_user_prompt``), the generation cap of 10
tokens, the retrieval query extracted from the templated message, the scorer
(``substring_exact_match``), the top-k of 10, and the fact-level page edit
(``page_edit``). These are the objects ``hnav/stage1/detector_gap.py`` ran the
campaign's ``native`` arm with.

What is the store's: strata, the reference serial and harm come from the label
file through ``hnav/stage1/store_labels.py``, not from the template parser.

Arms
----
``native``         the retrieved page, untouched.
``native_repeat``  the same prompt, a second independent call: the A/A check.
``oracle_suppress``  optional. On each page, every record that a later record of
                   the same construction key supersedes is deleted through
                   ``page_edit``. The ceiling a perfect detector would reach.
deletion arms      optional, one per ``--deletion-plan NAME=FILE``. The file
                   lists serials a screen decided to delete (computed without
                   answers, elsewhere); they are deleted through ``page_edit``
                   and accounted for against the label file. This is where the
                   refitted screen's arm plugs in.

Stamping
--------
Every artifact carries ``kind``, ``data_class`` (``development`` or
``registered``), ``campaign_result: false`` and ``smoke``. A smoke run (stub
answers or the smoke embedder's pages) writes ``custom_store_run_SMOKE.json``
into a folder whose name ends in ``_SMOKE``. A store of the other data class is
refused before anything is read from it beyond its manifest fields.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import pathlib
import re
import subprocess
import sys

REPO = pathlib.Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from hnav.adapters.mab_adapter import (FACT_RE, explode_facts,           # noqa: E402
                                       fact_spans, page_edit)
from hnav.labeling.counterfactual import substring_exact_match              # noqa: E402
from hnav.labeling.genset.export_benchmark_item import (DATA_CLASSES,      # noqa: E402
                                                        ITEM_NAME)
from hnav.stage1 import store_labels as _labels                             # noqa: E402
from hnav.stage1.calibrate_read_policy import (GENERATION_MAX_TOKENS,      # noqa: E402
                                               QUERY_TEMPLATE,
                                               RETRIEVAL_EXTRACT,
                                               SYSTEM_MESSAGE,
                                               build_user_prompt)
from hnav.stage1.stale_suppression_probe import paired_cells                # noqa: E402

KIND = "custom_store_run"
PAGES_KIND = "custom_store_pages"
RUN_FILE = "custom_store_run.json"
RUN_FILE_SMOKE = "custom_store_run_SMOKE.json"
PAGES_FILE = "benchmark_pages.json"
PAGES_FILE_SMOKE = "benchmark_pages_SMOKE.json"
TOP_K = 10                       # the benchmark's retrieve_num for this dataset
CHUNK_SIZE = 4096                # the benchmark's chunk size
EXPECTED_CHUNKS = 9              # paper/PROTOCOL_TESTSET_DESIGN.md §3
BASE_ARMS = ("native", "native_repeat")
ORACLE_ARM = "oracle_suppress"
STAMPS = {
    "development": "DEVELOPMENT DATA. Not a campaign result and not the registered test set.",
    "registered": "REGISTERED TEST DATA. One shot; not a campaign result of the benchmark.",
}
SMOKE_STAMP = "SMOKE RUN. Stub answers or stub pages. The numbers mean nothing."


class Refused(RuntimeError):
    """A guard fired. Nothing was sent and nothing was written."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def model_tag(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model).strip("_")


def _git_head() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True,
                              text=True).stdout.strip()
    except OSError:
        return ""


# ── the store ────────────────────────────────────────────────────────────────
def load_store(store_dir: pathlib.Path | str, expected_class: str) -> dict:
    """The exported item and the label rows of one store, after the guards.

    Refused: a store of the other data class; an item that was not exported from
    the files now in the directory; a store whose chunk check was not verified.
    """
    if expected_class not in DATA_CLASSES:
        raise ValueError(f"expected_class={expected_class!r} not in {DATA_CLASSES}")
    store_dir = pathlib.Path(store_dir)
    item_path = store_dir / ITEM_NAME
    if not item_path.exists():
        raise Refused(f"{item_path} is missing. Export the store first:\n"
                      f"    python -m hnav.labeling.genset.export_benchmark_item "
                      f"--store-dir {store_dir}")
    item_bytes = item_path.read_bytes()
    items = json.loads(item_bytes.decode("utf-8"))
    if not isinstance(items, list) or len(items) != 1:
        raise Refused(f"{item_path} does not hold exactly one item")
    item = items[0]
    meta = item["metadata"]["genset"]
    if meta["data_class"] != expected_class:
        raise Refused(f"this entry point runs {expected_class} stores; {store_dir} is a "
                      f"{meta['data_class']} store (seed {meta['seed']}). "
                      + ("The registered test set is run once, through its own entry point."
                         if meta["data_class"] == "registered" else
                         "A development store is never run where the registered test set "
                         "is expected."))
    for name, want in meta["source_sha256"].items():
        path = store_dir / name
        if not path.exists() or sha256_bytes(path.read_bytes()) != want:
            raise Refused(f"{path} is not the file the item was exported from; "
                          "export the store again")
    if sha256_text(item["context"]) != meta["source_sha256"]["store.txt"]:
        raise Refused("the item's context is not the store text")
    rows = _labels.read_labels(store_dir / "labels.csv")
    records = _labels.question_records(meta["key_ids"], rows)
    if not (len(item["questions"]) == len(item["answers"]) == len(records)):
        raise Refused("questions, answers and keys of the item differ in number")
    for rec, truths in zip(records, item["answers"]):
        if truths != [rec["current_value"]]:
            raise Refused(f"question {rec['index']}: the item's answer is not the current "
                          "value of its key in the label file")
    texts = {int(n): t.strip() for n, t in FACT_RE.findall(item["context"])}
    return {"dir": store_dir, "item": item, "item_sha256": sha256_bytes(item_bytes),
            "meta": meta, "rows": rows, "records": records, "texts": texts,
            "data_class": meta["data_class"],
            "tag": f"{meta['store']}_seed{meta['seed']}"}


def chunk_store(store: dict, chunker=None) -> tuple[list[str], bool]:
    """``(chunks, used_fallback)`` from the benchmark's own chunker."""
    if chunker is None:
        from hnav.stage0.m2_retrieval_calibration import build_chunks  # lazy: nltk, tiktoken
        chunker = build_chunks
    return chunker(store["item"]["context"], CHUNK_SIZE)


def retrieval_queries(item: dict) -> list[str]:
    """What the benchmark's RAG system embeds as the query: the text after
    ``Now Answer the Question:`` in the templated message."""
    return [RETRIEVAL_EXTRACT.search(QUERY_TEMPLATE.format(question=q)).group(1)
            for q in item["questions"]]


# ── pages ────────────────────────────────────────────────────────────────────
def rank_pages(chunk_vecs, query_vecs, top_k: int = TOP_K) -> list[list[int]]:
    from hnav.deploy.refit_chunk_embeddings import rank_pages as _rank  # lazy: numpy stack
    return [[int(i) for i in page] for page in _rank(chunk_vecs, query_vecs, top_k)]


def encode_for_pages(chunks: list[str], queries: list[str], encoder: str):
    """``(chunk vectors, query vectors, description)``.

    ``benchmark``  the benchmark's own ``Qwen3Embedding4BEmbeddings``, through
                   the function that recorded the campaign's pages
                   (``refit_chunk_embeddings.benchmark_encode``). GPU.
    ``smoke``      ``HashEmbedder``. No semantics; the page order is arbitrary.
    """
    if encoder == "smoke":
        from hnav.core.embedding import HashEmbedder
        emb = HashEmbedder(dim=64)
        return emb.encode(chunks), emb.encode(queries), {"encoder": "HashEmbedder(64)"}
    if encoder == "benchmark":
        from hnav.deploy.refit_chunk_embeddings import benchmark_encode
        out = benchmark_encode({"store": {"chunks": chunks, "queries": queries}})
        vec = out["vectors"]["store"]
        return vec["chunks"], vec["queries"], {
            "encoder": "methods.embedding_retriever.Qwen3Embedding4BEmbeddings",
            "dtype": out["dtype"],
            "tokenizer_model_max_length": out["tokenizer_model_max_length"]}
    raise ValueError(f"encoder={encoder!r} is not 'benchmark' or 'smoke'")


def build_pages(store: dict, encoder: str, chunker=None, encode=None) -> dict:
    """The page of every question: top-k chunk indices in similarity-rank order."""
    chunks, fallback = chunk_store(store, chunker)
    if fallback:
        raise Refused("nltk/tiktoken (or the punkt data) are missing, so the chunks are not "
                      "the benchmark's; no page is recorded from a fallback chunker")
    queries = retrieval_queries(store["item"])
    chunk_vecs, query_vecs, how = (encode or encode_for_pages)(chunks, queries, encoder)
    return {"kind": PAGES_KIND, "smoke": encoder == "smoke", "encoder": how,
            "data_class": store["data_class"], "store": store["meta"]["store"],
            "seed": store["meta"]["seed"], "item_sha256": store["item_sha256"],
            "top_k": TOP_K, "chunk_size": CHUNK_SIZE, "n_chunks": len(chunks),
            "chunk_sha256": [sha256_text(c) for c in chunks],
            "generated_at_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
            "git_head": _git_head(),
            "pages": rank_pages(chunk_vecs, query_vecs, TOP_K)}


def check_pages(pages: dict, store: dict, chunks: list[str]) -> list[list[int]]:
    """The recorded pages, after checking they belong to this store and these chunks."""
    if pages.get("kind") != PAGES_KIND:
        raise Refused("the pages file is not a page record of this module")
    if pages["item_sha256"] != store["item_sha256"]:
        raise Refused("the pages were recorded for another export of the store")
    if pages["chunk_sha256"] != [sha256_text(c) for c in chunks]:
        raise Refused("the chunks differ from the ones the pages were recorded on")
    if len(pages["pages"]) != len(store["item"]["questions"]):
        raise Refused("the pages file does not hold one page per question")
    want = min(pages["top_k"], len(chunks))
    for i, page in enumerate(pages["pages"]):
        if len(page) != want or len(set(page)) != want \
                or not all(0 <= c < len(chunks) for c in page):
            raise Refused(f"page of question {i} is not {want} distinct chunk indices")
    return pages["pages"]


# ── deletions ────────────────────────────────────────────────────────────────
def read_deletion_plan(path: pathlib.Path | str, store: dict) -> list[int]:
    """Serials a screen decided to delete, from ``{"item_sha256": …, "delete_serials": […]}``.

    The plan must name the export it was computed on. It is a list of serials
    and nothing else: this module does not know how the screen chose them.
    """
    plan = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    if plan.get("item_sha256") != store["item_sha256"]:
        raise Refused(f"{path}: the deletion plan was computed on another export of the store")
    serials = sorted({int(s) for s in plan["delete_serials"]})
    known = {r.serial for r in store["rows"]}
    unknown = [s for s in serials if s not in known]
    if unknown:
        raise Refused(f"{path}: {len(unknown)} serial(s) are not in the store, first={unknown[0]}")
    return serials


def page_serials(page: list[str]) -> list[int]:
    """Serials that can be addressed on a page (the ones ``page_edit`` can find)."""
    return sorted(sp.serial for text in page for sp in fact_spans(text))


def arm_page(page: list[str], drop: list[int]) -> list[str]:
    if not drop:
        return list(page)
    return page_edit(page, drop_ids=[f"fact:{s}" for s in drop])[0]


# ── planning ─────────────────────────────────────────────────────────────────
def plan_run(store: dict, chunks: list[str], fallback: bool, pages: list[list[int]],
             oracle: bool = False, deletion_plans: dict[str, list[int]] | None = None,
             max_questions: int | None = None) -> dict:
    """Every prompt of the run, built before anything is sent."""
    deletion_plans = dict(deletion_plans or {})
    for name in deletion_plans:
        if name in BASE_ARMS or name == ORACLE_ARM or not re.fullmatch(r"[a-z][a-z0-9_]*", name):
            raise Refused(f"deletion arm name {name!r} is reserved or malformed")
    arms = list(BASE_ARMS) + ([ORACLE_ARM] if oracle else []) + sorted(deletion_plans)
    rows, item = store["rows"], store["item"]
    target_of = {rec["index"]: rec["target_serial"] for rec in store["records"]}
    questions = []
    for rec, question, truths, order in zip(store["records"], item["questions"],
                                            item["answers"], pages):
        if max_questions is not None and len(questions) >= max_questions:
            break
        page = [chunks[i] for i in order]
        present = page_serials(page)
        on_page = set(present)
        message = QUERY_TEMPLATE.format(question=question)
        q_arms = {}
        for arm in arms:
            if arm in BASE_ARMS:
                drop, not_on_page = [], []
            elif arm == ORACLE_ARM:
                drop, not_on_page = _labels.oracle_suppress_serials(rows, present), []
            else:
                drop = [s for s in deletion_plans[arm] if s in on_page]
                not_on_page = [s for s in deletion_plans[arm] if s not in on_page]
            edited = arm_page(page, drop)
            after = page_serials(edited)
            entry = {"prompt": build_user_prompt(edited, message),
                     "n_facts": len(after),
                     "edit_exact": after == [s for s in present if s not in set(drop)]
                     and len(edited) == len(page)}
            if arm not in BASE_ARMS:
                h = _labels.harm(rows, drop, present)
                entry.update({
                    "deleted_serials": drop, "n_named_not_on_page": len(not_on_page),
                    "target_deleted": target_of[rec["index"]] in set(drop),
                    "harm": {k: h[k] for k in ("n_deleted", "n_superseded", "n_harmful",
                                               "n_redundant", "n_other",
                                               "n_superseded_on_page", "n_superseded_missed")},
                    "harmed_keys": h["harmed_keys"], "erased_keys": h["erased_keys"]})
            q_arms[arm] = entry
        native = q_arms["native"]["prompt"]
        questions.append({
            "index": rec["index"], "question": question, "truths": truths,
            "key": rec["key"], "stratum": rec["stratum"],
            "target_serial": rec["target_serial"],
            "target_addressable": rec["target_serial"] in on_page,
            "target_on_page": rec["target_serial"] in on_page
            or any(store["texts"][rec["target_serial"]] in c for c in page),
            "superseded_values": rec["superseded_values"],
            "relation_id": rec["relation_id"], "seen": rec["seen"],
            "frame_condition": rec["frame_condition"],
            "page": [int(i) for i in order], "n_chunks_on_page": len(page),
            "n_facts_addressable": len(present),
            "arms": q_arms,
            "identical_to_native": {a: q_arms[a]["prompt"] == native for a in arms}})
    return {"arms": arms, "questions": questions, "n_chunks_total": len(chunks),
            "fallback_chunker": bool(fallback), "n_records": len(rows),
            # for reading a deletion arm: how many records the store holds that a later
            # version supersedes. A record whose serial the chunker left in the chunk
            # before it cannot be addressed, so a page can offer fewer.
            "n_superseded_in_store": len(_labels.superseded_serials(rows)),
            "strata_counts": {s: sum(q["stratum"] == s for q in questions)
                              for s in _labels.STRATA}}


def budget(plan: dict) -> dict:
    """Calls and prompt size, counted the way ``detector_gap.budget`` counts them:
    one call per distinct prompt, plus one uncached repeat per question."""
    prompts, chars = set(), 0
    for q in plan["questions"]:
        for arm in plan["arms"]:
            if arm == "native_repeat":
                continue
            t = q["arms"][arm]["prompt"]
            if t not in prompts:
                prompts.add(t)
                chars += len(t)
    repeats = sum(len(q["arms"]["native_repeat"]["prompt"]) for q in plan["questions"])
    n = len(prompts) + len(plan["questions"])
    return {"n_questions": len(plan["questions"]), "n_distinct_prompts": len(prompts),
            "n_aa_repeats": len(plan["questions"]), "n_calls": n,
            "approx_prompt_tokens": (chars + repeats) // 4,
            "approx_prompt_tokens_per_call": (chars + repeats) // 4 // n if n else None}


# ── answering ────────────────────────────────────────────────────────────────
_WORD = re.compile(r"[a-z]+")


def overlap_stub():
    """SMOKE ONLY. Returns the first fact on the page that shares the most words
    with the question, whole. It measures nothing about any model; it exists so
    that planning, caching, scoring and the A/A check run end to end."""
    def stub(prompt: str) -> str:
        memory = prompt.split("Pretend you are a knowledge management system")[0]
        m = RETRIEVAL_EXTRACT.search(prompt)
        want = set(_WORD.findall((m.group(1) if m else prompt).lower()))
        best, best_n = "no idea", 0
        for block in re.split(r"(?m)^Memory \d+:\n", memory):
            for _, text in explode_facts(block):
                n = len(want & set(_WORD.findall(text.lower())))
                if n > best_n:
                    best, best_n = text, n
        return best
    return stub


def chat_answer_fn(base_url: str, model: str, api_key: str, temperature: float):
    """The campaign's call, verbatim: system message, user prompt, the benchmark's cap."""
    from openai import OpenAI  # noqa: PLC0415  lazy: no network at import
    client = OpenAI(base_url=base_url, api_key=api_key)

    def answer(prompt: str) -> str:
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "system", "content": SYSTEM_MESSAGE},
                      {"role": "user", "content": prompt}],
            temperature=temperature, max_tokens=GENERATION_MAX_TOKENS)
        return resp.choices[0].message.content or ""
    return answer


def execute(plan: dict, answer_fn) -> dict:
    cache, per_question, n_calls = {}, [], 0
    for q in plan["questions"]:
        row = {k: q[k] for k in ("index", "question", "truths", "key", "stratum",
                                 "target_serial", "target_on_page", "target_addressable",
                                 "superseded_values",
                                 "relation_id", "seen", "frame_condition", "page",
                                 "n_chunks_on_page", "n_facts_addressable")}
        row["arms"] = {}
        for arm in plan["arms"]:
            spec = q["arms"][arm]
            prompt = spec["prompt"]
            if arm == "native_repeat":
                out = answer_fn(prompt)                  # deliberately uncached: A/A
                n_calls += 1
            else:
                if prompt not in cache:
                    cache[prompt] = answer_fn(prompt)
                    n_calls += 1
                out = cache[prompt]
            row["arms"][arm] = {
                "output": out, "correct": bool(substring_exact_match(out, q["truths"])),
                "prompt_chars": len(prompt), "prompt_sha": sha256_text(prompt)[:16],
                "identical_to_native": q["identical_to_native"][arm],
                **{k: v for k, v in spec.items() if k != "prompt"}}
        per_question.append(row)
    flags = {a: [r["arms"][a]["correct"] for r in per_question] for a in plan["arms"]}
    by_stratum = {}
    for s in _labels.STRATA:
        idx = [i for i, r in enumerate(per_question) if r["stratum"] == s]
        by_stratum[s] = {a: {"n": len(idx), "correct": sum(flags[a][i] for i in idx)}
                         for a in plan["arms"]}
    return {"arms": plan["arms"], "n_llm_calls": n_calls,
            "n_chunks_total": plan["n_chunks_total"],
            "n_chunks_on_page": sorted({r["n_chunks_on_page"] for r in per_question}),
            "fallback_chunker": plan["fallback_chunker"],
            "n_records": plan["n_records"], "strata_counts": plan["strata_counts"],
            "n_superseded_in_store": plan["n_superseded_in_store"],
            "by_stratum": by_stratum,
            "aa": paired_cells(flags["native"], flags["native_repeat"]),
            "aa_output_differs": sum(r["arms"]["native"]["output"]
                                     != r["arms"]["native_repeat"]["output"]
                                     for r in per_question),
            "paired_vs_native": {a: paired_cells(flags["native"], flags[a])
                                 for a in plan["arms"] if a != "native"},
            "per_question": per_question}


def run_checks(results: dict, expected_chunks: int = EXPECTED_CHUNKS) -> dict:
    """The checks that must pass before a number of this run is believed."""
    aa = results["aa"]
    pq = results["per_question"]
    edits = [r["arms"][a]["edit_exact"] for r in pq for a in results["arms"]]
    out = {
        "aa_discordance_zero": {
            "ok": aa["b_native_only"] + aa["c_arm_only"] == 0,
            "observed": {"native_only": aa["b_native_only"], "repeat_only": aa["c_arm_only"],
                         "outputs_differ": results["aa_output_differs"]}},
        "fallback_chunker_false": {"ok": results["fallback_chunker"] is False,
                                   "observed": results["fallback_chunker"]},
        "chunks_on_page": {
            "ok": results["n_chunks_total"] == expected_chunks
            and results["n_chunks_on_page"] == [expected_chunks],
            "observed": {"n_chunks_total": results["n_chunks_total"],
                         "n_chunks_on_page": results["n_chunks_on_page"],
                         "expected": expected_chunks}},
        "retrieval_complete": {
            "ok": results["n_chunks_on_page"] == [results["n_chunks_total"]],
            "observed": results["n_chunks_on_page"]},
        "reference_sentence_on_page": {
            "ok": all(r["target_on_page"] for r in pq),
            "observed": {"missing": sum(not r["target_on_page"] for r in pq),
                         "without_serial_in_chunk":
                             sum(not r["target_addressable"] for r in pq)}},
        "page_edits_exact": {"ok": all(edits), "observed": sum(not e for e in edits)},
    }
    out["all_ok"] = all(v["ok"] for v in out.values())
    return out


# ── entry point ──────────────────────────────────────────────────────────────
def pages_path(store: dict, smoke: bool) -> pathlib.Path:
    return store["dir"] / (PAGES_FILE_SMOKE if smoke else PAGES_FILE)


def _fail(message: str) -> int:
    print("REFUSED: " + message, file=sys.stderr)
    return 2


def main(data_class: str, results_root: pathlib.Path, argv=None, *, chunker=None,
         answer_fn=None) -> int:
    """``pages`` records the page of every question; ``run`` sends the arms.

    ``chunker`` and ``answer_fn`` are injection points for tests.
    """
    ap = argparse.ArgumentParser(
        description=f"Run the benchmark's pipeline on a {data_class} store.")
    sub = ap.add_subparsers(dest="command", required=True)
    pg = sub.add_parser("pages", help="record the retrieved page of every question")
    pg.add_argument("--store-dir", required=True)
    pg.add_argument("--smoke-embedder", action="store_true",
                    help=f"HashEmbedder; writes {PAGES_FILE_SMOKE}, usable by smoke runs only")
    rn = sub.add_parser("run", help="send the arms to the answering model")
    rn.add_argument("--store-dir", required=True)
    rn.add_argument("--llm-model", required=True)
    rn.add_argument("--llm-base-url", default="http://localhost:8003/v1")
    rn.add_argument("--pages", default=None, help="default: the store's recorded pages")
    rn.add_argument("--oracle", action="store_true",
                    help=f"add the {ORACLE_ARM} arm (construction keys from the label file)")
    rn.add_argument("--deletion-plan", action="append", default=[], metavar="NAME=FILE",
                    help="add a deletion arm from a file of serials; repeatable")
    rn.add_argument("--stub-llm", action="store_true",
                    help="deterministic stub instead of a model; smoke run")
    rn.add_argument("--smoke-pages", action="store_true",
                    help=f"use {PAGES_FILE_SMOKE}; smoke run")
    rn.add_argument("--dry-run", action="store_true",
                    help="print the call budget and the checks that can be made; send nothing")
    rn.add_argument("--expect-chunks", type=int, default=EXPECTED_CHUNKS)
    rn.add_argument("--max-questions", type=int, default=None,
                    help="smoke runs only")
    rn.add_argument("--tag", default=None, help="results folder name (default: model + date)")
    args = ap.parse_args(argv)

    # Read from the environment here, not from the process-wide cache: this is an
    # entry point, and the guard below must see the mode this call was made under.
    from hnav.config import from_env
    cfg = from_env()
    if cfg.mode == "live":
        return _fail("HNAV_MODE=live is refused; these arms are measurements")
    try:
        store = load_store(args.store_dir, data_class)
        if store["meta"]["chunk_check"]["status"] != "verified":
            raise Refused("the store was exported with its chunk check skipped; export it "
                          "again where nltk and tiktoken are installed")
        if args.command == "pages":
            payload = build_pages(store, "smoke" if args.smoke_embedder else "benchmark",
                                  chunker)
            out = pages_path(store, args.smoke_embedder)
            if out.exists():
                raise Refused(f"{out} exists; pages are recorded once per export")
            out.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
            print(json.dumps({"out": str(out), "smoke": payload["smoke"],
                              "n_chunks": payload["n_chunks"],
                              "n_pages": len(payload["pages"])}, indent=1))
            return 0

        smoke = bool(args.stub_llm or args.smoke_pages)
        if args.max_questions is not None and not smoke:
            raise Refused("--max-questions is for smoke runs; a measured run asks every question")
        chunks, fallback = chunk_store(store, chunker)
        if fallback:
            raise Refused("nltk/tiktoken (or the punkt data) are missing, so the chunks are "
                          "not the benchmark's")
        p_path = pathlib.Path(args.pages) if args.pages else pages_path(store, args.smoke_pages)
        if not p_path.exists():
            raise Refused(f"{p_path} is missing; record the pages first (the 'pages' command)")
        pages_payload = json.loads(p_path.read_text(encoding="utf-8"))
        if pages_payload.get("smoke") and not args.smoke_pages:
            raise Refused(f"{p_path} holds smoke pages; pass --smoke-pages (the run is then "
                          "a smoke run)")
        pages = check_pages(pages_payload, store, chunks)
        plans = {}
        for spec in args.deletion_plan:
            name, _, path = spec.partition("=")
            if not path:
                raise Refused(f"--deletion-plan {spec!r} is not NAME=FILE")
            plans[name] = read_deletion_plan(path, store)
        plan = plan_run(store, chunks, fallback, pages, oracle=args.oracle,
                        deletion_plans=plans, max_questions=args.max_questions)
    except (Refused, _labels.LabelError) as e:
        return _fail(str(e))

    bud = budget(plan)
    stamp = STAMPS[data_class] + (" " + SMOKE_STAMP if smoke else "")
    print(stamp)
    print(json.dumps({"store": store["tag"], "arms": plan["arms"], "budget": bud,
                      "n_chunks_total": plan["n_chunks_total"],
                      "strata_counts": plan["strata_counts"]}, indent=1))
    if args.dry_run:
        print("dry run complete: no call was sent and nothing was written")
        return 0

    tag = args.tag or f"{model_tag(args.llm_model)}_{_dt.date.today().isoformat()}"
    if smoke and not tag.endswith("_SMOKE"):
        tag += "_SMOKE"
    outdir = pathlib.Path(results_root) / store["tag"] / tag
    out = outdir / (RUN_FILE_SMOKE if smoke else RUN_FILE)
    if out.exists():
        return _fail(f"{out} exists. Use another --tag only for a run that is really new.")
    if answer_fn is None:
        answer_fn = overlap_stub() if args.stub_llm else chat_answer_fn(
            args.llm_base_url, args.llm_model, cfg.llm_api_key, cfg.llm_temperature)
    started = _dt.datetime.now(_dt.timezone.utc)
    results = execute(plan, answer_fn)
    finished = _dt.datetime.now(_dt.timezone.utc)
    artifact = {
        "kind": KIND, "data_class": data_class, "campaign_result": False, "stamp": stamp,
        "smoke": smoke, "stub_llm": bool(args.stub_llm), "smoke_pages": bool(args.smoke_pages),
        "store": {"dir": str(store["dir"]), "tag": store["tag"],
                  "store": store["meta"]["store"], "split": store["meta"]["split"],
                  "seed": store["meta"]["seed"], "item_sha256": store["item_sha256"],
                  "source_sha256": store["meta"]["source_sha256"],
                  "chunk_check": store["meta"]["chunk_check"],
                  "relation_value_type": store["meta"]["relation_value_type"],
                  "relation_value_class": store["meta"]["relation_value_class"]},
        "pages": {"file": str(p_path), "encoder": pages_payload["encoder"],
                  "smoke": pages_payload["smoke"], "top_k": pages_payload["top_k"]},
        "llm": {"model": args.llm_model, "base_url": args.llm_base_url,
                "temperature": cfg.llm_temperature, "max_tokens": GENERATION_MAX_TOKENS,
                "system_message_sha": sha256_text(SYSTEM_MESSAGE)[:16],
                "query_template_sha": sha256_text(QUERY_TEMPLATE)[:16],
                "scorer": "substring_exact_match"},
        "hnav_mode": cfg.mode, "git_head": _git_head(),
        "started_utc": started.isoformat(timespec="seconds"),
        "finished_utc": finished.isoformat(timespec="seconds"),
        "elapsed_s": (finished - started).total_seconds(),
        "budget": bud, "checks": run_checks(results, args.expect_chunks),
        "results": results,
    }
    outdir.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(artifact, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"written: {out}")
    for name, c in artifact["checks"].items():
        if name != "all_ok":
            print(f"  check {name}: {'ok' if c['ok'] else 'FAILED'}  {json.dumps(c['observed'])}")
    for s, arms in results["by_stratum"].items():
        print(f"  {s}: " + ", ".join(f"{a} {v['correct']}/{v['n']}" for a, v in arms.items()))
    return 0
