"""The run path for a generated store (``pipelines/_shared/custom_store.py``) and
its table (``pipelines/dev_store/analyse.py``).

No model is called. Answers come from scripted readers written here, whose
accuracy on every slice is known in closed form from the records the toy store
was written from; the pages come from ``HashEmbedder``. The smoke path (stub
answers, stub pages) is run end to end through the command line entry.
"""
from __future__ import annotations

import json
from collections import Counter

import numpy as np
import pytest

from hnav.core.embedding import HashEmbedder
from hnav.stage1 import store_labels as sl
from hnav.tests._genset_store import TOY, joiner, write_store
from pipelines._shared import custom_store as cs
from pipelines._shared import runner
from pipelines.dev_store import analyse as an

QUESTION_MARK = "Now Answer the Question: Based on the provided Knowledge Pool, "


@pytest.fixture(autouse=True)
def _mode_off(monkeypatch):
    monkeypatch.delenv("HNAV_MODE", raising=False)


@pytest.fixture()
def made(tmp_path):
    directory = tmp_path / "store"
    by_serial = write_store(directory)
    return directory, by_serial


def fake_encode(chunks, queries, encoder):
    emb = HashEmbedder(dim=64)
    return emb.encode(chunks), emb.encode(queries), {"encoder": "test"}


def ready(directory, dangling=False):
    """Store, chunks and (non-smoke) pages, as the ``run`` command prepares them."""
    chunker = joiner(dangling=dangling)
    store = cs.load_store(directory, "development")
    chunks, fallback = cs.chunk_store(store, chunker)
    pages = cs.build_pages(store, "benchmark", chunker, encode=fake_encode)
    return store, chunks, fallback, pages


def question_of(prompt: str) -> str:
    return prompt.split(QUESTION_MARK, 1)[1].rsplit(" \nAnswer:", 1)[0]


def keys_by_question(store, by_serial) -> dict:
    """question text -> the old / new / unique records of its key, from the records
    the store was written from."""
    out = {}
    for question, key in zip(store["item"]["questions"], store["meta"]["key_ids"]):
        out[question] = {r["role"]: r for r in by_serial.values() if r["key_id"] == key}
    return out


def stale_reader(store, by_serial):
    """Answers with the old value whenever the old sentence is on the page."""
    table = keys_by_question(store, by_serial)

    def answer(prompt):
        v = table[question_of(prompt)]
        if "unique" in v:
            return v["unique"]["value"]
        return v["old"]["value"] if v["old"]["text"] in prompt else v["new"]["value"]
    return answer


def sliced_reader(store, by_serial):
    """Same-frame keys: the old value. Different-frame keys: nothing useful for a seen
    relation, the right value for an unseen one. Unique keys: the right value."""
    table = keys_by_question(store, by_serial)

    def answer(prompt):
        v = table[question_of(prompt)]
        if "unique" in v:
            return v["unique"]["value"] + "."
        if v["new"]["frame_condition"] == "same":
            return "It is " + v["old"]["value"]
        return "no idea" if v["new"]["seen"] else v["new"]["value"]
    return answer


# ── the store and its guards ─────────────────────────────────────────────────
def test_load_store_reads_strata_from_the_label_file(made):
    directory, by_serial = made
    store = cs.load_store(directory, "development")
    assert store["data_class"] == "development" and store["tag"] == "test_seed314"
    new = {r["key_id"]: r for r in by_serial.values() if r["role"] == "new"}
    uniq = {r["key_id"]: r for r in by_serial.values() if r["role"] == "unique"}
    assert len(store["records"]) == 40
    for rec in store["records"]:
        r = new.get(rec["key"]) or uniq[rec["key"]]
        assert rec["stratum"] == ("conflicted" if rec["key"] in new else "unique")
        assert rec["target_serial"] == r["position"]
    assert store["texts"] == {s: r["text"] for s, r in by_serial.items()}


def test_a_store_of_the_other_data_class_is_refused_both_ways(made):
    directory, _ = made
    with pytest.raises(cs.Refused, match="development store"):
        cs.load_store(directory, "registered")
    # the same files, exported as a registered store would be
    p = directory / "benchmark_item.json"
    items = json.loads(p.read_text())
    items[0]["metadata"]["genset"].update(data_class="registered", seed=2026112601,
                                          registered_commit="abc1234")
    p.write_text(json.dumps(items))
    with pytest.raises(cs.Refused, match="registered store"):
        cs.load_store(directory, "development")
    with pytest.raises(ValueError):
        cs.load_store(directory, "campaign")
    assert runner.ALLOWED_SUBSETS == ("sh_6k", "sh_32k", "sh_64k")     # untouched


def test_files_changed_after_the_export_are_refused(made):
    directory, _ = made
    labels = directory / "labels.csv"
    original = labels.read_text()
    labels.write_text(original.replace(",old,", ",new,", 1))
    with pytest.raises(cs.Refused, match="labels.csv is not the file"):
        cs.load_store(directory, "development")
    labels.write_text(original)
    p = directory / "benchmark_item.json"
    items = json.loads(p.read_text())
    items[0]["answers"][0] = ["Something else"]
    p.write_text(json.dumps(items))
    with pytest.raises(cs.Refused, match="not the current value"):
        cs.load_store(directory, "development")
    p.unlink()
    with pytest.raises(cs.Refused, match="Export the store first"):
        cs.load_store(directory, "development")


# ── pages ────────────────────────────────────────────────────────────────────
def test_pages_are_the_cosine_ranking_of_the_retrieval_queries(made):
    directory, _ = made
    store, chunks, _, payload = ready(directory)
    assert len(chunks) == 9 and payload["n_chunks"] == 9 and payload["smoke"] is False
    queries = cs.retrieval_queries(store["item"])
    # the benchmark embeds what follows "Now Answer the Question:" in the message
    assert queries == [f"Based on the provided Knowledge Pool, {q} \nAnswer:"
                       for q in store["item"]["questions"]]
    emb = HashEmbedder(dim=64)
    sims = emb.encode(queries).astype(np.float64) @ emb.encode(chunks).astype(np.float64).T
    for page, row in zip(payload["pages"], sims):
        assert sorted(page) == list(range(9))                 # nine chunks, top-k ten: all
        assert all(row[a] >= row[b] for a, b in zip(page, page[1:]))
    assert len({tuple(p) for p in payload["pages"]}) > 1      # the order depends on the query
    assert cs.check_pages(payload, store, chunks) == payload["pages"]


def test_pages_recorded_for_other_chunks_or_another_export_are_refused(made):
    directory, _ = made
    store, chunks, _, payload = ready(directory)
    with pytest.raises(cs.Refused, match="chunks differ"):
        cs.check_pages(payload, store, joiner(per=20)(store["item"]["context"], 0)[0])
    with pytest.raises(cs.Refused, match="another export"):
        cs.check_pages({**payload, "item_sha256": "0" * 64}, store, chunks)
    with pytest.raises(cs.Refused, match="one page per question"):
        cs.check_pages({**payload, "pages": payload["pages"][:-1]}, store, chunks)
    bad = [list(p) for p in payload["pages"]]
    bad[3][0] = bad[3][1]
    with pytest.raises(cs.Refused, match="question 3"):
        cs.check_pages({**payload, "pages": bad}, store, chunks)
    from hnav.tests._genset_store import fallback_chunker
    with pytest.raises(cs.Refused, match="fallback"):
        cs.build_pages(store, "smoke", fallback_chunker)
    assert cs.build_pages(store, "smoke", joiner())["smoke"] is True


# ── prompts ──────────────────────────────────────────────────────────────────
def test_native_prompt_is_the_benchmark_layout_of_the_retrieved_page(made):
    directory, by_serial = made
    store, chunks, fallback, payload = ready(directory)
    plan = cs.plan_run(store, chunks, fallback, payload["pages"])
    assert plan["arms"] == ["native", "native_repeat"]
    assert plan["strata_counts"] == {"conflicted": 30, "unique": 10}
    for q, page in zip(plan["questions"], payload["pages"]):
        prompt = q["arms"]["native"]["prompt"]
        memory = "\n".join(f"Memory {i + 1}:\n{chunks[c]}" for i, c in enumerate(page))
        assert prompt.startswith(memory + "\nPretend you are a knowledge management system.")
        assert prompt.endswith(f"{QUESTION_MARK}{q['question']} \nAnswer:")
        assert q["arms"]["native_repeat"]["prompt"] == prompt
        assert q["arms"]["native"]["n_facts"] == 112 and q["target_on_page"]
        for serial, r in by_serial.items():
            assert prompt.count(r["text"]) == 1 and f"{serial}. {r['text']}" in prompt
    b = cs.budget(plan)
    assert (b["n_questions"], b["n_distinct_prompts"], b["n_calls"]) == (40, 40, 80)
    assert b["approx_prompt_tokens"] == 2 * sum(
        len(q["arms"]["native"]["prompt"]) for q in plan["questions"]) // 4


def test_the_call_is_the_campaigns_call():
    """System message, cap and temperature reach the client as the benchmark sets them."""
    import sys
    import types
    sent = {}

    class _Completions:
        def create(self, **kw):
            sent.update(kw)
            msg = types.SimpleNamespace(content="Oslo")
            return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])

    class OpenAI:
        def __init__(self, base_url, api_key):
            sent["base_url"] = base_url
            self.chat = types.SimpleNamespace(completions=_Completions())

    had = sys.modules.get("openai")
    sys.modules["openai"] = types.SimpleNamespace(OpenAI=OpenAI)
    try:
        fn = cs.chat_answer_fn("http://x/v1", "some/model", "EMPTY", 0.0)
        assert fn("PROMPT") == "Oslo"
    finally:
        if had is None:
            del sys.modules["openai"]
        else:
            sys.modules["openai"] = had
    assert sent["max_tokens"] == 10 and sent["temperature"] == 0.0
    assert sent["model"] == "some/model" and sent["base_url"] == "http://x/v1"
    assert sent["messages"] == [
        {"role": "system", "content": "You are a helpful assistant that can read the context "
                                      "and memorize it for future retrieval."},
        {"role": "user", "content": "PROMPT"}]


# ── execution, A/A, checks ───────────────────────────────────────────────────
def test_execution_scores_and_counts_against_a_scripted_reader(made):
    directory, by_serial = made
    store, chunks, fallback, payload = ready(directory)
    plan = cs.plan_run(store, chunks, fallback, payload["pages"])
    calls = []
    reader = stale_reader(store, by_serial)

    def counted(prompt):
        calls.append(prompt)
        return reader(prompt)

    res = cs.execute(plan, counted)
    assert res["n_llm_calls"] == len(calls) == 80
    assert Counter(calls) == Counter({q["arms"]["native"]["prompt"]: 2
                                      for q in plan["questions"]})
    # a reader that takes the old value: every conflicted question wrong, every unique right
    assert res["by_stratum"]["conflicted"]["native"] == {"n": 30, "correct": 0}
    assert res["by_stratum"]["unique"]["native"] == {"n": 10, "correct": 10}
    assert res["by_stratum"]["conflicted"]["native_repeat"] == {"n": 30, "correct": 0}
    assert (res["aa"]["b_native_only"], res["aa"]["c_arm_only"]) == (0, 0)
    assert res["aa_output_differs"] == 0
    checks = cs.run_checks(res)
    assert checks["all_ok"] and all(v["ok"] for k, v in checks.items() if k != "all_ok")
    assert checks["chunks_on_page"]["observed"] == {
        "n_chunks_total": 9, "n_chunks_on_page": [9], "expected": 9}


def test_checks_fail_on_a_reader_that_is_not_repeatable_and_on_the_wrong_page(made):
    directory, by_serial = made
    store, chunks, fallback, payload = ready(directory)
    plan = cs.plan_run(store, chunks, fallback, payload["pages"])
    reader = stale_reader(store, by_serial)
    seen = Counter()

    def flaky(prompt):                      # right the first time, silent the second
        seen[prompt] += 1
        key = keys_by_question(store, by_serial)[question_of(prompt)]
        if "unique" in key and seen[prompt] == 2:
            return ""
        return reader(prompt)

    res = cs.execute(plan, flaky)
    assert res["aa"]["b_native_only"] == 10 and res["aa_output_differs"] == 10
    checks = cs.run_checks(res)
    assert not checks["aa_discordance_zero"]["ok"] and not checks["all_ok"]

    good = cs.execute(plan, reader)
    assert not cs.run_checks(good, expected_chunks=8)["chunks_on_page"]["ok"]
    assert not cs.run_checks({**good, "fallback_chunker": True})["fallback_chunker_false"]["ok"]
    short = [p[:5] for p in payload["pages"]]            # a page that is not the whole store
    partial = cs.execute(cs.plan_run(store, chunks, fallback, short), reader)
    c = cs.run_checks(partial)
    assert not c["retrieval_complete"]["ok"] and not c["chunks_on_page"]["ok"]
    assert not c["reference_sentence_on_page"]["ok"]


def test_a_record_that_lost_its_serial_at_a_boundary_is_still_on_the_page(tmp_path):
    directory = tmp_path / "store"
    by_serial = write_store(directory, chunker=joiner(dangling=True))
    store, chunks, fallback, payload = ready(directory, dangling=True)
    assert store["meta"]["chunk_check"]["detached_serials"] == [12, 25, 38, 51, 64, 77, 90, 103]
    plan = cs.plan_run(store, chunks, fallback, payload["pages"])
    assert {q["n_facts_addressable"] for q in plan["questions"]} == {104}
    # the oracle can delete only what it can address: an old version without a serial
    # stays, and so does the old version of a key whose new version has none
    plan_o = cs.plan_run(store, chunks, fallback, payload["pages"], oracle=True)
    lost = {12, 25, 38, 51, 64, 77, 90, 103}
    olds = {r["position"]: r for r in by_serial.values() if r["role"] == "old"}
    news = {r["key_id"]: r["position"] for r in by_serial.values() if r["role"] == "new"}
    reachable = sorted(s for s, r in olds.items()
                       if s not in lost and news[r["key_id"]] not in lost)
    assert plan_o["n_superseded_in_store"] == 30
    for q in plan_o["questions"]:
        assert q["arms"]["oracle_suppress"]["deleted_serials"] == reachable
        assert q["arms"]["oracle_suppress"]["edit_exact"]
    detached_targets = [q for q in plan["questions"] if not q["target_addressable"]]
    assert {q["target_serial"] for q in detached_targets} <= {12, 25, 38, 51, 64, 77, 90, 103}
    assert all(q["target_on_page"] for q in plan["questions"])
    for r in by_serial.values():
        assert plan["questions"][0]["arms"]["native"]["prompt"].count(r["text"]) == 1


# ── deletion arms ────────────────────────────────────────────────────────────
def test_oracle_arm_deletes_the_old_versions_through_the_page_edit(made):
    directory, by_serial = made
    store, chunks, fallback, payload = ready(directory)
    plan = cs.plan_run(store, chunks, fallback, payload["pages"], oracle=True)
    assert plan["arms"] == ["native", "native_repeat", "oracle_suppress"]
    olds = sorted(s for s, r in by_serial.items() if r["role"] == "old")
    for q in plan["questions"]:
        arm = q["arms"]["oracle_suppress"]
        assert arm["deleted_serials"] == olds and arm["n_facts"] == 112 - 30
        assert arm["edit_exact"] and not arm["target_deleted"]
        assert arm["harm"] == {"n_deleted": 30, "n_superseded": 30, "n_harmful": 0,
                               "n_redundant": 0, "n_other": 0, "n_superseded_on_page": 30,
                               "n_superseded_missed": 0}
        for s, r in by_serial.items():
            assert arm["prompt"].count(r["text"]) == (0 if r["role"] == "old" else 1)
        assert len(arm["prompt"]) < len(q["arms"]["native"]["prompt"])
        assert arm["prompt"].count("Memory ") == 9
    res = cs.execute(plan, stale_reader(store, by_serial))
    assert res["n_llm_calls"] == 120
    assert res["by_stratum"]["conflicted"]["native"]["correct"] == 0
    assert res["by_stratum"]["conflicted"]["oracle_suppress"] == {"n": 30, "correct": 30}
    assert res["by_stratum"]["unique"]["oracle_suppress"] == {"n": 10, "correct": 10}
    assert res["paired_vs_native"]["oracle_suppress"]["net"] == 30
    assert cs.run_checks(res)["all_ok"]


def test_a_deletion_plan_is_applied_and_its_harm_is_counted(made, tmp_path):
    directory, by_serial = made
    store, chunks, fallback, payload = ready(directory)
    new = next(r for r in by_serial.values() if r["role"] == "new")
    old = next(r for r in by_serial.values() if r["role"] == "old"
               and r["key_id"] != new["key_id"])
    look = next(r for r in by_serial.values() if r["role"] == "lookalike")
    plan_file = tmp_path / "plan.json"
    plan_file.write_text(json.dumps({
        "item_sha256": store["item_sha256"],
        "delete_serials": [new["position"], old["position"], look["position"]]}))
    serials = cs.read_deletion_plan(plan_file, store)
    assert serials == sorted([new["position"], old["position"], look["position"]])
    plan = cs.plan_run(store, chunks, fallback, payload["pages"],
                       deletion_plans={"screen_v2": serials})
    assert plan["arms"] == ["native", "native_repeat", "screen_v2"]
    hit = [q for q in plan["questions"] if q["key"] == new["key_id"]]
    assert len(hit) == 1
    for q in plan["questions"]:
        arm = q["arms"]["screen_v2"]
        assert arm["harm"]["n_harmful"] == 2 and arm["harm"]["n_superseded"] == 1
        assert arm["harm"]["n_superseded_missed"] == 29
        assert arm["harmed_keys"] == sorted([new["key_id"], look["key_id"]])
        assert arm["erased_keys"] == [look["key_id"]]
        assert arm["target_deleted"] is (q is hit[0]) and arm["n_facts"] == 109
        assert new["text"] not in arm["prompt"] and look["text"] not in arm["prompt"]
    res = cs.execute(plan, stale_reader(store, by_serial))
    # the key that lost its old version is now answered; nothing else changes for this reader
    assert res["by_stratum"]["conflicted"]["screen_v2"]["correct"] == 1

    plan_file.write_text(json.dumps({"item_sha256": "0" * 64, "delete_serials": [1]}))
    with pytest.raises(cs.Refused, match="another export"):
        cs.read_deletion_plan(plan_file, store)
    plan_file.write_text(json.dumps({"item_sha256": store["item_sha256"],
                                     "delete_serials": [5000]}))
    with pytest.raises(cs.Refused, match="not in the store"):
        cs.read_deletion_plan(plan_file, store)
    for name in ("native", "oracle_suppress", "Bad-Name"):
        with pytest.raises(cs.Refused, match="reserved or malformed"):
            cs.plan_run(store, chunks, fallback, payload["pages"], deletion_plans={name: [1]})


# ── the command line, smoke ──────────────────────────────────────────────────
def test_smoke_run_end_to_end_is_marked_everywhere(made, tmp_path, capsys):
    directory, _ = made
    results = tmp_path / "results"
    base = ["--store-dir", str(directory)]
    assert cs.main("development", results, ["pages", *base, "--smoke-embedder"],
                   chunker=joiner()) == 0
    assert (directory / cs.PAGES_FILE_SMOKE).exists() and not (directory / cs.PAGES_FILE).exists()
    assert cs.main("development", results, ["pages", *base, "--smoke-embedder"],
                   chunker=joiner()) == 2                    # recorded once

    run = ["run", *base, "--llm-model", "stub/model", "--tag", "plumbing"]
    # no real pages exist, and smoke pages are not picked up silently
    assert cs.main("development", results, run + ["--stub-llm"], chunker=joiner()) == 2
    assert cs.main("development", results,
                   run + ["--stub-llm", "--pages", str(directory / cs.PAGES_FILE_SMOKE)],
                   chunker=joiner()) == 2
    assert cs.main("development", results, run + ["--max-questions", "3"],
                   chunker=joiner()) == 2
    assert not results.exists()
    assert cs.main("development", results, run + ["--stub-llm", "--smoke-pages", "--dry-run"],
                   chunker=joiner()) == 0
    assert not results.exists()                              # a dry run writes nothing
    capsys.readouterr()
    assert cs.main("development", results, run + ["--stub-llm", "--smoke-pages", "--oracle"],
                   chunker=joiner()) == 0
    printed = capsys.readouterr().out
    assert cs.SMOKE_STAMP in printed and "DEVELOPMENT DATA" in printed
    out = results / "test_seed314" / "plumbing_SMOKE" / cs.RUN_FILE_SMOKE
    assert [p.name for p in out.parent.iterdir()] == [cs.RUN_FILE_SMOKE]
    art = json.loads(out.read_text())
    assert (art["kind"], art["data_class"], art["campaign_result"], art["smoke"]) == \
        ("custom_store_run", "development", False, True)
    assert art["stub_llm"] and art["smoke_pages"] and art["pages"]["smoke"]
    assert art["hnav_mode"] == "off" and art["llm"]["max_tokens"] == 10
    assert art["results"]["arms"] == ["native", "native_repeat", "oracle_suppress"]
    assert art["results"]["n_llm_calls"] == art["budget"]["n_calls"] == 120
    assert art["checks"]["aa_discordance_zero"]["ok"]        # the stub is deterministic
    # every recorded score is the score of the recorded output
    from hnav.labeling.counterfactual import substring_exact_match
    for q in art["results"]["per_question"]:
        for a in q["arms"].values():
            assert a["correct"] is bool(substring_exact_match(a["output"], q["truths"]))
            assert "prompt" not in a
    # one shot per tag
    assert cs.main("development", results, run + ["--stub-llm", "--smoke-pages", "--oracle"],
                   chunker=joiner()) == 2

    # the table refuses it, and marks every line when asked to print it anyway
    assert an.main([str(out)]) == 2
    assert "smoke run" in capsys.readouterr().err
    assert an.main([str(out), "--allow-smoke"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines and all(line.startswith(an.SMOKE_MARK) for line in lines if line)
    assert any("VERDICT: SMOKE RUN" in line for line in lines)
    assert an.main([str(out), "--allow-smoke", "--json", str(tmp_path / "t.json")]) == 2
    assert not (tmp_path / "t.json").exists()
    # a smoke file is recognised even with its flags edited away
    art.update(smoke=False, stub_llm=False, smoke_pages=False)
    art["pages"]["smoke"] = False
    out.write_text(json.dumps(art))
    with pytest.raises(cs.Refused, match="smoke run"):
        an.load_run(out)


def test_dev_entry_refuses_a_registered_store_and_live_mode(made, tmp_path, monkeypatch, capsys):
    directory, _ = made
    results = tmp_path / "results"
    monkeypatch.setenv("HNAV_MODE", "live")
    assert cs.main("development", results, ["pages", "--store-dir", str(directory),
                                            "--smoke-embedder"], chunker=joiner()) == 2
    assert "HNAV_MODE=live" in capsys.readouterr().err
    monkeypatch.delenv("HNAV_MODE")
    p = directory / "benchmark_item.json"
    items = json.loads(p.read_text())
    items[0]["metadata"]["genset"].update(data_class="registered")
    p.write_text(json.dumps(items))
    assert cs.main("development", results, ["pages", "--store-dir", str(directory),
                                            "--smoke-embedder"], chunker=joiner()) == 2
    assert "registered store" in capsys.readouterr().err
    assert not (directory / cs.PAGES_FILE_SMOKE).exists() and not results.exists()
    import pipelines.dev_store.run as entry
    assert entry.DATA_CLASS == "development"
    assert entry.RESULTS.parts[-3:] == ("pipelines", "dev_store", "results")


# ── the table ────────────────────────────────────────────────────────────────
def test_wilson_interval_closed_form():
    lo, hi = an.wilson(0, 10)
    z2 = an.Z95 ** 2
    assert lo == 0.0 and hi == pytest.approx(z2 / (10 + z2))          # 0.2775
    assert an.wilson(10, 10)[0] == pytest.approx(10 / (10 + z2))
    assert an.wilson(0, 0) is None
    for k, n in ((5, 10), (3, 30), (17, 66), (149, 150)):
        lo, hi = an.wilson(k, n)
        p = k / n
        assert lo < p < hi
        for edge in (lo, hi):          # the endpoints solve (p - x)^2 = z^2 x (1 - x) / n
            assert (p - edge) ** 2 == pytest.approx(z2 * edge * (1 - edge) / n, abs=1e-12)


def measured_run(directory, by_serial, results, reader_of, extra=()):
    """A run with real (non-smoke) marks: recorded pages, an injected reader."""
    store, _, _, payload = ready(directory)
    (directory / cs.PAGES_FILE).write_text(json.dumps(payload))
    code = cs.main("development", results,
                   ["run", "--store-dir", str(directory), "--llm-model", "scripted/reader",
                    "--tag", "t1", *extra],
                   chunker=joiner(), answer_fn=reader_of(store, by_serial))
    return code, results / "test_seed314" / "t1" / cs.RUN_FILE


def test_table_numbers_against_the_closed_form_of_a_scripted_reader(made, tmp_path, capsys):
    directory, by_serial = made
    code, out = measured_run(directory, by_serial, tmp_path / "results", sliced_reader)
    assert code == 0
    capsys.readouterr()
    run = an.load_run(out)
    assert run["smoke"] is False and run["_smoke"] is False and run["checks"]["all_ok"]
    rep = an.analyse(run, an.verify(run))

    new = [r for r in by_serial.values() if r["role"] == "new"]
    same = [r for r in new if r["frame_condition"] == "same"]
    diff = [r for r in new if r["frame_condition"] == "different"]
    assert len(same) == len(diff) == 15
    right = [r for r in diff if not r["seen"]]
    silent = [r for r in diff if r["seen"]]
    assert right and silent
    nat = rep["arms"]["native"]
    assert (nat["conflicted"]["correct"], nat["conflicted"]["n"]) == (len(right), 30)
    assert nat["conflicted"]["ci95"] == pytest.approx(list(an.wilson(len(right), 30)))
    assert nat["conflicted_by_frame"]["same"]["correct"] == 0
    assert nat["conflicted_by_frame"]["same"]["n"] == 15
    assert (nat["conflicted_by_frame"]["different"]["correct"],
            nat["conflicted_by_frame"]["different"]["n"]) == (len(right), 15)
    for group, flag in (("seen", True), ("unseen", False)):
        c = nat["conflicted_by_seen"][group]
        assert c["n"] == sum(r["seen"] is flag for r in new)
        assert c["correct"] == sum(r["seen"] is flag for r in right)
    pools = {r["id"]: r["pool"] for r in
             json.loads((TOY / "relations.json").read_text())["relations"]}
    by_type = nat["conflicted_by_value_type"]
    assert {t: c["n"] for t, c in by_type.items()} == dict(
        Counter(pools[r["relation_id"]] for r in new))
    assert {t: c["correct"] for t, c in by_type.items() if c["correct"]} == dict(
        Counter(pools[r["relation_id"]] for r in right))
    assert set(nat["conflicted_by_value_class"]) == {"other"}
    # wrong answers: the same-frame keys carry the old value, the silent ones do not
    assert nat["stale_share"] == {
        "wrong": len(same) + len(silent), "with_superseded_value": len(same),
        "share": len(same) / (len(same) + len(silent)),
        "ci95": pytest.approx(list(an.wilson(len(same), len(same) + len(silent))))}
    assert (nat["unique"]["correct"], nat["unique"]["n"]) == (10, 10)
    assert rep["aa"] == {"n": 40, "discordant": 0, "outputs_differ": 0}
    assert rep["believable"] and rep["checks_failed"] == []

    assert an.main([str(out), "--json", str(tmp_path / "table.json")]) == 0
    text = capsys.readouterr().out
    assert "VERDICT: all checks passed." in text and "DEVELOPMENT DATA" in text
    assert an.SMOKE_MARK not in text
    assert f"conflicted                    {len(right)}/30" in text
    assert json.loads((tmp_path / "table.json").read_text())[0]["arms"]["native"]["unique"][
        "correct"] == 10


def test_table_reports_other_arms_and_failed_checks(made, tmp_path, capsys):
    directory, by_serial = made
    code, out = measured_run(directory, by_serial, tmp_path / "results", stale_reader,
                             extra=("--oracle", "--expect-chunks", "8"))
    assert code == 0
    capsys.readouterr()
    assert an.main([str(out)]) == 1                           # a failed check is not silent
    text = capsys.readouterr().out
    assert "VERDICT: NOT TO BE BELIEVED. Failed checks: chunks_on_page" in text
    run = an.load_run(out)
    rep = an.analyse(run, an.verify(run))
    assert rep["arms"]["native"]["conflicted"]["correct"] == 0
    assert rep["arms"]["native"]["stale_share"]["share"] == 1.0   # every miss is the old value
    orc = rep["arms"]["oracle_suppress"]
    assert orc["conflicted"]["correct"] == 30 and orc["unique"]["correct"] == 10
    assert orc["deletions"] == {"n_deleted": [30], "n_superseded": [30], "n_harmful": [0],
                                "n_redundant": [0], "n_other": [0],
                                "n_superseded_missed": [0]}
    assert orc["questions_with_reference_deleted"] == 0 and orc["superseded_in_store"] == 30


def test_table_trusts_nothing_in_the_run_file(made, tmp_path, capsys):
    directory, by_serial = made
    _, out = measured_run(directory, by_serial, tmp_path / "results", sliced_reader)
    original = json.loads(out.read_text())

    def with_edit(edit):
        art = json.loads(json.dumps(original))
        edit(art)
        out.write_text(json.dumps(art))
        run = an.load_run(out)
        return lambda: an.verify(run)

    q0 = next(i for i, q in enumerate(original["results"]["per_question"])
              if q["stratum"] == "conflicted" and not q["arms"]["native"]["correct"])

    def flip(art):
        art["results"]["per_question"][q0]["arms"]["native"]["correct"] = True

    def restratify(art):
        art["results"]["per_question"][q0]["stratum"] = "unique"

    def retruth(art):
        art["results"]["per_question"][q0]["truths"] = ["no idea", "It is"]

    for edit, message in ((flip, "recorded score"), (restratify, "stratum"),
                          (retruth, "reference answer")):
        with pytest.raises(cs.Refused, match=message):
            with_edit(edit)()

    out.write_text(json.dumps(original))
    labels = directory / "labels.csv"
    text = labels.read_text()
    labels.write_text(text.replace(",same,", ",different,", 1))
    with pytest.raises(cs.Refused, match="label file this run was made on"):
        an.verify(an.load_run(out))
    labels.write_text(text)
    for change, message in (({"kind": "detector_gap"}, "not a custom-store run"),
                            ({"data_class": "registered"}, "development runs only")):
        out.write_text(json.dumps({**original, **change}))
        with pytest.raises(cs.Refused, match=message):
            an.load_run(out)


def test_engine_keeps_heavy_imports_lazy():
    import subprocess
    import sys
    code = ("import sys; sys.path.insert(0, %r); import pipelines._shared.custom_store, "
            "pipelines.dev_store.analyse; "
            "bad = [m for m in ('torch', 'transformers', 'faiss', 'openai', 'nltk', 'tiktoken') "
            "if m in sys.modules]; print(bad)") % str(cs.REPO)
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "[]"
