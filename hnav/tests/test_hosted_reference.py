"""Runner of the hosted reference model (hnav/stage1/hosted_reference.py).

No test calls a language model: `run` is exercised against a fake `claude` executable.
Every dataset here is a toy with invented names. Expected prompts, fits and scores are
written out or recomputed independently in this file, not taken from the code under test.
"""
from __future__ import annotations

import hashlib
import json
import re
import stat
import string
import sys
from pathlib import Path

import pytest

from hnav.labeling.genset.paraphrase import BackendCallError, ModelCallsNotAllowed
from hnav.stage1 import hosted_reference as H

REPO = Path(__file__).resolve().parents[2]
SYSTEM = "You are a helpful assistant that can read the context and memorize it for future retrieval."
CLEAN_ENV: dict = {}


# =========================================================================== toy data

FACTS = ["0. Alda Venn lives in the town of Quillhaven.",
         "1. Borin Tesk studies glasswork.",
         "2. Alda Venn lives in the town of Marrowick.",
         "3. Cadda Rill plays the cittern.",
         "4. Borin Tesk studies cartography.",
         "5. Dunmere Row is painted ochre."]
CHUNKS = [" ".join(FACTS[0:2]), " ".join(FACTS[2:4]), " ".join(FACTS[4:6])]
QUESTIONS = ["Where does Alda Venn live?", "What does Borin Tesk study?",
             "What does Cadda Rill play?"]
PAGES = [[1, 0], [2, 0, 1], [1]]                 # top-k chunk indices, rank order
PLANS = [[0], [1], []]                           # serials the frozen plan deletes
SENTINELS = ["GOLDSENTINEL-ALPHA", "GOLDSENTINEL-BRAVO", "GOLDSENTINEL-CHARLIE"]
# What the filtered page must read, written by hand: the named fact and one separator gone.
FILTERED = [[CHUNKS[1], FACTS[1]],
            [CHUNKS[2], FACTS[0], CHUNKS[1]],
            [CHUNKS[1]]]


def toy_chunker(context, chunk_size):
    assert context == "\n".join(FACTS)
    return list(CHUNKS), False


def expected_user(chunks, question):
    """RAGSystem's prompt, laid out by hand; only the query template is imported."""
    from hnav.stage1.calibrate_read_policy import QUERY_TEMPLATE
    body = ""
    for i, c in enumerate(chunks):
        body += f"Memory {i + 1}:\n{c}\n"
    return body + QUERY_TEMPLATE.format(question=question)


def sha16(text):
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


def write_toy_inputs(tmp_path, *, break_question=None):
    """A dataset, a pages file and a committed-run file for subset sh_6k."""
    data = [{"context": "\n".join(FACTS), "questions": QUESTIONS, "answers": SENTINELS,
             "metadata": {"qa_pair_ids": ["factconsolidation_sh_6k_no0"]}},
            {"context": "9. Unused.", "questions": ["?"], "answers": ["x"],
             "metadata": {"qa_pair_ids": ["factconsolidation_sh_262k_no0"]}}]
    data_path = tmp_path / "data.json"
    data_path.write_text(json.dumps(data), encoding="utf-8")
    pages_path = tmp_path / "pages.json"
    pages_path.write_text(json.dumps(
        {"subsets": {"sh_6k": {"pages": {"benchmark": PAGES}}}}), encoding="utf-8")
    per_question = []
    for qi, q in enumerate(QUESTIONS):
        native = expected_user([CHUNKS[i] for i in PAGES[qi]], q)
        filtered = expected_user(FILTERED[qi], q)
        if qi == break_question:
            filtered += " "
        per_question.append({
            "index": qi, "stratum": "conflicted", "truths": [SENTINELS[qi]],
            "plan": {"suppress_serials": PLANS[qi], "demote_serials": []},
            "arms": {"native": {"output": SENTINELS[qi], "correct": True,
                                "prompt_sha": sha16(native), "prompt_chars": len(native)},
                     "detector_suppress": {"output": SENTINELS[qi], "correct": True,
                                           "prompt_sha": sha16(filtered),
                                           "prompt_chars": len(filtered)}}})
    ref_dir = tmp_path / "reference"
    ref_dir.mkdir()
    (ref_dir / "detector_gap_sh_6k.json").write_text(json.dumps(
        {"results": [{"subset": "sh_6k", "harness": "retrieval", "page_source": "benchmark",
                      "per_question": per_question}]}), encoding="utf-8")
    return data_path, pages_path, ref_dir


def export_toy(tmp_path, out=None, **kw):
    data_path, pages_path, ref_dir = write_toy_inputs(tmp_path, **kw)
    out = out or tmp_path / "bundle"
    manifest = H.export_bundle(out, subsets=["sh_6k"], data_path=data_path,
                               pages_path=pages_path, reference_dir=ref_dir,
                               chunker=toy_chunker)
    return out, manifest


# =========================================================================== export

def test_prompt_sha_is_sha1_of_the_user_prompt_first_16_hex():
    assert H.prompt_sha("abc") == "a9993e364706816a"          # sha1("abc"), known vector
    assert H.prompt_sha("ü") == hashlib.sha1("ü".encode()).hexdigest()[:16]


def test_export_rebuilds_the_prompts_written_by_hand(tmp_path):
    out, manifest = export_toy(tmp_path)
    rows = [json.loads(x) for x in (out / "bundle.jsonl").read_text("utf-8").splitlines()]
    assert len(rows) == 6 and manifest["n_calls"] == 6
    assert [(r["index"], r["arm"]) for r in rows] == [
        (0, "native"), (0, "detector_suppress"), (1, "native"), (1, "detector_suppress"),
        (2, "native"), (2, "detector_suppress")]
    for r in rows:
        chunks = ([CHUNKS[i] for i in PAGES[r["index"]]] if r["arm"] == "native"
                  else FILTERED[r["index"]])
        want = expected_user(chunks, QUESTIONS[r["index"]])
        assert r["user"] == want
        assert r["system"] == SYSTEM
        assert r["prompt_sha"] == sha16(want) and r["prompt_chars"] == len(want)
        assert r["subset"] == "sh_6k"
    assert len({r["id"] for r in rows}) == 6
    cell = manifest["subsets"]["sh_6k"]
    assert cell["arms"]["native"]["n_verified"] == 3
    assert cell["arms"]["detector_suppress"]["n_verified"] == 3
    # question 2 has an empty plan: both arms carry the same prompt
    assert cell["n_questions_identical_across_arms"] == 1
    assert rows[4]["user"] == rows[5]["user"] and rows[4]["id"] != rows[5]["id"]


def test_bundle_holds_prompts_only_and_no_reference_answer(tmp_path):
    out, _ = export_toy(tmp_path)
    raw = (out / "bundle.jsonl").read_text("utf-8") + (out / "manifest.json").read_text("utf-8")
    for s in SENTINELS:
        assert s not in raw
    for word in ("stratum", "conflicted", "truths", "answers", "suppress_serials"):
        assert word not in raw
    for line in (out / "bundle.jsonl").read_text("utf-8").splitlines():
        assert set(json.loads(line)) == {"id", "subset", "arm", "index", "system", "user",
                                         "prompt_sha", "prompt_chars"}
    assert sorted(p.name for p in out.iterdir()) == ["bundle.jsonl", "manifest.json"]


def test_export_stops_on_a_mismatch_and_names_the_question(tmp_path):
    with pytest.raises(H.ExportError, match=r"sh_6k question 1 arm detector_suppress"):
        export_toy(tmp_path, break_question=1)
    assert not (tmp_path / "bundle").exists()                 # nothing was written


def test_export_refuses_the_fallback_chunker(tmp_path):
    data_path, pages_path, ref_dir = write_toy_inputs(tmp_path)
    with pytest.raises(H.ExportError, match="fell back"):
        H.export_bundle(tmp_path / "bundle", subsets=["sh_6k"], data_path=data_path,
                        pages_path=pages_path, reference_dir=ref_dir,
                        chunker=lambda c, n: (list(CHUNKS), True))


def test_export_refuses_a_path_inside_the_repository(tmp_path):
    data_path, pages_path, ref_dir = write_toy_inputs(tmp_path)
    target = REPO / "hnav" / "_out" / "hosted_bundle_must_not_exist"
    for bad in (REPO, target):
        with pytest.raises(H.ResultsError, match="inside the repository"):
            H.export_bundle(bad, subsets=["sh_6k"], data_path=data_path,
                            pages_path=pages_path, reference_dir=ref_dir,
                            chunker=toy_chunker)
    assert not target.exists()


def test_export_refuses_sh_262k_and_a_directory_with_other_files(tmp_path):
    data_path, pages_path, ref_dir = write_toy_inputs(tmp_path)
    with pytest.raises(ValueError, match="sh_262k"):
        H.export_bundle(tmp_path / "bundle", subsets=["sh_262k"], data_path=data_path,
                        pages_path=pages_path, reference_dir=ref_dir, chunker=toy_chunker)
    busy = tmp_path / "busy"
    busy.mkdir()
    (busy / "notes.txt").write_text("x")
    with pytest.raises(H.ResultsError, match="other files"):
        H.export_bundle(busy, subsets=["sh_6k"], data_path=data_path,
                        pages_path=pages_path, reference_dir=ref_dir, chunker=toy_chunker)


# =========================================================================== run

FAKE = r'''#!%(python)s
import json, sys, os
from pathlib import Path
here = Path(__file__).resolve().parent
if sys.argv[1:] == ["--version"]:
    print("9.9.9 (Fake Claude)")
    sys.exit(0)
mode = (here / "mode").read_text().strip()
stdin = sys.stdin.read()
with open(here / "log.jsonl", "a") as f:
    f.write(json.dumps({"argv": sys.argv[1:], "stdin": stdin, "cwd": os.getcwd(),
                        "cwd_entries": sorted(os.listdir("."))}) + "\n")
n = sum(1 for _ in open(here / "log.jsonl"))
if mode == "exit3":
    sys.stderr.write("usage limit reached\n")
    sys.exit(3)
if mode == "malformed":
    print("this is not json {")
    sys.exit(0)
if mode == "is_error":
    print(json.dumps({"type": "result", "subtype": "error_during_execution",
                      "is_error": True, "result": "boom"}))
    sys.exit(0)
print(json.dumps({
    "type": "result", "subtype": "success", "is_error": False,
    "result": "answer %%d" %% n, "duration_ms": 1234, "duration_api_ms": 1000,
    "num_turns": 1, "total_cost_usd": 0.01,
    "usage": {"input_tokens": 7, "output_tokens": 5,
              "cache_creation_input_tokens": len(stdin) // 4,
              "cache_read_input_tokens": 0},
    "modelUsage": {"fake-model-20260101": {"inputTokens": 7, "outputTokens": 5}}}))
'''


class FakeCli:
    def __init__(self, root: Path):
        self.root = root
        root.mkdir()
        self.exe = root / "claude"
        self.exe.write_text(FAKE % {"python": sys.executable})
        self.exe.chmod(self.exe.stat().st_mode | stat.S_IXUSR)
        self.mode("success")

    def mode(self, m):
        (self.root / "mode").write_text(m)

    def calls(self):
        p = self.root / "log.jsonl"
        return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


@pytest.fixture
def setup(tmp_path):
    out, _ = export_toy(tmp_path)
    cli = FakeCli(tmp_path / "fakebin")
    return {"bundle": out / "bundle.jsonl", "results": tmp_path / "results", "cli": cli,
            "rows": [json.loads(x) for x in (out / "bundle.jsonl").read_text("utf-8").splitlines()]}


def run(setup, **kw):
    args = dict(model="fake-model", allow_model_calls=True, executable=str(setup["cli"].exe),
                env=CLEAN_ENV)
    args.update(kw)
    return H.run_bundle(setup["bundle"], setup["results"], **args)


def records(setup):
    return H.read_jsonl(setup["results"] / "calls.jsonl")


def test_run_refuses_without_allow_model_calls(setup):
    with pytest.raises(ModelCallsNotAllowed):
        run(setup, allow_model_calls=False)
    assert setup["cli"].calls() == [] and not setup["results"].exists()
    code = H.main(["run", "--bundle", str(setup["bundle"]), "--results",
                   str(setup["results"]), "--model", "m",
                   "--executable", str(setup["cli"].exe)])
    assert code == 2 and setup["cli"].calls() == []


def test_run_refuses_from_inside_an_agent_session(setup):
    with pytest.raises(H.AgentSessionRefused, match="CLAUDECODE"):
        run(setup, env={"CLAUDECODE": "1"})
    assert setup["cli"].calls() == [] and not setup["results"].exists()


def test_run_refuses_paths_inside_the_repository(setup, tmp_path):
    inside = REPO / "hnav" / "_out" / "hosted_results_must_not_exist"
    with pytest.raises(H.ResultsError, match="results directory .* inside the repository"):
        H.run_bundle(setup["bundle"], inside, model="m", allow_model_calls=True,
                     executable=str(setup["cli"].exe), env=CLEAN_ENV)
    with pytest.raises(BackendCallError, match="inside the repository"):
        run(setup, workdir=REPO / "hnav" / "_out" / "hosted_workdir_must_not_exist")
    with pytest.raises(H.ResultsError, match="bundle .* inside the repository"):
        H.run_bundle(REPO / "bundle.jsonl", setup["results"], model="m",
                     allow_model_calls=True, executable=str(setup["cli"].exe), env=CLEAN_ENV)
    assert not inside.exists()
    assert not (REPO / "hnav" / "_out" / "hosted_workdir_must_not_exist").exists()
    busy = tmp_path / "busy"
    busy.mkdir()
    (busy / "CLAUDE.md").write_text("x")
    with pytest.raises(BackendCallError, match="not empty"):
        run(setup, workdir=busy)
    assert setup["cli"].calls() == []


def test_run_success_records_every_call_and_passes_the_bundle_prompts(setup, tmp_path):
    work = tmp_path / "work"
    summary = run(setup, workdir=work, effort="low")
    # six lines, one of them (question 2, filtered) byte-identical to its native line
    assert summary["calls_made"] == 5 and summary["reused"] == 1 and summary["failed"] == 0
    calls = setup["cli"].calls()
    assert len(calls) == 5
    made_rows = [r for r in setup["rows"] if not (r["index"] == 2 and r["arm"] == "detector_suppress")]
    for c, row in zip(calls, made_rows):
        assert c["stdin"] == row["user"]
        assert c["cwd"] == str(work.resolve()) and c["cwd_entries"] == []
        assert c["argv"] == ["-p", "--system-prompt", SYSTEM, "--tools", "",
                             "--output-format", "json", "--model", "fake-model",
                             "--strict-mcp-config", "--disable-slash-commands",
                             "--no-session-persistence", "--setting-sources", "",
                             "--safe-mode", "--effort", "low"]
    recs = records(setup)
    assert [r["id"] for r in recs] == [r["id"] for r in setup["rows"]]
    for n, (r, row) in enumerate(zip(recs[:5], setup["rows"][:5]), 1):
        assert r["answer"] == f"answer {n}" and r["error"] is None and r["exit_status"] == 0
        assert r["model"] == "fake-model-20260101" and r["model_requested"] == "fake-model"
        assert r["cli_version"] == "9.9.9 (Fake Claude)" and r["effort"] == "low"
        assert r["tokens"] == {"input_tokens": 7, "output_tokens": 5,
                               "cache_creation_input_tokens": len(row["user"]) // 4,
                               "cache_read_input_tokens": 0}
        assert r["duration_ms"] == 1234 and r["duration_s"] >= 0 and r["num_turns"] == 1
        assert r["started_at_utc"].endswith("+00:00") and r["call_made"] is True
        assert r["prompt_sha"] == row["prompt_sha"] and r["system_chars"] == len(SYSTEM)
        # the recorded flags hold the sha of the system message, not its text, and no prompt
        assert SYSTEM not in r["flags"] and "--safe-mode" in r["flags"]
        assert set(r) >= {"subset", "arm", "index", "repeat", "stdout_sha256"}
    reused = recs[5]
    assert reused["call_made"] is False and reused["reused_from"] == setup["rows"][4]["id"]
    assert reused["answer"] == recs[4]["answer"] and reused["arm"] == "detector_suppress"
    assert reused["tokens"]["input_tokens"] is None
    # nothing but prompts went in, and the results hold no reference answer
    raw = (setup["results"] / "calls.jsonl").read_text("utf-8")
    assert all(s not in raw for s in SENTINELS)


def test_run_without_reuse_calls_identical_prompts_separately(setup):
    summary = run(setup, reuse_identical=False)
    assert summary["calls_made"] == 6 and summary["reused"] == 0
    assert len(setup["cli"].calls()) == 6


def test_resume_makes_no_call_for_recorded_ids(setup):
    first = run(setup, limit=2)
    assert first["calls_made"] == 2 and first["stopped"] == "--limit 2 reached"
    assert first["not_reached"] == 4 and len(setup["cli"].calls()) == 2
    second = run(setup)
    assert second["already_recorded"] == 2 and second["calls_made"] == 3 and second["reused"] == 1
    sent = [c["stdin"] for c in setup["cli"].calls()]
    assert len(sent) == 5 and len(set(sent)) == 5              # no prompt sent twice
    third = run(setup)
    assert third["already_recorded"] == 6 and third["calls_made"] == 0
    assert len(setup["cli"].calls()) == 5 and len(records(setup)) == 6


def test_limit_zero_makes_no_call(setup):
    assert run(setup, limit=0)["calls_made"] == 0
    assert setup["cli"].calls() == []


def test_subset_and_arm_filters_and_repeats(setup):
    summary = run(setup, arms=["native"], repeats=3)
    assert summary["selected"] == 9 and summary["calls_made"] == 9
    recs = records(setup)
    assert sorted((r["repeat"], r["index"]) for r in recs) == [(k, i) for k in range(3) for i in range(3)]
    assert {r["arm"] for r in recs} == {"native"}
    assert len({r["answer"] for r in recs}) == 9               # nine independent calls
    again = run(setup, arms=["native"], repeats=3)
    assert again["calls_made"] == 0 and again["already_recorded"] == 9
    with pytest.raises(ValueError, match="sh_262k"):
        run(setup, subsets=["sh_262k"])


@pytest.mark.parametrize("mode, text", [("exit3", "exited with 3: usage limit reached"),
                                        ("malformed", "CLI output is not JSON"),
                                        ("is_error", "reported an error")])
def test_a_failed_call_is_recorded_stops_the_run_and_is_retried(setup, mode, text):
    setup["cli"].mode(mode)
    summary = run(setup)
    assert summary["calls_made"] == 1 and summary["failed"] == 1
    assert summary["not_reached"] == 5 and text in summary["stopped"]
    assert len(setup["cli"].calls()) == 1                       # the run stopped there
    rec = records(setup)[0]
    assert text in rec["error"] and rec["answer"] is None
    assert rec["exit_status"] == (3 if mode == "exit3" else 0)
    setup["cli"].mode("success")
    summary = run(setup)
    assert summary["calls_made"] == 5 and summary["failed"] == 0 and summary["already_recorded"] == 0
    recs = records(setup)
    assert len(recs) == 7 and recs[0]["id"] == recs[1]["id"] and recs[1]["error"] is None


def test_run_refuses_results_of_another_model_or_another_bundle(setup, tmp_path):
    run(setup, limit=1)
    with pytest.raises(H.ResultsError, match="One results directory per model"):
        run(setup, model="other-model")
    other = tmp_path / "other_results"
    other.mkdir()
    (other / "calls.jsonl").write_text(json.dumps(
        {"id": "c0000000000000000", "prompt_sha": "0" * 16, "error": None, "answer": "x"}) + "\n")
    with pytest.raises(H.ResultsError, match="another bundle"):
        H.run_bundle(setup["bundle"], other, model="fake-model", allow_model_calls=True,
                     executable=str(setup["cli"].exe), env=CLEAN_ENV)


def test_load_bundle_refuses_extra_fields_and_edited_prompts(tmp_path):
    out, _ = export_toy(tmp_path)
    rows = [json.loads(x) for x in (out / "bundle.jsonl").read_text("utf-8").splitlines()]
    extra = tmp_path / "extra.jsonl"
    extra.write_text(json.dumps(dict(rows[0], truths=["x"])) + "\n")
    with pytest.raises(H.ResultsError, match="fields"):
        H.load_bundle(extra)
    edited = tmp_path / "edited.jsonl"
    edited.write_text(json.dumps(dict(rows[0], user=rows[0]["user"] + "!")) + "\n")
    with pytest.raises(H.ResultsError, match="does not match"):
        H.load_bundle(edited)


# =========================================================================== smoke-check

def call_rec(chars, input_tokens, cache_w=0, cache_r=0, out=4, answer="Paris", **kw):
    rec = {"id": f"c{chars}", "repeat": 0, "subset": "sh_6k", "arm": "native", "index": 0,
           "prompt_chars": chars - 100, "system_chars": 100, "call_made": True,
           "model": "m", "model_usage": {"m": {}}, "num_turns": 1, "answer": answer,
           "error": None,
           "tokens": {"input_tokens": input_tokens, "output_tokens": out,
                      "cache_creation_input_tokens": cache_w, "cache_read_input_tokens": cache_r}}
    rec.update(kw)
    return rec


def test_smoke_check_ratio_and_fit_against_hand_computed_values():
    # input_total = 100 + 0.25 * chars exactly: 350, 600, 850 for 1000, 2000, 3000 chars;
    # the total is spread over the three input fields in a different way on each call.
    recs = [call_rec(1000, 350), call_rec(2000, 10, cache_w=590),
            call_rec(3000, 50, cache_w=300, cache_r=500, out=9, answer="a b c")]
    rep = H.smoke_check(recs)
    assert rep["n_calls"] == 3
    assert [c["chars"] for c in rep["calls"]] == [1000, 2000, 3000]
    assert [c["input_tokens_total"] for c in rep["calls"]] == [350, 600, 850]
    assert [c["tokens_per_char"] for c in rep["calls"]] == pytest.approx([0.35, 0.30, 850 / 3000])
    fit = rep["fit_input_tokens_vs_chars"]
    assert fit["a"] == pytest.approx(100.0) and fit["b"] == pytest.approx(0.25)
    assert fit["max_abs_residual"] == pytest.approx(0.0, abs=1e-9)
    assert rep["estimated_overhead_tokens"] == pytest.approx(100.0)
    assert rep["tokens_per_char"]["min"] == pytest.approx(850 / 3000)
    assert rep["tokens_per_char"]["max"] == pytest.approx(0.35)
    assert rep["output_tokens"] == {"min": 4, "max": 9, "sum": 17}
    assert rep["calls"][2]["answer_words"] == 3 and rep["calls"][2]["output_tokens"] == 9
    assert "100.0 tokens (estimated overhead)" in H.format_smoke(rep)


def test_smoke_check_fit_with_noise_matches_the_closed_form():
    # points (0,1), (1,3), (2,2): slope = 0.5, intercept = 1.5, residuals 0.5, 1.0, 0.5
    fit = H.least_squares([0.0, 1.0, 2.0], [1.0, 3.0, 2.0])
    assert fit["b"] == pytest.approx(0.5) and fit["a"] == pytest.approx(1.5)
    assert fit["max_abs_residual"] == pytest.approx(1.0)
    assert H.least_squares([5.0, 5.0], [1.0, 2.0]) is None
    assert H.least_squares([5.0], [1.0]) is None


def test_smoke_check_skips_failed_and_reused_records_and_sets_no_threshold():
    recs = [call_rec(1000, 350), call_rec(1000, 9000, error="BackendCallError: x"),
            call_rec(1000, None, call_made=False)]
    rep = H.smoke_check(recs)
    assert rep["n_calls"] == 1 and rep["skipped"] == {"failed": 1, "reused": 1, "no_token_count": 0}
    assert rep["fit_input_tokens_vs_chars"] is None and rep["estimated_overhead_tokens"] is None
    assert not any(k in rep for k in ("pass", "passed", "ok", "verdict"))
    assert "not determined" in H.format_smoke(rep)


def test_smoke_check_on_the_fake_run_end_to_end(setup):
    run(setup)
    rep = H.smoke_check(records(setup))
    assert rep["n_calls"] == 5 and rep["skipped"]["reused"] == 1
    for c, row in zip(rep["calls"], setup["rows"]):
        assert c["chars"] == len(row["user"]) + len(SYSTEM)
        assert c["input_tokens_total"] == 7 + len(row["user"]) // 4


# =========================================================================== score

def oracle_correct(prediction, truths):
    """The benchmark's rule, rewritten here: lower-case, drop punctuation, drop the
    articles, collapse spaces; correct if any truth is then a substring."""
    def norm(s):
        s = "".join(ch for ch in s.lower() if ch not in string.punctuation)
        return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())
    return any(norm(t) in norm(prediction) for t in truths)


LONG = ("The value was first Alpha but, according to the newest fact in the knowledge "
        "pool, it is now Beta.")
SCORE_ANSWERS = [["Beta"], ["the Gamma"], ["Delta"], ["Epsilon"]]
SCORE_STRATA = {"conflicted": [0, 1, 3], "unique": [2], "ambiguous": [], "unmatched": []}
# (index, arm) -> answer of the hosted model
SCORE_OUTPUTS = {
    (0, "native"): "Alpha",                       # stale value: wrong both ways
    (0, "detector_suppress"): LONG,               # both values; the current one is late
    (1, "native"): "Gamma.\n\nIt replaced the earlier Omega.",
    (1, "detector_suppress"): "  gamma",
    (2, "native"): "Delta",
    (2, "detector_suppress"): "I cannot find it.\nPossibly Delta.",   # only on line two
    (3, "native"): "Epsilon",
    (3, "detector_suppress"): "Zeta",             # harmed
}
EXPECT_FULL = {(0, "native"): False, (0, "detector_suppress"): True,
               (1, "native"): True, (1, "detector_suppress"): True,
               (2, "native"): True, (2, "detector_suppress"): True,
               (3, "native"): True, (3, "detector_suppress"): False}
EXPECT_CUT = dict(EXPECT_FULL)
EXPECT_CUT[(0, "detector_suppress")] = False      # "Beta" is the 19th word
EXPECT_CUT[(2, "detector_suppress")] = False      # "Delta" is on the second line


def write_score_inputs(tmp_path):
    data_path = tmp_path / "score_data.json"
    data_path.write_text(json.dumps([{
        "context": "0. x", "questions": ["q0", "q1", "q2", "q3"], "answers": SCORE_ANSWERS,
        "metadata": {"qa_pair_ids": ["factconsolidation_sh_32k_no0"]}}]))
    strata_path = tmp_path / "strata.json"
    strata_path.write_text(json.dumps(
        {"subsets": [{"subset": "sh_32k", "indices": SCORE_STRATA}]}))
    return data_path, strata_path


def score_recs(repeat=0, outputs=SCORE_OUTPUTS):
    recs = []
    for (qi, arm), answer in outputs.items():
        recs.append({"id": f"c{qi}{arm}", "repeat": repeat, "subset": "sh_32k", "arm": arm,
                     "index": qi, "prompt_sha": "0" * 16, "prompt_chars": 1000 + qi,
                     "call_made": True, "reused_from": None, "model": "m",
                     "model_requested": "m", "answer": answer, "error": None,
                     "tokens": {"input_tokens": 3, "output_tokens": 2,
                                "cache_creation_input_tokens": 250,
                                "cache_read_input_tokens": 0}})
    return recs


def test_truncation_rule_first_line_then_ten_whitespace_tokens():
    assert H.truncate_answer("  Paris \n\nBecause it is the capital.") == "Paris"
    assert H.truncate_answer("a b c d e f g h i j k l") == "a b c d e f g h i j"
    assert H.truncate_answer("\n\n  second line first\nx") == "second line first"
    assert H.truncate_answer("") == "" and H.truncate_answer("   \n ") == ""
    assert H.truncate_answer(LONG) == "The value was first Alpha but, according to the newest"


def test_score_matches_the_oracle_on_both_scorings(tmp_path):
    data_path, strata_path = write_score_inputs(tmp_path)
    payload = H.score_results(score_recs(), data_path=data_path, strata_path=strata_path,
                              reference_dir=None)
    assert payload["pooled_across_subsets"] is False and len(payload["results"]) == 1
    res = payload["results"][0]
    assert res["subset"] == "sh_32k" and len(res["repeats"]) == 1
    rep = res["repeats"][0]
    stratum_of = {i: s for s, idx in SCORE_STRATA.items() for i in idx}
    for q in rep["per_question"]:
        assert q["stratum"] == stratum_of[q["index"]]
        for arm, a in q["arms"].items():
            key = (q["index"], arm)
            out = SCORE_OUTPUTS[key]
            assert a["output"] == out
            # hand-written expectation, the oracle, and the code agree
            assert a["correct"] == EXPECT_FULL[key] == oracle_correct(out, SCORE_ANSWERS[q["index"]])
            assert a["correct_truncated"] == EXPECT_CUT[key] == oracle_correct(
                a["output_truncated"], SCORE_ANSWERS[q["index"]])
    # the long answer holds both the stale and the current value: the full score counts it
    # correct, the truncated one does not, because the cut ends before the current value
    long_arm = rep["per_question"][0]["arms"]["detector_suppress"]
    assert long_arm["correct"] is True and long_arm["correct_truncated"] is False
    assert "Alpha" in long_arm["output_truncated"] and "Beta" not in long_arm["output_truncated"]

    conf = rep["by_stratum"]["conflicted"]
    assert conf["n_questions"] == 3
    assert conf["arms"]["native"] == {"n": 3, "n_correct": 2, "accuracy": 2 / 3,
                                      "n_correct_truncated": 2, "accuracy_truncated": 2 / 3}
    assert conf["arms"]["detector_suppress"] == {
        "n": 3, "n_correct": 2, "accuracy": 2 / 3,
        "n_correct_truncated": 1, "accuracy_truncated": 1 / 3}
    assert conf["paired_vs_native"] == {"n_paired": 3, "full": {"helped": 1, "harmed": 1},
                                        "truncated": {"helped": 0, "harmed": 1}}
    uniq = rep["by_stratum"]["unique"]
    assert uniq["arms"]["detector_suppress"]["n_correct"] == 1
    assert uniq["arms"]["detector_suppress"]["n_correct_truncated"] == 0
    assert uniq["paired_vs_native"]["truncated"] == {"helped": 0, "harmed": 1}
    assert rep["by_stratum"]["all"]["arms"]["native"]["n_correct"] == 3
    assert rep["tokens"]["native"] == {"n_calls_made": 4, "n_reused": 0,
                                       "prompt_chars": 1000 + 1001 + 1002 + 1003,
                                       "input_tokens_total": 4 * 253, "output_tokens": 8}
    assert "sh_32k" in H.format_score(payload)


def test_score_keeps_repeats_apart_ignores_failed_records_and_takes_the_retry(tmp_path):
    data_path, strata_path = write_score_inputs(tmp_path)
    second = dict(SCORE_OUTPUTS)
    second[(0, "native")] = "Beta"
    failed = dict(score_recs()[0], answer=None, error="BackendCallError: x")
    recs = [failed] + score_recs(0) + score_recs(1, second)
    payload = H.score_results(recs, data_path=data_path, strata_path=strata_path,
                              reference_dir=None)
    assert payload["n_records_failed"] == 1
    reps = payload["results"][0]["repeats"]
    assert [r["repeat"] for r in reps] == [0, 1]
    assert reps[0]["by_stratum"]["conflicted"]["arms"]["native"]["n_correct"] == 2
    assert reps[1]["by_stratum"]["conflicted"]["arms"]["native"]["n_correct"] == 3


def test_score_checks_the_prompt_sha_against_the_committed_run(tmp_path):
    out, _ = export_toy(tmp_path)
    rows = [json.loads(x) for x in (out / "bundle.jsonl").read_text("utf-8").splitlines()]
    strata_path = tmp_path / "strata6.json"
    strata_path.write_text(json.dumps(
        {"subsets": [{"subset": "sh_6k", "indices": {"conflicted": [0, 1], "unique": [2]}}]}))

    def recs(shift=0):
        return [{"id": r["id"], "repeat": 0, "subset": "sh_6k", "arm": r["arm"],
                 "index": (r["index"] + shift) % 3, "prompt_sha": r["prompt_sha"],
                 "prompt_chars": r["prompt_chars"], "call_made": True, "model": "m",
                 "model_requested": "m", "answer": SENTINELS[r["index"]], "error": None,
                 "tokens": {}} for r in rows]
    kw = dict(data_path=tmp_path / "data.json", strata_path=strata_path,
              reference_dir=tmp_path / "reference")
    payload = H.score_results(recs(), **kw)
    block = payload["results"][0]["repeats"][0]["by_stratum"]
    assert block["conflicted"]["arms"]["native"]["n_correct"] == 2
    assert block["unique"]["arms"]["detector_suppress"]["n_correct"] == 1
    with pytest.raises(H.ResultsError, match="not that of the committed run"):
        H.score_results(recs(shift=1), **kw)                   # answers tied to other questions


# --------------------------------------------------------------------------- strict score

STRICT_FACTS = ["0. The capital of Vellmoor is Alpha.",
                "1. The capital of Vellmoor is Beta.",
                "2. The capital of Tarnholt is Gamma.",
                "3. The capital of Quessa is York.",
                "4. The capital of Quessa is New York."]
STRICT_ANSWERS = [["Beta"], ["Gamma"], ["New York"]]
STRICT_STRATA = {"conflicted": [0, 2], "unique": [1]}
STRICT_OUTPUTS = {
    (0, "native"): "Alpha",                       # the superseded value alone
    (0, "detector_suppress"): LONG,               # names Alpha and Beta
    (1, "native"): "Gamma",
    (1, "detector_suppress"): "Gamma, not Alpha", # Alpha is no value of THIS key
    (2, "native"): "New York",                    # "York" only inside the current value
    (2, "detector_suppress"): "York or New York", # a free "York" beside the current value
}
# written by hand: (standard, strict) on the full answer, then on the truncated answer
STRICT_EXPECT = {
    (0, "native"): ((False, False), (False, False)),
    (0, "detector_suppress"): ((True, False), (False, False)),
    (1, "native"): ((True, True), (True, True)),
    (1, "detector_suppress"): ((True, True), (True, True)),
    (2, "native"): ((True, True), (True, True)),
    (2, "detector_suppress"): ((True, False), (True, False)),
}


def write_strict_inputs(tmp_path):
    data_path = tmp_path / "strict_data.json"
    data_path.write_text(json.dumps([{
        "context": "\n".join(STRICT_FACTS),
        "questions": ["What is the capital of Vellmoor?", "What is the capital of Tarnholt?",
                      "What is the capital of Quessa?"],
        "answers": STRICT_ANSWERS,
        "metadata": {"qa_pair_ids": ["factconsolidation_sh_32k_no0"]}}]))
    strata_path = tmp_path / "strict_strata.json"
    strata_path.write_text(json.dumps(
        {"subsets": [{"subset": "sh_32k", "indices": STRICT_STRATA}]}))
    return data_path, strata_path


def test_score_reports_the_strict_score_beside_the_unchanged_columns(tmp_path):
    data_path, strata_path = write_strict_inputs(tmp_path)
    payload = H.score_results(score_recs(outputs=STRICT_OUTPUTS), data_path=data_path,
                              strata_path=strata_path, reference_dir=None)
    res = payload["results"][0]
    rep = res["repeats"][0]
    assert [q["superseded_values"] for q in rep["per_question"]] == [["Alpha"], [], ["York"]]
    for q in rep["per_question"]:
        for arm, a in q["arms"].items():
            (std, strict), (std_cut, strict_cut) = STRICT_EXPECT[(q["index"], arm)]
            assert (a["correct"], a["correct_strict"]) == (std, strict), (q["index"], arm)
            assert (a["correct_truncated"], a["correct_strict_truncated"]) == \
                (std_cut, strict_cut), (q["index"], arm)
            assert a["correct"] == oracle_correct(a["output"], STRICT_ANSWERS[q["index"]])
            assert not (a["correct_strict"] and not a["correct"])          # strict => standard
            assert not (a["correct_strict_truncated"] and not a["correct_truncated"])
    long_arm = rep["per_question"][0]["arms"]["detector_suppress"]
    assert long_arm["both_values"] is True and long_arm["both_values_truncated"] is False

    conf = rep["by_stratum"]["conflicted"]
    # the columns that existed before: same keys, same numbers
    assert conf["arms"]["native"] == {"n": 2, "n_correct": 1, "accuracy": 1 / 2,
                                      "n_correct_truncated": 1, "accuracy_truncated": 1 / 2}
    assert conf["arms"]["detector_suppress"] == {
        "n": 2, "n_correct": 2, "accuracy": 1.0,
        "n_correct_truncated": 1, "accuracy_truncated": 1 / 2}
    assert conf["paired_vs_native"] == {"n_paired": 2, "full": {"helped": 1, "harmed": 0},
                                        "truncated": {"helped": 0, "harmed": 0}}
    # the strict block: the method's two standard-correct answers both name two values
    assert conf["strict"]["arms"]["native"] == {
        "n": 2, "n_correct": 1, "accuracy": 1 / 2, "n_correct_truncated": 1,
        "accuracy_truncated": 1 / 2, "n_both_values": 0, "n_both_values_truncated": 0,
        "n_superseded_only": 0, "n_superseded_only_truncated": 0}
    assert conf["strict"]["arms"]["detector_suppress"] == {
        "n": 2, "n_correct": 0, "accuracy": 0.0, "n_correct_truncated": 0,
        "accuracy_truncated": 0.0, "n_both_values": 2, "n_both_values_truncated": 1,
        "n_superseded_only": 0, "n_superseded_only_truncated": 0}
    # the comparison changes sign: +1 under the benchmark's scorer, -1 under the strict one
    assert conf["strict"]["paired_vs_native"] == {
        "n_paired": 2, "full": {"helped": 0, "harmed": 1},
        "truncated": {"helped": 0, "harmed": 1}}
    # unique question: no other value of the key, strict equals standard
    uniq = rep["by_stratum"]["unique"]
    assert uniq["strict"]["arms"]["detector_suppress"]["n_correct"] == \
        uniq["arms"]["detector_suppress"]["n_correct"] == 1
    assert uniq["strict"]["arms"]["detector_suppress"]["n_both_values"] == 0
    assert res["strict_labels"] == {"n_questions_with_another_value": 2,
                                    "n_conflicted_without_another_value": 0,
                                    "n_nested_values": 1}
    assert "correct_strict" in payload["scorings"]
    assert payload["grader"] == "hnav.labeling.counterfactual.substring_exact_match"
    text = H.format_score(payload)
    assert "strict %" in text and "paired strict: full helped 0 harmed 1" in text


def test_strict_equals_standard_when_the_store_holds_no_other_value(tmp_path):
    """The earlier toy store has no parseable key, so no question has another value: the
    strict block must repeat the standard one, and the count of such questions is reported."""
    data_path, strata_path = write_score_inputs(tmp_path)
    payload = H.score_results(score_recs(), data_path=data_path, strata_path=strata_path,
                              reference_dir=None)
    res = payload["results"][0]
    assert res["strict_labels"] == {"n_questions_with_another_value": 0,
                                    "n_conflicted_without_another_value": 3,
                                    "n_nested_values": 0}
    for name, block in res["repeats"][0]["by_stratum"].items():
        for arm in H.ARMS:
            a, t = block["arms"][arm], block["strict"]["arms"][arm]
            assert {k: t[k] for k in a} == a, (name, arm)
            assert t["n_both_values"] == 0 and t["n_superseded_only"] == 0
        assert block["strict"]["paired_vs_native"] == block["paired_vs_native"]


def test_run_still_refuses_an_agent_session_after_the_scoring_change(tmp_path):
    for var in H.AGENT_SESSION_VARS:
        with pytest.raises(H.AgentSessionRefused):
            H.run_bundle(tmp_path / "b.jsonl", tmp_path / "r", model="m",
                         allow_model_calls=True, env={var: "1"})


# =========================================================================== module rules

def test_run_and_smoke_check_need_only_the_standard_library():
    """The module is imported with numpy, nltk and tiktoken blocked; export's imports are
    inside functions, so the authors can run `run` and `smoke-check` with plain python3."""
    import subprocess
    code = ("import sys\n"
            "for m in ('numpy', 'nltk', 'tiktoken'): sys.modules[m] = None\n"
            "from hnav.stage1 import hosted_reference as H\n"
            "print(H.smoke_check([])['n_calls'])\n")
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=REPO)
    assert proc.returncode == 0 and proc.stdout.strip() == "0", proc.stderr


def test_committed_strata_cover_the_three_subsets():
    for s in H.SUBSETS:
        strata = H.load_strata(H.STRATA, s)
        assert sorted(strata) == list(range(100))
        assert set(strata.values()) <= {"conflicted", "unique"}
    assert "sh_262k" not in H.SUBSETS
