"""Hosted reference model: export prompts, run them through `claude -p`, check, score.  [offline]

Plan: paper/journal/WEEKLY_PLAN.md, Week 1 ("Write the runner for the hosted model") and
Week 2 ("Large-model reference"); protocol: paper/PROTOCOL_GENERALISATION_ADDITIONS.md.

The hosted model sees the same retrieved page, the same system message, the same query
template and the same scorer as the local answering models of `detector_gap.py --harness
retrieval --page-source benchmark`, in two arms: `native` (the benchmark's own top-k page)
and `detector_suppress` (the page after the frozen plan's deletions). Subsets are sh_6k,
sh_32k and sh_64k; sh_262k is refused.

Four steps, four subcommands. Only `export` and `score` touch the repository's data; `run`
and `smoke-check` read a prompt-only bundle and a results file, both outside the repository.

    export       Rebuild every system and user prompt from committed files and verify each
                 against the committed run: sha1(user prompt)[:16] == prompt_sha and
                 len(user prompt) == prompt_chars. One mismatch stops the export and names
                 the question. Writes bundle.jsonl + manifest.json into a directory outside
                 the repository. The bundle holds prompts only: no reference answer, no
                 stratum, no label. Needs nltk (punkt) and tiktoken; the fallback chunker is
                 refused.
    run          One `claude -p` call per bundle line, from an empty directory outside the
                 repository: system prompt replaced by the bundle's, all tools off, JSON
                 output, no session persistence, no setting source, safe mode. Appends one
                 record per call to <results>/calls.jsonl. Resumable. Refuses without
                 --allow-model-calls, and refuses when started from inside a Claude Code
                 session (the run is the authors' step, from a plain shell).
    smoke-check  From calls.jsonl: reported input tokens against the length of our prompt,
                 per call, and the least-squares fit input_tokens = a + b * chars. Prints
                 numbers; sets no threshold.
    score        Inside the repository: joins calls.jsonl with the dataset's reference
                 answers and scores with `substring_exact_match`, twice: the full answer and
                 a truncated answer (first line, then at most the first 10 whitespace-
                 separated tokens). Both are reported; which one the paper uses is the
                 authors' decision. Per subset, never pooled across subsets. Beside
                 both, the strict score of `hnav/stage1/strict_score.py` (the answer
                 contains a current value and no other value of the questioned key), in
                 blocks of its own (`strict`); the existing fields are unchanged.

Command lines for the authors, from a plain shell (not from a Claude Code session).
REPO is the repository root, OUT any directory outside it:

    # 1. export, once (inside the repository; downloads nltk punkt on first use)
    cd "$REPO" && uv run --no-project --with nltk --with tiktoken --with numpy \\
        python hnav/stage1/hosted_reference.py export --out "$OUT/bundle"

    # 2. ten-question smoke test: five native calls on sh_6k and five on sh_32k, so that
    #    the prompt length varies and the fit of step 3 is determined
    python3 "$REPO/hnav/stage1/hosted_reference.py" run --bundle "$OUT/bundle/bundle.jsonl" \\
        --results "$OUT/smoke" --model MODEL --subsets sh_6k --arms native --limit 5 \\
        --allow-model-calls
    python3 "$REPO/hnav/stage1/hosted_reference.py" run --bundle "$OUT/bundle/bundle.jsonl" \\
        --results "$OUT/smoke" --model MODEL --subsets sh_32k --arms native --limit 5 \\
        --allow-model-calls

    # 3. what reached the model
    python3 "$REPO/hnav/stage1/hosted_reference.py" smoke-check --results "$OUT/smoke/calls.jsonl"

    # 4. the reported run (after the smoke test is accepted): one run per cell, three on sh_64k
    python3 "$REPO/hnav/stage1/hosted_reference.py" run --bundle "$OUT/bundle/bundle.jsonl" \\
        --results "$OUT/run_MODEL" --model MODEL --subsets sh_6k,sh_32k --allow-model-calls
    python3 "$REPO/hnav/stage1/hosted_reference.py" run --bundle "$OUT/bundle/bundle.jsonl" \\
        --results "$OUT/run_MODEL" --model MODEL --subsets sh_64k --repeats 3 --allow-model-calls

    # 5. score (inside the repository)
    cd "$REPO" && python3 hnav/stage1/hosted_reference.py score \\
        --results "$OUT/run_MODEL/calls.jsonl" --out "$OUT/run_MODEL/score.json"

`run` and `smoke-check` use the standard library only. The CLI convention (flags, envelope,
working-directory rule, --allow-model-calls) is that of hnav/labeling/genset/paraphrase.py.

Not verified by any test here, because no test calls a model (the smoke test is what
checks them): that `--tools ""` and `--system-prompt` leave nothing but our two messages in
the request; how the CLI splits input tokens between `input_tokens` and the two cache
fields; whether `--effort` changes hidden reasoning; that the answer text is in the
envelope's `result` field for the chosen model. The sampling temperature and the output cap
cannot be set through this route.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):  # run as a script
    sys.path.insert(0, str(REPO))

from hnav.labeling.genset.paraphrase import (BackendCallError,  # noqa: E402
                                             ClaudeCliBackend, ModelCallsNotAllowed,
                                             _refuse_inside_repo, check_workdir)

DATA = REPO / "In-Episode-Knowledge/INEP-KNOW/MemoryAgentBench/data/Conflict_Resolution.json"
STRATA = REPO / "stage0_results/question_strata.json"
REFERENCE_DIR = REPO / "pipelines/hnav_geo/results/Qwen_Qwen3-4B-Instruct-2507_2026-08-29"

SUBSETS = ("sh_6k", "sh_32k", "sh_64k")          # never sh_262k (user decision 2026-08-24)
ARMS = ("native", "detector_suppress")           # unedited page, page after the deletions
BUNDLE_NAME = "bundle.jsonl"
MANIFEST_NAME = "manifest.json"
CALLS_NAME = "calls.jsonl"
BUNDLE_FIELDS = ("id", "subset", "arm", "index", "system", "user", "prompt_sha",
                 "prompt_chars")
TRUNCATE_TOKENS = 10                             # the local models' generation cap
TOKEN_FIELDS = ("input_tokens", "output_tokens", "cache_creation_input_tokens",
                "cache_read_input_tokens")
# Set by Claude Code in the shells it starts. The reported run is never made from there.
AGENT_SESSION_VARS = ("CLAUDECODE", "CLAUDE_CODE_ENTRYPOINT", "CLAUDE_CODE_SESSION_ID")


class ExportError(RuntimeError):
    """A prompt cannot be rebuilt or does not match the committed run."""


class ResultsError(RuntimeError):
    """A bundle or results file does not meet its contract."""


class AgentSessionRefused(RuntimeError):
    """Real calls were requested from inside a Claude Code session."""


# --------------------------------------------------------------------------- shared

def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def prompt_sha(text: str) -> str:
    """The committed runs' `prompt_sha` (`stale_suppression_probe._sha`): sha1 of the USER
    prompt alone, UTF-8, first 16 hex digits. The system message is not part of it."""
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def call_id(subset: str, arm: str, index: int, system: str, user: str) -> str:
    """Opaque and stable: the same call always gets the same id."""
    blob = json.dumps([subset, arm, index, system, user], ensure_ascii=False)
    return "c" + _sha256_text(blob)[:16]


def outside_repo(path: Path | str, what: str, repo: Path = REPO) -> Path:
    """`path` resolved, or an error if it is the repository or lies inside it."""
    try:
        return _refuse_inside_repo(Path(path), repo)
    except BackendCallError:
        raise ResultsError(f"{what} {Path(path).resolve()} is inside the repository "
                           f"{Path(repo).resolve()}; it must be outside") from None


def check_subsets(subsets) -> tuple[str, ...]:
    bad = [s for s in subsets if s not in SUBSETS]
    if bad:
        raise ValueError(f"subsets {bad} are not allowed; allowed: {list(SUBSETS)}")
    return tuple(subsets)


def read_jsonl(path: Path | str) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for n, raw in enumerate(f, 1):
            if not raw.strip():
                continue
            try:
                rows.append(json.loads(raw))
            except json.JSONDecodeError as e:
                raise ResultsError(f"{path} line {n}: not JSON ({e})") from None
    return rows


# --------------------------------------------------------------------------- export

def _subset_of(item: dict) -> str:
    return item["metadata"]["qa_pair_ids"][0].rsplit("_no", 1)[0] \
        .replace("factconsolidation_", "")


def _benchmark_chunker(context: str, chunk_size: int):
    from hnav.stage0.m2_retrieval_calibration import build_chunks  # noqa: PLC0415
    return build_chunks(context, chunk_size)


def load_reference(reference_dir: Path, subset: str) -> list[dict]:
    """Per question of the committed run: index, the plan's deletions, and per arm the
    prompt sha and length. Nothing else is taken from the file (it also holds outputs and
    reference answers, which the export has no use for)."""
    path = Path(reference_dir) / f"detector_gap_{subset}.json"
    if not path.exists():
        raise ExportError(f"no committed run for {subset}: {path} is missing")
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = [r for r in payload.get("results", []) if r.get("subset") == subset]
    if len(rows) != 1:
        raise ExportError(f"{path.name}: {len(rows)} result blocks for {subset}, expected 1")
    if rows[0].get("harness") != "retrieval" or rows[0].get("page_source") != "benchmark":
        raise ExportError(f"{path.name}: harness={rows[0].get('harness')!r} "
                          f"page_source={rows[0].get('page_source')!r}; expected the "
                          "retrieval harness on the benchmark's page")
    out = []
    for q in rows[0]["per_question"]:
        out.append({"index": int(q["index"]),
                    "suppress_serials": [int(s) for s in q["plan"]["suppress_serials"]],
                    "arms": {a: {"prompt_sha": q["arms"][a]["prompt_sha"],
                                 "prompt_chars": int(q["arms"][a]["prompt_chars"])}
                             for a in ARMS}})
    return out


def build_calls(subset: str, context: str, questions: list[str], pages: list[list[int]],
                reference: list[dict], chunker=None) -> list[dict]:
    """The bundle lines of one subset, each verified against the committed run.

    The page is rebuilt exactly as `detector_gap.plan_subset` builds it under the retrieval
    harness: the benchmark's chunks (its own chunker, fallback refused), the benchmark's own
    top-k chunk indices in rank order, the edit through `retrieval_arm_page` (which is
    `page_edit(page, drop_ids=[fact:<serial>, ...])` for the filtered arm), then
    `build_user_prompt` with the query template. Only `context` and `questions` of the
    dataset item are passed in; the reference answers never reach this function.
    """
    from hnav.stage1.calibrate_read_policy import (QUERY_TEMPLATE,  # noqa: PLC0415
                                                   SYSTEM_MESSAGE, build_user_prompt)
    from hnav.stage1.detector_gap import CHUNK_SIZE, retrieval_arm_page  # noqa: PLC0415

    chunks, fallback = (chunker or _benchmark_chunker)(context, CHUNK_SIZE)
    if fallback:
        raise ExportError(
            f"{subset}: nltk/punkt or tiktoken is missing, so the chunker fell back and "
            "these are not the benchmark's chunks. Run the export with "
            "`uv run --no-project --with nltk --with tiktoken --with numpy python ...`.")
    if len(pages) < len(reference):
        raise ExportError(f"{subset}: {len(pages)} recorded pages for "
                          f"{len(reference)} questions of the committed run")
    calls = []
    for ref in reference:
        qi = ref["index"]
        if not 0 <= qi < len(questions):
            raise ExportError(f"{subset} question {qi}: not in the dataset")
        try:
            page = [chunks[i] for i in pages[qi]]
        except IndexError:
            raise ExportError(f"{subset} question {qi}: the recorded page names a chunk "
                              f"beyond the {len(chunks)} rebuilt chunks") from None
        message = QUERY_TEMPLATE.format(question=questions[qi])
        plan = {"suppress_serials": ref["suppress_serials"], "demote_serials": []}
        for arm in ARMS:
            try:
                edited = retrieval_arm_page(arm, page, plan)
            except (LookupError, ValueError) as e:
                raise ExportError(f"{subset} question {qi} arm {arm}: the page edit "
                                  f"failed ({e!r})") from None
            user = build_user_prompt(edited, message)
            want = ref["arms"][arm]
            got_sha, got_chars = prompt_sha(user), len(user)
            if got_sha != want["prompt_sha"] or got_chars != want["prompt_chars"]:
                raise ExportError(
                    f"{subset} question {qi} arm {arm}: rebuilt prompt does not match the "
                    f"committed run (sha {got_sha} vs {want['prompt_sha']}, "
                    f"chars {got_chars} vs {want['prompt_chars']})")
            calls.append({"id": call_id(subset, arm, qi, SYSTEM_MESSAGE, user),
                          "subset": subset, "arm": arm, "index": qi,
                          "system": SYSTEM_MESSAGE, "user": user,
                          "prompt_sha": got_sha, "prompt_chars": got_chars})
    return calls


def _module_version(name: str) -> str | None:
    try:
        from importlib.metadata import version  # noqa: PLC0415
        return version(name)
    except Exception:  # noqa: BLE001 - absent package: recorded as null
        return None


def _git_head(repo: Path) -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                             cwd=repo, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout.strip() or None if out.returncode == 0 else None


def export_bundle(out_dir: Path | str, *, subsets=SUBSETS, data_path: Path | str = DATA,
                  pages_path: Path | str | None = None,
                  reference_dir: Path | str = REFERENCE_DIR, chunker=None,
                  repo: Path = REPO) -> dict:
    """Write bundle.jsonl and manifest.json into `out_dir` (outside the repository).

    Nothing is written unless every prompt of every requested subset matches the committed
    run. Returns the manifest.
    """
    from hnav.stage1 import detector_gap  # noqa: PLC0415

    subsets = check_subsets(subsets)
    out = outside_repo(out_dir, "export directory", repo)
    if out.exists():
        if not out.is_dir():
            raise ResultsError(f"export directory {out} is not a directory")
        foreign = sorted(p.name for p in out.iterdir()
                         if p.name not in (BUNDLE_NAME, MANIFEST_NAME))
        if foreign:
            raise ResultsError(f"export directory {out} holds other files "
                               f"({foreign[:5]}); give it a directory of its own")
    pages_path = Path(pages_path or detector_gap.BENCHMARK_PAGES)
    data = json.loads(Path(data_path).read_text(encoding="utf-8"))
    items = {_subset_of(i): i for i in data if _subset_of(i) in subsets}
    calls, per_cell = [], {}
    for s in subsets:
        if s not in items:
            raise ExportError(f"no dataset item for {s}")
        pages = detector_gap.benchmark_pages(s, pages_path)
        if pages is None:
            raise ExportError(f"no benchmark page recorded for {s} in {pages_path}")
        # Only the context and the question texts leave the item.
        got = build_calls(s, items[s]["context"], list(items[s]["questions"]), pages,
                          load_reference(Path(reference_dir), s), chunker=chunker)
        calls.extend(got)
        by_q: dict[int, set[str]] = {}
        for c in got:
            by_q.setdefault(c["index"], set()).add(c["user"])
        per_cell[s] = {
            "arms": {a: {"n_verified": sum(c["arm"] == a for c in got),
                         "prompt_chars_total": sum(c["prompt_chars"] for c in got
                                                   if c["arm"] == a),
                         "prompt_chars_min": min(c["prompt_chars"] for c in got
                                                 if c["arm"] == a),
                         "prompt_chars_max": max(c["prompt_chars"] for c in got
                                                 if c["arm"] == a)} for a in ARMS},
            "n_questions": len(by_q),
            "n_questions_identical_across_arms": sum(len(v) == 1 for v in by_q.values())}

    ids = [c["id"] for c in calls]
    if len(set(ids)) != len(ids):
        raise ExportError("two calls received the same id")
    systems = sorted({c["system"] for c in calls})
    manifest = {
        "generated_at_utc": _now(), "git_head": _git_head(repo),
        "n_calls": len(calls), "subsets": per_cell, "arms": list(ARMS),
        "verified": "sha1(user)[:16] == prompt_sha and len(user) == prompt_chars of the "
                    "committed run, for every call",
        "system_message_sha256": [_sha256_text(s) for s in systems],
        "system_chars": [len(s) for s in systems],
        "fields": list(BUNDLE_FIELDS),
        "sources": {
            "dataset_sha256": _sha256_file(Path(data_path)),
            "benchmark_pages_sha256": _sha256_file(pages_path),
            "reference_runs_sha256": {
                s: _sha256_file(Path(reference_dir) / f"detector_gap_{s}.json")
                for s in subsets},
            "reference_dir": Path(reference_dir).name},
        "chunker": {"function": "hnav.stage0.m2_retrieval_calibration.build_chunks",
                    "chunk_size": detector_gap.CHUNK_SIZE, "fallback": False,
                    "injected": chunker is not None,
                    "nltk": _module_version("nltk"),
                    "tiktoken": _module_version("tiktoken")},
    }
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / (BUNDLE_NAME + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        for c in calls:
            f.write(json.dumps({k: c[k] for k in BUNDLE_FIELDS}, ensure_ascii=False) + "\n")
    os.replace(tmp, out / BUNDLE_NAME)
    (out / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


# --------------------------------------------------------------------------- run

def load_bundle(path: Path | str) -> list[dict]:
    """The bundle, with its contract checked: exactly the prompt-only fields, the sha and
    the length consistent with the text, ids unique."""
    calls, seen = [], set()
    for n, row in enumerate(read_jsonl(path), 1):
        if not isinstance(row, dict) or set(row) != set(BUNDLE_FIELDS):
            raise ResultsError(f"bundle line {n}: fields {sorted(row)} are not exactly "
                               f"{sorted(BUNDLE_FIELDS)}")
        if prompt_sha(row["user"]) != row["prompt_sha"] or \
                len(row["user"]) != row["prompt_chars"]:
            raise ResultsError(f"bundle line {n} ({row['id']}): the prompt text does not "
                               "match its recorded sha or length")
        if row["id"] in seen:
            raise ResultsError(f"bundle line {n}: duplicate id {row['id']}")
        seen.add(row["id"])
        calls.append(row)
    return calls


def claude_command(executable: str, system: str, model: str,
                   effort: str | None = None) -> list[str]:
    """The flags of `paraphrase.ClaudeCliBackend.command`, with the bundle's system
    message. The user prompt goes in on standard input."""
    cmd = [executable, "-p",
           "--system-prompt", system,
           "--tools", "",
           "--output-format", "json",
           "--model", model,
           "--strict-mcp-config",
           "--disable-slash-commands",
           "--no-session-persistence",
           "--setting-sources", "",
           "--safe-mode"]
    if effort:
        cmd += ["--effort", effort]
    return cmd


def _recorded_flags(cmd: list[str], system: str) -> list[str]:
    """The command as recorded: the system message replaced by its sha256."""
    return [f"<system sha256:{_sha256_text(system)}>" if x == system else x for x in cmd]


def cli_version(executable: str, cwd: Path) -> str:
    try:
        proc = subprocess.run([executable, "--version"], capture_output=True, text=True,
                              cwd=cwd, timeout=60)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise BackendCallError(f"cannot run {executable} --version: {e}") from None
    if proc.returncode != 0:
        raise BackendCallError(f"{executable} --version exited with {proc.returncode}")
    return proc.stdout.strip()


def call_once(call: dict, *, executable: str, model: str, workdir: Path, version: str,
              effort: str | None, timeout: float, repeat: int, repo: Path = REPO) -> dict:
    """One call; always returns a record. `error` is None only for a call that exited with
    status 0 and returned a result envelope that reports success."""
    cmd = claude_command(executable, call["system"], model, effort)
    rec = {
        "id": call["id"], "repeat": repeat, "subset": call["subset"], "arm": call["arm"],
        "index": call["index"], "prompt_sha": call["prompt_sha"],
        "prompt_chars": call["prompt_chars"], "system_chars": len(call["system"]),
        "call_made": True, "reused_from": None,
        "model_requested": model, "model": None, "model_usage": None,
        "cli_version": version, "flags": _recorded_flags(cmd, call["system"]),
        "effort": effort, "started_at_utc": _now(), "duration_s": None,
        "duration_ms": None, "duration_api_ms": None,
        "tokens": {k: None for k in TOKEN_FIELDS}, "num_turns": None,
        "total_cost_usd": None, "answer": None, "exit_status": None,
        "stdout_sha256": None, "error": None,
    }
    try:
        check_workdir(workdir, repo)          # still empty, still outside the repository
        t0 = time.monotonic()
        try:
            proc = subprocess.run(cmd, input=call["user"], capture_output=True, text=True,
                                  cwd=workdir, timeout=timeout)
        except (OSError, subprocess.TimeoutExpired) as e:
            raise BackendCallError(f"cannot run {executable}: {e}") from None
        rec["duration_s"] = round(time.monotonic() - t0, 3)
        rec["exit_status"] = proc.returncode
        rec["stdout_sha256"] = _sha256_text(proc.stdout)
        if proc.returncode != 0:
            raise BackendCallError(f"{executable} exited with {proc.returncode}: "
                                   f"{proc.stderr.strip()[:300]}")
        env = ClaudeCliBackend._envelope(proc.stdout)
        usage = env.get("usage") or {}
        rec["tokens"] = {k: usage.get(k) for k in TOKEN_FIELDS}
        rec["model_usage"] = env.get("modelUsage") or None
        models = sorted((env.get("modelUsage") or {}).keys())
        rec["model"] = "+".join(models) if models else None
        for k in ("duration_ms", "duration_api_ms", "num_turns", "total_cost_usd"):
            rec[k] = env.get(k)
        if env.get("is_error") or env.get("subtype", "success") != "success":
            raise BackendCallError(
                f"{executable} reported an error: subtype={env.get('subtype')!r} "
                f"result={str(env.get('result'))[:300]!r}")
        if not isinstance(env.get("result"), str):
            raise BackendCallError("the result envelope holds no answer text")
        rec["answer"] = env["result"]
    except BackendCallError as e:
        rec["error"] = f"{type(e).__name__}: {e}"
    return rec


def _ok(rec: dict) -> bool:
    return rec.get("error") is None and isinstance(rec.get("answer"), str)


def run_bundle(bundle_path: Path | str, results_dir: Path | str, *, model: str,
               allow_model_calls: bool = False, workdir: Path | str | None = None,
               executable: str = "claude", limit: int | None = None, repeats: int = 1,
               subsets=None, arms=None, effort: str | None = None, timeout: float = 900.0,
               reuse_identical: bool = True, repo: Path = REPO, env=None) -> dict:
    """Run the bundle. Returns counts for this invocation.

    * `limit` caps the calls MADE by this invocation (recorded and reused ones are free).
    * `repeats` K runs every selected call K times (repeat 0..K-1), each its own record.
    * A call already recorded as successful for (id, repeat) is not made again.
    * With `reuse_identical`, a line whose system and user prompt are byte-identical to a
      call already answered in the same subset and repeat (the filtered arm of a question
      on which the plan deletes nothing) takes that answer and is recorded with
      `call_made: false`; the local harness does the same through its prompt cache.
    * The first failed call is recorded and stops the run; a later invocation retries it.
    """
    if not allow_model_calls:
        raise ModelCallsNotAllowed(
            "`run` calls a language model and refuses to start without --allow-model-calls. "
            "The authors pass that flag, from a plain shell, after the model is chosen.")
    env = os.environ if env is None else env
    inside = [v for v in AGENT_SESSION_VARS if env.get(v)]
    if inside:
        raise AgentSessionRefused(
            f"started from inside a Claude Code session ({', '.join(inside)} set). The "
            "answering-model run is never made by an agent; run it from a plain shell.")
    if not model:
        raise ValueError("--model is required")
    if repeats < 1:
        raise ValueError("--repeats must be at least 1")
    if limit is not None and limit < 0:
        raise ValueError("--limit must not be negative")
    subsets = check_subsets(subsets or SUBSETS)
    arms = tuple(arms or ARMS)
    if [a for a in arms if a not in ARMS]:
        raise ValueError(f"arms {list(arms)} not in {list(ARMS)}")

    bundle_path = outside_repo(bundle_path, "bundle", repo)
    results = outside_repo(results_dir, "results directory", repo)
    if workdir is None:
        workdir = tempfile.mkdtemp(prefix="hosted-reference-")
    else:
        _refuse_inside_repo(Path(workdir), repo)      # before anything is created
        Path(workdir).mkdir(parents=True, exist_ok=True)
    workdir = check_workdir(Path(workdir), repo)
    if workdir == results or workdir == bundle_path.parent:
        raise ResultsError("the working directory must be a directory of its own")

    bundle = load_bundle(bundle_path)
    by_id = {c["id"]: c for c in bundle}
    calls = [c for c in bundle if c["subset"] in subsets and c["arm"] in arms]
    results.mkdir(parents=True, exist_ok=True)
    calls_path = results / CALLS_NAME

    done: dict[tuple[str, int], dict] = {}
    answered: dict[tuple[str, str, int], dict] = {}   # (subset, prompt, repeat) -> record

    def prompt_key(c: dict, repeat: int) -> tuple[str, str, int]:
        return c["subset"], _sha256_text(c["system"] + "\0" + c["user"]), repeat

    if calls_path.exists():
        for rec in read_jsonl(calls_path):
            c = by_id.get(rec.get("id"))
            if c is None or c["prompt_sha"] != rec.get("prompt_sha"):
                raise ResultsError(f"{calls_path}: record {rec.get('id')!r} is not a call "
                                   "of this bundle; the results belong to another bundle")
            if not _ok(rec):
                continue
            if rec.get("model_requested") != model:
                raise ResultsError(
                    f"{calls_path} holds calls of model {rec.get('model_requested')!r}; "
                    f"this run asks for {model!r}. One results directory per model.")
            done[(rec["id"], rec["repeat"])] = rec
            if rec.get("call_made"):
                answered.setdefault(prompt_key(c, rec["repeat"]), rec)

    summary = {"selected": len(calls) * repeats, "already_recorded": 0, "calls_made": 0,
               "reused": 0, "failed": 0, "not_reached": 0, "stopped": None,
               "results": str(calls_path), "workdir": str(workdir)}
    version = None
    todo = [(r, c) for r in range(repeats) for c in calls]
    with open(calls_path, "a", encoding="utf-8") as out:
        def write(rec: dict) -> None:
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()

        for n, (repeat, c) in enumerate(todo):
            if (c["id"], repeat) in done:
                summary["already_recorded"] += 1
                continue
            src = answered.get(prompt_key(c, repeat)) if reuse_identical else None
            if src is not None:
                rec = dict(src)
                rec.update(id=c["id"], arm=c["arm"], index=c["index"], call_made=False,
                           reused_from=src["id"], tokens={k: None for k in TOKEN_FIELDS},
                           duration_s=None, duration_ms=None, duration_api_ms=None,
                           total_cost_usd=None, model_usage=None, stdout_sha256=None)
                write(rec)
                done[(c["id"], repeat)] = rec
                summary["reused"] += 1
                continue
            if limit is not None and summary["calls_made"] >= limit:
                summary["not_reached"] = sum(
                    1 for r2, c2 in todo[n:] if (c2["id"], r2) not in done)
                summary["stopped"] = f"--limit {limit} reached"
                break
            if version is None:
                version = cli_version(executable, workdir)
            rec = call_once(c, executable=executable, model=model, workdir=workdir,
                            version=version, effort=effort, timeout=timeout,
                            repeat=repeat, repo=repo)
            write(rec)
            summary["calls_made"] += 1
            if not _ok(rec):
                summary["failed"] += 1
                summary["not_reached"] = sum(
                    1 for r2, c2 in todo[n + 1:] if (c2["id"], r2) not in done)
                summary["stopped"] = f"call {c['id']} failed: {rec['error']}"
                break
            done[(c["id"], repeat)] = rec
            answered.setdefault(prompt_key(c, repeat), rec)
    return summary


# --------------------------------------------------------------------------- smoke-check

def input_tokens_total(tokens: dict) -> int | None:
    """Everything the model read: uncached input plus both cache fields."""
    if not isinstance(tokens, dict) or tokens.get("input_tokens") is None:
        return None
    return sum(int(tokens.get(k) or 0) for k in
               ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))


def least_squares(xs: list[float], ys: list[float]) -> dict | None:
    """y = a + b x by ordinary least squares, or None when x does not vary."""
    n = len(xs)
    if n < 2:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0:
        return None
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    a = my - b * mx
    resid = [y - (a + b * x) for x, y in zip(xs, ys)]
    return {"a": a, "b": b, "n": n, "max_abs_residual": max(abs(r) for r in resid)}


def smoke_check(records: list[dict]) -> dict:
    """Numbers only. Per call that was made and succeeded: our characters (system + user),
    the reported input tokens (uncached + cache creation + cache read), their ratio, the
    output tokens and the length of the answer. Over all of them: the fit
    input_tokens = a + b * chars, where `a` estimates what reached the model besides our
    prompt, in tokens."""
    rows, skipped = [], {"failed": 0, "reused": 0, "no_token_count": 0}
    for r in records:
        if not _ok(r):
            skipped["failed"] += 1
            continue
        if not r.get("call_made", True):
            skipped["reused"] += 1
            continue
        total = input_tokens_total(r.get("tokens"))
        if total is None:
            skipped["no_token_count"] += 1
            continue
        chars = int(r["prompt_chars"]) + int(r.get("system_chars") or 0)
        t = r["tokens"]
        rows.append({
            "id": r["id"], "repeat": r.get("repeat", 0), "subset": r["subset"],
            "arm": r["arm"], "index": r["index"], "model": r.get("model"),
            "n_models_in_usage": len(r["model_usage"]) if r.get("model_usage") else None,
            "num_turns": r.get("num_turns"), "chars": chars,
            "input_tokens": t.get("input_tokens"),
            "cache_creation_input_tokens": t.get("cache_creation_input_tokens"),
            "cache_read_input_tokens": t.get("cache_read_input_tokens"),
            "input_tokens_total": total, "tokens_per_char": total / chars,
            "output_tokens": t.get("output_tokens"),
            "answer_chars": len(r["answer"]), "answer_words": len(r["answer"].split()),
        })
    ratios = [x["tokens_per_char"] for x in rows]
    outs = [x["output_tokens"] for x in rows if x["output_tokens"] is not None]
    fit = least_squares([float(x["chars"]) for x in rows],
                        [float(x["input_tokens_total"]) for x in rows])
    return {
        "n_calls": len(rows), "skipped": skipped, "calls": rows,
        "tokens_per_char": ({"min": min(ratios), "max": max(ratios),
                             "mean": sum(ratios) / len(ratios)} if ratios else None),
        "fit_input_tokens_vs_chars": fit,
        "estimated_overhead_tokens": fit["a"] if fit else None,
        "output_tokens": ({"min": min(outs), "max": max(outs), "sum": sum(outs)}
                          if outs else None),
        "models": sorted({x["model"] for x in rows if x["model"]}),
        "note": "No threshold is applied. tokens_per_char should be stable across calls; "
                "the intercept `a` of the fit is the estimated number of input tokens "
                "that did not come from our prompt; output_tokens well above the answer "
                "length means tokens were spent on something other than the answer.",
    }


def format_smoke(rep: dict) -> str:
    lines = [f"{'subset':7} {'arm':18} {'idx':>3} {'rep':>3} {'chars':>8} {'in':>7} "
             f"{'cache_w':>7} {'cache_r':>7} {'in_total':>8} {'tok/char':>8} {'out':>5} "
             f"{'words':>5} {'turns':>5}"]
    for x in rep["calls"]:
        def n(v):
            return "-" if v is None else str(v)
        lines.append(
            f"{x['subset']:7} {x['arm']:18} {x['index']:>3} {x['repeat']:>3} "
            f"{x['chars']:>8} {n(x['input_tokens']):>7} "
            f"{n(x['cache_creation_input_tokens']):>7} "
            f"{n(x['cache_read_input_tokens']):>7} {x['input_tokens_total']:>8} "
            f"{x['tokens_per_char']:>8.4f} {n(x['output_tokens']):>5} "
            f"{x['answer_words']:>5} {n(x['num_turns']):>5}")
    lines.append(f"calls: {rep['n_calls']}  skipped: {rep['skipped']}  "
                 f"models: {rep['models']}")
    if rep["tokens_per_char"]:
        t = rep["tokens_per_char"]
        lines.append(f"tokens per character: min {t['min']:.4f}  mean {t['mean']:.4f}  "
                     f"max {t['max']:.4f}")
    fit = rep["fit_input_tokens_vs_chars"]
    if fit:
        lines.append(f"fit input_tokens = a + b*chars over {fit['n']} calls: "
                     f"a = {fit['a']:.1f} tokens (estimated overhead), "
                     f"b = {fit['b']:.5f} tokens/char, "
                     f"max |residual| = {fit['max_abs_residual']:.1f} tokens")
    else:
        lines.append("fit input_tokens = a + b*chars: not determined (fewer than two "
                     "calls, or all prompts of the same length)")
    if rep["output_tokens"]:
        o = rep["output_tokens"]
        lines.append(f"output tokens: min {o['min']}  max {o['max']}  sum {o['sum']}")
    lines.append(rep["note"])
    return "\n".join(lines)


# --------------------------------------------------------------------------- score

def truncate_answer(text: str, n_tokens: int = TRUNCATE_TOKENS) -> str:
    """First line of the stripped answer, then at most its first `n_tokens`
    whitespace-separated tokens. An approximation of the local models' cap of 10 generated
    tokens: a whitespace token is usually more than one model token, so this cut is the
    more generous of the two."""
    lines = (text or "").strip().splitlines()
    return " ".join(lines[0].split()[:n_tokens]) if lines else ""


def load_strata(path: Path | str, subset: str) -> dict[int, str]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = [r for r in payload["subsets"] if r["subset"] == subset]
    if len(rows) != 1:
        raise ResultsError(f"{path}: {len(rows)} strata blocks for {subset}")
    out = {}
    for stratum, indices in rows[0]["indices"].items():
        for i in indices:
            out[int(i)] = stratum
    return out


def _rate(k: int, n: int) -> float | None:
    return k / n if n else None


def score_results(records: list[dict], *, data_path: Path | str = DATA,
                  strata_path: Path | str = STRATA,
                  reference_dir: Path | str | None = REFERENCE_DIR, subsets=None) -> dict:
    """Join the recorded answers with the reference answers and score both ways.

    With `reference_dir`, every record's prompt sha is checked against the committed run
    for its (subset, arm, question), which ties each answer to the question it is scored
    on. Per subset and per repeat; nothing is pooled across subsets.
    """
    from hnav.labeling.counterfactual import substring_exact_match  # noqa: PLC0415
    from hnav.stage1.strict_score import question_values, strict_detail  # noqa: PLC0415

    ok = [r for r in records if _ok(r)]
    present = sorted({r["subset"] for r in ok}, key=lambda s: SUBSETS.index(s)
                     if s in SUBSETS else 99)
    subsets = check_subsets(subsets or present)
    data = json.loads(Path(data_path).read_text(encoding="utf-8"))
    items = {_subset_of(i): i for i in data if _subset_of(i) in subsets}
    out_subsets = []
    for s in subsets:
        if s not in items:
            raise ResultsError(f"no dataset item for {s}")
        answers = items[s]["answers"]
        strata = load_strata(strata_path, s)
        # Offline labels: the other values of each question's key in the store.
        values = {v["index"]: v for v in question_values(items[s])}
        ref = None
        if reference_dir is not None:
            ref = {q["index"]: q for q in load_reference(Path(reference_dir), s)}
        latest: dict[tuple[int, int, str], dict] = {}
        for r in ok:
            if r["subset"] != s:
                continue
            if r["arm"] not in ARMS or not 0 <= r["index"] < len(answers):
                raise ResultsError(f"record {r['id']}: unknown arm or question")
            if ref is not None and \
                    ref[r["index"]]["arms"][r["arm"]]["prompt_sha"] != r["prompt_sha"]:
                raise ResultsError(
                    f"record {r['id']} ({s} question {r['index']} arm {r['arm']}): its "
                    "prompt sha is not that of the committed run")
            latest[(r.get("repeat", 0), r["index"], r["arm"])] = r
        models = sorted({r["model"] for r in latest.values() if r.get("model")})
        requested = sorted({r["model_requested"] for r in latest.values()
                            if r.get("model_requested")})
        repeats = []
        for rep in sorted({k[0] for k in latest}):
            per_question = []
            for qi in sorted({k[1] for k in latest if k[0] == rep}):
                if qi not in strata:
                    raise ResultsError(f"{s} question {qi}: no stratum recorded")
                truths = answers[qi]
                other = values[qi]["superseded"] if qi in values else []
                row = {"index": qi, "stratum": strata[qi], "superseded_values": other,
                       "arms": {}}
                for arm in ARMS:
                    r = latest.get((rep, qi, arm))
                    if r is None:
                        continue
                    cut = truncate_answer(r["answer"])
                    d_full = strict_detail(r["answer"], truths, other)
                    d_cut = strict_detail(cut, truths, other)
                    row["arms"][arm] = {
                        "output": r["answer"],
                        "correct": bool(substring_exact_match(r["answer"], truths)),
                        "output_truncated": cut,
                        "correct_truncated": bool(substring_exact_match(cut, truths)),
                        "correct_strict": d_full["strict"],
                        "correct_strict_truncated": d_cut["strict"],
                        "both_values": d_full["both_values"],
                        "both_values_truncated": d_cut["both_values"],
                        "superseded_only": d_full["superseded_only"],
                        "superseded_only_truncated": d_cut["superseded_only"],
                        "prompt_chars": r["prompt_chars"], "prompt_sha": r["prompt_sha"],
                        "input_tokens_total": input_tokens_total(r.get("tokens")),
                        "output_tokens": (r.get("tokens") or {}).get("output_tokens"),
                        "call_made": r.get("call_made", True),
                        "reused_from": r.get("reused_from")}
                per_question.append(row)
            by_stratum = {}
            names = ["all"] + sorted({q["stratum"] for q in per_question})
            for name in names:
                qs = [q for q in per_question if name == "all" or q["stratum"] == name]
                arms_out = {}
                for arm in ARMS:
                    got = [q["arms"][arm] for q in qs if arm in q["arms"]]
                    k_full = sum(a["correct"] for a in got)
                    k_cut = sum(a["correct_truncated"] for a in got)
                    arms_out[arm] = {"n": len(got), "n_correct": k_full,
                                     "accuracy": _rate(k_full, len(got)),
                                     "n_correct_truncated": k_cut,
                                     "accuracy_truncated": _rate(k_cut, len(got))}
                both = [q["arms"] for q in qs if all(a in q["arms"] for a in ARMS)]
                paired = {"n_paired": len(both)}
                for label, field in (("full", "correct"), ("truncated", "correct_truncated")):
                    paired[label] = {
                        "helped": sum(a["detector_suppress"][field]
                                      and not a["native"][field] for a in both),
                        "harmed": sum(a["native"][field]
                                      and not a["detector_suppress"][field] for a in both)}
                # The strict score, in a block of its own beside the unchanged ones.
                strict_arms = {}
                for arm in ARMS:
                    got = [q["arms"][arm] for q in qs if arm in q["arms"]]
                    k_full = sum(a["correct_strict"] for a in got)
                    k_cut = sum(a["correct_strict_truncated"] for a in got)
                    strict_arms[arm] = {
                        "n": len(got), "n_correct": k_full,
                        "accuracy": _rate(k_full, len(got)),
                        "n_correct_truncated": k_cut,
                        "accuracy_truncated": _rate(k_cut, len(got)),
                        "n_both_values": sum(a["both_values"] for a in got),
                        "n_both_values_truncated": sum(a["both_values_truncated"]
                                                       for a in got),
                        "n_superseded_only": sum(a["superseded_only"] for a in got),
                        "n_superseded_only_truncated": sum(
                            a["superseded_only_truncated"] for a in got)}
                strict_paired = {"n_paired": len(both)}
                for label, field in (("full", "correct_strict"),
                                     ("truncated", "correct_strict_truncated")):
                    strict_paired[label] = {
                        "helped": sum(a["detector_suppress"][field]
                                      and not a["native"][field] for a in both),
                        "harmed": sum(a["native"][field]
                                      and not a["detector_suppress"][field] for a in both)}
                by_stratum[name] = {"n_questions": len(qs), "arms": arms_out,
                                    "paired_vs_native": paired,
                                    "strict": {"arms": strict_arms,
                                               "paired_vs_native": strict_paired}}
            tokens = {}
            for arm in ARMS:
                got = [q["arms"][arm] for q in per_question if arm in q["arms"]]
                made = [a for a in got if a["call_made"]]
                tokens[arm] = {
                    "n_calls_made": len(made), "n_reused": len(got) - len(made),
                    "prompt_chars": sum(a["prompt_chars"] for a in got),
                    "input_tokens_total": sum(a["input_tokens_total"] or 0 for a in made),
                    "output_tokens": sum(a["output_tokens"] or 0 for a in made)}
            repeats.append({"repeat": rep, "n_questions_scored": len(per_question),
                            "by_stratum": by_stratum, "tokens": tokens,
                            "per_question": per_question})
        scored = sorted({k[1] for k in latest})
        out_subsets.append({"subset": s, "n_questions_dataset": len(answers),
                            "model": models, "model_requested": requested,
                            "strict_labels": {
                                "n_questions_with_another_value": sum(
                                    bool(values[q]["superseded"]) for q in scored
                                    if q in values),
                                "n_conflicted_without_another_value": sum(
                                    strata.get(q) == "conflicted"
                                    and not (q in values and values[q]["superseded"])
                                    for q in scored),
                                "n_nested_values": sum(
                                    bool(values[q]["nested"]) for q in scored
                                    if q in values)},
                            "repeats": repeats})
    return {
        "generated_at_utc": _now(), "arms": list(ARMS),
        "grader": "hnav.labeling.counterfactual.substring_exact_match",
        "scorings": {
            "correct": "the full answer text",
            "correct_truncated": f"first line of the stripped answer, then at most its "
                                 f"first {TRUNCATE_TOKENS} whitespace-separated tokens",
            "decision": "open: the local models are cut at 10 generated tokens and the "
                        "hosted model cannot be; both scores are reported and the "
                        "authors choose",
            "correct_strict": "hnav.stage1.strict_score.strict_detail on the full "
                              "answer: a current value is contained and no other value "
                              "of the questioned key is (nested values: the longer "
                              "occurrence owns the shorter)",
            "correct_strict_truncated": "the same on the truncated answer",
            "strict_blocks": "by_stratum[*]['strict'] mirrors 'arms' and "
                             "'paired_vs_native' under the strict score; a question "
                             "whose key has no other value in the store scores the "
                             "same both ways"},
        "strata_source": str(Path(strata_path).name),
        "reference_check": Path(reference_dir).name if reference_dir is not None else None,
        "n_records": len(records), "n_records_failed": len(records) - len(ok),
        "pooled_across_subsets": False, "results": out_subsets}


def format_score(payload: dict) -> str:
    def pct(x):
        return "   -  " if x is None else f"{100 * x:6.1f}"
    lines = []
    for res in payload["results"]:
        for rep in res["repeats"]:
            lines.append(f"{res['subset']}  repeat {rep['repeat']}  model {res['model']}  "
                         f"questions scored {rep['n_questions_scored']}")
            lines.append(f"  {'stratum':11} {'arm':18} {'n':>4} {'full %':>7} {'cut %':>7} "
                         f"{'strict %':>8} {'strict cut %':>12} {'both':>4} {'both cut':>8}")
            for name, block in rep["by_stratum"].items():
                for arm in ARMS:
                    a = block["arms"][arm]
                    t = block["strict"]["arms"][arm]
                    lines.append(f"  {name:11} {arm:18} {a['n']:>4} "
                                 f"{pct(a['accuracy']):>7} {pct(a['accuracy_truncated']):>7} "
                                 f"{pct(t['accuracy']):>8} {pct(t['accuracy_truncated']):>12} "
                                 f"{t['n_both_values']:>4} {t['n_both_values_truncated']:>8}")
                p = block["paired_vs_native"]
                lines.append(f"  {name:11} paired n={p['n_paired']}: full helped "
                             f"{p['full']['helped']} harmed {p['full']['harmed']}; "
                             f"cut helped {p['truncated']['helped']} harmed "
                             f"{p['truncated']['harmed']}")
                sp = block["strict"]["paired_vs_native"]
                lines.append(f"  {name:11} paired strict: full helped "
                             f"{sp['full']['helped']} harmed {sp['full']['harmed']}; "
                             f"cut helped {sp['truncated']['helped']} harmed "
                             f"{sp['truncated']['harmed']}")
    lines.append("full = whole answer; cut = first line, first "
                 f"{TRUNCATE_TOKENS} whitespace tokens. Which one is reported is open.")
    lines.append("strict = a current value and no other value of the questioned key; "
                 "both = answers that name both.")
    return "\n".join(lines)


# --------------------------------------------------------------------------- CLI

def _csv(text: str | None) -> list[str] | None:
    return [x for x in text.split(",") if x] if text else None


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)

    e = sub.add_parser("export", help="rebuild, verify and write the prompt-only bundle")
    e.add_argument("--out", required=True, help="directory outside the repository")
    e.add_argument("--subsets", default=",".join(SUBSETS))
    e.add_argument("--reference-dir", default=str(REFERENCE_DIR))

    r = sub.add_parser("run", help="one `claude -p` call per bundle line")
    r.add_argument("--bundle", required=True, help="bundle.jsonl, outside the repository")
    r.add_argument("--results", required=True, help="directory outside the repository")
    r.add_argument("--model", required=True)
    r.add_argument("--workdir", help="empty directory outside the repository "
                                     "(default: a fresh temporary directory)")
    r.add_argument("--subsets", default=",".join(SUBSETS))
    r.add_argument("--arms", default=",".join(ARMS))
    r.add_argument("--limit", type=int, help="at most N calls made by this invocation")
    r.add_argument("--repeats", type=int, default=1,
                   help="independent runs of every selected call (3 on sh_64k)")
    r.add_argument("--effort", help="passed to the CLI as --effort and recorded")
    r.add_argument("--timeout", type=float, default=900.0)
    r.add_argument("--executable", default="claude")
    r.add_argument("--no-reuse-identical", action="store_true",
                   help="call the filtered arm even where its prompt equals the native one")
    r.add_argument("--allow-model-calls", action="store_true",
                   help="required; passed by the authors from a plain shell")

    s = sub.add_parser("smoke-check", help="input tokens against prompt length, per call")
    s.add_argument("--results", required=True, help="calls.jsonl")
    s.add_argument("--json", action="store_true", help="print the full report as JSON")

    c = sub.add_parser("score", help="score against the reference answers (in the repository)")
    c.add_argument("--results", required=True, help="calls.jsonl")
    c.add_argument("--out", help="write the full JSON here")
    c.add_argument("--subsets")
    c.add_argument("--reference-dir", default=str(REFERENCE_DIR))
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "export":
            m = export_bundle(args.out, subsets=_csv(args.subsets),
                              reference_dir=args.reference_dir)
            for s, row in m["subsets"].items():
                for arm, a in row["arms"].items():
                    print(f"{s:7} {arm:18} verified {a['n_verified']:>4}  chars total "
                          f"{a['prompt_chars_total']:>9}  min {a['prompt_chars_min']:>7}  "
                          f"max {a['prompt_chars_max']:>7}")
                print(f"{s:7} questions with the same prompt in both arms: "
                      f"{row['n_questions_identical_across_arms']} of {row['n_questions']}")
            print(f"{m['n_calls']} calls verified against the committed run; bundle in "
                  f"{Path(args.out).resolve()}")
        elif args.command == "run":
            summary = run_bundle(
                args.bundle, args.results, model=args.model,
                allow_model_calls=args.allow_model_calls, workdir=args.workdir,
                executable=args.executable, limit=args.limit, repeats=args.repeats,
                subsets=_csv(args.subsets), arms=_csv(args.arms), effort=args.effort,
                timeout=args.timeout, reuse_identical=not args.no_reuse_identical)
            print(json.dumps(summary, indent=2))
            return 1 if summary["failed"] else 0
        elif args.command == "smoke-check":
            rep = smoke_check(read_jsonl(args.results))
            print(json.dumps(rep, indent=2) if args.json else format_smoke(rep))
        else:
            payload = score_results(read_jsonl(args.results), subsets=_csv(args.subsets),
                                    reference_dir=args.reference_dir)
            if args.out:
                Path(args.out).write_text(json.dumps(payload, indent=2, ensure_ascii=False)
                                          + "\n", encoding="utf-8")
            print(format_score(payload))
    except (ModelCallsNotAllowed, AgentSessionRefused) as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    except (ExportError, ResultsError, BackendCallError, ValueError) as e:
        print(f"stopped: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
