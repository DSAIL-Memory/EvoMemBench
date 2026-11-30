"""Rewording step of the test-set generator: plan.jsonl -> reworded.jsonl.  [offline]

Design: paper/PROTOCOL_TESTSET_DESIGN.md, sections 4 and 7.

    python hnav/labeling/genset/paraphrase.py --plan plan.jsonl --out reworded.jsonl \
        --log rewording_log.jsonl --backend stub|claude-cli|openai-compatible \
        [--model M] [--effort high] [--batch-size N] [--workdir DIR] [--allow-model-calls]

The two real backends (claude-cli, openai-compatible) refuse to start without
--allow-model-calls. The authors pass that flag only after the protocol is registered and
the rewording model is chosen; before that day the step runs on the stub backend and on
fakes in the tests.

What the step does, per record of the plan:

* A record whose `frame_source` is set (new version of a same-frame key) is never sent to a
  model. Its text is the accepted sentence of the source record with the source's value
  replaced by its own (exactly one occurrence), `rewording.source = "copied"`.
* A look-alike whose `lookalike_frame_source` is set is never sent to a model either. Its
  text is the accepted sentence of that version of its key with the subject replaced by
  its own and the value replaced by its own (each exactly one occurrence),
  `rewording.source = "copied"`.
* Every other record is reworded by the backend at its own level, in batches. A candidate
  is accepted only if the filter (filters.py) passes; for the source of a same-frame key
  the copy derived from it must pass too; for the two versions of a different-frame key
  the masked frames must differ. A refused attempt is logged with the rule that refused it.
  After three refused attempts the record takes a hand-written level 2 frame from
  data/fallback_frames.json and is flagged.
* The run is resumable: records already in the output are not sent again, and refusals
  recorded in the log count towards the three attempts. To start over, delete both the
  output and the log.

Reasoning effort. `--effort` (low, medium, high, xhigh, max) is passed to the claude-cli
backend as `claude --effort <level>`; it is written into every line of the log, into the
`rewording` object of every record and, through assembly, into the manifest. Without the
option no effort is passed and `null` is recorded. A run cannot be resumed at another
effort than the one its output was written with.

Several stores in parallel. One process per store, each with its own plan, output, log
and working directory; nothing is shared, so the processes cannot disturb each other:

    for S in dev1 dev2; do
      python hnav/labeling/genset/paraphrase.py --plan $OUT/$S/plan.jsonl \
          --out $OUT/$S/reworded.jsonl --log $OUT/$S/rewording_log.jsonl \
          --backend claude-cli --model claude-sonnet-5-5 --effort high \
          --workdir $WORK/$S --allow-model-calls > $OUT/$S/rewording.stdout 2>&1 &
    done; wait

($WORK must lie outside the repository.) That two processes do not write one file is
enforced, not assumed: a run holds an exclusive lock (`flock` on `<file>.lock`) on its
output, on its log and, for claude-cli, on its working directory for as long as it runs,
and a second process that names any of the three stops at once with exit status 1. The
lock dies with the process, so a killed run leaves nothing to clean up; the empty
`.lock` files may be deleted.

Standard library only; no language-model client is imported.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

try:  # POSIX
    import fcntl
except ImportError:  # Windows: msvcrt locks a byte range instead
    fcntl = None
    import msvcrt

REPO = Path(__file__).resolve().parents[3]
if __package__ in (None, ""):  # run as a script
    sys.path.insert(0, str(REPO))

from hnav.labeling.genset import filters  # noqa: E402

HERE = Path(__file__).resolve().parent
PROMPT_PATHS = {"L1": HERE / "prompts" / "reword_L1.txt",
                "L2": HERE / "prompts" / "reword_L2.txt"}
FALLBACK_FRAMES_PATH = HERE / "data" / "fallback_frames.json"

LEVELS = ("L1", "L2")
MAX_ATTEMPTS = 3
DEFAULT_BATCH_SIZE = 20
REAL_BACKENDS = ("claude-cli", "openai-compatible")
EFFORTS = ("low", "medium", "high", "xhigh", "max")      # `claude --help`, 25 Nov 2026
REQUIRED_FIELDS = ("record_id", "key_id", "relation_id", "subject", "value", "canonical",
                   "frame_condition", "level", "frame_source", "role")


class PlanError(ValueError):
    """The plan (or an existing output) does not meet the contract of section 7."""


class RewordingError(RuntimeError):
    """A record cannot be given a text by the rules; the message names the record."""


class ModelCallsNotAllowed(RuntimeError):
    """A real backend was requested without --allow-model-calls."""


class BackendError(RuntimeError):
    pass


class FileInUse(RuntimeError):
    """Another running process holds the lock of an output, a log or a working directory."""


def lock_path(path: Path | str) -> Path:
    path = Path(path)
    return path.with_name(path.name + ".lock")


def acquire_lock(path: Path | str):
    """An exclusive, non-blocking lock on `<path>.lock`; the open file is the handle.

    The lock belongs to the open file description, so it ends when the handle is
    closed or the process dies. Raises FileInUse when another process holds it.
    """
    lp = lock_path(path)
    lp.parent.mkdir(parents=True, exist_ok=True)
    handle = open(lp, "a+")
    try:
        if fcntl is not None:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        else:
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError:
        handle.close()
        raise FileInUse(f"{path} is in use by another rewording process (lock {lp}); "
                        "every store needs its own output, log and working directory") from None
    return handle


@contextlib.contextmanager
def exclusive(*paths):
    """Hold the locks of all `paths` for the duration of the block."""
    handles = []
    try:
        for path in sorted({str(Path(p).resolve()) for p in paths}):
            handles.append(acquire_lock(path))
        yield
    finally:
        for h in handles:
            if fcntl is not None:
                with contextlib.suppress(OSError):
                    os.unlink(h.name)       # still held: nobody else owns this file
                h.close()
            else:                           # Windows cannot delete an open file
                h.close()
                with contextlib.suppress(OSError):
                    os.unlink(h.name)


class BackendCallError(BackendError):
    """The call itself failed (exit status, transport, envelope). The run stops."""


class BackendOutputError(BackendError):
    """The call succeeded but the model's answer is not the JSON object asked for.
    Counts as a refused attempt for every record of the batch."""


# --------------------------------------------------------------------------- prompts

def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def prompt_text(level: str) -> str:
    if level not in PROMPT_PATHS:
        raise PlanError(f"unknown level {level!r}")
    return PROMPT_PATHS[level].read_text(encoding="utf-8")


def prompt_sha(level: str) -> str:
    return sha256_text(prompt_text(level))


def user_message(batch: list[dict]) -> str:
    """The batch as the model sees it: id, canonical sentence, subject, value."""
    items = [{"id": b["id"], "canonical": b["canonical"], "subject": b["subject"],
              "value": b["value"]} for b in batch]
    return json.dumps(items, ensure_ascii=False, indent=1)


def parse_model_json(text, batch_ids: list[str]) -> tuple[dict, list[str]]:
    """The model's answer as {id: sentence} restricted to the batch, plus the extra ids.

    A surrounding markdown code fence is tolerated; anything else that is not one JSON
    object raises BackendOutputError. Missing ids are simply absent from the result.
    """
    if not isinstance(text, str):
        raise BackendOutputError("model answer is not text")
    body = text.strip()
    fence = re.fullmatch(r"```[A-Za-z]*\s*\n(.*?)\n?```", body, flags=re.DOTALL)
    if fence:
        body = fence.group(1).strip()
    try:
        obj = json.loads(body)
    except json.JSONDecodeError as e:
        raise BackendOutputError(f"model answer is not JSON: {e}") from None
    if not isinstance(obj, dict):
        raise BackendOutputError("model answer is JSON but not an object")
    wanted = set(batch_ids)
    extra = sorted(k for k in obj if k not in wanted)
    return {k: v for k, v in obj.items() if k in wanted}, extra


def _empty_meta(model=None, version=None, effort=None) -> dict:
    return {"model": model, "version": version, "tokens": None, "duration_s": None,
            "raw_output_sha": None, "extra_ids": [], "error": None, "params": None,
            "effort": effort}


# --------------------------------------------------------------------------- backends
# Interface: reword(batch, level, attempt=1) -> {record_id: sentence}; after every call
# (also a failed one) `last_call` holds the metadata that goes into the log.

class StubBackend:
    """Deterministic, no model. Its sentences are not data; `model` is recorded as 'stub'."""
    name = "stub"
    version = "stub-1"
    effort = None

    def __init__(self):
        self.model = "stub"
        self.last_call = _empty_meta(self.model, self.version)

    @staticmethod
    def sentence(item: dict, level: str) -> str:
        core = item["canonical"].rstrip(". ")
        if level == "L1":
            return f"{core} indeed."
        if not core.startswith(item["subject"]):
            core = core[:1].lower() + core[1:]
        return f"That {core} is a fact."

    def reword(self, batch: list[dict], level: str, attempt: int = 1) -> dict:
        out = {b["id"]: self.sentence(b, level) for b in batch}
        raw = json.dumps(out, ensure_ascii=False, sort_keys=True)
        self.last_call = _empty_meta(self.model, self.version)
        self.last_call.update(duration_s=0.0, raw_output_sha=sha256_text(raw))
        return out


def _refuse_inside_repo(workdir: Path, repo: Path = REPO) -> Path:
    wd = Path(workdir).resolve()
    repo = Path(repo).resolve()
    if wd == repo or repo in wd.parents:
        raise BackendCallError(f"working directory {wd} is inside the repository {repo}")
    return wd


def check_workdir(workdir: Path, repo: Path = REPO) -> Path:
    """An existing, empty directory outside the repository."""
    wd = _refuse_inside_repo(workdir, repo)
    if not wd.is_dir():
        raise BackendCallError(f"working directory {wd} does not exist")
    if any(wd.iterdir()):
        raise BackendCallError(f"working directory {wd} is not empty")
    return wd


class ClaudeCliBackend:
    """One non-interactive `claude -p` call per batch.

    The call runs from an empty directory outside the repository, with the system prompt
    replaced by the committed level prompt, all tools off, no MCP server, no skills or
    slash commands, no setting source (user, project, local) and no saved session. The
    batch goes in on standard input; the JSON envelope on standard output gives the model
    identifier, the token counts and the duration.

    `effort` is the reasoning effort, passed as `--effort <level>`; None passes nothing.
    The working directory is locked for the life of the backend, so two processes cannot
    run their calls from one directory.
    """
    name = "claude-cli"

    def __init__(self, model: str, workdir: Path | str | None = None,
                 executable: str = "claude", timeout: float = 900.0, repo: Path = REPO,
                 effort: str | None = None):
        if not model:
            raise BackendCallError("the claude-cli backend needs --model")
        if effort is not None and effort not in EFFORTS:
            raise BackendCallError(f"unknown effort {effort!r}; the CLI knows {EFFORTS}")
        self.model = model
        self.effort = effort
        self.executable = executable
        self.timeout = timeout
        self.repo = repo
        if workdir is None:
            workdir = tempfile.mkdtemp(prefix="genset-reword-")
        else:
            _refuse_inside_repo(Path(workdir), repo)   # before anything is created
            Path(workdir).mkdir(parents=True, exist_ok=True)
        self.workdir = check_workdir(Path(workdir), repo)
        try:
            self._workdir_lock = acquire_lock(self.workdir)     # beside it, not inside
        except FileInUse as e:
            raise BackendCallError(str(e)) from None
        self._version: str | None = None
        self.last_call = _empty_meta(model, effort=effort)

    def command(self, level: str) -> list[str]:
        return [
            self.executable, "-p",
            *(("--effort", self.effort) if self.effort else ()),
            "--system-prompt", prompt_text(level),
            "--tools", "",
            "--output-format", "json",
            "--model", self.model,
            "--strict-mcp-config",
            "--disable-slash-commands",
            "--no-session-persistence",
            "--setting-sources", "",
            "--safe-mode",
        ]

    def version(self) -> str:
        if self._version is None:
            try:
                proc = subprocess.run([self.executable, "--version"], capture_output=True,
                                      text=True, cwd=self.workdir, timeout=60)
            except (OSError, subprocess.TimeoutExpired) as e:
                raise BackendCallError(f"cannot run {self.executable} --version: {e}") from None
            if proc.returncode != 0:
                raise BackendCallError(
                    f"{self.executable} --version exited with {proc.returncode}")
            self._version = proc.stdout.strip()
        return self._version

    def reword(self, batch: list[dict], level: str, attempt: int = 1) -> dict:
        self.last_call = _empty_meta(self.model, effort=self.effort)
        self.last_call["params"] = {"model_requested": self.model,
                                    "effort_requested": self.effort}
        try:
            self.last_call["version"] = self.version()
            check_workdir(self.workdir, self.repo)
            t0 = time.monotonic()
            try:
                proc = subprocess.run(self.command(level), input=user_message(batch),
                                      capture_output=True, text=True, encoding="utf-8",
                                      cwd=self.workdir, timeout=self.timeout)
            except (OSError, subprocess.TimeoutExpired) as e:
                raise BackendCallError(f"cannot run {self.executable}: {e}") from None
            self.last_call["duration_s"] = round(time.monotonic() - t0, 3)
            self.last_call["raw_output_sha"] = sha256_text(proc.stdout)
            if proc.returncode != 0:
                raise BackendCallError(
                    f"{self.executable} exited with {proc.returncode}: "
                    f"{proc.stderr.strip()[:300]}")
            envelope = self._envelope(proc.stdout)
            self._read_envelope(envelope)
            if envelope.get("is_error") or envelope.get("subtype", "success") != "success":
                raise BackendCallError(
                    f"{self.executable} reported an error: subtype="
                    f"{envelope.get('subtype')!r} result={str(envelope.get('result'))[:300]!r}")
            mapping, extra = parse_model_json(envelope.get("result"), [b["id"] for b in batch])
            self.last_call["extra_ids"] = extra
            return mapping
        except BackendError as e:
            self.last_call["error"] = f"{type(e).__name__}: {e}"
            raise

    @staticmethod
    def _envelope(stdout: str) -> dict:
        try:
            env = json.loads(stdout)
        except json.JSONDecodeError as e:
            raise BackendCallError(f"CLI output is not JSON: {e}") from None
        if isinstance(env, list):  # the verbose form is a list of events
            results = [x for x in env if isinstance(x, dict) and x.get("type") == "result"]
            env = results[-1] if results else None
        if not isinstance(env, dict) or env.get("type") != "result":
            raise BackendCallError("CLI output holds no object of type 'result'")
        return env

    def _read_envelope(self, env: dict) -> None:
        usage = env.get("usage") or {}
        self.last_call["tokens"] = {
            k: usage.get(k) for k in ("input_tokens", "output_tokens",
                                      "cache_creation_input_tokens",
                                      "cache_read_input_tokens")}
        models = sorted((env.get("modelUsage") or {}).keys())
        if models:
            self.last_call["model"] = "+".join(models)
        self.last_call["params"].update(
            duration_ms=env.get("duration_ms"), duration_api_ms=env.get("duration_api_ms"),
            total_cost_usd=env.get("total_cost_usd"), num_turns=env.get("num_turns"))
        if isinstance(env.get("duration_ms"), (int, float)):
            self.last_call["duration_s"] = env["duration_ms"] / 1000.0


class OpenAICompatibleBackend:
    """Chat completions over urllib, for a local vLLM server.

    The seed of a call is `seed + attempt - 1`, so a retry is not a replay of the refused
    attempt and the seed of an attempt does not depend on where a run was resumed.
    """
    name = "openai-compatible"
    effort = None

    def __init__(self, base_url: str, model: str, temperature: float, seed: int,
                 api_key: str | None = None, timeout: float = 900.0,
                 max_tokens: int | None = None):
        if not base_url or not model:
            raise BackendCallError("the openai-compatible backend needs --base-url and --model")
        if temperature is None or seed is None:
            raise BackendCallError(
                "the openai-compatible backend needs --temperature and --seed")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.temperature = float(temperature)
        self.seed = int(seed)
        self.api_key = api_key
        self.timeout = timeout
        self.max_tokens = max_tokens
        self.last_call = _empty_meta(model)

    def payload(self, batch: list[dict], level: str, attempt: int) -> dict:
        body = {"model": self.model,
                "messages": [{"role": "system", "content": prompt_text(level)},
                             {"role": "user", "content": user_message(batch)}],
                "temperature": self.temperature,
                "seed": self.seed + attempt - 1}
        if self.max_tokens is not None:
            body["max_tokens"] = self.max_tokens
        return body

    def reword(self, batch: list[dict], level: str, attempt: int = 1) -> dict:
        body = self.payload(batch, level, attempt)
        self.last_call = _empty_meta(self.model)
        self.last_call["params"] = {"model_requested": self.model, "base_url": self.base_url,
                                    "temperature": body["temperature"], "seed": body["seed"]}
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(self.base_url + "/chat/completions",
                                     data=json.dumps(body).encode("utf-8"),
                                     headers=headers, method="POST")
        try:
            t0 = time.monotonic()
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    raw = resp.read().decode("utf-8", errors="replace")
            except urllib.error.HTTPError as e:
                raise BackendCallError(f"HTTP {e.code} from {self.base_url}") from None
            except (urllib.error.URLError, OSError) as e:
                raise BackendCallError(f"cannot reach {self.base_url}: {e}") from None
            self.last_call["duration_s"] = round(time.monotonic() - t0, 3)
            self.last_call["raw_output_sha"] = sha256_text(raw)
            try:
                env = json.loads(raw)
                content = env["choices"][0]["message"]["content"]
            except (json.JSONDecodeError, KeyError, IndexError, TypeError) as e:
                raise BackendCallError(
                    f"server answer is not a chat completion: {type(e).__name__}") from None
            usage = env.get("usage") or {}
            self.last_call["tokens"] = {"input_tokens": usage.get("prompt_tokens"),
                                        "output_tokens": usage.get("completion_tokens")}
            self.last_call["model"] = env.get("model") or self.model
            self.last_call["version"] = env.get("system_fingerprint")
            mapping, extra = parse_model_json(content, [b["id"] for b in batch])
            self.last_call["extra_ids"] = extra
            return mapping
        except BackendError as e:
            self.last_call["error"] = f"{type(e).__name__}: {e}"
            raise


def make_backend(name: str, *, allow_model_calls: bool = False, model: str | None = None,
                 workdir: str | None = None, base_url: str | None = None,
                 temperature: float | None = None, seed: int | None = None,
                 api_key: str | None = None, executable: str = "claude",
                 effort: str | None = None):
    if name not in ("stub",) + REAL_BACKENDS:
        raise ValueError(f"unknown backend {name!r}")
    if effort is not None and name != "claude-cli":
        raise BackendCallError(f"--effort is passed to the claude-cli backend only; "
                               f"backend {name!r} has no such setting")
    if name == "stub":
        return StubBackend()
    if not allow_model_calls:
        raise ModelCallsNotAllowed(
            f"backend {name!r} calls a language model and refuses to start without "
            "--allow-model-calls. The authors pass that flag after the protocol is "
            "registered and the rewording model is chosen.")
    if name == "claude-cli":
        return ClaudeCliBackend(model=model, workdir=workdir, executable=executable,
                                effort=effort)
    return OpenAICompatibleBackend(base_url=base_url, model=model, temperature=temperature,
                                   seed=seed, api_key=api_key)


# --------------------------------------------------------------------------- plan, frames

class Rec:
    __slots__ = ("line", "data", "id")

    def __init__(self, line: str, data: dict):
        self.line = line
        self.data = data
        self.id = data["record_id"]

    def __getitem__(self, key):
        return self.data[key]


def load_plan(path: Path | str) -> list[Rec]:
    recs: list[Rec] = []
    seen: set[str] = set()
    with open(path, encoding="utf-8", newline="") as f:
        for n, raw in enumerate(f, 1):
            line = raw.rstrip("\r\n")
            if not line.strip():
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError as e:
                raise PlanError(f"plan line {n}: not JSON ({e})") from None
            if not isinstance(data, dict) or not line.endswith("}"):
                raise PlanError(f"plan line {n}: not a JSON object on one line")
            missing = [k for k in REQUIRED_FIELDS if k not in data]
            if missing:
                raise PlanError(f"plan line {n}: missing fields {missing}")
            rid = data["record_id"]
            if "text" in data or "rewording" in data:
                raise PlanError(f"record {rid}: already has 'text' or 'rewording'")
            if rid in seen:
                raise PlanError(f"record {rid}: duplicate record_id")
            seen.add(rid)
            if data["level"] not in LEVELS:
                raise PlanError(f"record {rid}: level {data['level']!r}")
            if data["frame_condition"] not in ("same", "different", "none"):
                raise PlanError(f"record {rid}: frame_condition {data['frame_condition']!r}")
            for k in ("subject", "value", "canonical"):
                if not isinstance(data[k], str) or not data[k]:
                    raise PlanError(f"record {rid}: field {k!r} is not a non-empty string")
            if not filters.occurrences(data["canonical"], data["subject"]) or not \
                    filters.value_spans_outside_subject(data["canonical"], data["subject"],
                                                        data["value"]):
                raise PlanError(f"record {rid}: canonical sentence lacks subject or value")
            recs.append(Rec(line, data))
    by_id = {r.id: r for r in recs}
    for r in recs:
        src_id = r["frame_source"]
        if src_id is None:
            continue
        src = by_id.get(src_id)
        if src is None:
            raise PlanError(f"record {r.id}: frame_source {src_id!r} is not in the plan")
        if src["frame_source"] is not None:
            raise PlanError(f"record {r.id}: frame_source {src_id!r} is itself a copy")
        if src["key_id"] != r["key_id"] or src["subject"] != r["subject"]:
            raise PlanError(f"record {r.id}: frame_source {src_id!r} has another key or subject")
        if r["frame_condition"] != "same" or src["frame_condition"] != "same":
            raise PlanError(f"record {r.id}: frame_source set outside a same-frame key")
    for r in recs:
        src_id = r.data.get("lookalike_frame_source")
        if src_id is None:
            continue
        src = by_id.get(src_id)
        if src is None:
            raise PlanError(f"record {r.id}: lookalike_frame_source {src_id!r} is not in the plan")
        if r["role"] != "lookalike" or r["frame_source"] is not None:
            raise PlanError(f"record {r.id}: lookalike_frame_source set on a record that "
                            "is not a look-alike")
        if copy_source(src) is not None:
            raise PlanError(f"record {r.id}: lookalike_frame_source {src_id!r} is itself a copy")
        if src["role"] not in ("old", "new") or src["key_id"] != r.data.get("lookalike_of") \
                or src["relation_id"] != r["relation_id"]:
            raise PlanError(f"record {r.id}: lookalike_frame_source {src_id!r} is not a "
                            "version of the key the look-alike belongs to")
        if src["subject"] == r["subject"]:
            raise PlanError(f"record {r.id}: a look-alike has the subject of its key")
    return recs


def copy_source(rec) -> str | None:
    """The record whose accepted sentence `rec` copies, or None when it is reworded."""
    return rec["frame_source"] or rec.data.get("lookalike_frame_source")


def derive_copy(src, src_text: str, rec) -> str:
    """The text of `rec` copied from the accepted sentence of its source record."""
    if rec["frame_source"] is not None:      # same subject: the value alone changes
        return filters.replace_value(src_text, src["subject"], src["value"], rec["value"],
                                     rec.id)
    return filters.replace_subject_and_value(src_text, src["subject"], src["value"],
                                             rec["subject"], rec["value"], rec.id)


def different_frame_pairs(recs: list[Rec]) -> dict[str, tuple[Rec, Rec]]:
    """key_id -> (first, later) for different-frame keys. The later one is the version
    with role 'new' (plan order if the roles do not decide)."""
    groups: dict[str, list[Rec]] = {}
    for r in recs:
        if r["frame_condition"] == "different":
            groups.setdefault(r["key_id"], []).append(r)
    pairs = {}
    for key, members in groups.items():
        if len(members) != 2:
            raise PlanError(f"different-frame key {key}: {len(members)} records, expected 2")
        if any(m["frame_source"] is not None for m in members):
            raise PlanError(f"different-frame key {key}: frame_source is set")
        a, b = members
        if a["role"] == "new" and b["role"] != "new":
            a, b = b, a
        pairs[key] = (a, b)
    return pairs


def load_fallback_frames(path: Path | str | None = None) -> dict[str, list[str]]:
    raw = json.loads(Path(path or FALLBACK_FRAMES_PATH).read_text(encoding="utf-8"))
    return {rid: list(entry["frames"]) for rid, entry in raw["frames"].items()}


def fill_frame(frame: str, subject: str, value: str) -> str:
    return re.sub(r"\{s\}|\{o\}", lambda m: subject if m.group() == "{s}" else value, frame)


# --------------------------------------------------------------------------- the driver

def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _out_line(rec: Rec, text: str, rewording: dict) -> str:
    """The plan line, byte for byte, with the two new fields appended."""
    tail = (', "text": ' + json.dumps(text, ensure_ascii=False)
            + ', "rewording": ' + json.dumps(rewording, ensure_ascii=False, sort_keys=True) + "}")
    return rec.line[:-1] + tail


def load_existing_output(path: Path, by_id: dict[str, Rec]) -> dict[str, tuple[str, dict]]:
    accepted: dict[str, tuple[str, dict]] = {}
    if not path.exists():
        return accepted
    with open(path, encoding="utf-8", newline="") as f:
        for n, raw in enumerate(f, 1):
            line = raw.rstrip("\r\n")
            if not line.strip():
                continue
            data = json.loads(line)
            rid = data.get("record_id")
            rec = by_id.get(rid)
            if rec is None:
                raise PlanError(f"output line {n}: record {rid!r} is not in the plan")
            text, rewording = data.get("text"), data.get("rewording")
            if not isinstance(text, str) or not isinstance(rewording, dict) \
                    or line != _out_line(rec, text, rewording):
                raise PlanError(
                    f"output line {n}: record {rid} does not match the plan; the output "
                    "belongs to another plan or was edited")
            if rewording.get("source") == "model" and \
                    rewording.get("prompt_sha") != prompt_sha(rec["level"]):
                raise PlanError(
                    f"output line {n}: record {rid} was reworded with another prompt")
            accepted[rid] = (text, rewording)
    return accepted


def prior_refusals(log_path: Path) -> Counter:
    counts: Counter = Counter()
    if log_path.exists():
        with open(log_path, encoding="utf-8") as f:
            for raw in f:
                if raw.strip():
                    entry = json.loads(raw)
                    if entry.get("event") == "refusal":
                        counts[entry["record_id"]] += 1
    return counts


def summarise(recs: list[Rec], accepted: dict[str, tuple[str, dict]]) -> dict:
    s = {"records": len(recs), "accepted_first": 0, "accepted_second": 0,
         "accepted_third": 0, "fallback": 0, "copied": 0, "flagged": 0, "pending": 0}
    names = {1: "accepted_first", 2: "accepted_second", 3: "accepted_third"}
    for r in recs:
        if r.id not in accepted:
            s["pending"] += 1
            continue
        rw = accepted[r.id][1]
        if rw["flagged"]:
            s["flagged"] += 1
        if rw["source"] == "model":
            s[names[rw["attempts"]]] += 1
        elif rw["source"] == "fallback":
            s["fallback"] += 1
        elif rw["source"] == "copied":
            s["copied"] += 1
    return s


def run(plan_path, out_path, log_path, backend, *, batch_size: int = DEFAULT_BATCH_SIZE,
        max_attempts: int = MAX_ATTEMPTS, lists: filters.FilterLists | None = None,
        fallback_frames: dict[str, list[str]] | None = None) -> dict:
    """Reword the plan. Returns the summary; `calls` and `refusals` count this run only."""
    if batch_size < 1:
        raise ValueError("batch size must be at least 1")
    out_path, log_path = Path(out_path), Path(log_path)
    if out_path.resolve() == log_path.resolve():
        raise PlanError("the output and the log are the same file")
    with exclusive(out_path, log_path):
        return _run(plan_path, out_path, log_path, backend, batch_size=batch_size,
                    max_attempts=max_attempts, lists=lists, fallback_frames=fallback_frames)


def _run(plan_path, out_path: Path, log_path: Path, backend, *, batch_size: int,
         max_attempts: int, lists, fallback_frames) -> dict:
    effort = getattr(backend, "effort", None)
    lists = lists or filters.default_lists()
    frames = fallback_frames if fallback_frames is not None else load_fallback_frames()
    recs = load_plan(plan_path)
    by_id = {r.id: r for r in recs}
    pairs = different_frame_pairs(recs)
    partner: dict[str, Rec] = {}
    later_ids: set[str] = set()
    for first, later in pairs.values():
        partner[first.id], partner[later.id] = later, first
        later_ids.add(later.id)
    dependants: dict[str, list[Rec]] = {}
    for r in recs:
        if copy_source(r) is not None:
            dependants.setdefault(copy_source(r), []).append(r)

    accepted = load_existing_output(out_path, by_id)
    for rid, (_, rw) in accepted.items():
        if rw.get("source") == "model" and rw.get("effort") != effort:
            raise PlanError(
                f"record {rid} was reworded at effort {rw.get('effort')!r}; this run asks "
                f"for {effort!r}. One store is reworded at one effort.")
    attempts = prior_refusals(log_path)
    shas = {level: prompt_sha(level) for level in LEVELS}
    counters = {"calls": 0, "refusals": 0}

    def write_output() -> None:
        tmp = out_path.with_name(out_path.name + ".tmp")
        with open(tmp, "w", encoding="utf-8", newline="") as f:
            for r in recs:
                if r.id in accepted:
                    f.write(_out_line(r, *accepted[r.id]) + "\n")
        os.replace(tmp, out_path)

    def write_log(entries: list[dict]) -> None:
        if entries:
            with open(log_path, "a", encoding="utf-8") as f:
                for e in entries:
                    f.write(json.dumps(e, ensure_ascii=False, sort_keys=True) + "\n")

    def refusal_of(rec: Rec, text) -> tuple[str, str, list[str]] | None:
        """(rule, detail, all rules) if `text` cannot be the text of `rec`, else None."""
        if not isinstance(text, str):
            return "not_a_string", f"{type(text).__name__}", ["not_a_string"]
        broken = filters.violations(text, rec["subject"], rec["value"], rec["canonical"], lists)
        if broken:
            return broken[0][0], broken[0][1], [b[0] for b in broken]
        for dep in dependants.get(rec.id, ()):
            try:
                derived = derive_copy(rec, text, dep)
            except filters.CopyError as e:
                return "copy_value_count", str(e), ["copy_value_count"]
            broken = filters.violations(derived, dep["subject"], dep["value"],
                                        dep["canonical"], lists)
            if broken:
                return ("copy_" + broken[0][0], f"copy for {dep.id}: {broken[0][1]}",
                        ["copy_" + b[0] for b in broken])
        other = partner.get(rec.id)
        if other is not None and other.id in accepted and not filters.frames_differ(
                text, rec["subject"], rec["value"],
                accepted[other.id][0], other["subject"], other["value"]):
            return ("same_frame_as_partner", f"masked frame equals that of {other.id}",
                    ["same_frame_as_partner"])
        return None

    def take_fallback(rec: Rec) -> None:
        if rec["relation_id"] not in frames:
            raise RewordingError(
                f"record {rec.id}: no fallback frame for relation {rec['relation_id']!r}")
        reasons = []
        for frame in frames[rec["relation_id"]]:
            text = fill_frame(frame, rec["subject"], rec["value"])
            refused = refusal_of(rec, text)
            if refused is None:
                accepted[rec.id] = (text, {"attempts": attempts[rec.id], "effort": None,
                                           "flagged": True, "model": None,
                                           "prompt_sha": None, "source": "fallback"})
                return
            reasons.append(f"{frame!r}: {refused[0]}")
        raise RewordingError(f"record {rec.id}: no fallback frame is usable ({'; '.join(reasons)})")

    def call_batch(batch: list[Rec], level: str, attempt: int) -> None:
        items = [{"id": r.id, "canonical": r["canonical"], "subject": r["subject"],
                  "value": r["value"]} for r in batch]
        when = _now()
        fatal: BackendCallError | None = None
        malformed: str | None = None
        answer: dict = {}
        try:
            answer = backend.reword(items, level, attempt)
        except BackendOutputError as e:
            malformed = str(e)
        except BackendCallError as e:
            fatal = e
        counters["calls"] += 1
        meta = dict(getattr(backend, "last_call", None) or _empty_meta())
        if fatal is not None and not meta.get("error"):
            meta["error"] = f"BackendCallError: {fatal}"
        if malformed is not None and not meta.get("error"):
            meta["error"] = f"BackendOutputError: {malformed}"
        entries = [{"event": "call", "time": when, "backend": backend.name,
                    "model": meta.get("model"), "version": meta.get("version"),
                    "batch_ids": [r.id for r in batch], "level": level, "attempt": attempt,
                    "prompt_sha": shas[level], "tokens": meta.get("tokens"),
                    "duration_s": meta.get("duration_s"),
                    "raw_output_sha": meta.get("raw_output_sha"),
                    "extra_ids": meta.get("extra_ids") or [], "params": meta.get("params"),
                    "error": meta.get("error"), "effort": effort}]
        if fatal is not None:
            write_log(entries)
            raise fatal
        for r in batch:
            if malformed is not None:
                refused = ("malformed_output", malformed, ["malformed_output"])
                candidate = None
            elif r.id not in answer:
                refused = ("missing_from_output", "id not in the model's answer",
                           ["missing_from_output"])
                candidate = None
            else:
                candidate = answer[r.id]
                if isinstance(candidate, str):
                    candidate = candidate.strip()
                refused = refusal_of(r, candidate)
            if refused is None:
                accepted[r.id] = (candidate, {"attempts": attempt, "effort": effort,
                                              "flagged": False,
                                              "model": meta.get("model"),
                                              "prompt_sha": shas[level], "source": "model"})
            else:
                attempts[r.id] += 1
                counters["refusals"] += 1
                entries.append({"event": "refusal", "time": when, "record_id": r.id,
                                "attempt": attempt, "level": level, "rule": refused[0],
                                "rules": refused[2], "detail": refused[1],
                                "candidate": candidate, "prompt_sha": shas[level],
                                "effort": effort})
        write_log(entries)
        write_output()

    def model_phase(members: list[Rec]) -> None:
        while True:
            dirty = False
            for r in members:
                if r.id not in accepted and attempts[r.id] >= max_attempts:
                    take_fallback(r)
                    dirty = True
            if dirty:
                write_output()
            groups: dict[tuple[str, int], list[Rec]] = {}
            for r in members:
                if r.id not in accepted:
                    groups.setdefault((r["level"], attempts[r.id] + 1), []).append(r)
            if not groups:
                return
            for (level, attempt) in sorted(groups):
                group = groups[(level, attempt)]
                for i in range(0, len(group), batch_size):
                    call_batch(group[i:i + batch_size], level, attempt)

    # 1. sources and every record without a partner constraint; 2. the later version of
    # each different-frame key, checked against its partner; 3. the copies.
    model_phase([r for r in recs if copy_source(r) is None and r.id not in later_ids])
    model_phase([r for r in recs if r.id in later_ids])
    copied_now = False
    for r in recs:
        if copy_source(r) is None or r.id in accepted:
            continue
        src = by_id[copy_source(r)]
        src_text, src_rw = accepted[src.id]
        text = derive_copy(src, src_text, r)
        broken = filters.violations(text, r["subject"], r["value"], r["canonical"], lists)
        if broken:
            raise RewordingError(
                f"record {r.id}: the sentence copied from {src.id} is refused by "
                f"{broken[0][0]} ({broken[0][1]})")
        accepted[r.id] = (text, {"attempts": 0, "effort": src_rw.get("effort"),
                                 "flagged": bool(src_rw["flagged"]),
                                 "model": src_rw["model"], "prompt_sha": src_rw["prompt_sha"],
                                 "source": "copied"})
        copied_now = True
    if copied_now or not out_path.exists():
        write_output()

    summary = summarise(recs, accepted)
    summary.update(counters)
    return summary


def format_summary(s: dict) -> str:
    return (f"records {s['records']}: accepted on first attempt {s['accepted_first']}, "
            f"second {s['accepted_second']}, third {s['accepted_third']}; "
            f"fallback {s['fallback']}; copied {s['copied']}; flagged {s['flagged']}; "
            f"pending {s['pending']} | this run: {s['calls']} backend calls, "
            f"{s['refusals']} refusals")


# --------------------------------------------------------------------------- CLI

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--plan", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--log", required=True)
    p.add_argument("--backend", required=True, choices=("stub",) + REAL_BACKENDS)
    p.add_argument("--model")
    p.add_argument("--effort", choices=EFFORTS,
                   help="claude-cli: reasoning effort, passed as `claude --effort`; "
                        "recorded in the log and in every record")
    p.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    p.add_argument("--workdir", help="claude-cli: empty directory outside the repository "
                                     "(default: a fresh temporary directory)")
    p.add_argument("--base-url", help="openai-compatible: e.g. http://localhost:8000/v1")
    p.add_argument("--temperature", type=float, help="openai-compatible (required)")
    p.add_argument("--seed", type=int, help="openai-compatible (required)")
    p.add_argument("--api-key-env", help="openai-compatible: name of the environment "
                                         "variable that holds the API key, if any")
    p.add_argument("--allow-model-calls", action="store_true",
                   help="required for claude-cli and openai-compatible; the authors pass "
                        "it after the protocol is registered")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        backend = make_backend(
            args.backend, allow_model_calls=args.allow_model_calls, model=args.model,
            workdir=args.workdir, base_url=args.base_url, temperature=args.temperature,
            seed=args.seed, effort=args.effort,
            api_key=os.environ.get(args.api_key_env) if args.api_key_env else None)
        summary = run(args.plan, args.out, args.log, backend, batch_size=args.batch_size)
    except ModelCallsNotAllowed as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    except (BackendError, PlanError, RewordingError, FileInUse, filters.CopyError) as e:
        print(f"stopped: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    print(format_summary(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
