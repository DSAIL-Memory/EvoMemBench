"""Hashes and provenance of the assembled files.  [offline]

Design: ``paper/PROTOCOL_TESTSET_DESIGN.md`` §6. ``assemble`` writes one
``manifest.json`` per store; ``combine`` joins the manifests of the test store
and of the calibration stores into the single manifest that is committed before
any embedding or answering model reads the files. No timestamp is written, so a
manifest is reproducible from its inputs and the generator's commit.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
PACKAGE = "hnav/labeling/genset"


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def generator_commit() -> dict:
    """HEAD of the repository and whether the generator's own files differ from it."""
    def git(*args) -> str:
        return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True,
                              text=True, check=True).stdout.strip()
    try:
        return {"commit": git("rev-parse", "HEAD"),
                "generator_dirty": bool(git("status", "--porcelain", "--", PACKAGE))}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": "unknown", "generator_dirty": None}


def dumps(manifest: dict) -> str:
    return json.dumps(manifest, ensure_ascii=False, indent=1, sort_keys=True) + "\n"


def combine(manifests: list[dict]) -> dict:
    """One manifest over several stores; refuses stores built by different generators."""
    stores = [m["store"] for m in manifests]
    if len(set(stores)) != len(stores):
        raise ValueError(f"a store appears twice: {stores}")
    kinds = {m.get("split") == "dev" for m in manifests}
    if len(kinds) > 1:
        raise ValueError("development stores and registered stores cannot share a manifest")
    if any(m.get("kind") == "frame_twins" for m in manifests):
        raise ValueError("a frame-twin manifest is not a store manifest")
    for field in ("generator", "registry_sha256"):
        if len({json.dumps(m[field], sort_keys=True) for m in manifests}) > 1:
            raise ValueError(f"the stores disagree on {field}")
    return {
        "generator": manifests[0]["generator"],
        "registry_sha256": manifests[0]["registry_sha256"],
        "stores": {m["store"]: m for m in sorted(manifests, key=lambda m: m["store"])},
        "totals": {
            "records": sum(m["counts"]["records"] for m in manifests),
            "questions": sum(m["counts"]["questions"] for m in manifests),
            "version_pairs": sum(m["counts"]["version_pairs"] for m in manifests),
            "flagged": sum(m["counts"]["flagged"] for m in manifests),
        },
    }
