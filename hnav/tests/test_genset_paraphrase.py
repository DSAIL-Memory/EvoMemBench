"""Rewording layer of the test-set generator (hnav/labeling/genset).

No test calls a language model. The real backends are run against a fake executable and
a fake HTTP server on the loopback interface. Every plan record here is a toy: invented
relations (lives in, favourite colour, studies) and invented names. Expected sentences are
written out by hand, not computed with the code under test.
"""
from __future__ import annotations

import hashlib
import http.server
import json
import os
import stat
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from hnav.labeling.genset import filters as F
from hnav.labeling.genset import paraphrase as P

REPO = Path(__file__).resolve().parents[2]
GENSET = REPO / "hnav" / "labeling" / "genset"

S, V = "Tovin Ardell", "Quillhaven"
CANON = "Tovin Ardell lives in the town of Quillhaven."
GOOD = "Tovin Ardell resides in the town of Quillhaven."


# =========================================================================== filter rules

def test_good_sentence_breaks_no_rule():
    assert F.violations(GOOD, S, V, CANON) == []
    assert F.passes(GOOD, S, V, CANON)


@pytest.mark.parametrize("sentence", [
    "Tovin Ardell resides in Quillhaven. The town is small.",
    "Tovin Ardell resides in the town of Quillhaven",
    "Does Tovin Ardell reside in the town of Quillhaven?",
    "Tovin Ardell resides in the town of Quillhaven!",
    "Tovin Ardell resides in a town; the town is Quillhaven.",
    "Tovin Ardell resides in the town\nof Quillhaven.",
    "Tovin Ardell resides in the  town of Quillhaven.",
    " Tovin Ardell resides in the town of Quillhaven.",
    "",
])
def test_one_sentence_refuses(sentence):
    assert F.check_one_sentence(sentence, S, V) is not None


def test_one_sentence_ignores_full_stops_inside_subject_and_value():
    assert F.check_one_sentence("Tovin Ardell resides in the town of Quillhaven.", S, V) is None
    s = "The mascot of Dunmere Rowers Inc. is St. Puddle."
    assert F.check_one_sentence(s, "Dunmere Rowers Inc.", "St. Puddle") is None
    # the same full stops outside subject and value are a boundary
    assert F.check_one_sentence(s, "Dunmere Rowers", "Puddle") is not None


def test_max_words_boundary():
    assert F.MAX_WORDS == 22          # from the measured chunk budget; see filters.py
    at_limit = " ".join(["word"] * 21) + " end."
    one_over = " ".join(["word"] * 22) + " end."
    assert len(at_limit.split()) == 22 and len(one_over.split()) == 23
    assert F.check_max_words(at_limit) is None
    assert F.check_max_words(one_over) is not None
    # subject and value count as the words they are
    long_subject = " ".join(["Name"] * 20)
    assert F.check_max_words(f"{long_subject} likes teal.") is None            # 22
    assert F.check_max_words(f"{long_subject} really likes teal.") is not None  # 23


def test_subject_verbatim():
    assert F.check_subject_verbatim(GOOD, S) is None
    assert F.check_subject_verbatim("The home of Tovin Ardell's family is Quillhaven.", S) is None
    assert F.check_subject_verbatim("tovin ardell resides in the town of Quillhaven.", S)
    assert F.check_subject_verbatim("Tovin resides in the town of Quillhaven.", S)
    assert F.check_subject_verbatim("Tovin B. Ardell resides in the town of Quillhaven.", S)
    assert F.check_subject_verbatim("Tovin Ardellson resides in the town of Quillhaven.", S)


def test_value_verbatim():
    assert F.check_value_verbatim(GOOD, S, V) is None
    assert F.check_value_verbatim("Tovin Ardell resides in the town of quillhaven.", S, V)
    assert F.check_value_verbatim("Tovin Ardell resides in the town of Quillhavens.", S, V)
    # a value that only occurs inside the subject is not in the sentence
    subject = "Quillhaven Rowers"
    assert F.check_value_verbatim("Quillhaven Rowers trains in a town.", subject, V)
    assert F.check_value_verbatim("Quillhaven Rowers trains in Quillhaven.", subject, V) is None


def test_no_digit_and_its_false_hits():
    assert F.check_no_digit("Tovin Ardell has resided in Quillhaven for 3 terms.", S, V)
    assert F.check_no_digit(GOOD, S, V) is None
    assert F.check_no_digit("Unit 7 Rowers plays at Gate 12 Arena.", "Unit 7 Rowers", "Gate 12 Arena") is None
    assert F.check_no_digit("Unit 7 Rowers plays at Gate 12 Arena.", "Unit 7 Rowers", "Arena")


@pytest.mark.parametrize("sentence,entry", [
    ("Tovin Ardell has resided in the town of Quillhaven since childhood.", "since"),
    ("Tovin Ardell moved to the town of Quillhaven last year.", "last year"),
    ("Tovin Ardell recently settled in the town of Quillhaven.", "recently"),
    ("Tovin Ardell now resides in the town of Quillhaven.", "now"),
    ("Currently Tovin Ardell resides in the town of Quillhaven.", "currently"),
    ("Tovin Ardell formerly resided in the town of Quillhaven.", "formerly"),
    ("Tovin Ardell previously resided in the town of Quillhaven.", "previously"),
    ("Tovin Ardell used to reside in the town of Quillhaven.", "used to"),
    ("Tovin Ardell no longer resides outside the town of Quillhaven.", "no longer"),
    ("Tovin Ardell settled in the town of Quillhaven in March.", "march"),
    ("Tovin Ardell resides in the town of Quillhaven in winter.", "winter"),
    ("Tovin Ardell may reside in the town of Quillhaven.", "may"),
    ("The current home town of Tovin Ardell is Quillhaven.", "current"),
])
def test_time_expression_refuses(sentence, entry):
    detail = F.check_no_time_expression(sentence, S, V)
    assert detail is not None and repr(entry) in detail


@pytest.mark.parametrize("sentence,subject,value", [
    (GOOD, S, V),
    # 'now' inside known, 'ever' inside several, 'fall' inside Fallon, 'then' inside Athena
    ("Tovin Ardell is known to reside in the town of Quillhaven.", S, V),
    ("Fallon Marchetti is one of several residents of Quillhaven.", "Fallon Marchetti", V),
    # a subject called May, a value called Winter Park, a value with 'Now' in it
    ("May Okoro resides in the town of Winter Park.", "May Okoro", "Winter Park"),
    ("The favourite song of Tovin Ardell is Now and Then.", S, "Now and Then"),
    ("The favourite song of August Summers is Since Yesterday.", "August Summers", "Since Yesterday"),
])
def test_time_expression_false_hits(sentence, subject, value):
    assert F.check_no_time_expression(sentence, subject, value) is None


def test_time_expression_modal_may_next_to_a_subject_called_may():
    # the name is masked, the modal verb is not
    assert F.check_no_time_expression("May Okoro may reside in Quillhaven.", "May Okoro", V)
    assert F.check_no_time_expression("May Okoro resides in Quillhaven.", "May Okoro", V) is None


@pytest.mark.parametrize("sentence,entry", [
    ("He resides in the town of Quillhaven.", "he"),
    ("Tovin Ardell and her family reside in the town of Quillhaven.", "her"),
    ("Quillhaven counts Tovin Ardell among its residents.", "its"),
    ("It is in Quillhaven that Tovin Ardell resides.", "it"),
    ("Their home, that of Tovin Ardell, is Quillhaven.", "their"),
    ("Quillhaven is home to them, Tovin Ardell included.", "them"),
])
def test_pronoun_refuses(sentence, entry):
    detail = F.check_no_pronoun(sentence, S, V)
    assert detail is not None and repr(entry) in detail


@pytest.mark.parametrize("sentence,subject,value", [
    (GOOD, S, V),
    # he/her/it/them/his inside the, where, city, citizen, anthem, item, this, there, either
    ("The city where Tovin Ardell is a citizen is Quillhaven.", S, V),
    ("This item is the anthem of Tovin Ardell there in Quillhaven.", S, V),
    # pronouns as words of a value or of a subject
    ("The favourite film of Tovin Ardell is It Takes Two.", S, "It Takes Two"),
    ("Her Majesty Rowers trains in Quillhaven.", "Her Majesty Rowers", V),
])
def test_pronoun_false_hits(sentence, subject, value):
    assert F.check_no_pronoun(sentence, subject, value) is None


def test_differs_from_canonical():
    assert F.check_differs_from_canonical(CANON, CANON)
    assert F.check_differs_from_canonical("tovin ardell LIVES in the town of quillhaven.", CANON)
    assert F.check_differs_from_canonical("Tovin Ardell lives in the town of Quillhaven", CANON)
    assert F.check_differs_from_canonical(GOOD, CANON) is None


def test_violations_reports_every_broken_rule_in_order():
    bad = "He lived there since 1999. Really"
    rules = [r for r, _ in F.violations(bad, S, V, CANON)]
    assert rules == ["one_sentence", "subject_verbatim", "value_verbatim", "no_digit",
                     "no_time_expression", "no_pronoun"]
    assert [r for r, _ in F.violations(CANON, S, V, CANON)] == ["differs_from_canonical"]
    assert F.violations(None, S, V, CANON)[0][0] == "one_sentence"
    assert set(F.RULES) == {
        "one_sentence", "max_words", "subject_verbatim", "value_verbatim", "no_digit",
        "no_time_expression", "no_pronoun", "differs_from_canonical"}


def test_committed_lists_hold_the_entries_the_design_names():
    lists = F.load_lists()
    times = set(lists.time_expressions)
    for entry in ["since", "last year", "recently", "now", "currently", "formerly",
                  "previously", "used to", "no longer",
                  "january", "february", "march", "april", "may", "june", "july", "august",
                  "september", "october", "november", "december",
                  "spring", "summer", "autumn", "winter"]:
        assert entry in times, entry
    assert {"he", "she", "they", "it", "his", "her", "their", "its", "him",
            "them"} <= set(lists.pronouns)
    for entry in lists.time_expressions + lists.pronouns:
        assert entry == entry.lower().strip()
    assert len(times) == len(lists.time_expressions)


def test_mask_longer_string_first():
    masked = F.mask("Quillhaven Rowers trains in Quillhaven.", "Quillhaven Rowers", "Quillhaven")
    assert masked == f"{F.SUBJECT_MASK} trains in {F.VALUE_MASK}."
    masked = F.mask("Ardell is the hero of The Book of Ardell.", "Ardell", "The Book of Ardell")
    assert masked == f"{F.SUBJECT_MASK} is the hero of {F.VALUE_MASK}."


def test_frames_differ_rule():
    a = "Tovin Ardell resides in the town of Quillhaven."
    same_frame = "Tovin Ardell resides in the town of Stonmoor."
    only_case = "TOVIN ARDELL RESIDES IN THE TOWN OF Stonmoor"
    other = "The town where Tovin Ardell resides is Stonmoor."
    assert not F.frames_differ(a, S, V, same_frame, S, "Stonmoor")
    assert F.frames_differ(a, S, V, other, S, "Stonmoor")
    # the masks stand for the strings as given, so a shouted subject is not masked ...
    assert F.frames_differ(a, S, V, only_case, S, "Stonmoor")
    # ... but case and final punctuation of the frame itself are ignored
    assert not F.frames_differ(a, S, V, "Tovin Ardell RESIDES in the Town of Stonmoor", S, "Stonmoor")


def test_replace_value_exactly_one_occurrence():
    assert F.replace_value(GOOD, S, V, "Stonmoor", "r9") == \
        "Tovin Ardell resides in the town of Stonmoor."
    with pytest.raises(F.CopyError, match="r9.*0 times"):
        F.replace_value("Tovin Ardell resides in a town.", S, V, "Stonmoor", "r9")
    with pytest.raises(F.CopyError, match="r9.*2 times"):
        F.replace_value("Quillhaven is the town of Tovin Ardell, Quillhaven.", S, V, "Stonmoor", "r9")
    # an occurrence inside the subject is not a value occurrence
    assert F.replace_value("Quillhaven Rowers trains in Quillhaven.", "Quillhaven Rowers",
                           "Quillhaven", "Stonmoor") == "Quillhaven Rowers trains in Stonmoor."


# =========================================================================== prompts

L1_EXAMPLES = [
    ("Tovin Ardell", "Quillhaven", "Tovin Ardell lives in the town of Quillhaven.",
     "Tovin Ardell resides in the town of Quillhaven."),
    ("Selka Brandt", "teal", "The favourite colour of Selka Brandt is teal.",
     "The preferred colour of Selka Brandt is teal."),
    ("Perrin Oake", "heraldry", "Perrin Oake studies the subject of heraldry.",
     "Perrin Oake is a student of the subject of heraldry."),
]
L2_EXAMPLES = [
    ("Tovin Ardell", "Quillhaven", "Tovin Ardell lives in the town of Quillhaven.",
     "The town where Tovin Ardell lives is Quillhaven."),
    ("Selka Brandt", "teal", "The favourite colour of Selka Brandt is teal.",
     "Selka Brandt has teal as favourite colour."),
    ("Perrin Oake", "heraldry", "Perrin Oake studies the subject of heraldry.",
     "The subject that Perrin Oake studies is heraldry."),
]
REAL_ATTRIBUTE_PHRASES = [
    "born in", "headquarters", "capital of", "citizen", "sport", "chief executive",
    "head coach", "married", "author of", "founded", "currency", "blood type", "stadium",
    "port of registry", "main hub", "doctoral", "architect", "editor-in-chief", "captain",
    "patron saint", "died in", "continent", "religion", "language of", "university",
    "employed by", "chairperson", "performed by",
]


@pytest.mark.parametrize("level,examples", [("L1", L1_EXAMPLES), ("L2", L2_EXAMPLES)])
def test_prompt_states_constraints_and_its_examples_pass_the_filter(level, examples):
    path = GENSET / "prompts" / f"reword_{level}.txt"
    text = path.read_text(encoding="utf-8")
    assert f"LEVEL {level[1]}" in text
    for needle in ["exactly one sentence", "exactly the one fact", "verbatim",
                   "no time expression", "no pronoun in place of the subject",
                   "no information", "no hedge", "no negation", "at most 22 words",
                   "has to be inferred", "one JSON object and nothing else",
                   '"id"', '"canonical"', '"subject"', '"value"']:
        assert needle in text, needle
    for subject, value, canonical, sentence in examples:
        assert canonical in text and json.dumps(sentence) in text
        assert F.violations(sentence, subject, value, canonical) == []
    lowered = text.lower()
    for phrase in REAL_ATTRIBUTE_PHRASES:
        assert phrase not in lowered, f"prompt example uses a relation of the design: {phrase}"
    assert P.prompt_text(level) == text
    assert P.prompt_sha(level) == hashlib.sha256(path.read_bytes()).hexdigest()


def test_prompt_examples_of_the_two_levels_have_different_frames():
    for (s, v, _, one), (_, _, _, two) in zip(L1_EXAMPLES, L2_EXAMPLES):
        assert F.frames_differ(one, s, v, two, s, v)
    assert P.prompt_sha("L1") != P.prompt_sha("L2")


def test_user_message_carries_only_the_four_fields():
    batch = [{"id": "r1", "canonical": CANON, "subject": S, "value": V, "secret": "x"}]
    assert json.loads(P.user_message(batch)) == [
        {"id": "r1", "canonical": CANON, "subject": S, "value": V}]


# =========================================================================== fallback frames

FILLINGS = [("Tovin Ardell", "Quillhaven"),
            ("May Okoro It", "It Takes 2 Winters"),       # words the lists forbid, and a digit
            ("Quillhaven Rowers Inc.", "Quillhaven")]      # value inside the subject


def test_fallback_frames_complete_and_filter_clean():
    raw = json.loads((GENSET / "data" / "fallback_frames.json").read_text(encoding="utf-8"))
    entries = raw["frames"]
    # The expectation is the committed relation table, read as JSON (not through the
    # generator): one entry per relation, written against that relation's canonical
    # sentence. A relation that is added or reworded without its frames fails here.
    table = json.loads((GENSET / "data" / "relations.json").read_text(encoding="utf-8"))
    table_canonical = {r["id"]: r["canonical"] for r in table["relations"]}
    expected_ids = sorted(table_canonical)
    assert sorted(entries) == expected_ids and len(expected_ids) == 30
    loaded = P.load_fallback_frames()
    for rid in expected_ids:
        canonical, frames = entries[rid]["canonical"], entries[rid]["frames"]
        assert loaded[rid] == frames
        assert canonical == table_canonical[rid], rid
        assert len(frames) == 2
        assert all(len(f.split()) + 6 <= F.MAX_WORDS for f in frames), rid   # room for names
        for frame in frames:
            assert frame.count("{s}") == 1 and frame.count("{o}") == 1
        for subject, value in FILLINGS:
            filled_canonical = canonical.replace("{s}", subject).replace("{o}", value)
            filled = [f.replace("{s}", subject).replace("{o}", value) for f in frames]
            for sentence in filled:
                assert F.violations(sentence, subject, value, filled_canonical) == [], (rid, sentence)
                assert F.frames_differ(sentence, subject, value,
                                       filled_canonical, subject, value), (rid, sentence)
                # a same-frame copy can be derived from it
                assert F.replace_value(sentence, subject, value, "Stonmoor") == \
                    sentence.replace(subject, "\0").replace(value, "Stonmoor").replace("\0", subject)
            assert F.frames_differ(filled[0], subject, value, filled[1], subject, value), rid


def test_fill_frame_does_not_reinterpret_slots_inside_names():
    assert P.fill_frame("{o} is the town of {s}.", "The {o} Club", "Quillhaven") == \
        "Quillhaven is the town of The {o} Club."


# =========================================================================== driver helpers

TOY_FRAMES = {"x01": ["The town where {s} lives is {o}.", "{o} is the town in which {s} lives."],
              "x03": ["The subject that {s} studies is {o}.", "{o} is the subject that {s} studies."]}


def rec(record_id, key_id, subject, value, canonical, *, relation_id="x01", level="L1",
        frame_condition="none", frame_source=None, role="unique", position=0,
        lookalike_of=None, shares=None, lookalike_frame_source=None):
    return {"record_id": record_id, "split": "toy", "store": "toy", "position": position,
            "role": role, "key_id": key_id, "relation_id": relation_id, "seen": False,
            "subject": subject, "subject_type": "person", "value": value,
            "canonical": canonical, "frame_condition": frame_condition, "level": level,
            "frame_source": frame_source, "lookalike_of": lookalike_of, "shares": shares,
            "questioned": True, "lookalike_frame_source": lookalike_frame_source}


def lives(record_id, key_id, subject, value, **kw):
    return rec(record_id, key_id, subject, value,
               f"{subject} lives in the town of {value}.", **kw)


def write_plan(tmp_path, records, name="plan.jsonl"):
    path = tmp_path / name
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return path


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line]


class FakeBackend:
    """Scripted backend: `responder(batch, level, attempt, call_number)` returns the
    mapping, or an exception to raise."""
    name = "fake"

    def __init__(self, responder, model="fake-model-1"):
        self.responder = responder
        self.model = model
        self.calls = []
        self.last_call = None

    def reword(self, batch, level, attempt=1):
        self.calls.append({"ids": [b["id"] for b in batch], "level": level, "attempt": attempt})
        self.last_call = {"model": self.model, "version": "fake-v1",
                          "tokens": {"input_tokens": 11, "output_tokens": 7},
                          "duration_s": 0.5, "raw_output_sha": "ab" * 32, "extra_ids": [],
                          "error": None, "params": None}
        result = self.responder(batch, level, attempt, len(self.calls))
        if isinstance(result, Exception):
            raise result
        return result


def resides(batch, *_):
    return {b["id"]: f"{b['subject']} resides in the town of {b['value']}." for b in batch}


def echo_canonical(batch, *_):
    return {b["id"]: b["canonical"] for b in batch}


def run(tmp_path, plan, backend, **kw):
    kw.setdefault("fallback_frames", TOY_FRAMES)
    return P.run(plan, tmp_path / "reworded.jsonl", tmp_path / "log.jsonl", backend, **kw)


def toy_plan():
    return [
        lives("r1", "k1", "Tovin Ardell", "Quillhaven", level="L1"),
        rec("r2", "k2", "Selka Brandt", "teal", "The favourite colour of Selka Brandt is teal.",
            relation_id="x02", level="L2"),
        rec("r3", "k3", "Perrin Oake", "heraldry", "Perrin Oake studies the subject of heraldry.",
            relation_id="x03", level="L2", frame_condition="same", role="old"),
        rec("r4", "k3", "Perrin Oake", "falconry", "Perrin Oake studies the subject of falconry.",
            relation_id="x03", level="L2", frame_condition="same", role="new", frame_source="r3"),
        lives("r5", "k5", "Ilsa Morrow", "Stonmoor", level="L1", frame_condition="different", role="old"),
        lives("r6", "k5", "Ilsa Morrow", "Dunmere", level="L2", frame_condition="different", role="new"),
    ]


# =========================================================================== driver

def test_stub_run_end_to_end(tmp_path):
    plan = write_plan(tmp_path, toy_plan())
    summary = run(tmp_path, plan, P.StubBackend(), batch_size=2)
    out = {r["record_id"]: r for r in read_jsonl(tmp_path / "reworded.jsonl")}
    assert [r["record_id"] for r in read_jsonl(tmp_path / "reworded.jsonl")] == \
        ["r1", "r2", "r3", "r4", "r5", "r6"]
    assert {k: v["text"] for k, v in out.items()} == {
        "r1": "Tovin Ardell lives in the town of Quillhaven indeed.",
        "r2": "That the favourite colour of Selka Brandt is teal is a fact.",
        "r3": "That Perrin Oake studies the subject of heraldry is a fact.",
        "r4": "That Perrin Oake studies the subject of falconry is a fact.",
        "r5": "Ilsa Morrow lives in the town of Stonmoor indeed.",
        "r6": "That Ilsa Morrow lives in the town of Dunmere is a fact.",
    }
    sha = {lv: hashlib.sha256((GENSET / "prompts" / f"reword_{lv}.txt").read_bytes()).hexdigest()
           for lv in ("L1", "L2")}
    assert out["r1"]["rewording"] == {"attempts": 1, "effort": None, "flagged": False, "model": "stub",
                                      "prompt_sha": sha["L1"], "source": "model"}
    assert out["r3"]["rewording"]["prompt_sha"] == sha["L2"]
    assert out["r4"]["rewording"] == {"attempts": 0, "effort": None, "flagged": False, "model": "stub",
                                      "prompt_sha": sha["L2"], "source": "copied"}
    assert summary == {"records": 6, "accepted_first": 5, "accepted_second": 0,
                       "accepted_third": 0, "fallback": 0, "copied": 1, "flagged": 0,
                       "pending": 0, "calls": 3, "refusals": 0}
    log = read_jsonl(tmp_path / "log.jsonl")
    # phase 1: L1 [r1, r5], L2 [r2, r3]; phase 2: L2 [r6]; the copy r4 is never sent
    assert [(e["level"], e["batch_ids"]) for e in log] == [
        ("L1", ["r1", "r5"]), ("L2", ["r2", "r3"]), ("L2", ["r6"])]
    assert all(e["event"] == "call" and e["backend"] == "stub" for e in log)


def test_output_keeps_every_plan_field_byte_for_byte(tmp_path):
    records = toy_plan()
    records[0]["extra_field"] = {"nested": [1, 2.50, None], "note": "kept"}
    lines = [
        json.dumps(records[0], ensure_ascii=True),
        json.dumps(records[1], separators=(",", ":")),
        json.dumps(lives("r7", "k7", "Zoë Ardell", "Ærøby"), ensure_ascii=False),
        json.dumps(lives("r8", "k8", "Zoë Brandt", "Ærøby"), ensure_ascii=True, sort_keys=True),
        '{ "record_id" : "r9",' + json.dumps(lives("r9", "k9", "Orrin Vale", "Dunmere"))[20:-1] + " }",
    ]
    assert json.loads(lines[4])["record_id"] == "r9"
    plan = tmp_path / "plan.jsonl"
    plan.write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
    run(tmp_path, plan, P.StubBackend())
    out_lines = (tmp_path / "reworded.jsonl").read_bytes().decode("utf-8").splitlines()
    assert len(out_lines) == len(lines)
    for plan_line, out_line in zip(lines, out_lines):
        assert out_line.startswith(plan_line[:-1])
        added = out_line[len(plan_line) - 1:]
        assert added.startswith(', "text": ')
        full, original = json.loads(out_line), json.loads(plan_line)
        assert list(full)[:-2] == list(original) and list(full)[-2:] == ["text", "rewording"]
        assert {k: v for k, v in full.items() if k not in ("text", "rewording")} == original
        assert sorted(full["rewording"]) == ["attempts", "effort", "flagged", "model",
                                             "prompt_sha", "source"]
    assert json.loads(out_lines[2])["text"] == "Zoë Ardell lives in the town of Ærøby indeed."


def test_three_refusals_then_fallback_and_flag(tmp_path):
    plan = write_plan(tmp_path, [lives("r1", "k1", "Tovin Ardell", "Quillhaven")])
    backend = FakeBackend(echo_canonical)
    summary = run(tmp_path, plan, backend)
    assert [c["attempt"] for c in backend.calls] == [1, 2, 3]
    (out,) = read_jsonl(tmp_path / "reworded.jsonl")
    assert out["text"] == "The town where Tovin Ardell lives is Quillhaven."
    assert out["rewording"] == {"attempts": 3, "effort": None, "flagged": True, "model": None,
                                "prompt_sha": None, "source": "fallback"}
    log = read_jsonl(tmp_path / "log.jsonl")
    refusals = [e for e in log if e["event"] == "refusal"]
    assert [(e["record_id"], e["attempt"], e["rule"]) for e in refusals] == [
        ("r1", 1, "differs_from_canonical"), ("r1", 2, "differs_from_canonical"),
        ("r1", 3, "differs_from_canonical")]
    assert refusals[0]["candidate"] == "Tovin Ardell lives in the town of Quillhaven."
    assert summary["fallback"] == 1 and summary["flagged"] == 1 and summary["refusals"] == 3
    assert summary["accepted_first"] == summary["accepted_second"] == summary["accepted_third"] == 0


def test_accepted_on_second_and_third_attempt(tmp_path):
    plan = write_plan(tmp_path, [lives("r1", "k1", "Tovin Ardell", "Quillhaven"),
                                 lives("r2", "k2", "Ilsa Morrow", "Stonmoor"),
                                 lives("r3", "k3", "Orrin Vale", "Dunmere")])

    def responder(batch, level, attempt, n):
        out = {}
        for b in batch:
            need = {"r1": 1, "r2": 2, "r3": 3}[b["id"]]
            if attempt >= need:
                out[b["id"]] = f"{b['subject']} resides in the town of {b['value']}."
            elif b["id"] == "r2":
                out[b["id"]] = f"She resides in the town of {b['value']}."
            else:
                out[b["id"]] = f"{b['subject']} now resides in the town of {b['value']}."
        return out

    backend = FakeBackend(responder)
    summary = run(tmp_path, plan, backend)
    assert [(c["ids"], c["attempt"]) for c in backend.calls] == [
        (["r1", "r2", "r3"], 1), (["r2", "r3"], 2), (["r3"], 3)]
    out = {r["record_id"]: r["rewording"]["attempts"] for r in read_jsonl(tmp_path / "reworded.jsonl")}
    assert out == {"r1": 1, "r2": 2, "r3": 3}
    assert (summary["accepted_first"], summary["accepted_second"], summary["accepted_third"],
            summary["flagged"]) == (1, 1, 1, 0)
    refusals = [(e["record_id"], e["attempt"], e["rule"], e["rules"])
                for e in read_jsonl(tmp_path / "log.jsonl") if e["event"] == "refusal"]
    assert refusals == [("r2", 1, "subject_verbatim", ["subject_verbatim", "no_pronoun"]),
                        ("r3", 1, "no_time_expression", ["no_time_expression"]),
                        ("r3", 2, "no_time_expression", ["no_time_expression"])]


def different_key():
    return [lives("r5", "k5", "Ilsa Morrow", "Stonmoor", level="L1",
                  frame_condition="different", role="old"),
            lives("r6", "k5", "Ilsa Morrow", "Dunmere", level="L2",
                  frame_condition="different", role="new")]


def test_different_frame_collision_retry_then_fallback_uses_the_other_frame(tmp_path):
    # The plan lists the new version first: the later one is decided by role, not by line.
    plan = write_plan(tmp_path, different_key()[::-1])

    def responder(batch, *_):  # both versions always come back in the first fallback frame
        return {b["id"]: f"The town where {b['subject']} lives is {b['value']}." for b in batch}

    backend = FakeBackend(responder)
    summary = run(tmp_path, plan, backend)
    assert [(c["ids"], c["level"], c["attempt"]) for c in backend.calls] == [
        (["r5"], "L1", 1), (["r6"], "L2", 1), (["r6"], "L2", 2), (["r6"], "L2", 3)]
    out = {r["record_id"]: r for r in read_jsonl(tmp_path / "reworded.jsonl")}
    assert out["r5"]["text"] == "The town where Ilsa Morrow lives is Stonmoor."
    assert out["r5"]["rewording"]["source"] == "model"
    # first fallback frame would repeat the partner's frame; the second one is taken
    assert out["r6"]["text"] == "Dunmere is the town in which Ilsa Morrow lives."
    assert out["r6"]["rewording"] == {"attempts": 3, "effort": None, "flagged": True, "model": None,
                                      "prompt_sha": None, "source": "fallback"}
    rules = [(e["record_id"], e["rule"]) for e in read_jsonl(tmp_path / "log.jsonl")
             if e["event"] == "refusal"]
    assert rules == [("r6", "same_frame_as_partner")] * 3
    assert summary["flagged"] == 1 and summary["accepted_first"] == 1


def test_different_frame_collision_retry_succeeds(tmp_path):
    plan = write_plan(tmp_path, different_key())

    def responder(batch, level, attempt, n):
        if attempt == 1:
            return resides(batch)
        return {b["id"]: f"The town in which {b['subject']} resides is {b['value']}." for b in batch}

    backend = FakeBackend(responder)
    run(tmp_path, plan, backend)
    out = {r["record_id"]: r for r in read_jsonl(tmp_path / "reworded.jsonl")}
    assert out["r5"]["text"] == "Ilsa Morrow resides in the town of Stonmoor."
    assert out["r6"]["text"] == "The town in which Ilsa Morrow resides is Dunmere."
    assert out["r6"]["rewording"]["attempts"] == 2 and not out["r6"]["rewording"]["flagged"]


def same_key():
    return [lives("r3", "k3", "Perrin Oake", "Quillhaven", frame_condition="same", role="old", level="L2"),
            lives("r4", "k3", "Perrin Oake", "Stonmoor", frame_condition="same", role="new",
                  level="L2", frame_source="r3")]


def test_copy_is_never_sent_and_source_with_two_values_is_refused(tmp_path):
    plan = write_plan(tmp_path, same_key()[::-1])  # the copy stands before its source

    def responder(batch, level, attempt, n):
        if attempt == 1:  # passes the filter on its own, but the value could not be replaced
            return {b["id"]: f"{b['value']} is the town of {b['subject']}, known as {b['value']}."
                    for b in batch}
        return resides(batch)

    backend = FakeBackend(responder)
    summary = run(tmp_path, plan, backend)
    assert [c["ids"] for c in backend.calls] == [["r3"], ["r3"]]
    out = {r["record_id"]: r for r in read_jsonl(tmp_path / "reworded.jsonl")}
    assert out["r3"]["text"] == "Perrin Oake resides in the town of Quillhaven."
    assert out["r4"]["text"] == "Perrin Oake resides in the town of Stonmoor."
    assert out["r4"]["rewording"]["source"] == "copied"
    assert out["r4"]["rewording"]["model"] == "fake-model-1"
    assert out["r4"]["rewording"]["prompt_sha"] == out["r3"]["rewording"]["prompt_sha"]
    (refusal,) = [e for e in read_jsonl(tmp_path / "log.jsonl") if e["event"] == "refusal"]
    assert refusal["rule"] == "copy_value_count" and refusal["record_id"] == "r3"
    assert summary["copied"] == 1 and summary["accepted_second"] == 1


def test_source_is_refused_when_its_copy_would_break_the_filter(tmp_path):
    records = same_key()
    records[1]["value"] = " ".join(["Long"] * 8) + " Stonmoor"      # nine words
    records[1]["canonical"] = f"Perrin Oake lives in the town of {records[1]['value']}."
    plan = write_plan(tmp_path, records)
    filler = " ".join(["very"] * 10)
    long_candidate = f"Perrin Oake resides in the {filler} quiet town of Quillhaven."
    assert len(long_candidate.split()) == 19     # fine for the source, 27 after the copy
    assert 19 <= F.MAX_WORDS < 27

    def responder(batch, level, attempt, n):
        return {"r3": long_candidate} if attempt == 1 else resides(batch)

    run(tmp_path, plan, FakeBackend(responder))
    (refusal,) = [e for e in read_jsonl(tmp_path / "log.jsonl") if e["event"] == "refusal"]
    assert refusal["rule"] == "copy_max_words"
    out = {r["record_id"]: r["text"] for r in read_jsonl(tmp_path / "reworded.jsonl")}
    assert out["r4"] == f"Perrin Oake resides in the town of {records[1]['value']}."


def test_copy_of_a_fallback_source_is_flagged(tmp_path):
    plan = write_plan(tmp_path, same_key())
    summary = run(tmp_path, plan, FakeBackend(echo_canonical))
    out = {r["record_id"]: r for r in read_jsonl(tmp_path / "reworded.jsonl")}
    assert out["r3"]["rewording"]["source"] == "fallback"
    assert out["r4"]["text"] == "The town where Perrin Oake lives is Stonmoor."
    assert out["r4"]["rewording"] == {"attempts": 0, "effort": None, "flagged": True, "model": None,
                                      "prompt_sha": None, "source": "copied"}
    assert summary["flagged"] == 2 and summary["fallback"] == 1 and summary["copied"] == 1


def test_malformed_missing_extra_and_non_string_answers(tmp_path):
    plan = write_plan(tmp_path, [lives("r1", "k1", "Tovin Ardell", "Quillhaven"),
                                 lives("r2", "k2", "Ilsa Morrow", "Stonmoor")])

    def responder(batch, level, attempt, n):
        if n == 1:
            return P.BackendOutputError("model answer is not JSON: boom")
        if n == 2:   # r2 missing, an id nobody asked for, r1 not a string
            return {"r1": ["a list"], "zz": "Extra sentence."}
        return resides(batch)

    backend = FakeBackend(responder)
    summary = run(tmp_path, plan, backend)
    log = read_jsonl(tmp_path / "log.jsonl")
    calls = [e for e in log if e["event"] == "call"]
    refusals = [(e["record_id"], e["attempt"], e["rule"]) for e in log if e["event"] == "refusal"]
    assert len(calls) == len(backend.calls) == 3
    assert "not JSON" in calls[0]["error"] and calls[1]["error"] is None
    assert refusals == [("r1", 1, "malformed_output"), ("r2", 1, "malformed_output"),
                        ("r1", 2, "not_a_string"), ("r2", 2, "missing_from_output")]
    out = read_jsonl(tmp_path / "reworded.jsonl")
    assert [r["record_id"] for r in out] == ["r1", "r2"]
    assert all(r["rewording"]["attempts"] == 3 for r in out)
    assert summary["accepted_third"] == 2 and summary["refusals"] == 4


def test_log_accounts_for_every_call_and_refusal(tmp_path):
    plan = write_plan(tmp_path, toy_plan())

    def responder(batch, level, attempt, n):
        if attempt == 1 and level == "L1":
            return echo_canonical(batch)
        return {b["id"]: P.StubBackend.sentence(b, level) for b in batch}

    backend = FakeBackend(responder)
    summary = run(tmp_path, plan, backend, batch_size=1)
    log = read_jsonl(tmp_path / "log.jsonl")
    calls = [e for e in log if e["event"] == "call"]
    refusals = [e for e in log if e["event"] == "refusal"]
    assert len(calls) + len(refusals) == len(log)
    assert [(e["batch_ids"], e["level"], e["attempt"]) for e in calls] == \
        [(c["ids"], c["level"], c["attempt"]) for c in backend.calls]
    # L1 records r1 and r5 are refused once each; r2, r3, r6 pass at once; r4 is copied
    assert sorted(e["record_id"] for e in refusals) == ["r1", "r5"]
    assert len(calls) == 7 == summary["calls"] and summary["refusals"] == 2
    sha = {lv: hashlib.sha256((GENSET / "prompts" / f"reword_{lv}.txt").read_bytes()).hexdigest()
           for lv in ("L1", "L2")}
    for e in calls:
        assert e["backend"] == "fake" and e["model"] == "fake-model-1" and e["version"] == "fake-v1"
        assert e["prompt_sha"] == sha[e["level"]]
        assert e["tokens"] == {"input_tokens": 11, "output_tokens": 7}
        assert e["duration_s"] == 0.5 and e["raw_output_sha"] == "ab" * 32
        assert e["time"].endswith("+00:00")
    for e in refusals:
        assert e["rule"] == "differs_from_canonical" and e["candidate"] and e["time"]


def test_resume_sends_only_what_is_left_and_then_nothing(tmp_path):
    plan = write_plan(tmp_path, toy_plan())

    def failing(batch, level, attempt, n):
        if n == 2:
            return P.BackendCallError("exit status 3")
        return {b["id"]: P.StubBackend.sentence(b, level) for b in batch}

    first = FakeBackend(failing)
    with pytest.raises(P.BackendCallError):
        run(tmp_path, plan, first, batch_size=2)
    assert [r["record_id"] for r in read_jsonl(tmp_path / "reworded.jsonl")] == ["r1", "r5"]
    log = read_jsonl(tmp_path / "log.jsonl")
    assert len(log) == 2 and "exit status 3" in log[1]["error"]

    second = FakeBackend(lambda batch, level, *_: {b["id"]: P.StubBackend.sentence(b, level)
                                                   for b in batch})
    summary = run(tmp_path, plan, second, batch_size=2)
    assert [c["ids"] for c in second.calls] == [["r2", "r3"], ["r6"]]
    assert summary["pending"] == 0 and summary["calls"] == 2 and summary["copied"] == 1
    done = (tmp_path / "reworded.jsonl").read_bytes()
    log_done = (tmp_path / "log.jsonl").read_bytes()

    third = FakeBackend(lambda *a: pytest.fail("a finished run must make no backend call"))
    summary = run(tmp_path, plan, third)
    assert third.calls == [] and summary["calls"] == 0 and summary["accepted_first"] == 5
    assert (tmp_path / "reworded.jsonl").read_bytes() == done
    assert (tmp_path / "log.jsonl").read_bytes() == log_done

    # the same result as one uninterrupted run
    other = tmp_path / "fresh"
    other.mkdir()
    P.run(plan, other / "reworded.jsonl", other / "log.jsonl", P.StubBackend(),
          fallback_frames=TOY_FRAMES)
    fresh = [dict(r, rewording=dict(r["rewording"], model="fake-model-1"))
             for r in read_jsonl(other / "reworded.jsonl")]
    assert read_jsonl(tmp_path / "reworded.jsonl") == fresh


def test_resume_counts_refusals_already_in_the_log(tmp_path):
    plan = write_plan(tmp_path, [lives("r1", "k1", "Tovin Ardell", "Quillhaven")])

    def once_then_down(batch, level, attempt, n):
        return echo_canonical(batch) if n == 1 else P.BackendCallError("down")

    with pytest.raises(P.BackendCallError):
        run(tmp_path, plan, FakeBackend(once_then_down))
    backend = FakeBackend(echo_canonical)
    summary = run(tmp_path, plan, backend)
    assert [c["attempt"] for c in backend.calls] == [2, 3]      # not a fresh set of three
    (out,) = read_jsonl(tmp_path / "reworded.jsonl")
    assert out["rewording"]["source"] == "fallback" and out["rewording"]["attempts"] == 3
    assert summary["refusals"] == 2


def test_existing_output_of_another_plan_is_refused(tmp_path):
    plan = write_plan(tmp_path, [lives("r1", "k1", "Tovin Ardell", "Quillhaven")])
    run(tmp_path, plan, P.StubBackend())
    changed = write_plan(tmp_path, [lives("r1", "k1", "Tovin Ardell", "Stonmoor")], "plan2.jsonl")
    with pytest.raises(P.PlanError, match="r1"):
        run(tmp_path, changed, P.StubBackend())


def test_plan_errors_name_the_record(tmp_path):
    bad_source = same_key()
    bad_source[1]["frame_source"] = "nowhere"
    with pytest.raises(P.PlanError, match="r4"):
        P.load_plan(write_plan(tmp_path, bad_source, "a.jsonl"))
    no_value = [rec("r1", "k1", "Tovin Ardell", "Quillhaven", "Tovin Ardell lives in a town.")]
    with pytest.raises(P.PlanError, match="r1"):
        P.load_plan(write_plan(tmp_path, no_value, "b.jsonl"))
    lone = different_key()[:1]
    with pytest.raises(P.PlanError, match="k5"):
        P.different_frame_pairs(P.load_plan(write_plan(tmp_path, lone, "c.jsonl")))
    done = dict(lives("r1", "k1", "Tovin Ardell", "Quillhaven"), text="x")
    with pytest.raises(P.PlanError, match="r1"):
        P.load_plan(write_plan(tmp_path, [done], "d.jsonl"))


def test_missing_fallback_frame_names_the_record(tmp_path):
    plan = write_plan(tmp_path, [lives("r1", "k1", "Tovin Ardell", "Quillhaven", relation_id="x99")])
    with pytest.raises(P.RewordingError, match="r1.*x99"):
        run(tmp_path, plan, FakeBackend(echo_canonical))


# =========================================================================== answer parsing

def test_parse_model_json():
    ids = ["r1", "r2"]
    assert P.parse_model_json('{"r1": "A.", "r2": "B."}', ids) == ({"r1": "A.", "r2": "B."}, [])
    assert P.parse_model_json('```json\n{"r1": "A."}\n```', ids) == ({"r1": "A."}, [])
    assert P.parse_model_json('{"r1": "A.", "zz": "C.", "aa": "D."}', ids) == ({"r1": "A."}, ["aa", "zz"])
    for bad in ['Here is the JSON: {"r1": "A."}', '{"r1": "A."', '["A.", "B."]', "", None]:
        with pytest.raises(P.BackendOutputError):
            P.parse_model_json(bad, ids)


# =========================================================================== claude -p backend

FAKE_CLI = r'''#!%(python)s
import json, os, sys
args = sys.argv[1:]
if args == ["--version"]:
    print("9.9.9 (Fake Code)")
    sys.exit(0)
stdin = sys.stdin.read()
with open(os.environ["FAKE_CLAUDE_RECORD"], "a") as f:
    f.write(json.dumps({"argv": args, "cwd": os.getcwd(), "stdin": stdin}) + "\n")
mode = os.environ.get("FAKE_CLAUDE_MODE", "ok")
if mode == "exit3":
    sys.stderr.write("authentication failed\n")
    sys.exit(3)
if mode == "garbage":
    print("this is not json")
    sys.exit(0)
items = json.loads(stdin)
answer = {it["id"]: it["subject"] + " resides in the town of " + it["value"] + "." for it in items}
if mode == "missing":
    answer.pop(items[-1]["id"])
if mode == "extra":
    answer["zzz"] = "Extra sentence."
result = json.dumps(answer)
if mode == "malformed":
    result = "Sure, here it is: {oops"
print(json.dumps({"type": "result", "subtype": "success", "is_error": mode == "is_error",
                  "duration_ms": 1234, "duration_api_ms": 1100, "num_turns": 1,
                  "result": result, "total_cost_usd": 0.01,
                  "usage": {"input_tokens": 101, "output_tokens": 17,
                            "cache_creation_input_tokens": 5, "cache_read_input_tokens": 3},
                  "modelUsage": {"claude-fake-1": {"inputTokens": 101}}}))
'''

BATCH = [{"id": "r1", "canonical": CANON, "subject": S, "value": V},
         {"id": "r2", "canonical": "Ilsa Morrow lives in the town of Stonmoor.",
          "subject": "Ilsa Morrow", "value": "Stonmoor"}]


@pytest.fixture
def fake_cli(tmp_path, monkeypatch):
    exe = tmp_path / "bin" / "fake-claude"
    exe.parent.mkdir()
    exe.write_text(FAKE_CLI % {"python": sys.executable}, encoding="utf-8")
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
    record = tmp_path / "cli_calls.jsonl"
    monkeypatch.setenv("FAKE_CLAUDE_RECORD", str(record))
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "ok")
    workdir = tmp_path / "empty"
    backend = P.ClaudeCliBackend(model="some-model", workdir=workdir, executable=str(exe))
    return backend, record, workdir, monkeypatch


def test_cli_backend_command_isolation_and_metadata(fake_cli):
    backend, record, workdir, _ = fake_cli
    out = backend.reword(BATCH, "L2", attempt=1)
    assert out == {"r1": "Tovin Ardell resides in the town of Quillhaven.",
                   "r2": "Ilsa Morrow resides in the town of Stonmoor."}
    (call,) = read_jsonl(record)
    prompt = (GENSET / "prompts" / "reword_L2.txt").read_text(encoding="utf-8")
    assert backend.effort is None                 # no effort asked for: no flag is passed
    assert call["argv"] == ["-p", "--system-prompt", prompt, "--tools", "",
                            "--output-format", "json", "--model", "some-model",
                            "--strict-mcp-config", "--disable-slash-commands",
                            "--no-session-persistence", "--setting-sources", "", "--safe-mode"]
    assert "--bare" not in call["argv"]
    assert os.path.realpath(call["cwd"]) == os.path.realpath(workdir)
    assert REPO.resolve() not in Path(os.path.realpath(call["cwd"])).parents
    assert list(workdir.iterdir()) == []
    assert json.loads(call["stdin"]) == BATCH
    meta = backend.last_call
    assert meta["model"] == "claude-fake-1" and meta["version"] == "9.9.9 (Fake Code)"
    assert meta["tokens"] == {"input_tokens": 101, "output_tokens": 17,
                              "cache_creation_input_tokens": 5, "cache_read_input_tokens": 3}
    assert meta["duration_s"] == 1.234 and meta["error"] is None and meta["extra_ids"] == []
    assert len(meta["raw_output_sha"]) == 64
    assert meta["params"]["model_requested"] == "some-model"
    assert meta["params"]["total_cost_usd"] == 0.01


def test_cli_backend_failure_modes(fake_cli):
    backend, record, workdir, monkeypatch = fake_cli
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "missing")
    assert backend.reword(BATCH, "L1") == {"r1": "Tovin Ardell resides in the town of Quillhaven."}
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "extra")
    assert sorted(backend.reword(BATCH, "L1")) == ["r1", "r2"]
    assert backend.last_call["extra_ids"] == ["zzz"]
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "malformed")
    with pytest.raises(P.BackendOutputError):
        backend.reword(BATCH, "L1")
    assert "BackendOutputError" in backend.last_call["error"]
    assert backend.last_call["tokens"]["output_tokens"] == 17      # the call itself is on record
    for mode, needle in [("exit3", "exited with 3"), ("garbage", "not JSON"),
                         ("is_error", "reported an error")]:
        monkeypatch.setenv("FAKE_CLAUDE_MODE", mode)
        with pytest.raises(P.BackendCallError, match=needle):
            backend.reword(BATCH, "L1")
        assert needle in backend.last_call["error"]
    assert len(read_jsonl(record)) == 6


def test_cli_backend_refuses_a_bad_working_directory(tmp_path):
    with pytest.raises(P.BackendCallError, match="inside the repository"):
        P.ClaudeCliBackend(model="m", workdir=REPO / "hnav", executable="/nonexistent")
    with pytest.raises(P.BackendCallError, match="inside the repository"):
        P.check_workdir(REPO)
    full = tmp_path / "full"
    full.mkdir()
    (full / "CLAUDE.md").write_text("x")
    with pytest.raises(P.BackendCallError, match="not empty"):
        P.ClaudeCliBackend(model="m", workdir=full, executable="/nonexistent")
    with pytest.raises(P.BackendCallError, match="--model"):
        P.ClaudeCliBackend(model=None, workdir=tmp_path / "e")
    missing = P.ClaudeCliBackend(model="m", workdir=tmp_path / "e2", executable="/nonexistent/claude")
    with pytest.raises(P.BackendCallError):
        missing.reword(BATCH, "L1")


def test_cli_backend_through_the_driver(fake_cli, tmp_path):
    backend, record, workdir, monkeypatch = fake_cli
    plan = write_plan(tmp_path, [lives("r1", "k1", "Tovin Ardell", "Quillhaven"),
                                 lives("r2", "k2", "Ilsa Morrow", "Stonmoor")])
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "missing")
    with pytest.raises(P.RewordingError):      # r2 never comes back and has no toy frame
        run(tmp_path, plan, backend, fallback_frames={})
    out = read_jsonl(tmp_path / "reworded.jsonl")
    assert [(r["record_id"], r["rewording"]["model"]) for r in out] == [("r1", "claude-fake-1")]
    log = read_jsonl(tmp_path / "log.jsonl")
    calls = [e for e in log if e["event"] == "call"]
    assert len(calls) == len(read_jsonl(record)) == 3
    assert calls[0]["backend"] == "claude-cli" and calls[0]["version"] == "9.9.9 (Fake Code)"
    assert calls[0]["tokens"]["input_tokens"] == 101 and calls[0]["duration_s"] == 1.234
    assert [e["rule"] for e in log if e["event"] == "refusal"] == ["missing_from_output"] * 3

    monkeypatch.setenv("FAKE_CLAUDE_MODE", "exit3")
    plan2 = write_plan(tmp_path, [lives("r9", "k9", "Orrin Vale", "Dunmere")], "plan2.jsonl")
    with pytest.raises(P.BackendCallError):
        P.run(plan2, tmp_path / "o2.jsonl", tmp_path / "l2.jsonl", backend)
    (entry,) = read_jsonl(tmp_path / "l2.jsonl")
    assert entry["event"] == "call" and "exited with 3" in entry["error"]
    assert not (tmp_path / "o2.jsonl").exists()


def test_cli_backend_passes_the_effort_and_records_it_everywhere(fake_cli, tmp_path):
    backend, record, workdir, _ = fake_cli
    exe = backend.executable
    del backend                                    # frees the lock of its working directory
    # the flag as `claude --help` of 25 November 2026 prints it: --effort <level>
    assert P.EFFORTS == ("low", "medium", "high", "xhigh", "max")
    high = P.ClaudeCliBackend(model="claude-sonnet-5-5", workdir=tmp_path / "w-high",
                              executable=exe, effort="high")
    high.reword(BATCH, "L1")
    (call,) = read_jsonl(record)
    prompt = (GENSET / "prompts" / "reword_L1.txt").read_text(encoding="utf-8")
    assert call["argv"] == ["-p", "--effort", "high", "--system-prompt", prompt, "--tools", "",
                            "--output-format", "json", "--model", "claude-sonnet-5-5",
                            "--strict-mcp-config", "--disable-slash-commands",
                            "--no-session-persistence", "--setting-sources", "", "--safe-mode"]
    assert high.last_call["effort"] == "high"
    assert high.last_call["params"]["effort_requested"] == "high"
    with pytest.raises(P.BackendCallError, match="unknown effort"):
        P.ClaudeCliBackend(model="m", workdir=tmp_path / "w-bad", executable=exe,
                           effort="highest")

    # through the driver: every log line and every record carries it
    plan = write_plan(tmp_path, same_key() + [
        lives("r1", "k1", "Tovin Ardell", "Quillhaven"),
        rec("r7", "k7", "Orrin Vale", "heraldry", "Orrin Vale studies the subject of heraldry.",
            relation_id="x03")])

    class Scripted:                                # refuses r7 once, to get a refusal line
        name, effort, model = "claude-cli", "high", "claude-sonnet-5-5"

        def __init__(self):
            self.last_call = P._empty_meta(self.model, effort=self.effort)

        def reword(self, batch, level, attempt=1):
            self.last_call = P._empty_meta(self.model, effort=self.effort)
            return {b["id"]: (b["canonical"] if b["id"] == "r7" and attempt == 1
                              else b["canonical"].replace(" lives in ", " resides in ")
                              .replace(" studies ", " pursues "))
                    for b in batch}

    P.run(plan, tmp_path / "e.jsonl", tmp_path / "e.log", Scripted())
    log = read_jsonl(tmp_path / "e.log")
    assert {e["event"] for e in log} == {"call", "refusal"}
    assert all(e["effort"] == "high" for e in log)
    out = {r["record_id"]: r for r in read_jsonl(tmp_path / "e.jsonl")}
    assert {rid: r["rewording"]["effort"] for rid, r in out.items()} == {
        "r1": "high", "r3": "high", "r4": "high", "r7": "high"}       # r4 is a copy of r3
    assert out["r4"]["rewording"]["source"] == "copied"

    # a store is reworded at one effort: resuming at another is refused, nothing changes
    before = (tmp_path / "e.jsonl").read_bytes()
    with pytest.raises(P.PlanError, match="One store is reworded at one effort"):
        P.run(plan, tmp_path / "e.jsonl", tmp_path / "e.log", P.StubBackend())
    assert (tmp_path / "e.jsonl").read_bytes() == before


def test_effort_belongs_to_the_claude_cli_backend_only(tmp_path, capsys):
    for name in ("stub", "openai-compatible"):
        with pytest.raises(P.BackendCallError, match="claude-cli backend only"):
            P.make_backend(name, allow_model_calls=True, effort="high", base_url="http://x",
                           model="m", temperature=0.0, seed=1)
    backend = P.make_backend("claude-cli", allow_model_calls=True, model="m", effort="max",
                             workdir=str(tmp_path / "w"), executable="/nonexistent/claude")
    assert backend.effort == "max" and backend.command("L1")[1:4] == ["-p", "--effort", "max"]
    plan = write_plan(tmp_path, [lives("r1", "k1", "Tovin Ardell", "Quillhaven")])
    with pytest.raises(SystemExit):                # not one of the CLI's levels
        P.main(["--plan", str(plan), "--out", str(tmp_path / "o"), "--log", str(tmp_path / "l"),
                "--backend", "stub", "--effort", "extreme"])
    capsys.readouterr()
    # the effort alone never opens a real backend
    assert P.main(["--plan", str(plan), "--out", str(tmp_path / "o"), "--log", str(tmp_path / "l"),
                   "--backend", "claude-cli", "--model", "claude-sonnet-5-5", "--effort",
                   "high", "--workdir", str(tmp_path / "w2")]) == 2
    assert not (tmp_path / "o").exists() and not (tmp_path / "w2").exists()


# =========================================================================== one writer per file

HOLDER = r"""
import sys, time
sys.path.insert(0, %(repo)r)
from hnav.labeling.genset import paraphrase as P
with P.exclusive(sys.argv[1], sys.argv[2]):
    print("held", flush=True)
    time.sleep(60)
"""


def test_two_processes_cannot_write_one_output_or_log_or_share_a_workdir(tmp_path):
    plan = write_plan(tmp_path, [lives("r1", "k1", "Tovin Ardell", "Quillhaven")])
    out, log = tmp_path / "reworded.jsonl", tmp_path / "log.jsonl"
    holder = subprocess.Popen([sys.executable, "-c", HOLDER % {"repo": str(REPO)},
                               str(out), str(log)], stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout.readline().strip() == "held"
        for o, lg in ((out, tmp_path / "other.log"), (tmp_path / "other.jsonl", log)):
            with pytest.raises(P.FileInUse, match="in use by another rewording process"):
                P.run(plan, o, lg, P.StubBackend())
        assert not out.exists() and not log.exists() and not (tmp_path / "other.jsonl").exists()
        code = P.main(["--plan", str(plan), "--out", str(out), "--log", str(log),
                       "--backend", "stub"])
        assert code == 1
        # a run on its own files is not disturbed
        P.run(plan, tmp_path / "mine.jsonl", tmp_path / "mine.log", P.StubBackend())
    finally:
        holder.kill()
        holder.wait()
    # the lock died with its process: the same files can be written now
    summary = P.run(plan, out, log, P.StubBackend())
    assert summary["pending"] == 0 and out.exists()
    assert not P.lock_path(out).exists() and not P.lock_path(log).exists()
    with pytest.raises(P.PlanError, match="same file"):
        P.run(plan, out, out, P.StubBackend())

    first = P.ClaudeCliBackend(model="m", workdir=tmp_path / "w", executable="/nonexistent")
    with pytest.raises(P.BackendCallError, match="in use by another rewording process"):
        P.ClaudeCliBackend(model="m", workdir=tmp_path / "w", executable="/nonexistent")
    assert list((tmp_path / "w").iterdir()) == []      # the lock lies beside it, not inside
    del first
    P.ClaudeCliBackend(model="m", workdir=tmp_path / "w", executable="/nonexistent")


# =========================================================================== look-alikes that take a frame

def framed_plan():
    """A different-frame key (r5 old, r6 new), a same-frame key (r3, r4 copy), and three
    look-alikes: l1 takes the frame of r6 and its value, l2 the frame of r5 with another
    value, l3 the frame of the same-frame key's old version with the NEW value."""
    return different_key() + same_key() + [
        lives("l1", "k8", "Mara Quist", "Dunmere", role="lookalike", lookalike_of="k5",
              shares="new", level="L2", lookalike_frame_source="r6"),
        lives("l2", "k9", "Dunmere Halloway", "Harrowgate", role="lookalike",
              lookalike_of="k5", shares="none", level="L1", lookalike_frame_source="r5"),
        lives("l3", "k10", "Stonmoor Vance", "Stonmoor", role="lookalike", lookalike_of="k3",
              shares="new", level="L2", lookalike_frame_source="r3"),
        lives("l4", "k11", "Edda Rune", "Quillhaven", role="lookalike", lookalike_of="k3",
              shares="old", level="L1")]


def test_replace_subject_and_value():
    src = "The town where Ilsa Morrow lives is Stonmoor."
    assert F.replace_subject_and_value(src, "Ilsa Morrow", "Stonmoor", "Mara Quist",
                                       "Dunmere") == "The town where Mara Quist lives is Dunmere."
    # the value is kept when the look-alike shares it
    assert F.replace_subject_and_value(src, "Ilsa Morrow", "Stonmoor", "Mara Quist",
                                       "Stonmoor") == "The town where Mara Quist lives is Stonmoor."
    # a new subject that contains the old value is not rewritten by the value step,
    # which a chain of two str.replace calls would do
    got = F.replace_subject_and_value(src, "Ilsa Morrow", "Stonmoor", "Stonmoor Vance", "Dunmere")
    assert got == "The town where Stonmoor Vance lives is Dunmere."
    assert src.replace("Ilsa Morrow", "Stonmoor Vance").replace("Stonmoor", "Dunmere") != got
    with pytest.raises(F.CopyError, match="subject 'Ilsa Morrow' occurs 2 times"):
        F.replace_subject_and_value("Ilsa Morrow is Ilsa Morrow of Stonmoor.", "Ilsa Morrow",
                                    "Stonmoor", "A B", "C", "l9")
    with pytest.raises(F.CopyError, match="value 'Stonmoor' occurs 0 times"):
        F.replace_subject_and_value("Ilsa Morrow lives there.", "Ilsa Morrow", "Stonmoor",
                                    "A B", "C")


def test_lookalike_takes_the_frame_of_its_key_and_is_never_sent(tmp_path):
    plan = write_plan(tmp_path, framed_plan()[::-1])        # copies stand before sources

    def responder(batch, level, attempt, n):
        frames = {"L1": "{s} resides in the town of {o}.", "L2": "The town where {s} lives is {o}."}
        return {b["id"]: frames[level].replace("{s}", b["subject"]).replace("{o}", b["value"])
                for b in batch}

    backend = FakeBackend(responder)
    summary = run(tmp_path, plan, backend)
    sent = sorted(i for c in backend.calls for i in c["ids"])
    assert sent == ["l4", "r3", "r5", "r6"]                 # no copy ever reaches the model
    out = {r["record_id"]: r for r in read_jsonl(tmp_path / "reworded.jsonl")}
    assert out["r5"]["text"] == "Ilsa Morrow resides in the town of Stonmoor."
    assert out["r6"]["text"] == "The town where Ilsa Morrow lives is Dunmere."
    assert out["l1"]["text"] == "The town where Mara Quist lives is Dunmere."
    assert out["l2"]["text"] == "Dunmere Halloway resides in the town of Harrowgate."
    assert out["l3"]["text"] == "The town where Stonmoor Vance lives is Stonmoor."
    assert out["l4"]["text"] == "Edda Rune resides in the town of Quillhaven."
    for lid, src in (("l1", "r6"), ("l2", "r5"), ("l3", "r3")):
        assert out[lid]["rewording"] == {**out[src]["rewording"], "attempts": 0,
                                         "source": "copied"}
        # the frame is the source's, and the look-alike's own subject and value are in it
        assert F.masked_frame(out[lid]["text"], out[lid]["subject"], out[lid]["value"]) == \
            F.masked_frame(out[src]["text"], out[src]["subject"], out[src]["value"])
    assert out["l4"]["rewording"]["source"] == "model"
    assert summary["copied"] == 4 and summary["pending"] == 0


def test_a_source_whose_frame_cannot_carry_its_lookalike_is_refused(tmp_path):
    plan = write_plan(tmp_path, different_key() + [
        lives("l1", "k8", "Mara Quist", "Dunmere", role="lookalike", lookalike_of="k5",
              shares="new", level="L2", lookalike_frame_source="r6")])

    def responder(batch, level, attempt, n):
        out = {}
        for b in batch:
            if b["id"] == "r6" and attempt == 1:    # passes the filter, names the subject twice
                out[b["id"]] = (f"{b['subject']} is the resident {b['subject']} of the town "
                                f"of {b['value']}.")
            else:
                out[b["id"]] = (f"The town where {b['subject']} lives is {b['value']}."
                                if level == "L2" else
                                f"{b['subject']} resides in the town of {b['value']}.")
        return out

    run(tmp_path, plan, FakeBackend(responder))
    (refusal,) = [e for e in read_jsonl(tmp_path / "log.jsonl") if e["event"] == "refusal"]
    assert (refusal["record_id"], refusal["rule"]) == ("r6", "copy_value_count")
    assert "subject 'Ilsa Morrow' occurs 2 times" in refusal["detail"]
    out = {r["record_id"]: r["text"] for r in read_jsonl(tmp_path / "reworded.jsonl")}
    assert out["l1"] == "The town where Mara Quist lives is Dunmere."


@pytest.mark.parametrize("change,match", [
    (lambda r: r.update(lookalike_frame_source="zz"), "is not in the plan"),
    (lambda r: r.update(lookalike_frame_source="r4"), "is itself a copy"),
    (lambda r: r.update(lookalike_of="k3"), "not a version of the key"),
    (lambda r: r.update(role="other"), "not a look-alike"),
    (lambda r: r.update(frame_source="r5"), "frame_source"),
    (lambda r: r.update(subject="Ilsa Morrow",
                        canonical="Ilsa Morrow lives in the town of Dunmere."),
     "has the subject of its key"),
])
def test_plan_errors_for_a_lookalike_frame_source(tmp_path, change, match):
    records = framed_plan()
    change(next(r for r in records if r["record_id"] == "l1"))
    with pytest.raises(P.PlanError, match=match):
        P.load_plan(write_plan(tmp_path, records))


def test_a_plan_without_the_new_field_is_still_read(tmp_path):
    # plans written before 25 November have no lookalike_frame_source
    records = same_key() + different_key()
    for r in records:
        del r["lookalike_frame_source"]
    plan = write_plan(tmp_path, records)
    assert run(tmp_path, plan, P.StubBackend())["pending"] == 0


# =========================================================================== OpenAI-compatible backend

class _Handler(http.server.BaseHTTPRequestHandler):
    def do_POST(self):  # noqa: N802
        body = self.rfile.read(int(self.headers["Content-Length"])).decode("utf-8")
        srv = self.server
        srv.requests.append({"path": self.path, "auth": self.headers.get("Authorization"),
                             "body": json.loads(body)})
        mode = srv.mode
        if mode == "http500":
            self.send_response(500)
            self.end_headers()
            self.wfile.write(b"boom")
            return
        items = json.loads(json.loads(body)["messages"][1]["content"])
        answer = {it["id"]: f"{it['subject']} resides in the town of {it['value']}." for it in items}
        if mode == "missing":
            answer.pop(items[-1]["id"])
        if mode == "extra":
            answer["zzz"] = "Extra sentence."
        content = "no json here" if mode == "malformed" else json.dumps(answer)
        payload = {"model": "served-model-7", "system_fingerprint": "fp_fake",
                   "choices": [{"message": {"role": "assistant", "content": content}}],
                   "usage": {"prompt_tokens": 210, "completion_tokens": 33}}
        if mode == "no_choices":
            payload = {"error": "overloaded"}
        raw = b"<html>not json</html>" if mode == "garbage" else json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, *args):
        pass


@pytest.fixture
def fake_server(monkeypatch):
    for var in ("http_proxy", "HTTP_PROXY", "all_proxy", "ALL_PROXY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    server = http.server.HTTPServer(("127.0.0.1", 0), _Handler)
    server.requests, server.mode = [], "ok"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()
    thread.join(timeout=5)


def _openai(server, **kw):
    return P.OpenAICompatibleBackend(base_url=f"http://127.0.0.1:{server.server_address[1]}/v1/",
                                     model="local-model", temperature=0.25, seed=400, **kw)


def test_openai_backend_request_and_metadata(fake_server):
    backend = _openai(fake_server, api_key="secret-token")
    out = backend.reword(BATCH, "L1", attempt=3)
    assert out == {"r1": "Tovin Ardell resides in the town of Quillhaven.",
                   "r2": "Ilsa Morrow resides in the town of Stonmoor."}
    (req,) = fake_server.requests
    assert req["path"] == "/v1/chat/completions" and req["auth"] == "Bearer secret-token"
    prompt = (GENSET / "prompts" / "reword_L1.txt").read_text(encoding="utf-8")
    assert req["body"]["model"] == "local-model" and req["body"]["temperature"] == 0.25
    assert req["body"]["seed"] == 402                  # 400 + attempt - 1
    assert [m["role"] for m in req["body"]["messages"]] == ["system", "user"]
    assert req["body"]["messages"][0]["content"] == prompt
    assert json.loads(req["body"]["messages"][1]["content"]) == BATCH
    meta = backend.last_call
    assert meta["model"] == "served-model-7" and meta["version"] == "fp_fake"
    assert meta["tokens"] == {"input_tokens": 210, "output_tokens": 33}
    assert meta["params"]["seed"] == 402 and meta["params"]["temperature"] == 0.25
    assert meta["duration_s"] >= 0 and len(meta["raw_output_sha"]) == 64 and meta["error"] is None


def test_openai_backend_failure_modes(fake_server):
    backend = _openai(fake_server)
    fake_server.mode = "missing"
    assert sorted(backend.reword(BATCH, "L2")) == ["r1"]
    assert fake_server.requests[-1]["auth"] is None
    fake_server.mode = "extra"
    assert sorted(backend.reword(BATCH, "L2")) == ["r1", "r2"]
    assert backend.last_call["extra_ids"] == ["zzz"]
    fake_server.mode = "malformed"
    with pytest.raises(P.BackendOutputError):
        backend.reword(BATCH, "L2")
    for mode, needle in [("http500", "HTTP 500"), ("garbage", "not a chat completion"),
                         ("no_choices", "not a chat completion")]:
        fake_server.mode = mode
        with pytest.raises(P.BackendCallError, match=needle):
            backend.reword(BATCH, "L2")
        assert needle in backend.last_call["error"]
    port = fake_server.server_address[1]
    fake_server.shutdown()
    fake_server.server_close()
    dead = P.OpenAICompatibleBackend(base_url=f"http://127.0.0.1:{port}/v1", model="m",
                                     temperature=0.0, seed=1, timeout=5)
    with pytest.raises(P.BackendCallError, match="cannot reach"):
        dead.reword(BATCH, "L2")


def test_openai_backend_needs_its_parameters():
    with pytest.raises(P.BackendCallError, match="temperature"):
        P.OpenAICompatibleBackend(base_url="http://127.0.0.1:1/v1", model="m",
                                  temperature=None, seed=None)
    with pytest.raises(P.BackendCallError, match="base-url"):
        P.OpenAICompatibleBackend(base_url=None, model="m", temperature=0.0, seed=1)


# =========================================================================== guard and CLI

@pytest.mark.parametrize("backend", ["claude-cli", "openai-compatible"])
def test_real_backends_refuse_without_allow_model_calls(backend, tmp_path, capsys, monkeypatch):
    def forbidden(*a, **k):
        pytest.fail("no process and no connection may be started without the flag")

    monkeypatch.setattr(P.subprocess, "run", forbidden)
    monkeypatch.setattr(P.urllib.request, "urlopen", forbidden)
    with pytest.raises(P.ModelCallsNotAllowed, match="--allow-model-calls"):
        P.make_backend(backend, model="m", base_url="http://127.0.0.1:1/v1",
                       temperature=0.0, seed=1, workdir=str(tmp_path / "w"))
    plan = write_plan(tmp_path, [lives("r1", "k1", "Tovin Ardell", "Quillhaven")])
    code = P.main(["--plan", str(plan), "--out", str(tmp_path / "o.jsonl"),
                   "--log", str(tmp_path / "l.jsonl"), "--backend", backend, "--model", "m",
                   "--base-url", "http://127.0.0.1:1/v1", "--temperature", "0", "--seed", "1"])
    assert code == 2
    assert "--allow-model-calls" in capsys.readouterr().err
    assert not (tmp_path / "o.jsonl").exists() and not (tmp_path / "l.jsonl").exists()
    assert not (tmp_path / "w").exists()


def test_allow_model_calls_builds_the_real_backends(tmp_path):
    cli = P.make_backend("claude-cli", allow_model_calls=True, model="m",
                         workdir=str(tmp_path / "w"), executable="/nonexistent/claude")
    assert isinstance(cli, P.ClaudeCliBackend) and cli.workdir == (tmp_path / "w").resolve()
    oai = P.make_backend("openai-compatible", allow_model_calls=True, model="m",
                         base_url="http://127.0.0.1:1/v1", temperature=0.5, seed=9)
    assert isinstance(oai, P.OpenAICompatibleBackend) and oai.seed == 9
    assert isinstance(P.make_backend("stub"), P.StubBackend)


def test_script_form_runs_the_stub_from_another_directory(tmp_path):
    plan = write_plan(tmp_path, [lives("r1", "k1", "Tovin Ardell", "Quillhaven", relation_id="s01")])
    proc = subprocess.run(
        [sys.executable, str(GENSET / "paraphrase.py"), "--plan", str(plan),
         "--out", str(tmp_path / "o.jsonl"), "--log", str(tmp_path / "l.jsonl"),
         "--backend", "stub", "--batch-size", "5"],
        capture_output=True, text=True, cwd=tmp_path, timeout=120)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == (
        "records 1: accepted on first attempt 1, second 0, third 0; fallback 0; copied 0; "
        "flagged 0; pending 0 | this run: 1 backend calls, 0 refusals")
    (out,) = read_jsonl(tmp_path / "o.jsonl")
    assert out["text"] == "Tovin Ardell lives in the town of Quillhaven indeed."


def test_main_reports_a_plan_error(tmp_path, capsys):
    plan = tmp_path / "plan.jsonl"
    plan.write_text('{"record_id": "r1"}\n', encoding="utf-8")
    code = P.main(["--plan", str(plan), "--out", str(tmp_path / "o.jsonl"),
                   "--log", str(tmp_path / "l.jsonl"), "--backend", "stub"])
    assert code == 1 and "PlanError" in capsys.readouterr().err
