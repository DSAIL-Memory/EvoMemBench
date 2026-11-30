"""Registry of the test-set generator: relation table, value pools, name parts.

The committed registry is compared with sources written elsewhere -- the tables
of ``paper/PROTOCOL_TESTSET_DESIGN.md``, the benchmark's templates in
``conflict_analysis.py`` and the groups of the strict-conflict decision table --
and the pool rules are recomputed here by brute force rather than by calling the
validator. The validator itself is then run against deliberate violations on a
copy of the toy registry: a validator that cannot fail is decoration.
"""
from __future__ import annotations

import ast
import csv
import json
import random
import re
import shutil
import string
from pathlib import Path

import pytest

from hnav.labeling.genset.registry import (DATA_DIR, RegistryError, compatible,
                                           load_registry, normalize_answer,
                                           scorer_compatible, validate)

REPO = Path(__file__).resolve().parents[2]
TOY = REPO / "hnav/tests/fixtures/genset_toy"
DESIGN = REPO / "paper/PROTOCOL_TESTSET_DESIGN.md"
DECISIONS = REPO / "stage0_results/conflict_pairs/strict_review/decision_table.csv"
ANALYSIS = REPO / "hnav/labeling/conflict_analysis.py"
COUNTERFACTUAL = REPO / "hnav/labeling/counterfactual.py"
COUNTS = REPO / "stage0_results/dev_method/relations/benchmark_relation_counts.csv"
COUNTS_SUMMARY = REPO / "stage0_results/dev_method/relations/benchmark_relation_counts_summary.json"
FRAMES = DATA_DIR / "fallback_frames.json"

# Table of 25 November 2026, written out here independently of relations.json.
PERSON_POOLS = {"architect", "athlete", "business person", "musician", "public figure",
                "saint", "writer"}
PERSON_TEST_RELATIONS = {"s08", "s09", "s10", "u08", "u09", "u10"}
VALUE_TYPES = {
    "person": PERSON_POOLS,
    "place": {"airport", "city", "continent", "country", "mountain", "port", "stadium"},
    "organisation": {"developer", "employer", "university"},
    "category": {"blood type", "currency", "flower", "language", "position", "religion",
                 "sport"},
}
# Pools whose relations ask the same kind of question: an entry of one must not lie
# inside an entry of another, or the scorer could take one answer for the other.
SAME_QUESTION_POOLS = [PERSON_POOLS, VALUE_TYPES["organisation"], {"city", "port"}]

# §1 of the design, last paragraph, in its order.
CALIBRATION_ONLY = ["died in the city of", "was founded in the city of",
                    "was created in the country of", "is located in the continent of",
                    "is affiliated with the religion of", "speaks the language of",
                    "The university where | was educated is", "is employed by",
                    "The chairperson of | is", "was performed by"]
SUBJECT_TYPES = {"person", "organisation", "country", "town", "team", "book", "song", "ship",
                 "airline", "building", "magazine", "product"}


def scorer_normalise(text: str) -> str:
    """The scorer's normalisation, written a second time and differently from the registry's."""
    words = []
    for word in text.lower().split():
        word = word.translate(str.maketrans("", "", string.punctuation))
        if word and word not in ("a", "an", "the"):
            words.append(word)
    return " ".join(words)


def reference_normaliser():
    """``normalize_answer`` of counterfactual.py, taken from its source: importing the
    module would load the benchmark file."""
    tree = ast.parse(COUNTERFACTUAL.read_text(encoding="utf-8"))
    fn = next(n for n in tree.body
              if isinstance(n, ast.FunctionDef) and n.name == "normalize_answer")
    scope = {"re": re, "string": string}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(COUNTERFACTUAL), "exec"), scope)
    return scope["normalize_answer"]


def raw(root: Path) -> dict:
    table = json.loads((root / "relations.json").read_text(encoding="utf-8"))
    pools = {}
    for p in sorted((root / "pools").glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        pools[d["kind"]] = d
    return {"table": table, "pools": pools,
            "names": json.loads((root / "name_parts.json").read_text(encoding="utf-8"))}


def design_rows() -> dict:
    """id -> row of the two tables of §1, parsed from the design itself."""
    rows = {}
    for line in DESIGN.read_text(encoding="utf-8").splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 6 and cells[0][:1] == "s" and cells[0][1:].isdigit():
            rows[cells[0]] = dict(zip(("canonical", "subject_type", "pool", "kind", "question"),
                                      cells[1:]), group="seen")
        elif len(cells) == 5 and cells[0][:1] == "u" and cells[0][1:].isdigit():
            rows[cells[0]] = dict(zip(("canonical", "subject_type", "pool", "question"),
                                      cells[1:]), kind="single", group="unseen")
    return rows


def phrase(canonical: str) -> str:
    """Canonical sentence -> the relation string of the decision table."""
    assert canonical.endswith(".")
    body = canonical[:-1]
    if body.startswith("{s}"):
        return body[len("{s}"):].replace("{o}", "").strip()
    pre, rest = body.split("{s}")
    return f"{pre.strip()} | {rest.replace('{o}', '').strip()}"


def benchmark_templates() -> set[str]:
    """The benchmark's sentence templates, read from the parser's source (not imported:
    importing it loads the whole benchmark file)."""
    consts = {}
    for node in ast.parse(ANALYSIS.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") in (
                "SUFFIX_RELS", "PREFIX_RELS"):
            consts[node.targets[0].id] = ast.literal_eval(node.value)
    out = {"{s}" + mid + "{o}." for mid in consts["SUFFIX_RELS"]}
    out |= {pre + "{s}" + mid + "{o}." for pre, mid in consts["PREFIX_RELS"]}
    assert len(out) == 39
    return out


# ── the committed registry against its sources ───────────────────────────────
def test_real_registry_loads_and_validates():
    reg = load_registry()
    assert reg.root == DATA_DIR
    assert validate(reg) == []
    assert [r.id for r in reg.relations] == \
        [f"{g}{i:02d}" for g in "suc" for i in range(1, 11)]


def test_seen_and_unseen_relations_are_the_design_tables():
    rows = design_rows()
    assert len(rows) == 20
    reg = load_registry()
    for rid, want in rows.items():
        r = reg.relation(rid)
        got = {"canonical": r.canonical, "subject_type": r.subject_type, "pool": r.pool,
               "kind": r.kind, "question": r.question, "group": r.group}
        assert got == want, rid


def test_calibration_only_relations_follow_the_design_order_and_benchmark_wording():
    reg = load_registry()
    cal = [r for r in reg.relations if r.group == "calibration"]
    assert [r.id for r in cal] == [f"c{i:02d}" for i in range(1, 11)]
    assert [phrase(r.canonical) for r in cal] == CALIBRATION_ONLY
    templates = benchmark_templates()
    for r in reg.relations:
        if r.group == "unseen":
            assert r.canonical not in templates, r.id
        else:   # the benchmark misspells one word; the registry does not
            assert r.canonical.replace("university", "univeristy") in templates, r.id
    assert "univeristy" not in json.dumps(raw(DATA_DIR)["table"])


def test_kinds_follow_the_decision_table_groups():
    groups = {}
    with open(DECISIONS, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["group"] in "ABC" and row["group"]:
                groups[row["relation"]] = row["group"]
    reg = load_registry()
    checked = 0
    for r in reg.relations:
        if r.group == "unseen":
            assert r.kind == "single"
            continue
        group = groups[phrase(r.canonical).replace("university", "univeristy")]
        assert r.kind == ("multi" if group == "C" else "single"), r.id
        checked += 1
    assert checked == 20
    seen = [r for r in reg.relations if r.group == "seen"]
    # design §1 after 25 November: the two replacements are multi-valued in the benchmark
    assert sorted(r.id for r in seen if r.kind == "multi") == \
        ["s04", "s05", "s06", "s07", "s09", "s10"]
    cal = [r for r in reg.relations if r.group == "calibration"]
    assert sum(r.kind == "multi" for r in cal) == 5


def test_every_subject_type_of_the_design_has_a_naming_scheme():
    reg = load_registry()
    assert set(reg.name_parts["schemes"]) == SUBJECT_TYPES
    assert {r.subject_type for r in reg.relations} <= SUBJECT_TYPES


def test_real_pools_obey_the_rules_by_brute_force():
    data = raw(DATA_DIR)
    assert data["table"]["pool_min"] == {"seen": 40, "other": 20}
    rels = data["table"]["relations"]
    everything: dict[str, str] = {}
    for kind, pool in data["pools"].items():
        values = pool["values"]
        folded = [v.casefold() for v in values]
        assert len(set(folded)) == len(folded), kind
        for v in values:
            assert v == v.strip() and v and not any(c.isdigit() for c in v) and "." not in v, v
            assert everything.setdefault(v.casefold(), kind) == kind, f"{v} in two pools"
        inside = {frozenset((a, b)) for a in folded for b in folded if a != b and a in b}
        assert not inside, f"{kind}: substring pairs {inside}"
        assert "never_pair" not in pool, kind
        assert not {e.casefold() for e in pool.get("excluded", {})} & set(folded), kind
        users = [r for r in rels if r["pool"] == kind]
        assert users, f"{kind} is unused"
        if not pool["closed"]:
            need = 40 if any(r["group"] == "seen" for r in users) else 20
            assert len(values) >= need, f"{kind}: {len(values)} < {need}"
    assert {k for k, p in data["pools"].items() if p["closed"]} == {"blood type", "continent"}
    assert sorted(data["pools"]["blood type"]["values"]) == \
        ["B negative", "B positive", "O negative", "O positive"]
    assert len(data["pools"]["continent"]["values"]) == 7
    assert len(data["pools"]) == len(list((DATA_DIR / "pools").glob("*.json")))


def test_readme_states_who_compiled_the_lists():
    text = " ".join((DATA_DIR / "README.md").read_text(encoding="utf-8").split())
    assert "Claude Fable 5.2" in text and "24 November 2026" in text
    assert "general knowledge" in text and "checked by an author" in text


# ── the table of 25 November: groups, value kinds, the person-valued share ───
def test_counts_by_group_split_and_value_type():
    reg = load_registry()
    data = raw(DATA_DIR)
    assert {g: sum(r.group == g for r in reg.relations) for g in ("seen", "unseen", "calibration")} \
        == {"seen": 10, "unseen": 10, "calibration": 10}
    assert len(reg.relations_for("test")) == 20 and len(reg.relations_for("calibration")) == 20
    declared = {}
    for kind, pool in data["pools"].items():
        declared.setdefault(pool["value_type"], set()).add(kind)
    assert declared == VALUE_TYPES
    by_type = {}
    for r in reg.relations_for("test"):
        vt = data["pools"][r.pool]["value_type"]
        by_type[vt] = by_type.get(vt, 0) + 1
    assert by_type == {"person": 6, "place": 8, "category": 5, "organisation": 1}
    assert sum(by_type.values()) == 20


def test_six_of_twenty_test_relations_are_person_valued_three_seen_three_unseen():
    reg = load_registry()
    data = raw(DATA_DIR)
    person = {r["id"] for r in data["table"]["relations"]
              if r["pool"] in PERSON_POOLS and r["group"] in ("seen", "unseen")}
    assert person == PERSON_TEST_RELATIONS
    assert {r.id for r in reg.relations_for("test") if reg.person_valued(r)} == person
    assert sum(i.startswith("s") for i in person) == 3 and sum(i.startswith("u") for i in person) == 3
    for r in reg.relations:
        assert reg.person_valued(r) == (r.pool in PERSON_POOLS), r.id
        # a person is asked for with "Who", anything else is not
        assert r.question.startswith("Who ") == (r.pool in PERSON_POOLS), r.id
    # with 15 conflicted keys per relation: 90 of 300 keys
    comp = data["table"]["composition"]["conflicted_per_relation"]
    assert (len(person) * comp, 20 * comp) == (90, 300)


def test_unseen_relations_use_one_pool_each_and_no_pool_of_a_benchmark_relation():
    data = raw(DATA_DIR)
    rels = data["table"]["relations"]
    unseen_pools = [r["pool"] for r in rels if r["group"] == "unseen"]
    assert len(set(unseen_pools)) == 10
    assert not set(unseen_pools) & {r["pool"] for r in rels if r["group"] != "unseen"}


def benchmark_counts() -> dict:
    with open(COUNTS, encoding="utf-8", newline="") as f:
        return {row["relation"]: row for row in csv.DictReader(f)}


def test_seen_person_relations_follow_the_frequency_rule_of_the_committed_counts():
    """Rule of 25 November, recomputed from the committed count table: of the five
    person-valued relations of the table of 24 November keep the three with the most
    core conflict pairs; replace the other two by the non-person benchmark relations
    with the most core pairs that the table does not hold already."""
    counts = benchmark_counts()
    n = {rel: int(row["core_pairs"]) for rel, row in counts.items()}
    assert sum(n.values()) == 2388
    person_total = sum(v for rel, v in n.items() if counts[rel]["value_type"] == "person")
    assert person_total == 747 and round(100 * person_total / 2388) == 31
    summary = json.loads(COUNTS_SUMMARY.read_text(encoding="utf-8"))
    assert summary["core_pairs_person_valued"] == 747 and summary["core_pairs"] == 2388
    assert summary["update_conflicts_multi_valued"] == 1892 and summary["update_conflicts"] == 2670

    before = ["The chief executive officer of | is", "The head coach of | is", "is married to",
              "The author of | is", "was founded by"]
    kept = sorted(before, key=lambda rel: -n[rel])[:3]
    reg = load_registry()

    def key(r):
        return phrase(r.canonical).replace("university", "univeristy")

    seen = {key(r): r for r in reg.relations if r.group == "seen"}
    assert {rel for rel, r in seen.items() if reg.person_valued(r)} == set(kept)

    untouched = {key(r) for r in reg.relations if r.group != "unseen"} - \
        {"plays the position of", "was developed by"} | set(before)
    candidates = sorted((rel for rel in n if counts[rel]["value_type"] == "other"
                         and rel not in untouched), key=lambda rel: -n[rel])
    assert candidates[:2] == ["plays the position of", "was developed by"]
    assert n[candidates[1]] > n[candidates[2]]            # no tie at the cut
    assert set(candidates[:2]) <= set(seen)
    for rel in candidates[:2]:
        assert seen[rel].kind == counts[rel]["kind"] == "multi"
    # the same choice follows from the calibration subsets alone (sh_6k + sh_32k)
    cal = {rel: int(row["calibration_pairs"]) for rel, row in counts.items()}
    assert sorted(before, key=lambda rel: -cal[rel])[:3] == kept
    assert sorted(candidates, key=lambda rel: -cal[rel])[:2] == candidates[:2]


def test_unseen_person_relations_are_what_the_recorded_draw_leaves():
    before = ["u06", "u07", "u08", "u09", "u10"]          # ids of the table of 24 November
    canon = {"u06": "The doctoral advisor of {s} is {o}.", "u07": "The architect of {s} is {o}.",
             "u08": "The editor-in-chief of {s} is {o}.", "u09": "The captain of {s} is {o}.",
             "u10": "The patron saint of {s} is {o}."}
    dropped = random.Random(20261125).sample(before, 2)
    assert dropped == ["u06", "u08"]
    reg = load_registry()
    unseen_person = [r.canonical for r in reg.relations
                     if r.group == "unseen" and reg.person_valued(r)]
    assert unseen_person == [canon[i] for i in before if i not in dropped]
    readme = " ".join((DATA_DIR / "README.md").read_text(encoding="utf-8").split())
    assert "random.Random(20261125).sample" in readme
    assert "doctoral advisor" in readme and "editor-in-chief" in readme


# ── the substring rule under the scorer's normalisation ──────────────────────
def test_registry_normaliser_is_the_scorers():
    reference = reference_normaliser()
    probes = ["A positive", "The Star-Spangled Banner", "St. Elmo's fire", "an  Apple a day",
              "Hewlett-Packard", "AB positive", "", "the", "Chien-Shiung Wu", "wicket-keeper"]
    probes += load_registry().all_values()
    for text in probes:
        assert normalize_answer(text) == reference(text) == scorer_normalise(text), text
    assert normalize_answer("A positive") == "positive"
    assert not scorer_compatible("A positive", "O positive")     # the case the old rule missed
    assert compatible("A positive", "O positive")
    assert scorer_compatible("B positive", "O positive")
    assert not scorer_compatible("B positive", "AB positive")
    assert not scorer_compatible("the", "Oslo")                  # empty after normalisation


def test_no_pool_entry_is_a_substring_of_another_for_the_scorer():
    data = raw(DATA_DIR)
    assert data["table"]["substring_rule"] == "scorer"
    n_pairs = 0
    for kind, pool in data["pools"].items():
        norm = [scorer_normalise(v) for v in pool["values"]]
        assert all(norm), kind
        assert len(set(norm)) == len(norm), kind
        for i, a in enumerate(norm):
            for j, b in enumerate(norm):
                if i != j:
                    n_pairs += 1
                    assert a not in b, f"{kind}: {pool['values'][i]!r} inside {pool['values'][j]!r}"
    assert n_pairs > 30000        # the loop really ran over every ordered pair


def test_no_value_is_shared_or_contained_across_pools_that_answer_the_same_question():
    data = raw(DATA_DIR)
    owner = {}
    for kind, pool in data["pools"].items():
        for v in pool["values"]:
            n = scorer_normalise(v)
            assert owner.setdefault(n, kind) == kind, f"{v!r}: {owner[n]} and {kind}"
    for group in SAME_QUESTION_POOLS:
        assert group <= set(data["pools"])
        values = [(k, v, scorer_normalise(v)) for k in sorted(group) for v in data["pools"][k]["values"]]
        for ka, a, na in values:
            for kb, b, nb in values:
                if ka != kb:
                    assert na not in nb, f"{a!r} ({ka}) inside {b!r} ({kb})"


def test_planner_pairing_rule_follows_the_scorer_in_the_real_registry():
    reg = load_registry()
    assert reg.substring_rule == "scorer"
    assert load_registry(TOY).substring_rule == "casefold"       # unchanged default
    for kind, pool in reg.pools.items():
        for a in pool.values:
            for b in pool.values:
                assert reg.may_pair(kind, a, b) == (a != b), (kind, a, b)


# ── every canonical sentence and question is well formed ─────────────────────
def test_every_canonical_sentence_and_question_is_well_formed():
    reg = load_registry()
    data = raw(DATA_DIR)
    frames = json.loads(FRAMES.read_text(encoding="utf-8"))["frames"]
    assert set(frames) == {r.id for r in reg.relations}
    assert len({r.question for r in reg.relations}) == 30
    for r in reg.relations:
        for template, slots in ((r.canonical, ["{s}", "{o}"]), (r.question, ["{s}"])):
            for slot in ("{s}", "{o}"):
                assert template.count(slot) == (1 if slot in slots else 0), (r.id, template)
            assert template == " ".join(template.split()) and template[0] != " "
            assert not any(c.isdigit() for c in template)
        assert r.canonical.endswith(".") and r.canonical.count(".") == 1
        assert r.question.endswith("?") and r.question.count("?") == 1
        assert r.question.split()[0] in ("Who", "What", "Which", "In", "On", "At"), r.id
        value = data["pools"][r.pool]["values"][0]
        sentence = r.sentence("Mira Halden", value)
        assert sentence.count("Mira Halden") == 1 and sentence.count(value) == 1
        assert "{" not in sentence and "{" not in r.ask("Mira Halden")
        assert sentence[0].isupper() and len(sentence.split()) <= 20
        # the question does not give the answer away and is about the same subject
        assert scorer_normalise(value) not in scorer_normalise(r.ask("Mira Halden"))
        # a value that follows "the" does not bring an article of its own
        if "the {o}" in r.canonical:
            assert not any(v.lower().startswith(("the ", "a ", "an "))
                           for v in data["pools"][r.pool]["values"]), r.id
        # the fallback frames belong to this relation and are other sentences
        entry = frames[r.id]
        assert entry["canonical"] == r.canonical, r.id
        assert len(entry["frames"]) == 2 and len(set(entry["frames"])) == 2
        for frame in entry["frames"]:
            assert frame.count("{s}") == 1 and frame.count("{o}") == 1 and frame.endswith(".")
            assert frame != r.canonical


# ── pool halves ──────────────────────────────────────────────────────────────
@pytest.mark.parametrize("root", [TOY, DATA_DIR], ids=["toy", "real"])
def test_pool_halves_are_disjoint_cover_the_pool_and_split_only_shared_pools(root):
    reg = load_registry(root)
    data = raw(root)
    for kind, pool in data["pools"].items():
        groups = {r["group"] for r in data["table"]["relations"] if r["pool"] == kind}
        in_test = bool(groups & {"seen", "unseen"})
        in_cal = bool(groups & {"seen", "calibration"})
        test_half, cal_half = reg.pool_halves(kind)
        assert not set(test_half) & set(cal_half)
        assert sorted(test_half + cal_half) == sorted(pool["values"])
        assert abs(len(test_half) - len(cal_half)) <= 1
        assert reg.pool_is_split(kind) == (in_test and in_cal)
        if in_test and in_cal:
            assert reg.pool_values(kind, "test") == test_half
            assert reg.pool_values(kind, "calibration") == cal_half
        else:
            assert sorted(reg.pool_values(kind, "test")) == sorted(pool["values"])
        if "seen" in groups:
            assert reg.pool_is_split(kind)


def test_pool_halves_do_not_depend_on_anything_but_the_registry():
    a, b = load_registry(TOY), load_registry(TOY)
    assert all(a.pool_halves(k) == b.pool_halves(k) for k in a.pools)
    assert a.sha256 == b.sha256


def test_compatible_is_the_substring_rule():
    assert compatible("Oslo", "Paris")
    assert not compatible("York", "New York")
    assert not compatible("niger", "Nigeria")
    assert not compatible("B positive", "AB positive")
    assert compatible("A positive", "AB positive")
    assert not compatible("Oslo", "oslo")


# ── deliberate violations on a copy of the toy registry ──────────────────────
@pytest.fixture()
def toy_copy(tmp_path):
    root = tmp_path / "registry"
    shutil.copytree(TOY, root)
    return root


def edit(path: Path, change) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    change(data)
    path.write_text(json.dumps(data), encoding="utf-8")


def test_untouched_toy_copy_is_valid(toy_copy):
    assert validate(load_registry(toy_copy, validate_rules=False)) == []
    load_registry(toy_copy)


VIOLATIONS = [
    ("duplicate ignoring case", "pools/fruit.json",
     lambda d: d["values"].append("Apple"), "duplicate"),
    ("substring of another entry", "pools/fruit.json",
     lambda d: d["values"].append("crab apple"), "substring"),
    ("substring ignoring case", "pools/gemstone.json",
     lambda d: d["values"].append("Fire Opal"), "substring"),
    ("excluded alias", "pools/fruit.json",
     lambda d: d["values"].append("Pineapple"), "excluded as an alias or container"),
    ("excluded container", "pools/colour.json",
     lambda d: d["values"].append("red"), "excluded as an alias or container"),
    ("digit in a value", "pools/tool.json",
     lambda d: d["values"].append("size 9 spanner"), "contains a digit"),
    ("full stop in a value", "pools/tool.json",
     lambda d: d["values"].append("St. Elmo saw"), "contains a full stop"),
    ("seen pool too small", "pools/gemstone.json",
     lambda d: d.__setitem__("values", d["values"][:7]), "at least 8 required"),
    ("other pool too small", "pools/tool.json",
     lambda d: d.__setitem__("values", d["values"][:3]), "at least 4 required"),
    ("value in two pools", "pools/tool.json",
     lambda d: d["values"].append("Ruby"), "is in two pools"),
    ("substring pair in a closed set without never_pair", "pools/grade.json",
     lambda d: d.pop("never_pair"), "substring"),
    ("never_pair outside a closed set", "pools/grade.json",
     lambda d: d.__setitem__("closed", False), "closed pools only"),
    ("never_pair that is no substring pair", "pools/grade.json",
     lambda d: d["never_pair"].append(["A plus", "C plus"]), "not a substring pair"),
    ("unseen relation of the multi kind", "relations.json",
     lambda d: d["relations"][2].__setitem__("kind", "multi"), "must be of the single kind"),
    ("relation with a missing pool", "relations.json",
     lambda d: d["relations"][0].__setitem__("pool", "vegetable"), "no pool 'vegetable'"),
    ("relation without a naming scheme", "relations.json",
     lambda d: d["relations"][0].__setitem__("subject_type", "troll"), "no naming scheme"),
    ("canonical sentence without the value slot", "relations.json",
     lambda d: d["relations"][0].__setitem__("canonical", "{s} likes fruit."), "canonical sentence"),
    ("question that gives the answer slot", "relations.json",
     lambda d: d["relations"][0].__setitem__("question", "Is {o} the fruit of {s}?"), "question"),
    ("repeated relation id", "relations.json",
     lambda d: d["relations"][1].__setitem__("id", "ts1"), "more than once"),
    ("two stores in one slot", "relations.json",
     lambda d: d["stores"]["cal2"].__setitem__("slot", 1), "store slots"),
    ("duplicate name part", "name_parts.json",
     lambda d: d["shared"]["stem"].append("zim"), "duplicate part"),
    ("digit in a name part", "name_parts.json",
     lambda d: d["shared"]["end"].append("x9"), "contains a digit"),
]


@pytest.mark.parametrize("label,file,change,message", VIOLATIONS, ids=[v[0] for v in VIOLATIONS])
def test_validator_refuses_each_violation(toy_copy, label, file, change, message):
    edit(toy_copy / file, change)
    with pytest.raises(RegistryError, match=message):
        load_registry(toy_copy)


def scorer_rule(d):
    d["substring_rule"] = "scorer"


def test_toy_registry_breaks_the_scorer_rule_exactly_where_it_should(toy_copy):
    """The toy's grade pool holds "A plus": "plus" for the scorer, inside every grade."""
    edit(toy_copy / "relations.json", scorer_rule)
    problems = validate(load_registry(toy_copy, validate_rules=False))
    assert problems and all("pool grade" in p for p in problems)
    assert any("never_pair is not allowed" in p for p in problems)
    hits = [p for p in problems if "for the scorer" in p]
    # "plus" lies inside the three other grades, and "b plus" inside "ab plus"
    assert len(hits) == 4 and sum("'A plus'" in p for p in hits) == 3
    with pytest.raises(RegistryError, match="for the scorer"):
        load_registry(toy_copy)


SCORER_VIOLATIONS = [
    ("article that the scorer removes", "pools/fruit.json",
     lambda d: d["values"].append("a"), "empty after the scorer's normalisation"),
    ("substring only after punctuation is removed", "pools/tool.json",
     lambda d: d["values"].extend(["zig-zag saw", "zigzag"]), "substring of the other for the scorer"),
    ("same value for the scorer inside a pool", "pools/tool.json",
     lambda d: d["values"].extend(["zig-zag", "zigzag"]), "same value for the scorer"),
    ("same value for the scorer in two pools", "pools/tool.json",
     lambda d: d["values"].append("the Ruby"), "same value for the scorer"),
    ("unknown substring rule", "relations.json",
     lambda d: d.__setitem__("substring_rule", "loose"), "unknown substring_rule"),
]


@pytest.mark.parametrize("label,file,change,message", SCORER_VIOLATIONS,
                         ids=[v[0] for v in SCORER_VIOLATIONS])
def test_scorer_rule_refuses_each_violation(toy_copy, label, file, change, message):
    # the grade pool is made sound for the scorer first, so only the planted breach is left
    edit(toy_copy / "pools/grade.json",
         lambda d: (d.__setitem__("values", ["B plus", "C plus", "D plus"]), d.pop("never_pair")))
    edit(toy_copy / "relations.json", scorer_rule)
    if label != "unknown substring rule":
        load_registry(toy_copy)                       # sound before the breach
    edit(toy_copy / file, change)
    with pytest.raises(RegistryError, match=message):
        load_registry(toy_copy)


def test_closed_set_is_exempt_from_the_size_rule_and_keeps_its_listed_pair(toy_copy):
    edit(toy_copy / "pools/grade.json", lambda d: d["values"].remove("C plus"))
    reg = load_registry(toy_copy)
    grade = reg.pools["grade"]
    assert grade.closed and len(grade.values) == 3 < reg.pool_min_other
    assert not reg.may_pair("grade", "B plus", "AB plus")
    assert reg.may_pair("grade", "A plus", "AB plus")


def test_registry_hash_changes_with_any_registry_file(toy_copy):
    before = load_registry(toy_copy).sha256
    edit(toy_copy / "pools/tool.json", lambda d: d["values"].append("mallet"))
    assert load_registry(toy_copy).sha256 != before
