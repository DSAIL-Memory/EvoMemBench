"""Automatic filter of the rewording step.  [offline]

Design: paper/PROTOCOL_TESTSET_DESIGN.md, section 4. A rewording is accepted only if it is
one sentence of at most MAX_WORDS (22) words, contains subject and value verbatim, contains no digit, no
time expression and no pronoun from the committed lists, and differs from the canonical
sentence. The two versions of a different-frame key must also differ from each other after
subject and value are masked.

Every rule is a pure function that returns None when the sentence passes and a short detail
string when it does not. Rules that look for forbidden material (digit, time expression,
pronoun, sentence boundary) read the sentence with subject and value masked out, so that a
value such as "It Takes Two" or a subject called "May Okoro" cannot trigger them.

Standard library only.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data"
FILTER_LISTS_PATH = DATA_DIR / "filter_lists.json"

# The word limit follows from the chunk budget, not from style. Nine chunks of 4,096
# tokens over 1,250 records leave 29.49 tokens a record, serial included. Measured on
# 25 November 2026 with the benchmark's own chunker (punkt + the gpt-4o-mini encoding)
# on stores planned from the committed registry, every record padded to exactly W words:
# 23 words is the largest W at which a full store still fits in nine chunks (28.9 tokens
# a record); at 24 it takes ten. 22 leaves a margin of about 1.6 tokens a record for
# words that cost more than one token (the frame words of the registry cost 1.006 on
# average). The measurement is repeated by test_genset_assemble.py where nltk and
# tiktoken are installed, and stage0_results/genset_dev/chunk_budget.json holds the table.
MAX_WORDS = 22

# Private-use code points: not word characters, not digits, never produced by a model.
SUBJECT_MASK = ""
VALUE_MASK = ""

RULES = (
    "one_sentence",
    "max_words",
    "subject_verbatim",
    "value_verbatim",
    "no_digit",
    "no_time_expression",
    "no_pronoun",
    "differs_from_canonical",
)


@dataclass(frozen=True)
class FilterLists:
    time_expressions: tuple[str, ...]
    pronouns: tuple[str, ...]


def load_lists(path: Path | str | None = None) -> FilterLists:
    raw = json.loads(Path(path or FILTER_LISTS_PATH).read_text(encoding="utf-8"))
    times = tuple(raw["time_expressions"])
    pronouns = tuple(raw["pronouns"])
    for name, entries in (("time_expressions", times), ("pronouns", pronouns)):
        if not entries or any(not isinstance(e, str) or not e.strip() for e in entries):
            raise ValueError(f"filter list {name!r} is empty or holds a blank entry")
    return FilterLists(times, pronouns)


_DEFAULT_LISTS: FilterLists | None = None


def default_lists() -> FilterLists:
    global _DEFAULT_LISTS
    if _DEFAULT_LISTS is None:
        _DEFAULT_LISTS = load_lists()
    return _DEFAULT_LISTS


# --------------------------------------------------------------------------- spans

def _whole(text: str) -> re.Pattern[str]:
    """`text` standing on its own: not glued to a letter, digit or underscore."""
    return re.compile(r"(?<!\w)" + re.escape(text) + r"(?!\w)")


def occurrences(sentence: str, needle: str) -> list[tuple[int, int]]:
    """Spans where `needle` occurs verbatim (case-sensitive) as a whole string."""
    if not needle:
        raise ValueError("empty subject or value")
    return [m.span() for m in _whole(needle).finditer(sentence)]


def mask(sentence: str, subject: str, value: str) -> str:
    """The sentence with every whole occurrence of subject and value replaced by a mask.

    The longer string is masked first, so a value contained in the subject (or the other
    way round) does not break the longer one apart.
    """
    pairs = sorted(((subject, SUBJECT_MASK), (value, VALUE_MASK)),
                   key=lambda p: len(p[0]), reverse=True)
    out = sentence
    for needle, token in pairs:
        if not needle:
            raise ValueError("empty subject or value")
        out = _whole(needle).sub(token, out)
    return out


def _phrase_pattern(phrase: str) -> re.Pattern[str]:
    words = [re.escape(w) for w in phrase.split()]
    return re.compile(r"(?<!\w)" + r"\s+".join(words) + r"(?!\w)", re.IGNORECASE)


def _fold(sentence: str) -> str:
    """Case folded, whitespace collapsed, final punctuation and spaces dropped."""
    return " ".join(sentence.casefold().split()).rstrip(" .!?")


# --------------------------------------------------------------------------- rules

def check_one_sentence(sentence: str, subject: str, value: str) -> str | None:
    """Exactly one sentence: a single line that ends in one full stop and has no other
    sentence boundary (. ! ? ;) outside subject and value."""
    if not sentence or sentence != sentence.strip():
        return "empty, or leading or trailing white space"
    if re.search(r"[\n\r\t\v\f]", sentence) or "  " in sentence:
        return "line break, tab or double space"
    masked = mask(sentence, subject, value)
    if not masked.endswith("."):
        return "does not end with a full stop"
    body = masked[:-1]
    hit = re.search(r"[.!?;]", body)
    if hit:
        return f"sentence boundary {hit.group()!r} inside the sentence"
    if not re.search(r"[^\W\d_]", body):
        return "no word outside subject and value"
    return None


def check_max_words(sentence: str, max_words: int = MAX_WORDS) -> str | None:
    """At most `max_words` white-space separated words, subject and value included."""
    n = len(sentence.split())
    return f"{n} words" if n > max_words else None


def check_subject_verbatim(sentence: str, subject: str) -> str | None:
    return None if occurrences(sentence, subject) else "subject string not in the sentence"


def check_value_verbatim(sentence: str, subject: str, value: str) -> str | None:
    """The value occurs verbatim somewhere outside the subject."""
    return None if value_spans_outside_subject(sentence, subject, value) \
        else "value string not in the sentence"


def check_no_digit(sentence: str, subject: str, value: str) -> str | None:
    hit = re.search(r"\d", mask(sentence, subject, value))
    return f"digit {hit.group()!r}" if hit else None


def _check_list(sentence: str, subject: str, value: str, entries) -> str | None:
    masked = mask(sentence, subject, value)
    for entry in entries:
        if _phrase_pattern(entry).search(masked):
            return entry
    return None


def check_no_time_expression(sentence: str, subject: str, value: str,
                             lists: FilterLists | None = None) -> str | None:
    hit = _check_list(sentence, subject, value, (lists or default_lists()).time_expressions)
    return f"time expression {hit!r}" if hit else None


def check_no_pronoun(sentence: str, subject: str, value: str,
                     lists: FilterLists | None = None) -> str | None:
    hit = _check_list(sentence, subject, value, (lists or default_lists()).pronouns)
    return f"pronoun {hit!r}" if hit else None


def check_differs_from_canonical(sentence: str, canonical: str) -> str | None:
    """Not the canonical sentence, ignoring case, white space and final punctuation."""
    return "identical to the canonical sentence" if _fold(sentence) == _fold(canonical) else None


def violations(sentence: str, subject: str, value: str, canonical: str,
               lists: FilterLists | None = None) -> list[tuple[str, str]]:
    """Every rule the sentence breaks, as (rule, detail), in the order of RULES."""
    if not isinstance(sentence, str):
        return [("one_sentence", "not a string")]
    lists = lists or default_lists()
    results = (
        ("one_sentence", check_one_sentence(sentence, subject, value)),
        ("max_words", check_max_words(sentence)),
        ("subject_verbatim", check_subject_verbatim(sentence, subject)),
        ("value_verbatim", check_value_verbatim(sentence, subject, value)),
        ("no_digit", check_no_digit(sentence, subject, value)),
        ("no_time_expression", check_no_time_expression(sentence, subject, value, lists)),
        ("no_pronoun", check_no_pronoun(sentence, subject, value, lists)),
        ("differs_from_canonical", check_differs_from_canonical(sentence, canonical)),
    )
    return [(rule, detail) for rule, detail in results if detail is not None]


def passes(sentence: str, subject: str, value: str, canonical: str,
           lists: FilterLists | None = None) -> bool:
    return not violations(sentence, subject, value, canonical, lists)


# --------------------------------------------------------------------------- frames

def masked_frame(sentence: str, subject: str, value: str) -> str:
    """The frame of a sentence: subject and value masked, case folded, white space
    collapsed, final punctuation dropped."""
    return _fold(mask(sentence, subject, value))


def frames_differ(sentence_a: str, subject_a: str, value_a: str,
                  sentence_b: str, subject_b: str, value_b: str) -> bool:
    """Rule for the two versions of a different-frame key."""
    return masked_frame(sentence_a, subject_a, value_a) != masked_frame(sentence_b, subject_b, value_b)


# --------------------------------------------------------------------------- copy rule

class CopyError(ValueError):
    """The value of a same-frame source sentence cannot be replaced unambiguously."""


def value_spans_outside_subject(sentence: str, subject: str, value: str) -> list[tuple[int, int]]:
    """Whole occurrences of the value that do not lie inside an occurrence of the subject."""
    subject_spans = occurrences(sentence, subject)
    return [(a, b) for a, b in occurrences(sentence, value)
            if not any(sa <= a and b <= sb for sa, sb in subject_spans)]


def replace_value(sentence: str, subject: str, old_value: str, new_value: str,
                  record_id: str = "?") -> str:
    """Same-frame copy: the source sentence with its value replaced by `new_value`.

    Exactly one occurrence of the old value (outside the subject) must exist; zero or
    several raise CopyError naming the record.
    """
    spans = value_spans_outside_subject(sentence, subject, old_value)
    if len(spans) != 1:
        raise CopyError(
            f"record {record_id}: value {old_value!r} occurs {len(spans)} times in the "
            f"source sentence {sentence!r}; exactly one occurrence must be replaced")
    a, b = spans[0]
    return sentence[:a] + new_value + sentence[b:]


def replace_subject_and_value(sentence: str, subject: str, value: str, new_subject: str,
                              new_value: str, record_id: str = "?") -> str:
    """Frame copy for a look-alike: the source sentence with its subject replaced by
    `new_subject` and its value by `new_value` (which may equal the old value).

    The subject must occur exactly once, and the value exactly once outside the
    subject; anything else raises CopyError naming the record. Both spans are located
    in the source sentence before either is replaced, so a new subject that happens to
    contain the old value cannot be rewritten by the second replacement.
    """
    s_spans = occurrences(sentence, subject)
    if len(s_spans) != 1:
        raise CopyError(
            f"record {record_id}: subject {subject!r} occurs {len(s_spans)} times in the "
            f"source sentence {sentence!r}; exactly one occurrence must be replaced")
    v_spans = value_spans_outside_subject(sentence, subject, value)
    if len(v_spans) != 1:
        raise CopyError(
            f"record {record_id}: value {value!r} occurs {len(v_spans)} times in the "
            f"source sentence {sentence!r}; exactly one occurrence must be replaced")
    out = sentence
    for (a, b), new in sorted(((s_spans[0], new_subject), (v_spans[0], new_value)),
                              reverse=True):
        out = out[:a] + new + out[b:]
    return out
