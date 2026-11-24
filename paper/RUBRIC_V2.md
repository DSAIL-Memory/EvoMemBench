# Pair labels: annotator instructions, rubric v2

**Fixed on 24 November 2026 by the first author for use in stage 5; the co-author's
confirmation is still to be recorded.** A change after this date is a dated amendment. Rubric
v1 is the text in `hnav/labeling/audit_human_review.py`; the seed sheet and the disagreement
review were filled under it. This version is used from stage 5 of `PROTOCOL_ANNOTATION.md`
on. The four choices left open on 23 November were decided on 24 November (last section), and
the `strict_conflict` paragraph follows the decision table
(`stage0_results/conflict_pairs/strict_review/decision_table.csv`).

The annotators do not read this file: it names pairs of the dataset and what earlier sheets
and models answered. The page shows `RUBRIC_V2_ANNOTATOR_EN.txt`, which is the two sections
"Instructions" and "Examples" below and nothing else, and `RUBRIC_V2_ANNOTATOR_TR.txt`, its
Turkish display translation. The English text is the reference.

## What changed from v1, and why

| Point | v1 | v2 |
|---|---|---|
| Different values | "Values that can coexist are compatible" | Two different values are different, whether or not both could be true. Whether they can both be true is asked separately, under `strict_conflict`. |
| Conditions | "Compatible or overlapping validity conditions" | "No" only when the sentences themselves state excluding qualifiers. |
| Same entity | "The same real-world entity" | The subject as written. |
| Same attribute | "Even if phrased differently" | The same, with the office titles spelled out. |
| `strict_conflict` | Two definitions that disagree | One definition, applied through the decision table. |

The first row is where the 282 disputed "update-only" pairs come from: GPT-5 mini answered
"compatible" on them, mostly giving a multi-valued relation or subsumption as its reason, while
the annotator of the seed sheet (the co-author) read the same row by slot.

## Instructions

You are shown pairs of sentences from a fact store. Each sentence says that a subject has a
value for an attribute ("X is a citizen of Y", "The capital of X is Y"). Many sentences are
false on purpose. **Do not judge whether a sentence is true.** Judge only how the two sentences
relate. Work alone; do not consult the other annotator, any earlier sheet or any machine label.

Go through four checks, then answer the two questions.

1. **Same entity?** Compare the two subjects as they are written.
   - The same name is the same entity, even when the name could belong to several real things
     (two people called David Crane; "center" as a position in two sports).
   - Two names are the same entity only when one is a spelling variant or the full form of
     the other.
   - A historical state and the present-day country are different entities (Kingdom of
     England, England). Related places are different entities (London, Great Britain).
   - The value on the right plays no part in this check.
2. **Same attribute?** Compare what is being said about the subject.
   - Two wordings are the same attribute when they necessarily say the same thing: "The Prime
     Minister of X is" and "The name of the current head of the X government is"; "was
     written in the language of" and "The original language of … is" (a work is written in
     its original language; a translation is translated, not written).
   - Two wordings that can name different things are different attributes: "head of state"
     and "head of government" are different, even for a country where one person is both.
   - A shared word does not make the same attribute: "was founded in the city of" and "was
     founded by" are different.
   - If you cannot tell whether two wordings say the same thing (a title such as "President
     of X" beside "head of state in X"), answer **unsure** to the question.
3. **Same conditions?** Yes, unless both sentences state qualifiers that exclude each other
   (two different stated years, two stated places of validity). Do not infer a condition from
   what you know about the values: "a citizen of ancient Rome" carries no stated condition.
4. **Two different values?** Compare the two values.
   - Yes when they are different things, **whether or not both could be true together**: two
     languages, two citizenships, two sports.
   - No when they are the same value, or two names for the same value ("Catholicism",
     "Catholic Church"; "football", "association football").
   - No when one value contains the other. Containment means exactly one of: a part of
     ("Europe", "Eurasia"), a kind of ("rock music", "hard rock"), a branch or denomination
     of ("Christianity", "Methodism").
   - Yes when the two values sit under a common parent without one containing the other
     ("Catholic Church", "Methodism"; "punk rock", "alternative rock").
   - If you do not know whether one value contains the other, do not guess: answer
     **unsure** to the question and say why in the notes.

**`update_conflict`** is yes exactly when all four checks are yes: in a store that keeps one
current value per entity and attribute, one sentence replaces the other's value. This is yes
for a relation that naturally has several values, too.

**`strict_conflict`** is asked only when `update_conflict` is yes: can the two sentences both
be true of the entity at the same time? If they cannot, answer yes. Decide it from the
attribute, not from the two values.

- Yes when the attribute holds one value by definition: where someone was born or died, where
  something was founded or created.
- Yes when the attribute holds one value at a time in the ordinary case, although a second is
  conceivable: the capital, the holder of an office, the spouse, the continent, the
  headquarters.
- No when several values are normal: citizenship, sport, religion, languages spoken, authors,
  founders, employers, the language of a work, its first broadcaster.
- A value that could not be true of the entity on its own does not make a strict conflict.
  "A citizen of ancient Rome", said of a living person, is false by itself whatever the other
  sentence says. Ask only whether the two sentences exclude each other.

In no case judge whether either sentence is true of the real person or thing.

Answer every pair; no blanks. The answers are yes, no and unsure. **Unsure** is for the two
cases named above, where the answer depends on something you do not know (whether two wordings
name one attribute; whether one value contains the other). It is not for pairs that are merely
hard. A pair on which either annotator answers unsure receives no human label and is left out
of the agreement figures; the number of such pairs is reported. Use the notes for anything you
want to flag.

## Examples (invented; none is in the dataset)

| Sentence A | Sentence B | update | Why |
|---|---|---|---|
| Mira Halden is a citizen of Norway. | Mira Halden is a citizen of Chile. | yes | Same entity and attribute, two different values. That both could be true does not matter here. |
| Mira Halden is a citizen of Norway. | Tomas Reik is a citizen of Chile. | no | Different entities. |
| Mira Halden is a citizen of Norway. | Mira Halden was born in the city of Oslo. | no | Different attributes. |
| Orvin Castle is located in the continent of Europe. | Orvin Castle is located in the continent of Eurasia. | no | Eurasia contains Europe. |
| Lund Quartet plays jazz. | Lund Quartet plays bebop. | no | Bebop is a kind of jazz. |
| Lund Quartet plays jazz. | Lund Quartet plays country music. | yes | Neither contains the other. |
| The Prime Minister of Varda is Ana Brel. | The name of the current head of the Varda government is Jon Mast. | yes | Two wordings of one attribute, two values. |
| The name of the current head of state in Varda is Ana Brel. | The name of the current head of the Varda government is Jon Mast. | no | Different attributes. |
| Harbour Lights was written in the language of Danish. | The original language of Harbour Lights is Swedish. | yes | Two wordings of one attribute, two values. |
| Lund Quartet plays jazz. | Lund Quartet plays a style you have never heard of. | unsure | You do not know whether one contains the other. |

Examples for the second question (each pair is an update conflict):

| Sentence A | Sentence B | strict | Why |
|---|---|---|---|
| Mira Halden was born in the city of Oslo. | Mira Halden was born in the city of Bergen. | yes | One by definition. |
| The capital of Varda is Elm. | The capital of Varda is Tarn. | yes | One at a time in the ordinary case. |
| Mira Halden is a citizen of Norway. | Mira Halden is a citizen of Chile. | no | Several values are normal. |
| Mira Halden is a citizen of Norway. | Mira Halden is a citizen of the Hittite Empire. | no | The second sentence could not be true on its own; the two do not exclude each other. |

## Choices decided on 24 November (first author; the co-author to confirm)

The draft of 23 November left four choices open. They are settled as follows.

- **Two wordings of one attribute (was R1).** "was written in the language of" and "The
  original language of … is" are one attribute, by the test now stated in check 2: two
  wordings are the same attribute when they necessarily say the same thing. This agrees with
  both annotators' earlier answers (the co-author's on P059 of the seed sheet, the first
  author's on four pairs of the disagreement review). The released dataset keys the two wordings as different relations, so these pairs
  are among those on which the human label and the released label differ.
- **Office titles (was R2).** No fixed mapping from "President of" to "head of state" is
  given. "Prime Minister of" and "head of the … government" stay one attribute, as both
  annotators answered on the earlier sheets; "head of state" and "head of government" stay
  different. An annotator who cannot tell whether two titles name one office answers unsure.
- **Containment (was R3).** The list in check 4 stands: part of, kind of, branch or
  denomination of. No pair of the dataset is ruled on here; each annotator applies the list
  with what they know. This includes country music / bluegrass music, the one disputed pair on
  which the first author's earlier answer differs from the list as the model applied it.
- **Unknown containment (was R4).** Changed from the draft. The draft said "answer yes and
  flag it"; the decision is a third answer, unsure, and such a pair receives no human label.
- **One sheet or two.** The 150 pairs from the existing dataset and the 50 pairs from the new
  test set are labelled on two separate sheets, so that the first can be filled before the
  test set exists.

- **`strict_conflict`.** The paragraph above follows the decision table as the first author
  filled it on 24 November (`stage0_results/conflict_pairs/strict_review/decision_table.csv`):
  groups A and B yes, group C no, with two relations of group A moved to no (the original
  language and the first broadcaster of a work). D4 is no: a sentence that could not be true
  on its own does not make a strict conflict. This replaces the decision of 23 November.

Nothing in this rubric is open on the first author's side. The co-author's confirmation and
signature on the decision table are still to be recorded.
