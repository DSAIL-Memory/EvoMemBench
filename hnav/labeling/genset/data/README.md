# Registry data of the test-set generator

Design: `paper/PROTOCOL_TESTSET_DESIGN.md` §1 and §2. Loaded and validated by
`hnav/labeling/genset/registry.py` (`python -m hnav.labeling.genset.registry` prints the
pool sizes).

**Provenance.** The value pools (`pools/*.json`) and the name parts (`name_parts.json`) were
compiled by Claude Fable 5.2 on 24 November 2026 from general knowledge, without a lookup in
any source. They still have to be checked by an author: that every value is real and belongs
to its pool, that no two entries of a pool name the same thing, and that the coined name
parts do not compose into real entities. The pools `position`, `developer`, `mountain` and
`flower`, the naming scheme `product` and the changes listed under "Revision of 25 November"
were written by Claude Fable 5.2 on 25 November 2026, in the same way and with the same need
for a check.

| File | Holds |
|---|---|
| `relations.json` | The 30 relations (s01–s10 seen, u01–u10 unseen, c01–c10 calibration only), the stores, the composition of a store, the pool-split seed and the name seed |
| `pools/<kind>.json` | One pool of real values per value kind; people are listed by the role they are known for |
| `name_parts.json` | One naming scheme per subject type for the fictitious subjects |
| `fallback_frames.json`, `filter_lists.json` | Lists of the rewording step (`paraphrase.py`, `filters.py`); not read by the registry |

**Pool rules**, enforced at load time and tested in `hnav/tests/test_genset_registry.py`:

- no duplicates ignoring case, inside a pool or across pools;
- no entry is a substring of another entry of the same pool, and no two entries of any pools
  are equal, **as the scorer sees them**: lower case, punctuation removed, the articles a, an
  and the removed (`registry.normalize_answer`, a transcription of
  `hnav/labeling/counterfactual.py::normalize_answer`). `relations.json` switches this on with
  `"substring_rule": "scorer"`; there is no exception and no `never_pair` list (a registry
  without the key, such as the toy registry of the tests, keeps the older rule, which ignores
  case only and allows listed pairs in closed pools);
- among pools that answer the same kind of question (the pools of people; `developer`,
  `employer` and `university`; `city` and `port`) no entry lies inside an entry of another
  pool (tested, not enforced at load time);
- no entry from the pool's `excluded` list, which names known aliases and containers
  ("football" beside "association football", a denomination beside its religion);
- no digit and no full stop in a value; names are written without diacritics;
- at least 40 entries when a seen relation uses the pool (it is split into a test half and a
  calibration half), at least 20 otherwise; closed sets (`"closed": true`: blood types,
  continents) are as large as they are;
- every pool declares a `value_type` (`person`, `place`, `organisation` or `category`); the
  person-valued share of the relation table is counted from it.

## Revision of 25 November 2026

**Person-valued relations: 6 of the 20 test relations** (s08–s10, u08–u10), down from 10. The
benchmark has 747 of its 2,388 core conflict pairs (31 per cent) in person-valued relations;
6 of 20 is 30 per cent. Counts: `stage0_results/dev_method/relations/`.

- *Seen.* Of the five person-valued seen relations, the three with the most core conflict
  pairs stay: "The author of" (149), "was founded by" (116), "is married to" (91). "The chief
  executive officer of" (43) and "The head coach of" (18) leave. Their places s06 and s07 go to
  the non-person benchmark relations with the most core pairs that were not in the table: "plays
  the position of" (128) and "was developed by" (74). Both are multi-valued in the decision
  table, so the seen relations are now four single and six multi.
- *Unseen.* Two of the five person-valued unseen relations were dropped by
  `random.Random(20261125).sample(["u06", "u07", "u08", "u09", "u10"], 2)` (Python 3.14; ids
  of the table of 24 November), drawn once. Result: `["u06", "u08"]`, the doctoral advisor of
  and the editor-in-chief of. The new u06 and u07 are "The highest mountain of" (country,
  pool `mountain`) and "The official flower of" (town, pool `flower`); the architect of moved
  from u07 to u08.
- Pools removed because no relation uses them any more: `coach`, `scientist`, `journalist`.
  New subject type `product` for "was developed by". The `country` naming scheme has six more
  endings (16 in all): three relations now have a country as subject, and a store needs 105
  country names where it needed 70.

**Entries changed in existing pools**

| Pool | Change | Reason |
|---|---|---|
| blood type | "A positive", "A negative" removed | The scorer removes the article "a": both are scored as "positive" / "negative", which lies inside every other type of that sign |
| blood type | "AB positive", "AB negative" removed; `never_pair` removed | They contain "B positive" / "B negative" |
| port | "Limassol" removed | Contains "Lima" of the city pool |

No other entry of an existing pool was found to be wrong for its kind or listed under two
names. Nothing in any pool is marked "unverified": every entry is believed to be a real value
of its kind, from memory and without a lookup.

**For an author to look at by eye**

- `blood type`: four values only. Each occurs in about a quarter of the relation's records.
  The alternative is to exchange the relation (design §2, open point).
- `position` (new): positions of nine sports under each sport's own spelling ("centre-back",
  "defenceman" and the netball positions British, the baseball and American football ones
  American). "hooker" is the rugby position. "opening batsman", "long snapper" and "opposite
  hitter" are the least widely known.
- `developer` (new): companies and laboratories; some are known for games, some for aircraft
  (Lockheed Martin, Northrop Grumman, Dassault Aviation, Bombardier, Embraer), so a drawn pair
  can read oddly beside a product named "… Compiler". "Apple" and "Oracle" are also common
  words. "Sun Microsystems" and "Bell Labs" no longer exist under those names.
- `mountain` (new): "Mount Olympus" and "Mount Sinai" also name other things (a mythological
  seat, hospitals). "Kilimanjaro" contains the city "Lima"; the planner never puts a value that
  contains a subject's questioned value on that subject.
- `flower` (new): common names, some of them genera with many species ("orchid", "thistle").
- `sport`: "chess", "darts" and "snooker" are sports by some definitions only.
- `business person`: "Estee Lauder" and "Coco Chanel" are also company names; "Walt Disney"
  likewise.
- `port`: "Cartagena" names a port in Spain and one in Colombia; "Monrovia", "Nassau",
  "Majuro" and "Valletta" are capitals as well as ports; "Odessa" is the older spelling.
- `saint`: "Saint Stanislaus" and "Saint Valentine" each name more than one person; "Saint
  Lawrence" also names a river.
- `city`: "Naples", "Manchester" and "Boston" also name smaller cities elsewhere.
- `stadium`: "Soccer City" and "Ellis Park" are former or sponsor-free names; "Madison Square
  Garden" is an indoor arena.
- `employer`: "Ikea" and "Lego" are written in capitals by the companies.
- Across pools, a value of one pool can lie inside a value of another when the two answer
  different questions: a country inside a currency ("Japan" in "Japanese yen", 18 cases), a
  language inside a currency (13), a city inside a university (10), and single cases such as
  "Jordan" in "Michael Jordan", "Rome" in "Saint Jerome", "Milan" in "Milan Kundera",
  "Houston" in "Whitney Houston", "France" in "Stade de France", "euro" in "Europe". The
  planner refuses such a pair on one subject; nothing else depends on it.

**What the planner still does with the older rule.** `plan.py` and `names.py` compare values
ignoring case only (`registry.compatible`). Inside a pool that is now the same as the scorer's
rule, because no pool holds a pair the scorer confuses. Across pools ("other" facts, subject
names against pool values) the two rules can differ only where punctuation or an article
matters; `registry.scorer_compatible` is there for that code to use.

Changing any file here changes the registry hash recorded in every manifest, and after
registration needs a dated amendment.
