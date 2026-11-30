# Stage 5, first sheet

- `validation_sheet.csv`, `validation_label.html`, `validation_key.json`: the sheet, the page
  and the key (seed 20261126, build `841a11d328c139db`).
- `validation_sheet.filled.A.answers_only.csv`: the first author's answers.
- `validation_sheet.filled.B.answers_only.csv`: the co-author's answers.
- `VALIDATION_SUMMARY_SHEET1.md`, `.json`: `audit_validation.py score` on the two files.

How the sheet was filled (authors' statement, 24 and 25 November 2026): each annotator decided
every answer alone, and neither saw the other's answers. The answers were then entered into the
sheet file with a software tool, which chose no answer. The files therefore hold the answers
only: the page's time columns do not record reading time and are not part of the released
files, and this sheet has no record of reading time. See `paper/PROTOCOL_ANNOTATION.md`, §6,
item 12.
