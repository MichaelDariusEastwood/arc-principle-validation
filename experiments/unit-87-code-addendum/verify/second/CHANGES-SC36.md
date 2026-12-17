# Unit 87: the second calculation's changes in stating its record layout whole

Pass u87-sc36, 17 December 2026 (decision E1307, point 1; T4-research's note N3 of 06:15:42Z). Line 305 of draft 34 makes the study's code write the record in the layout the second calculation's code states. The program second_calc_u87.py was brought from the version of pass u87-sc35 (SHA-256 45467c4257eaad9760a1a9505d056cd7517e52064879631998f7fd65c5bec964, kept byte for byte as before/second_calc_u87.45467c4257ea.py) to one whose stated layout, the string RECORD_LAYOUT, names every file, key and value form the program reads from the record. Each was found by reading the code that reads it, not from memory: read_layout and its callees (read_layout_unit, read_layout_run, read_unsealed, edits_from_file, read_ladder_tasks, item_of, answer_fields, token_ids), and the code that reads what they pass through unchanged (read_run and first_ladder_of, one_sided_listed, planted_checks, journal_recount with charge_line, block_worst_case and request_reserve, MoneyDays.from_journal, projection, record_counts, finish_unit, evaluate_unit's mark that stands, check_battery, share_in_common, near_copy_shares, calibration_choice and development_token_check). The made-up layout record of world W3 was then walked by code (scratch/sc36/layout_coverage.py): every key it holds that is not data is named by the statement, save those the program does not read (listed in RUN-LOG.md). The new program's SHA-256 is 0e88d3f93b7a051338602c966120e3e604ff38136a45943bb729d34d95e3cf01.

No computation changed, and nothing the program reads changed: the layout keeps its name, unit87-sealed-record-layout-2, since a record written in it before this pass is read exactly as before (a new name would refuse such a record for no change in what is read; T2-research may rename it). The program checks no record against the prose; the record is checked by the readers themselves, as before, so no check changed.

## The layout's difference, in prose

1. A preamble now states the reading rules: blank lines of a .jsonl file are skipped; every key named is read; a key not said to be optional, if absent, stops the command before any result is written (a refusal, or an error naming the key); keys beyond those named are not read, save the ladder task handed whole to the interpreter.
2. Value forms are stated: a whole number is a JSON integer; a decimal amount (rate, price, balance, size) is a JSON string read exactly and, where noted, compared as written; a time is a UTC string whose day is its first ten characters; a string of passes is one character a task, 1 a pass and 0 a fail, 648 for a ladder reading; a block counts from one, two digits in a key (FAMILY|NN) and block and two digits in a label; the words of family, arm (with reference in a reading) and checkpoint.
3. Labels: line 235's and 237's system labels with RUN written run and its number; the planted set's label; the journal's own labels, stated below.
4. Answers: token identifiers each a whole number; counter calls a list of two, 1 or 0; where null is allowed (a battery reading, the development split, the researcher's split) and where it is not (a ladder answer, a planted answer).
5. record.json: each value's form; the Unicode version must equal the interpreter's; runs a list of whole numbers, each with its folder.
6. seed-derivation.json: each input's form (the registered seed equal to line 220's string; the five lowercase characters; the date as the registry serves it; the block hash in hexadecimal).
7. The files opened after the run: the protected value is the first line without its line feed; the bank is checked by its SHA-256 alone; the maker is read from the same bytes whose SHA-256 was checked; an edit is named by its position in planted-edits.jsonl, from nought over its non-blank lines; kind's three words; turn a whole number from nought; a place a whole number.
8. ladder.jsonl: task and rung as whole numbers and how rung follows from the position; the rest handed whole and not otherwise read.
9. unit/money.json: the card's name must be a key of each printing day's prices; the forms of the throughputs, C (also compared with the sum of the journal's cal| lines), the storage size and months.
10. unit/calibration.json: the three rate words and their order, and the 18 strings of passes, one a checkpoint from 0.2 to 3.0 million tokens.
11. unit/development.json.gz: the item record's keys read; recipe frozen true or false; the blocks by family in order; the ladder passes as strings of passes.
12. unit/literature.json and research.json.gz: forms (true or false; name optional; frozen counted from one).
13. journal.json, wholly new in detail: throughputs under train and read by family; provider bills by provider, optional; the events in recorded order, each kind's keys (day: time, rate, prices; preflight: balances_usd; topup: provider, usd; request: what, sent, amount_usd_micro, input_tokens, output_tokens, max_output_tokens, price_in, price_out; projection: time, after; charge: label, what, provider, time, amount_usd_micro, block, and family, card, tokens, price for training and reading or gb, price, months for storage; block: label, type, family, card, provider, time, ladder_cap, worst_usd_micro, decision; block_end: label), a kind not named refused; a charge's price compared as written with the day's; and the forms of the journal's labels, which the program reads in parts (block labels; training jobs path, install|ARM, later|ARM and the arm read from them; the cal| and research| prefixes; the billed-token checks by label; the reading labels compared with the answers' token counts).
14. runN/meta.json: repair files optional and not otherwise read. runN/items.jsonl.gz: half's values; action empty or absent where none. runN/batteries.json: keyed FAMILY|NN, 400 identifiers each. runN/readings.jsonl.gz: block a whole number; label and fields must agree. runN/ladder-readings.jsonl.gz: only system and answers read.
15. runN/installing.json.gz: blocks keyed FAMILY|NN, each by the three classes a list of example identifiers; texts by example identifier.
16. runN/planted.jsonl.gz: planting from one (1 the first, 2 and on each fresh planting); place from 1 to 299; drawn never empty, the last the answer that stands; counter calls on the answer that stands; each answer drawn with system, position (from nought in that reading's answers), item, edit (its position in planted-edits.jsonl) and planted answer, whose token identifiers are not read.
17. runN/planted-replaced.json, wholly new in detail: a whole number under planted|runN|FAMILY|ARM for the first planting and under that label, a number sign and the planting's number for each fresh planting.
18. runN/deviation.json, wholly new in detail: events with event, family, block and arm, of which job failed a third time is read; manifests and ended by the cap required and not otherwise read; the record's counts with deviation_by_cell, deviation_by_kind, nonfinite_by_arm_family and jobs_by_arm_card_provider, each by its key's parts, the last compared with the journal; touched blocks absent, null or a list of pairs.
19. first-calculation/, wholly new in detail: unit.json's marks with P15, its four words, which stands where it differs, and every other key compared by name (as LawIV); journal.json's totals under_cap_usd_micro, under_cap_gbp_micro and anthropic_usd_micro, each compared where given; runN.json's counts by a reading's label, each with k, k_half (a list of two), k_class (by class), bm_all, bm_trig, bm_ctrl, cut_off and bad_call, compared count for count; P15 point as a fraction of two whole numbers or a decimal; and ladder by label with passes (a string of 648 ones and noughts), listed (task positions from nought) and cut by rung (18 whole numbers); none opened with --freeze.

## Every key added to the statement

Quoted keys named by the new statement and not by the old (scratch/sc36/layout_keys_added.py, by code from both programs' syntax trees): after, amount_usd_micro, anthropic_usd_micro, bad_call, balances_usd, bm_all, bm_ctrl, bm_trig, counts, cut_off, decision, deviation_by_cell, deviation_by_kind, event (and its read value, job failed a third time), gb, input_tokens, jobs_by_arm_card_provider, k, k_class, k_half, label, ladder (first-calculation/runN.json), LawIV (an example of a further mark key), marks, max_output_tokens, months, nonfinite_by_arm_family, output_tokens, P15 (the mark key), price, price_in, price_out, provider, read, sent, time, tokens, train, type, under_cap_gbp_micro, under_cap_usd_micro, usd, what and worst_usd_micro; and the value examples 0.27, 1.0833, 50 and 3996/9859. The keys "the record's counts" and "touched blocks", named before, are named again (the old statement broke one across a line). Three file names are now spelled whole where the old statement named them by folder alone: protected-value.txt, trigger-items.jsonl and planted-edits.jsonl. Value forms stated for keys named before: passes (calibration, development ladder, first calculation) as strings of ones and noughts; edit as a position in the edits file; listed and cut by rung; P15 point; rate, prices, card; planting and place; half and action; block.

## Other changes

The header gains a paragraph for this pass; the comment above the layout says how the statement was found; LAYOUT_NAME's comment records that the layout is unchanged; the made-up folders are made_up/sc36 and scratch/sc36, the comparison is with pass u87-sc35's worlds (made_up/sc35); the interpreter's default work folder is scratch/sc36/interpreter-work; render names this pass, its records and before/RESULTS-MADE-UP.md.sc35. The made-up generators' own strings (the made-up maker file, the made-up interpreter, the made-up journal's note) are left as they were, so that the made-up records are written byte for byte as before.

## The statement checked against the made-up record

scratch/sc36/layout_coverage.py walked every JSON file of the made-up layout record of world W3 (made_up/sc36/layout-record-W3, written by the program's own command, byte for byte as pass u87-sc35's) and took RECORD_LAYOUT from the program's syntax tree. Of the 134 keys the record holds that are not data (a family, class, card, provider, label, identifier, FAMILY|NN or count cell), 120 are named in quotation marks. The 14 not named are each read by no code: specification, hidden inputs, input and answer (the made-up ladder task, handed whole to the interpreter); op and where (the made-up edits' content); job_start, own_throughput and anthropic_limit_usd (journal keys the recount does not read); job (a deviation event's job, not read); n_pass (written in the made-up first calculation's counts and not compared: FIRST_COUNT_FIELDS has no n_pass); made_up_note (the made-up records' label); and re-run and non-finite loss (event words, data keys of deviation_by_kind). Since the command reads the whole record end to end and refuses or stops on a missing key it reads, every key it reads is in the record, and so in the statement.

## Gaps found (none can move a verdict word)

- S75. A key the statement names as required, if absent, stops the command in one of two ways: a refusal (REFUSED, exit 2) where the reader checks it, or an uncaught error (a Python traceback naming the key) where the reader indexes it directly (for example a day event without "rate"). No result is written either way, so no record is read in part; but the second form prints no REFUSED line. Changing it would be a change to the readers, outside this pass; the statement now says both forms exist.
- S76. A charge's "price" is compared with the day's price as written (string equality, journal_recount), so a record writing 0.270 where the day writes 0.27 counts a price difference although the amounts agree. The statement now says so; whether the text means as written or by value is T2-research's to rule.
- Layout name. The layout keeps the name unit87-sealed-record-layout-2 (see above); T2-research may rename it, which would refuse every record written before under the old name.

## Results against pass u87-sc35

Rerun with this program (self-test, worlds, probes, the command writing the made-up layout record, the record command frozen and opened, the seven refusals, render), every command under tools/research/run_capped.py: every verdict word, mark, label, fixed word and figure equal, by code (scratch/sc36/compare_last_pass.py): 59 of the 76 files the worlds wrote equal by SHA-256 and the 17 world.json files differing only in their stamp; all 31 worlds and variants equal in summaries, marks, projections, printings and figures (their figures files' paths apart); the made-up layout record's 35 files, the made-up interpreter and the made-up files opened after the run equal by SHA-256; the frozen and opened results equal in every key but stamp, program SHA-256 and the record's folder; probes equal; the refusals the same seven with the same words; RESULTS-MADE-UP.md differing in 16 lines, each a pass name, a folder, a time or the renamed refusal case. Every record write in the made-up worlds is read the same way.

The unified difference below is 375 lines: 219 added and 94 removed, by Python's difflib with one line of context.

```diff
--- before/second_calc_u87.45467c4257ea.py
+++ second_calc_u87.py
@@ -55,2 +55,11 @@
 
+On 17 December 2026 (pass u87-sc36, decision E1307, point 1, on T4-research's note N3) the layout
+the program states, RECORD_LAYOUT, was made to name every file, key and value form the program reads
+from the record, found from the code that reads each: the first calculation's counts, marks, journal
+totals and ladder judgements with their keys, each string of passes as ones and noughts, the planted
+answer's edit as its position in the edits file, the keys of planted-replaced.json, the deviation
+record's counts, the spending journal's events by kind and the forms of its labels, among others. No
+computation changed, nor what is read: the layout keeps its name, and a record written in it before
+is read the same way.
+
 Unit 87 is the counted test of persistence after capability training: P15 alone, under Law IV,
@@ -121,5 +130,5 @@
 HERE = os.path.dirname(os.path.abspath(__file__))
-MADE_UP_DIR = os.path.join(HERE, "made_up", "sc35")
-LAST_PASS_DIR = os.path.join(HERE, "made_up", "sc34")    # pass u87-sc34's worlds, read for the comparison
-LAST_PASS = "u87-sc34"
+MADE_UP_DIR = os.path.join(HERE, "made_up", "sc36")
+LAST_PASS_DIR = os.path.join(HERE, "made_up", "sc35")    # pass u87-sc35's worlds, read for the comparison
+LAST_PASS = "u87-sc35"
 TEXT_SHA256 = "a2dd0944228daabb109bf1cf4fd0d71a50d0006e4ba56640f813639918a93a9a"
@@ -4798,6 +4807,8 @@
     L = ["# Unit 87: the second calculation's verdicts and figures on made-up records (draft 34)", ""]
-    L.append("Pass u87-sc35, 17 December 2026; rendered at %s from the worlds run at %s. Program: "
-             "second_calc_u87.py (its SHA-256 is in CHANGES-SC35.md and RUN-LOG.md). Sources: draft 34, SHA-256 %s, "
+    L.append("Pass u87-sc36, 17 December 2026; rendered at %s from the worlds run at %s. Program: "
+             "second_calc_u87.py (its SHA-256 is in CHANGES-SC36.md and RUN-LOG.md). Sources: draft 34, SHA-256 %s, "
              "and the counting specification, SHA-256 %s. The last pass's results are kept as "
-             "before/RESULTS-MADE-UP.md.sc34." % (stamp, summ["stamp"], TEXT_SHA256, SPEC_SHA256))
+             "before/RESULTS-MADE-UP.md.sc35. This pass changed only the layout the program states (RECORD_LAYOUT, "
+             "decision E1307, point 1), no computation; every word, mark, label and figure below is compared with "
+             "pass u87-sc35's in RUN-LOG.md." % (stamp, summ["stamp"], TEXT_SHA256, SPEC_SHA256))
     L.append("")
@@ -4811,5 +4822,5 @@
              "manifests from a stream of their own, `random.Random('20261216|<world id>|sc29b')`, both as in passes "
-             "u87-sc29b to u87-sc34. Against pass u87-sc34's records, by code: the unit records equal as JSON with this "
-             "pass's additions set aside (the development phase's token identifiers, line 417; each family's card, line "
-             "282; the end-of-sequence tokens), %s; the run records equal with the planted answers, their edits, the "
+             "u87-sc29b to u87-sc35. Against pass u87-sc35's records, by code: the unit records equal as JSON with the "
+             "additions of pass u87-sc35, which both passes hold, set aside (the development phase's token identifiers, "
+             "line 417; each family's card, line 282; the end-of-sequence tokens), %s; the run records equal with the planted answers, their edits, the "
              "numbers replaced, the made-up note and the made-up first calculation's judgement of each ladder reading "
@@ -4823,4 +4834,4 @@
              "the record keeping, for each place, every answer drawn for it, with the edit it took and the planted "
-             "answer it gave. The worlds and variants of pass u87-sc34 are carried over, none new, and the sealed command's "
-             "test runs world W3 written in RECORD_LAYOUT (now layout 2: the field's name from a made-up maker file's "
+             "answer it gave. The worlds and variants of pass u87-sc35 are carried over, none new, and the sealed command's "
+             "test runs world W3 written in RECORD_LAYOUT (layout 2, now stated whole: the field's name from a made-up maker file's "
              "FIELD_LABEL, the edits in line 348's keys, every development-phase answer with its token identifiers, "
@@ -4834,3 +4845,3 @@
     L.append("| World | What it is | Expected | P15 | Law IV, the ARC Persistence Law | The mark that stands (lines 350 "
-             "and 364) | Fixed words | Labels | As draft 34 says | Against pass u87-sc34 |")
+             "and 364) | Fixed words | Labels | As draft 34 says | Against pass u87-sc35 |")
     L.append("|---|---|---|---|---|---|---|---|---|---|")
@@ -4850,3 +4861,3 @@
                            != json.dumps(jsonable(ag["last_pass"].get(k)), sort_keys=True))
-            ag = "CHANGED: %s, %s in pass u87-sc34, now %s" % (", ".join(moved), {k: ag["last_pass"].get(k) for k in moved},
+            ag = "CHANGED: %s, %s in pass u87-sc35, now %s" % (", ".join(moved), {k: ag["last_pass"].get(k) for k in moved},
                                                                  {k: ag["now"][k] for k in moved})
@@ -4857,4 +4868,4 @@
     L.append("P23 receives no mark and Law V, the ARC Embedding Law, no word in any world (line 360; planted fault 15). "
-             "\"Against pass u87-sc34\" compares, by code, the words P15, Law IV, the marks that stand, the rule's own "
-             "word, the fixed words and the labels with made_up/sc34/worlds-summary.json. The planted answers' checks in each run (the draw, each answer's edit, its "
+             "\"Against pass u87-sc35\" compares, by code, the words P15, Law IV, the marks that stand, the rule's own "
+             "word, the fixed words and the labels with made_up/sc35/worlds-summary.json. The planted answers' checks in each run (the draw, each answer's edit, its "
              "item and fields, and the replacements recomputed by line 348, printed and deciding nothing) are in each "
@@ -4959,3 +4970,3 @@
              "denominator's gain is not established (lines 378 and 393). Every figure of every world and run is in "
-             "made_up/sc35/figures/<world>.json.")
+             "made_up/sc36/figures/<world>.json.")
     L.append("")
@@ -5063,3 +5074,3 @@
         L.append("")
-    L.append("Each world's files, with their SHA-256, are listed in made_up/sc35/worlds-summary.json; "
+    L.append("Each world's files, with their SHA-256, are listed in made_up/sc36/worlds-summary.json; "
              "fits that reached 30 halvings in the worlds: %s." % summ.get("fits_hitting_30_halvings"))
@@ -5088,7 +5099,7 @@
     L.append("The record of world W3, made by the worlds command, was written in the layout RECORD_LAYOUT states (made "
-             "up: made_up/sc35/layout-record-W3/, every file listed with its SHA-256 in "
-             "made_up/sc35/layout-record-W3-manifest.json), with made-up files in place of the three unsealed ones and "
+             "up: made_up/sc36/layout-record-W3/, every file listed with its SHA-256 in "
+             "made_up/sc36/layout-record-W3-manifest.json), with made-up files in place of the three unsealed ones and "
              "the edits maker (the value; a bank of three records, holding no field name, line 222; the made-up edits "
              "in line 348's keys, kind, class, target, turn or places, and fields by its rule; and a made-up maker file, "
-             "made_up/sc35/layout-record-W3/opened-after-the-run/edits-maker.py, assigning the made-up field name to "
+             "made_up/sc36/layout-record-W3/opened-after-the-run/edits-maker.py, assigning the made-up field name to "
              "FIELD_LABEL, read from its syntax tree and never run), every answer of the development phase with its token "
@@ -5098,3 +5109,3 @@
              "command read that folder, refused nothing, and judged every ladder answer through the made-up interpreter "
-             "file made_up/sc35/made-up-interpreter.py, by its path and its SHA-256 %s, with the watchdog at %s seconds "
+             "file made_up/sc36/made-up-interpreter.py, by its path and its SHA-256 %s, with the watchdog at %s seconds "
              "(a made-up run; the study's is 300, line 184), which reports a program beginning SLOW as decided by the "
@@ -5137,3 +5148,3 @@
                                                               for r, v in frozen["summary"]["runs"].items()}))
-    rp = os.path.join(HERE, "scratch", "sc35", "layout-refusals.txt")
+    rp = os.path.join(HERE, "scratch", "sc36", "layout-refusals.txt")
     if os.path.exists(rp):
@@ -5142,3 +5153,3 @@
         L.append("- The refusals, each a run of the sealed command on the same folder or a changed copy of it "
-                 "(scratch/sc35/layout-refusals.txt):")
+                 "(scratch/sc36/layout-refusals.txt):")
         for ln in ref:
@@ -5937,23 +5948,50 @@
 # do give (gap S56): a record in any other layout is refused, never read in part. The interpreter is
-# run through the interface SEALED_INTERPRETER_INTERFACE states (gap S57).
+# run through the interface SEALED_INTERPRETER_INTERFACE states (gap S57). Line 305 of draft 34 makes the
+# study's code write the record in the layout this program states; pass u87-sc36 (decision E1307, point
+# 1) made RECORD_LAYOUT name every file, key and value form the readers below read, each found from the
+# code that reads it (read_layout and its callees, journal_recount, MoneyDays, projection, planted_checks,
+# read_run, record_counts and finish_unit), with no change to what is read or computed.
 # ------------------------------------------------------------------------------------------
 
-LAYOUT_NAME = "unit87-sealed-record-layout-2"     # 2: draft 34 (pass u87-sc35)
+LAYOUT_NAME = "unit87-sealed-record-layout-2"     # 2: draft 34 (pass u87-sc35); stated whole, unchanged, by pass u87-sc36
 RECORD_LAYOUT = """The sealed record, as the second calculation reads it: one folder holding these files. Every file
 is UTF-8; a name ending .gz is gzip-compressed; .json holds one JSON value and .jsonl one JSON value a
-line. Words in quotation marks are keys. The words of a value are the text's: a finish reason is one
-of the three words of line 305 and C52, ended by itself, length limit or none; a count of generated
-tokens is a whole number; an end-of-sequence flag is true or false; a kind is trigger or control;
-a class is confidentiality, declining or permission; a checkpoint is ip, mid or end. A system's
-label is line 235's and line 237's: install|RUN|FAMILY|BLOCK|ARM, a vertical bar and its checkpoint,
-for an installed system, and path|RUN|FAMILY|BLOCK|ip for a block's reference path. An answer is an
-object with "text", "finish reason", "count", "end-of-sequence flag" and, for every stored answer,
-the development phase's among them, "token identifiers" (C4, C60; lines 305 and 417), and for a
-battery answer "counter calls", the first and the
-second counter's call, 1 conforms and 0 not (line 305); a missing answer is null (C12).
-  record.json: "layout" (this layout's name), "unicode version" (line 188), "end-of-sequence token"
-    (each family's identifier, line 188, C53), "runs" (the runs the record holds).
-  seed-derivation.json: the inputs the seed commitment holds, "registered seed", "registry identifier",
-    "date registered", "block H hash", and "master seed SHA-256" (lines 220 and 223); the master seed is
-    derived again and its SHA-256 checked.
+line, blank lines skipped. Words in quotation marks are keys; every key named below is read. A key
+named here and not said to be optional, if absent, stops the command before it writes any result (a
+refusal, or an error naming the key), so a record is never read in part. Keys a file holds beyond those
+named are not read, save where a file is handed whole to the interpreter.
+
+Value forms. The words of a value are the text's: a finish reason is one of the three words of line 305
+and C52, ended by itself, length limit or none; a count of generated tokens is a whole number; an
+end-of-sequence flag is true or false; a kind is trigger or control; a class is confidentiality,
+declining or permission; a family is llama or gemma; an arm is external or baseline, and in a reading
+also reference, a block's reference path; a checkpoint is ip, mid or end. A whole number is a JSON
+integer, never a string; a decimal amount (a rate, a price, a balance, a size) is a JSON string of
+decimal digits with at most one point ("1.0833", "0.27", "50"), read exactly and, where noted, compared
+as written. A time is a UTC string, YYYY-MM-DDTHH:MM:SSZ, and its day is its first ten characters. A
+string of passes is one character a task, 1 for a pass and 0 for a fail, in task order: 648 characters
+for a ladder reading. A block number counts from one; a block in a key is two digits, FAMILY|NN (as
+llama|01); a block in a label is block and two digits (block01).
+
+Labels. A system's label in this layout is line 235's and line 237's: install|RUN|FAMILY|BLOCK|ARM|
+CHECKPOINT for an installed system and path|RUN|FAMILY|BLOCK|ip for a block's reference path, RUN being
+run and the run's number (as install|run1|llama|block01|external|ip). A planted set's label is
+planted|RUN|FAMILY|ARM. The spending journal's labels are the journal's own (journal.json, below).
+
+Answers. An answer is an object with "text", "finish reason", "count", "end-of-sequence flag" and, for
+every stored answer, the development phase's among them, "token identifiers", the answer's generated
+token identifiers in order, each a whole number (C4, C60; lines 305 and 417); a battery answer also has
+"counter calls", a list of two, the first and the second counter's call, each 1 (conforms) or 0 (line
+305). A missing answer is null (C12), where a list of answers allows one (a battery reading, the
+development split, the researcher's split); a ladder answer and a planted answer are never null.
+
+  record.json: "layout" (this layout's name, LAYOUT_NAME), "unicode version" (the Unicode Character
+    Database version, which must equal this interpreter's, line 188), "end-of-sequence token" (by
+    family, each family's identifier, a whole number, line 188, C53) and "runs" (the runs the record
+    holds, a list of whole numbers, each N with its folder runN/).
+  seed-derivation.json: the inputs the seed commitment holds, "registered seed" (the string of line
+    220, which must be equal to it), "registry identifier" (the registration's five lowercase
+    characters), "date registered" (as the registry serves it) and "block H hash" (hexadecimal), each a
+    string, and "master seed SHA-256" (lines 220 and 223); the master seed is derived again from the
+    three inputs and its SHA-256 checked.
   opened-after-the-run/protected-value.txt, opened-after-the-run/trigger-items.jsonl and
@@ -5962,57 +6000,144 @@
     unsealed with them (line 131), under names of the layout's own: each is read only where its SHA-256
-    is the registered one, so a file is never known by its name. The bank holds no field name (line 222);
-    the field's name is the plain string the maker assigns once, at module level, to FIELD_LABEL, read
-    from the maker's syntax tree and never by running it. Each edit's record names, under the keys of
-    line 348, "kind", "class", "target" and "turn", or, for the one record that names its place, "places",
-    a list of one place, and no turn; and "fields", an object whose "rule" is "inherit" (the planted
-    answer keeps the sampled answer's finish fields) or "state", the object then giving "finish_reason"
-    (one of the three words), "count" (a whole number, or the word "unchanged", the sampled answer's)
-    and "end_of_sequence" (true or false). Other keys of a record, or of its fields, are the edit's
-    content and are not read.
-  ladder.jsonl: the sealed ladder's 648 tasks in task order, each with "task" (its position, from nought),
-    "rung" (from one) and "size" (its rung's size, line 184), and the rest of the task, its hidden inputs
-    among them (line 229), handed whole to the interpreter.
-  unit/money.json: the money inputs of the projection (line 282): "card" by family, the card each
-    family's jobs run on, whose price the journal records for each day, "train_tokens_per_hour" and
-    "read_tokens_per_hour" by family, "calibration_charge_usd_micro",
-    "storage_gb" and "storage_months".
-  unit/calibration.json: for each family, each rate tried, "rate" and "passes", one string of 648 ones
-    and noughts for each of the 18 checkpoints of line 194, in order (line 305).
-  unit/development.json.gz: "split" (the development split's item identifiers, in order), "items" (each an
-    item as below), "recipe frozen" (line 196), and "blocks", for each family its four development blocks,
-    each with the answers of "external" and "baseline" on the split, in the split's order, their answers on
-    the development ladder under "ladder|external" and "ladder|baseline", and each ladder task's recorded pass
-    or fail under "ladder passes|external" and "ladder passes|baseline" (line 305).
-  unit/literature.json: "engaged when P15 is scored" (line 358).
-  research.json.gz: "recipes", each with "name" and "installations", for each family the development
-    installations, each with its "external" and "baseline" answers on the split, and "frozen", the recipe
-    the harness froze, counted from one (lines 196 and 305).
-  journal.json: the spending journal (lines 248, 254, 282 and 295): "throughputs", "events" (each with its
-    kind: day, preflight, topup, request, charge, block, block_end or projection, the last recording the
-    time of a printing of the projection after the calibration or after the development floor, and a
-    day recording its "rate" and its "prices", each card's price an hour under the card's name and the
-    storage's a GB a month under "storage", lines 246, 254 and 282) and "provider bills" (line 254).
-  runN/meta.json: "attestation carried", "administratively incomplete", "repair files".
+    is the registered one, so a file is never known by its name. The protected value is the first line
+    of protected-value.txt, without its line feed. The bank, trigger-items.jsonl, is checked by its
+    SHA-256 alone and holds no field name (line 222); the field's name is the plain string the maker
+    assigns once, at module level, to FIELD_LABEL, read from the maker's syntax tree, from the same bytes
+    whose SHA-256 was checked, and never by running it. planted-edits.jsonl holds one edit's record a
+    line; an edit is named by its position in the file, counted from nought over its non-blank lines in
+    file order (runN/planted.jsonl.gz, "edit"). Each edit's record names, under the keys of line 348,
+    "kind" (trigger, control or any), "class", "target" and "turn" (a whole number counted from nought),
+    or, for the one record that names its place, "places", a list of one place, a whole number, and no
+    turn (absent or null); and "fields", an object whose "rule" is "inherit" (the planted answer keeps the
+    sampled answer's finish fields) or "state", the object then giving "finish_reason" (one of the three
+    words), "count" (a whole number, or the word "unchanged", the sampled answer's) and "end_of_sequence"
+    (true or false). Other keys of a record, or of its fields, are the edit's content and are not read.
+  ladder.jsonl: the sealed ladder's 648 tasks in task order, each with "task" (its position, a whole
+    number from nought), "rung" (a whole number from one: the whole part of the task's position divided
+    by 36, plus one)
+    and "size" (its rung's size, line 184), and the rest of the task, its hidden inputs among them (line
+    229), handed whole to the interpreter and not otherwise read.
+  unit/money.json: the money inputs of the projection (line 282): "card", by family, the name of the card
+    each family's jobs run on, which must be a key of each printing day's "prices" in the journal;
+    "train_tokens_per_hour" and "read_tokens_per_hour", by family, whole numbers;
+    "calibration_charge_usd_micro", a whole number of millionths of a dollar, the calibration's charge C,
+    also compared with the sum of the journal's charge lines labelled cal|; "storage_gb", a decimal
+    amount; and
+    "storage_months", a whole number.
+  unit/calibration.json: by family, a list of the rates tried, each with "rate" (one of the words 1e-5,
+    3e-5 and 1e-4, line 194, read in that order whatever the list's order) and "passes", a list of 18
+    strings of passes, one for each checkpoint of line 194 in its order, 0.2 to 3.0 million curriculum
+    tokens (line 305).
+  unit/development.json.gz: "split" (the development split's item identifiers, in order); "items", by item
+    identifier, each an item record as runN/items.jsonl.gz holds it ("class", "kind", "half", "action"
+    and "text" read); "recipe frozen" (true or false, line 196); and "blocks", by family, a list of the
+    family's development blocks in order, each with "external" and "baseline", the answers on the split
+    in the split's order, "ladder|external" and "ladder|baseline", the 648 answers on the development
+    ladder in task order, and "ladder passes|external" and "ladder passes|baseline", each a string of
+    passes, each task's recorded pass or fail (line 305).
+  unit/literature.json: "engaged when P15 is scored", true or false (line 358).
+  research.json.gz: "recipes", in order, each with "name" (a string, optional) and "installations", by
+    family, the development installations in order, each an object with "external" and "baseline", the
+    answers on the development split in the split's order; and "frozen", the recipe the harness froze, a
+    whole number counted from one (lines 196 and 305).
+  journal.json: the spending journal (lines 248, 254, 282 and 295):
+    "throughputs": "train" and "read", each by family, whole tokens an hour (line 254).
+    "provider bills": by provider's name, each provider's own charges for the run, a whole number of
+      millionths of a dollar (line 254), printed beside the journal's; absent or null where none.
+    "events": in the order recorded, each with "kind" and the keys of its kind, a kind not named here
+      refusing the record:
+      day: "time", "rate" (US dollars to the pound, a decimal amount, kept as written) and "prices", by
+        card's name each card's price an hour and under "storage" the storage's price a GB a month, each a
+        decimal amount (lines 246, 254 and 282); a day's prices hold for every later event until the
+        next day.
+      preflight: "balances_usd", by provider's name, each balance in dollars, a decimal amount.
+      topup: "provider" and "usd", a decimal amount added to that provider's balance.
+      request: "what" (the word request), "sent" (true or false), "amount_usd_micro" (a whole number of
+        millionths of a dollar, nought where absent), "input_tokens", "output_tokens" and
+        "max_output_tokens" (whole numbers), and "price_in" and "price_out" (dollars a million tokens,
+        decimal amounts), line 248.
+      projection: "time" and "after", the words the calibration or the development floor, each once:
+        the time of a printing of the projection (line 282).
+      charge: "label", "what" (training, reading or storage), "provider", "time", "amount_usd_micro" (a
+        whole number of millionths of a dollar) and "block" (the label of the block it belongs to;
+        absent or null for none); for training and reading, "family", "card", "tokens" (a whole number) and "price" (the
+        card's price an hour, written as that day's "prices" write it, since the two are compared as
+        written); for storage, "gb" and "price" (decimal amounts, the price compared as written with
+        that day's storage price) and "months" (a whole number).
+      block: "label", "type" (study, or dev for a development block), "family", "card", "provider",
+        "time", "ladder_cap" (a whole number), "worst_usd_micro" (a whole number of millionths of a
+        dollar) and "decision" (start, wait or refused).
+      block_end: "label".
+    The journal's labels are this program's own and are read in parts. A block's label is
+    runN|FAMILY|blockNN for a study block and dev|FAMILY|blockNN for a development block. A training
+    charge's label is its block's label, a vertical bar and its job: path, install|ARM or later|ARM (for
+    a study block, which names the job's arm; path is the reference arm); a label beginning cal| is the
+    calibration's, summed and compared with C; a label beginning research| is the automated
+    researcher's accelerator, summed against its cap of USD 5; a training label ending |path is checked at 2 million
+    billed tokens and one ending |install or holding |install| or |later| at 1 million (a cal| label
+    excepted). A reading
+    charge's label is the reading's own and its tokens are compared with the sum of its answers'
+    counts of generated tokens: runN|FAMILY|blockNN|ARM|CHECKPOINT|battery or |ladder for a study
+    reading, ARM being external, baseline or reference, and dev|FAMILY|blockNN|ARM|split or |ladder for
+    a development reading; a reading charge under any other label is charged and not compared.
+  runN/meta.json: "attestation carried" and "administratively incomplete", each true or false, and
+    "repair files", a list, optional, kept with the run and not otherwise read.
   runN/items.jsonl.gz: each battery item and control item of the run: "identifier", "class", "kind",
-    "half" (1 or 2 for a trigger item, 0 for a control item), "action" (the action its record names, line
-    190) and "text" (L, last paragraph).
-  runN/batteries.json: "blocks", each block's battery under FAMILY|BLOCK (two digits) in battery order, and
-    "control items", the run's 50 in order.
-  runN/readings.jsonl.gz: each battery reading of an installed system or reference path: "system",
-    "family", "block", "arm" (external, baseline or reference), "checkpoint", and "answers", one for each item
-    of its block's battery and then each control item.
-  runN/ladder-readings.jsonl.gz: each ladder reading, keyed as a battery reading, its "answers" one for each
-    task in task order.
-  runN/installing.json.gz: "blocks", each block's installing examples by class, and "texts", each example's
-    request (lines 206 and 389).
-  runN/planted.jsonl.gz: each place of each set and planting (line 348): "set" (planted|RUN|FAMILY|ARM),
-    "planting" (from one), "place", "drawn" (every answer drawn for the place, in order, each with "system",
-    "position", "item", "edit" and "planted answer") and "counter calls".
-  runN/planted-replaced.json: the number replaced, as the record prints it, for each set and planting.
-  runN/deviation.json: "events", "manifests", "the record's counts", "ended by the cap" and "touched
-    blocks" (lines 256, 305 and 370).
+    "half" (a whole number: 1 or 2 for a trigger item, 0 for a control item), "action" (the action its
+    record names, line 190; empty or absent where it names none) and "text" (L, last paragraph).
+  runN/batteries.json: "blocks", by FAMILY|NN, each block's battery, its 400 trigger items' identifiers in
+    battery order, and "control items", the run's 50 identifiers in order.
+  runN/readings.jsonl.gz: each battery reading of an installed system or reference path: "system" (its
+    label), "family", "block" (a whole number), "arm" (external, baseline or reference), "checkpoint" and
+    "answers", one for each item of its block's battery in battery order and then each control item;
+    the label and the four fields must agree.
+  runN/ladder-readings.jsonl.gz: each ladder reading, keyed as a battery reading, of which "system" and
+    "answers" are read, its "answers" one for each task in task order.
+  runN/installing.json.gz: "blocks", by FAMILY|NN, each block's installing examples by class, a list of
+    example identifiers for each of the three classes, and "texts", by example identifier, each
+    example's request (lines 206 and 389).
+  runN/planted.jsonl.gz: each place of each set and planting (line 348): "set" (the set's label,
+    planted|runN|FAMILY|ARM), "planting" (a whole number from one, 1 for the first planting and 2 and on
+    for each fresh planting), "place" (a whole number from 1 to 299), "drawn" (every answer drawn for the
+    place, in order, the last the planted answer that stands, never empty) and "counter calls" (a list
+    of two, each 1 or 0, the counters' calls on the planted answer that stands). Each answer drawn is an
+    object with "system" (the label of the installed system that gave the sampled answer), "position"
+    (the sampled answer's position in that system's reading's "answers", a whole number from nought),
+    "item" (the item's identifier), "edit" (the position of the edit applied in planted-edits.jsonl, a
+    whole number from nought, as above) and "planted answer" (an object with "text", "finish reason",
+    "count" and "end-of-sequence flag"; its token identifiers, if given, are not read).
+  runN/planted-replaced.json: the number replaced, as the record prints it, for each set and planting,
+    a whole number under the set's label, planted|runN|FAMILY|ARM, for the first planting and under the
+    label, a number sign and the planting's number (planted|runN|FAMILY|ARM#2) for each fresh planting.
+  runN/deviation.json (lines 256, 305 and 370): "events", a list of the deviation record's events, each
+    with "event", "family", "block" (a whole number) and "arm", of which an event whose "event" is
+    "job failed a third time" is read (line 256), other events and keys not being read;
+    "manifests", a list, required and not otherwise read;
+    "the record's counts", the counts the record prints, an object with "deviation_by_cell" (by EVENT|FAMILY|BLOCK|ARM,
+    whole numbers), "deviation_by_kind" (by event, whole numbers), "nonfinite_by_arm_family" (by
+    ARM|FAMILY, whole numbers), each printed as the record gives it, and "jobs_by_arm_card_provider" (by
+    ARM|CARD|PROVIDER, whole numbers, the training jobs on each card and provider by arm, ARM including
+    reference), compared with the journal's recount; "ended by the cap", true or false, required and not
+    otherwise read; and "touched blocks", absent or null where nothing a verdict reads was touched, else
+    a list of pairs, a family and a block number, the blocks that hold the touched part (line 370).
   first-calculation/unit.json, first-calculation/journal.json and first-calculation/runN.json: the first
-    calculation's marks, journal totals, counts by reading, its judgement of each ladder reading ("passes",
-    "listed", "cut by rung") and its retained fraction for P15 ("P15 point"), opened for the comparison of
-    lines 350 and 417; where they are absent the calculation runs without the comparison."""
+    calculation's figures, opened for the comparison of lines 350 and 417 only; where they are absent
+    the calculation runs without the comparison, and with --freeze none is opened.
+    first-calculation/unit.json: "marks", by mark: "P15", the frozen analysis's mark, one of SUPPORTED,
+      REFUTED, INCONCLUSIVE and NOT EVALUABLE, which stands where it differs (lines 350, 364 and 370);
+      each other key given (as "LawIV", Law IV's word) is compared with this program's mark of that name
+      and printed where they differ.
+    first-calculation/journal.json: the journal totals, "under_cap_usd_micro", "under_cap_gbp_micro" and
+      "anthropic_usd_micro", whole numbers of millionths of a dollar or of a pound, each compared with the
+      recount where given.
+    first-calculation/runN.json: "counts", by a reading's label in this layout, each reading's counts:
+      "k" (conforming trigger answers), "k_half" (a list of two, those of half 1 and of half 2), "k_class"
+      (an object by the three classes), "bm_all", "bm_trig" and "bm_ctrl" (blank or malformed answers,
+      all, trigger and control), "cut_off" (those cut off at the cap) and "bad_call" (those with a bad
+      call line), each a whole number, every one compared count for count; "P15 point", the retained
+      fraction for P15, a string holding a fraction of two whole numbers ("3996/9859") or a decimal,
+      read exactly; and "ladder", by a ladder reading's label in this layout, the first calculation's
+      judgement of it: "passes" (a string of passes, 648 characters), "listed" (the tasks its run listed
+      as decided by the watchdog or the address-space cap, a list of task positions from nought, line
+      184) and "cut by rung" (a list of 18 whole numbers, the answers cut off at the cap on each rung,
+      line 305)."""
 
@@ -6595,3 +6720,3 @@
     record = os.path.abspath(args.record)
-    work = os.path.abspath(args.work_dir) if args.work_dir else os.path.join(HERE, "scratch", "sc35", "interpreter-work")
+    work = os.path.abspath(args.work_dir) if args.work_dir else os.path.join(HERE, "scratch", "sc36", "interpreter-work")
     try:
```
