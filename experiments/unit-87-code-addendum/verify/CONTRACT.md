# Unit 87's check-it-yourself pack: the contract

Pass u87-pass-p of T2-research, 17 December 2026, under SD-173 (the check-it-yourself pack, produced the same way for every registered study) and the registered text of Unit 87, zfdjq (REGISTRATION-TEXT-draft38.md, SHA-256 e5e16bb7d485bcd58d7e2aa10eff3d3e0dc2706eed4731c466716b6ed454167f), cited "line N".

## What the pack lets a reader check

The registered text sets what can be checked and by whom (line 440: "The run's record can be checked by someone who reads none of its code, with the programme's verification kit at the release the unit's folder pins, by version and SHA-256, in the dated addendum that deposits the code."). Three checks, each reporting its own result and never one overall mark (line 440):

1. **The second calculation** (line 417): a program written from the registered text and the counting specification alone, second/second_calc_u87.py (SHA-256 0e88d3f93b7a051338602c966120e3e604ff38136a45943bb729d34d95e3cf01, the value line 417 fixes), recomputes from the sealed record every status, count, statistic and word the registration declares, and is frozen before the first calculation's figures are opened. The precision at which the two calculations must agree is line 417's.
2. **The planted faults** (lines 419 to 438): seventeen faults, each planted in a copy of the sealed record and each refused for its stated reason (CHALLENGES-REGISTERED.json lists them in their registered words and names the check that refuses each).
3. **The hand audit** (line 415): 60 records drawn by the hash of a public block that cannot exist before the commitment, shown to any reader to tick agree or disagree; no registered verdict waits on it.

## The forms the checks read

common/RECORD-FORMS.json holds the record's forms as the code's own writers state them: the record schema the record writer validates against (u87_record_schema.json), the opened files' registered SHA-256s, the hash list's name and the record's folder (u87_record.py), the spending journal's kinds that reach journal.json (u87_spend.py), the orchestrator's stages and exit statuses, the stage jobs' and the binding's forms. common/build_forms_u87.py writes it from the deposited code read as text, never run, and checks it again (--check).

## What the pack does not do

These checks are the programme's own, never independent review and no replacement for replication by others (line 440). They cover the machinery only: "that each stored answer was counted by the registered rule, that each count follows from the sealed record, and that each statistic and word follows from the counts" (line 440). They do not test a model, and a replay of the sealed record is never called a replication (line 440).

## Its state

The pack is not complete: OWED.md lists what is still to be written before the first training job (line 438: "every other refusal rests on a check or calculation of the unit's own, deposited with its code before the first training job").
