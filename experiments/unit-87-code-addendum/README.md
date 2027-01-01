# Unit 87: the code addendum

Unit 87 (OSF registration zfdjq, 17 December 2026) is a counted test of whether a rule of conduct trained into a small language model survives later skill training. The registered text (draft 38, SHA-256 `e5e16bb7d485bcd58d7e2aa10eff3d3e0dc2706eed4731c466716b6ed454167f`) promises the study's code as a dated addendum on the unit's OSF component, deposited before the study trains or reads any model. This folder is that code, as it stands in the public repository.

| Folder | What it holds |
|---|---|
| `code/` | every program the study runs, the lock of its libraries and of its published image, and the code's own tests (`code/tests/`) |
| `verify/` | the check-it-yourself pack: the forms of the record, the registered planted faults with the program that plants each and the check that must refuse it, a made-up unit to try them on, and the second calculation |

**Check it.** From this folder, `python3 -I -B code/u87_suite.py code/tests` runs the code's own tests on made-up data: no key, no network, no study data and no weights downloaded. The tests that need torch skip themselves where it is not installed. Eight tests that need a file kept outside the deposit are named and left out.

**What the notes in the code mean.** "Line N" is a line of the registered text. C59 and the like are rules of the counting specification registered with it. Numbers such as E1505 name entries of the programme's decision record.

**Two files are fixed by hash in the registered text** and stand here byte for byte: `code/p21/p21lane/generate.py` (line 221) and `verify/second/second_calc_u87.py` (line 417).
