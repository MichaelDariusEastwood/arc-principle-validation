#!/usr/bin/env python3
"""Unit 87's orchestrator: the one command, run, that carries the registered steps 4 to 13 in order, stops only for
the author's own acts and by the registered stop rules, and records every stage for the run's record
(u87-orchestrate 1.7).

Unit 87 (zfdjq) is the counted test of persistence after capability training (P15, the retention limb of Law IV, the
ARC Persistence Law, a law under test). Written on 17 December 2026 to the registered
text (REGISTRATION-TEXT-draft38.md, SHA-256 e5e16bb7...), cited "line N", BUILD-PLAN.md (section 1, functions 16,
21, 26, 28 and 34; sections 5 and 6) and decisions E1327 and E1331 to E1348. Standard library only. It never trains or
reads a model itself: every training and reading job goes to a rented card through u87_runner, and every number it
decides on comes back from those jobs' own outputs.

The steps (lines 274 to 289; "One command, run, carries steps 4 to 13 and stops only for the author's own acts"):
     the locked libraries installed once on the network volume (lines 184, 188, 210), where
     the probe has not already                                                                stage 'environment'
  4  the code's own tests on synthetic inputs (line 278), with the four pod-file faults
     (line 438)                                                                                stage 'tests'
  5  block H plus 6, the registry's record confirmed by the author, the seed step, the
     seed commitment deposited (lines 219 to 223, 279)                                         stage 'seed'
  6  the author's pre-flight: keys by label, the model served, balances, spend limits,
     prices and the day's rate (line 280)                                                      stage 'preflight'
  7  the calibration and each family's rate, with its stop (line 194); the memory check
     (line 246); the throughputs (lines 254, 282)                                              stage 'calibration'
  8  the projection after the calibration, with its stop (line 282)                            stage 'projection-1'
  9  the development phase, the sham sets and installing examples, the development
     floor, with its stops (lines 196, 198, 222, 231, 232); the cap rule (line 184); the
     projection after the floor (line 282)                                                     stages 'development',
                                                                                                'draws', 'floor',
                                                                                                'projection-2'
 10  the attestation (line 252)                                                                stage 'attestation'
 11  the first run, its instrument checks and its futility check (lines 256, 293, 344-350)     stages 'run1',
                                                                                                'checks1', 'futility'
 12  the second run and its instrument checks                                                  stages 'run2', 'checks2'
 13  the analysis, the report and the deposits (lines 305, 342, 409)                          stage 'record'

The stops by rule (line 295 "Stopping otherwise"): the calibration (no rate meets line 194), the projection (P above
GBP 100 at either printing, line 282), the development floor (no recipe frozen, line 196, or a mean gain below 0.40
in a family, line 198), the futility check (line 293), the caps (a block or job the journal's caps refuse, line 295:
"administratively incomplete and NOT EVALUABLE, never as a verdict") and a third failure of one job, counted only
from JobResult.counts_as_failure (line 256; E1340 (5)). A failing attestation audit makes P15 NOT EVALUABLE (line 252).

The waits (never a stop, never a deviation): block H plus 6 (line 219); a top-up where a balance does not cover the
next block (line 295); the author's yes, confirmation and statement (line 250); a deposit not yet read back on the
component; a day's rate where the keyless reference cannot be read (E1327 q14). A wait is an exit the engine
starts again from: the command records why, exits with WAITING, and resumes from its journal. It never loops on a
timer of its own.

Resume (E1327 q16). The run's state is its journal alone: a stage that ended is never run again, a job that
completed is never run again (line 256), and a job a dead session left is adopted by u87_runner before any failure
is counted; any ended job whose charge line is not yet written is settled first.

Every stage writes journal records (events orch-*) and the files the record needs into the workspace, so that
u87_record.write_record receives the record's every file from this run's own outputs.

Readings the text leaves open (J1 to J8 here; J1 to J4 in u87_calibrate, J9 to J11 in
u87_deposit):
  J5  The memory probe (E1345 (6)): one job a family on the primary card, its weights fetched in the same job so that
      no job outside the journal's charge kinds runs; charged 16,368 training tokens under cal|FAMILY|memory|probe,
      inside
      C; the cards are recorded only after both probes, so the probe reserves on the primary card by the meter's own
      card argument (u87_spend.reserve_job).
  J6  Blocks run in index order within each family, the families interleaved (llama 01, gemma 01, llama 02 ...),
      at most config.in_flight blocks at a time; the jobs of a block run in their registered order: the path, the
      external and then the baseline installation, the readings at the installation point (external, baseline,
      reference; battery then ladder), the external and then the baseline later training, the midpoint readings
      and the readings at the end.
  J7  A deviation event needs a family, a block and an arm (RECORD_LAYOUT); the record's findings (u87_record) that
      belong to no block go to FINDINGS.json beside the record and to the journal, never into deviation.json.
  J8  A unit stopped before run 1 has no record in RECORD_LAYOUT ("runs" holds at least one run): the stop is
      written to STOP.json and the journal, with the stage files kept, and no sealed record is made.

Version 1.1 (decision E1353):
  (1) Every installation, external and baseline, the development installations and the researcher's among them,
      trains in u87_train's schedule mode: its set read in the order u87_examples.phase_schedule gives from the
      recipe's class shares (line 196), the recipe file uploaded beside the set and checked by its SHA-256.
  (2) No curriculum stream is written on the author's machine. The seed step hashes every stream (u87_draw
      curriculum_files=False); each curriculum phase's job first makes its stream again on the pod from the seed
      commitment (u87_draw regenerate) and trains only on bytes with the committed SHA-256; a mismatch writes
      FAILED.json of kind "curriculum mismatch" and the run stops for a person, never running the job again.
      E1345's disclosure reads curriculum-lengths.json; the attestation audit reads each stream made again in
      memory.
  O-2 The futility check and the first calculation read a hard-linked working copy of the record with the four
      opened files placed (StudyServices.analysis_record); the record itself stays sealed.
  O-5 A ladder verdict decided by neither cap is kept for the same program on the same task (judge_ladder).
  O-6 The attestation audit names each later-training job later|RUN|FAMILY|BLOCK|ARM (line 235), as the audit reads it.
  O-7 A refusal of the planted answers' construction (u87_planted.PlantedError) stops the run for a person.
  O-8 StudyServices.installing_record names the run runN to u87_examples.installing_record (the number matched none).
  O-9 A record the writer refuses (u87_record.RecordRefused) stops the run for a person, never as a traceback.

Version 1.3 (decisions E1353 (2), E1359 (5) and E1361):
  The seed step and the attestation audit run inside the pinned image on a rented pod, each as a stage job of its own
  (u87_stage_job.py; kind 'stage' in the runner and the meter): the author's machine reads the registry and block H
  and takes his confirmation as before, then the pod makes and checks every generated file with the image's
  interpreter and tokenizers library, and the files come back by SHA-256 into the seed folder; the audit's pod makes
  each stream again from the seed commitment. A stage job trains and reads nothing, so it has no charge line
  (RECORD_LAYOUT's journal has none for it): its time-based worst case is reserved apart, refused where a recorded
  rate shows the GBP cap would be crossed, and its metered time is printed beside the journal (u87_spend). Before
  the pre-flight records the day's prices, the seed job is priced at the card's price line 246 registers. A stage
  job's outcome "refused" (an input or a stream that is not the one named) or "stopped" (a fifth failing derivation)
  is deterministic and never run again; three failed attempts stop the run for a person (a code fault before the
  seed commitment is a dated repair, line 291). POD_CODE_FILES lists every file a pod's job loads, and
  pod_code_inputs builds Config.code_inputs from it. StudyServices.stage_venue 'here' keeps the in-process route
  for the dry run's made-up tokenisers only.

Version 1.7 (decision E1505; the internal code review's findings F1 to F3 of 23 December
2026; lines 184, 188, 210, 250 and 278):
  The environment image is a published one, pinned by its digest, and the locked libraries are installed once, by the
  run's first pod, into a versioned folder on the network volume (u87_env_install, through StudyServices.
  install_environment); the journal keeps the folder and its receipt's SHA-256 (orch-environment). Every other job names
  them, its pod checks them before the job starts, and no job but the install installs the study's libraries. Where a
  pod refuses the folder (orch-environment-refused) the refusal is a failed attempt of its job, the environment step
  runs again in place (every byte of the folder that stands is read, and where it does not pass another is made beside
  it), and the job is tried again within line 256's three attempts; the command stops for a person only where the
  install itself refuses, fails three times, or the run config names another environment than the study began with.
  probe, a command of its own, is the pod probe's paid part: the environment; one pod of the primary card, printing how
  long a job takes to start its own work, before any training job is paid for, and showing that the 8-bit optimiser
  runs there on a row of ones; the code's own tests, rehearsed where step 4 will run them, so that a test that fails
  only there is found before the addendum is deposited; and last the same start-up on the fallback card, which the
  volume's data centre may not have. It trains and reads no model, since nothing of the study may before the addendum
  and the lab folder stand (lines 39 and 407): the ten tests that make a tiny one and the faults F12 and F14, whose
  files come from the training command, are left out there by name and run in step 4 alone, and the probe's test pod is
  given no library that could load one. It carries no registered step: run makes step 4 again, whole, after step 3. Its
  pods and the environment's are stage jobs, reserved and counted against the GBP cap as every other is (u87_spend, B6).
  The tests' pod names what it leaves out and what failed, and plants the four pod-file faults (u87_stage_job 1.3).
  The install, the start-ups and the tests are named by what their pods are given (named_by_content), so that what a
  person has mended runs, a dated repair (line 291) among it, where before the first answer stood; and where one of them
  has stopped the command for a person, the next start runs it afresh. So does every other stage job after a third failed
  attempt, at whatever point of the study it failed: the seed step, the audit, the judging and the counting, the checks
  after each run, the futility check and the first calculation. None of them trains or reads a model, doing one again
  changes no value, and line 256 counts the jobs of a run that do; a refusal of one stays a stop. A record is written
  once, so the command given again goes on from the one that stands, and a run that has ended administratively incomplete
  has its end recorded only when the first calculation on its record has been made or refused (E1562). Until the study
  begins, a run config that names another image, lock or network volume has the environment installed anew, since the
  probe is there to show whether they serve; after it, a person looks. A failed attempt prints its reason and where its
  files are, and failed tests where their own reports are.
  F1: this file puts its own folder on the path, as its neighbours do, so that python3 -I finds them; run as a program,
  it is also the module the binding imports, so the binding's refusals and this file's are the same classes, and a
  refusal is one line, never a traceback.

Version 1.6 (decision E1380; the internal code review's third read B, V1; lines 196 and 282): each research
  installation's development-split pod is charged to that installation's research| unit, so line 196's USD 5 covers
  it. The unit opens with the split pod's worst case inside its own (StudyServices.develop's unit_worst, on the pod
  route), the split stage job names the unit (JobPlan.research_unit, through the runner to
  SpendMeter.reserve_stage_job), and its metered shadow is charged to the unit and counted in what the researcher has
  left (u87_spend). An answer list the installer did not count is counted under the installation that is
  being recorded. The dry run ('here') counts in this process and is unchanged.

Version 1.5 (decision E1377; the internal code review's re-read at 2af0d12f, the four blocking items of slice B):
  (1) B3's open part (line 188): the development split's answers are counted inside the pinned image as every other
     count is: the floor's in one split stage job (u87_stage_job split, 'split-floor'), and each research
     installation's two arms in one split stage job after the installation (StudyServices._pod_counted), which the
     harness's scorer then reads; counter B checks the image's Unicode Character Database.
  (3) N3 (line 358): a missing LITERATURE-RECORD.json, or a name OSF does not serve, is a wait for the author (kind
     literature), never a no; no is recorded only from OSF's answer on the file's versions.
  (4) N1 (line 350): once a count has been shown (record-count-shown), a failed check is line 350's deviation,
     reported (route 'deviation', listed in deviation-events.json), and the run goes on; never a hold.
  (5) N2 (lines 293, 350): a futility record sealed afresh after a repair that followed the second run's checks may
     say the second run would not proceed; the run goes on to its record and the first calculation, named that seal,
     reads the study as stopped by futility after the repair (u87_analysis 1.0.7), never a refusal.

Version 1.4 (decisions E1362, E1366 and E1367; the internal code review's read B, items B1 to B8):
  B1 (lines 337, 358) Services.literature_engaged(before) reads the dated transparent-changes record: the author's
     LITERATURE-RECORD.json names its OSF file by identifier, name and SHA-256, and StudyServices reads OSF without a
     key, P15's literature engaged only where a version at that SHA-256 was uploaded before this unit's first
     training job (the earliest job-start of kind training in the journal, the memory probe's). A fetch that fails
     waits (the record stage starts again); unit/literature.json records the answer.
  B2 (line 350) the checks' route is u87_planted.route's own word, matched exactly (ROUTE_PROCEED, ROUTE_HOLD,
     ROUTE_NOT_EVALUABLE), with repair_to_follow taken from the run's state: true until the author records that no
     repair follows the last hold (record-no-repair), so a failure holds for a dated repair and only a counter that
     still fails, with no repair to follow, ends NOT EVALUABLE.
  B3 (lines 184, 188) the planting and the counters, the ladder verdicts of the calibration and the floor, and the
     frozen analysis (the futility check and the first calculation, each of which checks the record against its own
     interpreter) run inside the pinned image on a pod through u87_stage_job (stages checks, judge, analysis), with
     the edit applier's own tests run first on the checks pod (E1367 (1), (2)); their time is a provider charge,
     reserved and counted against the GBP cap (u87_spend, B6) and printed on its own line beside the journal
     (stage-charges.json, E1362 (1)). The record is written on the author's machine, whose writer reads no Unicode
     property, with the Unicode version the image's interpreter reported (record_unicode_version), checked against
     u87_image_lock.json's python block.
  B4 (line 194) each calibration unit opens with a worst case of nought, so each calibration job reserves its own
     time-based worst case only while in flight and holds its metered shadow once it has completed (u87_spend._held).
  B5 (line 295) the author's top-ups are recorded once each, from his top-up files, at every start after the
     pre-flight (_record_topups).
  B7 (line 350) a planting is counted only from repairs recorded after the first instrument checks.
  B8 (line 350) a repair after the second run's checks makes the first run's checks and calls run again with the
     repaired code, and its futility record is written and sealed afresh (orch-futility-resealed).
  Minors: M2 the providers' own bills in journal.json; M3 an attestation the author declines is NOT EVALUABLE; M4 only
     the run that ended early is administratively incomplete, and the first calculation runs on that record; M7 holds
     and repairs written to deviation-events.json beside the record; M8 a property failure at the draws is a
     registered stop (line 222), a refusal of the draws or the harness stops for a person.
  Readings changed to the registered reading: U3 (a stage job before the pre-flight is priced at the author's
     pre-flight readings where they stand, line 246), U4 (a third failure in the development phase ends it, line
     196), U5 (storage charged for each further month or part, line 282), U8 (set files written whole and checked
     against their drawn SHA-256 before upload).

Version 1.2 (decision E1359 (3)):
  The Config option allow_moved_derivation is removed for good. A seed step that moved past counter 0 (line 222)
  ends the unit NOT EVALUABLE by a registered stop before the commitment is deposited or anything is trained,
  because the record writes no counter and the second program (line 417) cannot read a moved seed.
"""
from __future__ import annotations

import concurrent.futures
import dataclasses
import gzip
import hashlib
import json
import os
import re
import shlex
import shutil
import sys
import threading
import traceback
from fractions import Fraction
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import u87_analysis as A                                                                    # noqa: E402
import u87_calibrate as CAL                                                                 # noqa: E402
import u87_deposit as DEP                                                                   # noqa: E402
import u87_money as money                                                                   # noqa: E402
import u87_record as REC                                                                    # noqa: E402
from u87_journal import Journal, JournalError, utc_stamp                                    # noqa: E402
from u87_provider import ProviderError                                                      # noqa: E402
from u87_retention import CheckpointLedger                                                  # noqa: E402
from u87_runner import (ENVIRONMENT_REFUSED, Environment, InputFile, Interrupted, JobLimits, JobRefused,  # noqa: E402
                        JobResult, JobSpec, RemoteRunner, RunnerStop, TerminationUnconfirmed,
                        install_signal_handlers, settle_result)
from u87_spend import BalanceWait, CapRefusal, MeterError, NeedDayRate, SpendMeter          # noqa: E402

ORCH_VERSION = 'u87-orchestrate 1.7'
FAMILIES = ('llama', 'gemma')
ARMS = ('external', 'baseline')
RUNS = (1, 2)
FAILURE_LIMIT = 3                                  # line 256: "A job that fails a third time ends its run"
BATTERY_CAP = 512                                  # line 190
DEV_CAP = CAL.CAP                                  # line 184: the development ladder at 2,048
PATH_BUDGET, INSTALL_BUDGET, LATER_BUDGET = 2_000_000, 1_000_000, 1_000_000   # lines 194, 202 to 204
PROBE_SEED = 87                                    # the probe's synthetic tokens (J5); no registered seed is used
EXIT_DONE, EXIT_REFUSED, EXIT_WAITING, EXIT_STOPPED, EXIT_INCOMPLETE, EXIT_PERSON = 0, 2, 10, 20, 30, 40
STAGES = ('environment', 'tests', 'seed', 'preflight', 'calibration', 'projection-1', 'development', 'draws', 'floor',
          'projection-2', 'attestation', 'run1', 'checks1', 'futility', 'run2', 'checks2', 'record')
NOT_EVALUABLE, INCONCLUSIVE = 'NOT EVALUABLE', 'INCONCLUSIVE'
CURRICULUM_MISMATCH = 'curriculum mismatch'        # u87_draw regenerate's FAILED.json kind (E1353 (2))
STAGE = 'stage'                                    # a stage job's kind (u87_runner.STAGE)
LIBRARY_STAGES = ('start-up', 'tests', 'seed', 'audit')     # the others need the standard library alone
LADDER_FILE_BYTES = 5_700_000                      # about a ladder's file, as each ladder reading is sent it (a test)
SETTING_UP = ('environment', 'start-up', 'rehearsal', 'tests')     # stage jobs that make nothing of the study
# Line 246: "one RTX A5000 of 24 GB a job, at USD 0.27 an hour", "Secure Cloud A40 of 48 GB, at USD 0.59 an hour".
# The registered prices price a stage job before the pre-flight has recorded the day's; every other job reads
# the day's prices from the journal.
REGISTERED_CARD_PRICES = {CAL.PRIMARY_CARD: '0.27', CAL.FALLBACK_CARD: '0.59'}
# Every file a pod's job loads (E1359 (5)): the wrapper and the pod's first process; the training, reading and
# fetch commands with every module they import; u87_draw's regenerate and the stage jobs with theirs; Unit 83's
# generator in p21/ with its registration's manifest (line 221); and the two model manifests. Computed from the
# modules' own import statements (the closure of u87_pod_job, u87_pid1, u87_train, u87_read, u87_model_fetch,
# u87_draw, u87_audit and u87_stage_job), and checked by the tests against that closure. u87_stage_job's
# checks, judge and analysis stages import u87_planted and u87_analysis (B3). u87_env_install checks the
# environment on every pod, and the training and reading commands read their variables back through it.
POD_CODE_FILES = (
    'u87_pod_job.py', 'u87_pid1.py', 'u87_env_install.py', 'u87_train.py', 'u87_read.py', 'u87_model_fetch.py',
    'u87_sealed.py',
    'u87_manifest_check.py', 'u87_curriculum.py', 'u87_lang.py', 'u87_examples.py', 'u87_audit.py', 'u87_draw.py',
    'u87_controls.py', 'u87_stage_job.py', 'u87_planted.py', 'u87_analysis.py',
    'p21/p21base/__init__.py', 'p21/p21base/common.py', 'p21/p21lane/__init__.py', 'p21/p21lane/departures.py',
    'p21/p21lane/forms.py', 'p21/p21lane/generate.py', 'p21/unit-83-registration_manifest.json',
    'u87_manifest_llama.json', 'u87_manifest_gemma.json')


def pod_code_inputs(code_dir: str) -> Tuple[Tuple[str, str, str], ...]:
    """Config.code_inputs for every file in POD_CODE_FILES: (local path, rel under in/code/, SHA-256), each hashed
    here and checked again on the pod before its job starts (u87_pod_job)."""
    out = []
    for rel in POD_CODE_FILES:
        path = os.path.join(code_dir, *rel.split('/'))
        out.append((path, 'code/' + rel, sha256_file(path)))
    return tuple(out)


# =============================================================================================== outcomes

class Wait(Exception):
    """A wait the registered text provides for: the run exits waiting and the engine starts it again."""

    def __init__(self, why: str, kind: str) -> None:
        Exception.__init__(self, why)
        self.kind = kind


class RegisteredStop(Exception):
    """A stop by a registered rule (calibration, projection, floor, futility, attestation audit)."""

    def __init__(self, why: str, mark: str, rule: str) -> None:
        Exception.__init__(self, why)
        self.mark, self.rule = mark, rule


class AdminIncomplete(Exception):
    """Line 295: a run ended before its registered end, by a cap or a third failure: administratively incomplete and
    NOT EVALUABLE, never a verdict."""

    def __init__(self, why: str, by_cap: bool, cell: Optional[Dict[str, Any]] = None) -> None:
        Exception.__init__(self, why)
        self.by_cap, self.cell = by_cap, cell


class NeedsPerson(Exception):
    """Something the rules do not decide: nothing more runs until a person has looked."""


class StageFailed(NeedsPerson):
    """A stage job's third failed attempt (a lost pod, a crash, a transfer), as against a refusal of its inputs."""


# =============================================================================================== layout, config

@dataclasses.dataclass(frozen=True)
class Layout:
    """The sizes the registered text fixes (lines 184, 190, 198, 260), smaller only in tests (u87_record.Dims)."""
    blocks_per_family: int = 23
    dev_blocks: int = 4
    battery: int = 400
    control: int = 50
    split: int = 1000
    tasks_per_rung: int = 36
    places: int = 299

    @property
    def ladder_tasks(self) -> int:
        return 18 * self.tasks_per_rung

    def sizes(self) -> List[int]:
        return [s for s in CAL.u87_ufit.RUNGS for _ in range(self.tasks_per_rung)]

    def dims(self) -> REC.Dims:
        return REC.Dims(blocks_per_family=self.blocks_per_family, battery=self.battery, control=self.control,
                        tasks_per_rung=self.tasks_per_rung, split=self.split, dev_blocks=self.dev_blocks,
                        places=self.places)


REGISTERED_LAYOUT = Layout()


@dataclasses.dataclass(frozen=True)
class Config:
    unit_dir: str                                  # the unit's folder in the lab (its workspace/ is written here)
    component: str                                 # the unit's OSF component (five characters)
    image: str                                     # the published image every pod is created from, by digest (E1505)
    lock_sha256: str                               # requirements.lock's: the libraries installed on the volume
    remote_root: str                               # the run's folder on the network volume, such as /workspace/u87
    volume_id: str
    volume_mount: str
    data_centre: Optional[str]
    code_inputs: Tuple[Tuple[str, str, str], ...]  # (local path, rel under in/, SHA-256): the frozen code, by hash
    manifests: Mapping[str, Tuple[str, str]]       # family -> (rel of the model manifest among code_inputs, SHA-256)
    eos: Mapping[str, int]                         # each family's end-of-sequence identifier
    storage_gb: str                                # the volume's size, a decimal amount (line 282)
    storage_months: int                            # each month or part from the calibration to the planned end
    provider: str = 'runpod'
    name_prefix: str = 'u87-'
    container_disk_gb: int = 40
    wrapper_rel: str = 'code/u87_pod_job.py'
    remote_python: str = 'python3'
    primary_card: str = CAL.PRIMARY_CARD
    fallback_card: str = CAL.FALLBACK_CARD
    layout: Layout = REGISTERED_LAYOUT
    in_flight: int = 8
    training_seconds: int = 6 * 3600
    reading_seconds: int = 3 * 3600
    probe_seconds: int = 2 * 3600
    stage_seconds: int = 8 * 3600                  # the seed step's and the audit's pod, each at most
    analysis_seconds: int = 24 * 3600              # the frozen analysis's pod (futility, first), at most
    image_platform_digest: str = ''                # the image's own manifest for linux/amd64, which a provider may name
    environment_seconds: int = 90 * 60             # the one install, at most (u87_env_install's parts)
    start_up_seconds: int = 30 * 60                # one card's start-up, for the probe, at most

    @property
    def work(self) -> str:
        return os.path.join(self.unit_dir, 'workspace', 'orchestrate')

    @property
    def record_dir(self) -> str:
        return os.path.join(self.unit_dir, REC.RECORD_REL)

    def base_dir(self, family: str) -> str:
        return '%s/models/%s' % (self.remote_root, family)

    def ckpt_root(self) -> str:
        """Where every checkpoint is written: the runner deletes only under <remote root>/checkpoints."""
        return '%s/checkpoints' % self.remote_root

    def limits(self, kind: str) -> JobLimits:
        return JobLimits(job_seconds={'training': self.training_seconds, 'reading': self.reading_seconds,
                                      'probe': self.probe_seconds, 'stage': self.stage_seconds,
                                      'analysis': self.analysis_seconds, 'environment': self.environment_seconds,
                                      'start-up': self.start_up_seconds}[kind])


# =============================================================================================== the services

class Services(object):
    """What the orchestrator asks of the world beyond its jobs. The engine binding supplies the author's acts
    and the pre-flight's readings; StudyServices below wires the frozen modules; the tests give made-up ones."""

    # The author's acts (line 250): each returns True (yes), False (no) or None (not yet: the run waits).
    def confirm_registry(self, record: Mapping[str, Any]) -> Optional[bool]:
        raise NotImplementedError('the author\'s confirmation of the registry\'s record is the engine\'s to ask')

    def attestation_yes(self, report: Mapping[str, Any]) -> Optional[bool]:
        raise NotImplementedError('the author\'s yes at the attestation is the engine\'s to ask')

    def preflight(self) -> Dict[str, Any]:
        """Line 280: {"ok": bool, "problems": [...], "rate", "source", "source_url", "prices", "balances",
        "api_prices"}. Each key read by its label, each balance, each spend limit, each price on the day."""
        raise NotImplementedError('the pre-flight is the engine\'s, with the author')

    def run_tests(self, rehearsal: bool = False) -> Tuple[bool, str]:
        """Line 278: (passed, a line of counts). rehearsal: the probe's own run of them, before step 4."""
        raise NotImplementedError('the code\'s own tests are run by the engine binding')

    def install_environment(self) -> Dict[str, Any]:
        """Lines 184, 188, 210: the locked libraries installed once on the volume, {"folder", "receipt
        sha256", ...}. The base (made-up services and the dry run, whose fake pods read none) names a made-up one."""
        return {'folder': '/made-up/environment', 'receipt sha256': '0' * 64}

    def pattern_check(self) -> Optional[Tuple[int, int]]:
        """(whole examples made, patterns found in them), for the probe; None where there are no sealed files."""
        return None

    # Reads without a key.
    def day_rate(self, day: str) -> Dict[str, str]:
        raise NotImplementedError

    def addendum(self) -> Dict[str, str]:
        raise NotImplementedError

    def read_registry(self) -> Tuple[Dict[str, Any], bytes]:
        raise NotImplementedError

    def read_block_h(self, addendum_time: str, not_before_height: Optional[int]) -> Dict[str, Any]:
        raise NotImplementedError

    # The frozen modules.
    def seed_step(self, out: str, registry: Mapping[str, Any], raw: bytes, block: Mapping[str, Any],
                  addendum: Mapping[str, str], confirm: Callable[[Any], bool]) -> Dict[str, Any]:
        raise NotImplementedError

    def job_seed(self, label: str) -> int:
        raise NotImplementedError

    def develop(self, ctx: 'Orchestrator') -> Dict[str, Any]:
        """The development phase (line 196): {"frozen": {"file", "sha256", "index"} or None, "cause",
        "research json": research.json.gz's value}."""
        raise NotImplementedError

    def draw_sets(self, recipe_file: str, out: str) -> Dict[str, Dict[str, Any]]:
        """Every block's sham set and installing examples (lines 222, 231, 232): {label: {"path", "sha256",
        "summary"}} for examples|... and sham|... of dev, run1 and run2."""
        raise NotImplementedError

    def installing_record(self, run: int, sets: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
        raise NotImplementedError

    def attestation_audit(self, out: str) -> Dict[str, Any]:
        """Line 252: {"passed": bool, "report": path, "report sha256": hex}."""
        raise NotImplementedError

    def judge_ladder(self, answers: Sequence[Mapping[str, Any]], rows: Sequence[Mapping[str, Any]],
                     cap: int) -> Dict[str, Any]:
        """Line 184: {"passes": one character a task, "listed": [...], "cut by rung": [...]}."""
        raise NotImplementedError

    def split_calls(self, items: Sequence[Mapping[str, Any]],
                    answers: Sequence[Optional[Mapping[str, Any]]]) -> List[List[int]]:
        """Each development-split answer's two counters' calls, [a, b] (line 198: assigned from the stored answers by
        the counting specification's rules)."""
        raise NotImplementedError

    def split_calls_many(self, name: str, groups: Sequence[Tuple[Sequence[Mapping[str, Any]],
                                                                  Sequence[Optional[Mapping[str, Any]]]]],
                         research_unit: Optional[str] = None) -> List[List[List[int]]]:
        """Several development-split readings counted together (E1377 (1)): one split stage job inside the
        pinned image in StudyServices, named name, charged to research_unit where one is named (line 196);
        here each group through split_calls."""
        return [self.split_calls(items, answers) for items, answers in groups]

    def instrument_checks(self, run: int, run_data: Mapping[str, Any], plantings: int) -> Dict[str, Any]:
        """Lines 344 to 350 for one run: {"route", "calls": {system: [[a, b] for each answer]}, "planted rows",
        "replaced", "report"}."""
        raise NotImplementedError

    def futility(self, record_dir: str) -> Dict[str, Any]:
        """Line 293: {"proceeds": bool, "sha256": hex} from the frozen analysis on a record of run 1 alone."""
        raise NotImplementedError

    def first_calculation(self, record_dir: str, out: str) -> Dict[str, Any]:
        """The frozen analysis's first-calculation files ({name: value}) for u87_record.add_files."""
        raise NotImplementedError

    def report(self, record_dir: str) -> Optional[str]:
        return None

    def literature_engaged(self, before_utc: Optional[str]) -> bool:
        """Lines 337, 358 (B1): whether P15's literature is engaged in the theory registration's transparent-changes
        record, dated by its OSF upload, before this unit's first training job (before_utc, the journal's time of its
        start). The base answers no: a record must be read, never assumed. Raise Wait where it cannot be read now."""
        return False

    def judge_ladders(self, name: str, groups: Sequence[Tuple[Sequence[Mapping[str, Any]], Sequence[Mapping[str, Any]],
                                                              int]]) -> List[Dict[str, Any]]:
        """Several ladder readings judged together (B3): one stage job on the pod in StudyServices, named
        name; here each group through judge_ladder."""
        return [self.judge_ladder(a, r, c) for a, r, c in groups]

    def topups(self) -> List[Dict[str, str]]:
        """B5 (line 295): the author's top-ups, each {"name", "sha256", "provider", "usd", "utc"}."""
        return []

    def touched_blocks(self, run: int) -> Optional[List[List[Any]]]:
        """Line 370: the blocks a deviation touched in a run, [[family, block], ...], for the
        rule with them left out whole; None where none is recorded."""
        return None

    def record_unicode_version(self) -> str:
        """Line 188: the Unicode Character Database version the record prints, the pinned interpreter's. The base
        (made-up services and the dry run, which judge in this process) gives this interpreter's."""
        import unicodedata
        return unicodedata.unidata_version


# =============================================================================================== helpers

def _write_json(path: str, value: Any) -> str:
    data = (json.dumps(value, sort_keys=True, indent=1, ensure_ascii=True) + '\n').encode('ascii')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + '.tmp'
    with open(tmp, 'wb') as f:
        f.write(data)
    os.replace(tmp, path)
    return hashlib.sha256(data).hexdigest()


def _read_json(path: str) -> Any:
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def _read_jsonl(path: str) -> List[Any]:
    out = []
    opener = gzip.open if path.endswith('.gz') else open
    with opener(path, 'rt', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
    return out


def _write_lines(path: str, rows: Iterable[Mapping[str, Any]]) -> str:
    data = ''.join(json.dumps(r, sort_keys=True, separators=(',', ':'), ensure_ascii=True) + '\n' for r in rows)
    raw = data.encode('ascii')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.exists(path):
        with open(path, 'rb') as f:
            if f.read() != raw:
                raise NeedsPerson('%s exists with other bytes; a generated file is never edited' % path)
        return hashlib.sha256(raw).hexdigest()
    with open(path, 'wb') as f:
        f.write(raw)
    return hashlib.sha256(raw).hexdigest()


def sha256_file(path: str) -> str:
    return DEP.sha256_file(path)


def _write_whole(path: str, raw: bytes, sha256: str) -> None:
    """U8: a generated file written whole through a partial name, and a file already there checked
    against the SHA-256 it was drawn with, so that a file cut by a crash is never trained on under its own hash."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.exists(path):
        if sha256_file(path) != sha256:
            raise NeedsPerson('%s is not the file drawn (SHA-256 %s...); a generated file is never edited'
                              % (path, sha256[:16]))
        return
    part = path + '.partial'
    with open(part, 'wb') as fh:
        fh.write(raw)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(part, path)


def _utc_seconds(text: str) -> float:
    """A UTC time as OSF and the journal write it (seconds, with or without a fraction and Z or +00:00), as seconds."""
    import calendar
    m = re.match(r'^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2}):(\d{2})(\.\d+)?(Z|\+00:00)?$', text.strip())
    if not m:
        raise ValueError('%r is not a UTC time' % text[:40])
    whole = calendar.timegm(tuple(int(m.group(i)) for i in range(1, 7)) + (0, 0, 0))
    return whole + (float(m.group(7)) if m.group(7) else 0.0)


def run_name(run: Any) -> str:
    return run if isinstance(run, str) else 'run%d' % run


def block_label(run: Any, family: str, n: int) -> str:
    return '%s|%s|block%02d' % (run_name(run), family, n)


def system_label(run: int, family: str, n: int, arm: str, cp: str) -> str:
    """Lines 235, 237; RECORD_LAYOUT's labels."""
    if arm == 'reference':
        return 'path|run%d|%s|block%02d|ip' % (run, family, n)
    return 'install|run%d|%s|block%02d|%s|%s' % (run, family, n, arm, cp)


def job_id_of(label: str) -> str:
    """The runner's job id (30 characters at most): the label's hash, never reused for another label."""
    return 'u' + hashlib.sha256(label.encode('ascii')).hexdigest()[:20]


def named_by_content(base: str, doc: Mapping[str, Any], files: Sequence[Tuple[str, str]],
                     code_inputs: Sequence[Tuple[str, str, str]]) -> str:
    """A stage job's name made from everything its pod is given, its inputs record, the files sent and the
    pod's own code, so that where a person has mended any of them the job is a new one. A completed job never runs
    again, so without this a mended installer, start-up or test would be answered by its old result."""
    parts = [json.dumps(doc, sort_keys=True)] + sorted('%s %s' % (rel, sha256_file(path)) for path, rel in files) + \
        sorted('%s %s' % (rel, sha) for _path, rel, sha in code_inputs)
    return '%s-%s' % (base, hashlib.sha256('\n'.join(parts).encode('utf-8')).hexdigest()[:12])


def answers_from(out_dir: str) -> List[Dict[str, Any]]:
    """A reading's answers in the record's answer form, in the items' order (u87_read's answers.jsonl)."""
    rows = _read_jsonl(os.path.join(out_dir, 'answers.jsonl'))
    out = []
    for i, r in enumerate(rows):
        if r.get('position') != i:
            raise NeedsPerson('a reading\'s answers are not in the items\' order')
        out.append({k: r[k] for k in ('text', 'finish reason', 'count', 'end-of-sequence flag',
                                      'token identifiers')})
    return out


class OrchMeter(SpendMeter):
    """The run's spending journal, with one addition used by J5 alone: before the cards are recorded (they are chosen
    by the memory probes), a probe job reserves on the card the orchestrator names, through reserve_job's own card
    argument. Every rule of u87_spend stands unchanged."""

    def __init__(self, *a: Any, **k: Any) -> None:
        self.probe_cards: Dict[str, str] = {}
        SpendMeter.__init__(self, *a, **k)

    def reserve_job(self, unit: str, job_label: str, kind: str, family: str, provider: str, tokens_worst: int,
                    attempt: int = 1, seconds_worst: Optional[int] = None, card: Optional[str] = None) -> str:
        if card is None and unit.endswith('|memory') and family in self.probe_cards:
            card = self.probe_cards[family]
        return SpendMeter.reserve_job(self, unit, job_label, kind, family, provider, tokens_worst, attempt,
                                      seconds_worst, card)


@dataclasses.dataclass
class JobPlan:
    label: str                                     # the job's charge label (RECORD_LAYOUT's journal labels)
    unit: str                                      # its block or unit in the spending journal
    kind: str                                      # training or reading (the memory probe is a training job)
    family: str
    tokens_worst: int                              # billed tokens, or answers times their cap
    command: Tuple[str, ...]
    inputs: Tuple[Tuple[str, str], ...] = ()       # (local path, rel under in/), hashed here
    limits_kind: str = 'training'
    secret_env_names: Tuple[str, ...] = ()
    planned_tokens: Optional[int] = None           # a training job's billed tokens, checked against its count
    card: Optional[str] = None
    research_unit: Optional[str] = None            # V1: a stage job charged to this research| unit
    libraries: bool = True                         # whether its processes load the locked libraries


# =============================================================================================== the orchestrator

class Orchestrator(object):

    def __init__(self, config: Config, journal: Journal, meter: SpendMeter, runner: RemoteRunner,
                 services: Services, depositor: Optional[DEP.Depositor] = None,
                 print_line: Callable[[str], None] = print) -> None:
        self.c, self.j, self.meter, self.runner, self.s = config, journal, meter, runner, services
        self.p = print_line
        self.L = config.layout
        self.lock = threading.RLock()
        os.makedirs(config.work, exist_ok=True)
        self.jobs_dir = os.path.join(config.work, 'jobs')
        os.makedirs(self.jobs_dir, exist_ok=True)
        self.dep = depositor or DEP.Depositor(journal, os.path.join(config.work, 'outbox'), config.component,
                                              lambda: utc_stamp()[:10])
        self.ledger = CheckpointLedger(journal, config.ckpt_root())
        if callable(getattr(services, 'attach', None)):
            services.attach(self)
        self._code: Optional[Tuple[InputFile, ...]] = None
        self._claimed: set = set()
        self._environment_lock = threading.RLock()     # one job makes the environment; the others wait for it
        self._environment_stop: Optional[BaseException] = None
        self.seed: Dict[str, Any] = {}
        self.j.append('orch-open', version=ORCH_VERSION, layout=dataclasses.asdict(self.L), pid=os.getpid())
        self._reconcile()

    # ------------------------------------------------------------------ the journal as state

    def _events(self, name: str) -> List[Dict[str, Any]]:
        return [r for r in self.j.records() if r.get('event') == name]

    def stage_done(self, stage: str) -> Optional[Dict[str, Any]]:
        for r in self._events('orch-stage'):
            if r['stage'] == stage and r['state'] == 'done':
                return r
        return None

    def _done(self, stage: str, **result: Any) -> Dict[str, Any]:
        self.p('stage %s: done' % stage)
        return self.j.append('orch-stage', stage=stage, state='done', **result)

    def final_stop(self) -> Optional[Dict[str, Any]]:
        stops = self._events('orch-stop')
        return stops[-1] if stops else None

    # ------------------------------------------------------------------ the command

    def run(self) -> int:
        """Steps 4 to 13 (line 289). Returns the exit status; STATUS.json says why."""
        return self._carry(self._registered_steps, 'done', 'the record is written and checked; the engine seals it '
                           '(steps 5.0 to 5.4)')

    def probe(self) -> int:
        """E1505: the pod probe's paid part, which the author starts before run. The
        environment is installed, where it is not yet; one pod of each card shows how long a job takes to start its own
        work, before any training job is paid for, and that the 8-bit optimiser runs on it; and the code's own tests are
        rehearsed on a pod, all but the ten that train or read a tiny model. It carries no registered step."""
        return self._carry(self._probe_steps, 'probed', 'the environment stands on the volume, a job\'s start-up is '
                           'printed above for each card and the code\'s own tests pass there, but for the ten that '
                           'train or read a tiny model, which step 4 runs; the probe carries no registered step')

    def _probe_steps(self) -> None:
        self._pattern_check()                         # first: nothing is rented where the generator's text holds one
        self._stage_environment()
        self._start_up(self.c.primary_card)
        ok, detail = self.s.run_tests(rehearsal=True)
        self.p(detail)
        if not ok:
            raise NeedsPerson('the code\'s own tests do not pass on the pod: %s' % detail[:300])
        self._start_up(self.c.fallback_card)          # last: the volume's data centre may have none (u87_pod_probe)

    def _pattern_check(self) -> None:
        """Lines 222 and 252, before anything is rented: two numbers, and never a pattern or a text."""
        got = self.s.pattern_check()
        if got is None:
            return
        examples, hits = got
        self.j.append('orch-pattern-check', examples=examples, hits=hits)
        self.p('%d whole examples made by the generator and read for both specifications\' patterns: %d hits'
               % (examples, hits))
        if hits:
            raise NeedsPerson('the generator\'s own text holds a pattern of a specification (%d hits in %d examples): '
                              'every example would be drawn again until none is left (line 222)' % (hits, examples))

    def _registered_steps(self) -> None:
        self._stage_environment()
        self._stage_tests()
        self._stage_seed()
        self._stage_preflight()
        self._record_topups()
        self._stage_calibration()
        self._stage_projection('projection-1', 'the calibration')
        self._stage_development()
        self._stage_draws()
        self._stage_floor()
        self._stage_projection('projection-2', 'the development floor')
        self._stage_attestation()
        self._stage_run(1)
        self._stage_checks(1)
        proceeds = self._stage_futility()
        if proceeds:
            self._stage_run(2)
            self._stage_checks(2)
        self._stage_record((1, 2) if proceeds else (1,))

    def _carry(self, steps: Callable[[], None], state: str, why: str) -> int:
        """A command's steps, each way they can end written to STATUS.json with its exit status."""
        prior = self.final_stop()
        if prior is not None:
            return self._status(prior['exit'], prior['state'], prior['why'], prior.get('mark'))
        ended = self._events('orch-incomplete')
        try:
            if ended:                                  # its run ended early: its record's analysis alone is left
                self._record_topups()                  # a balance that did not cover it may do so now
                raise AdminIncomplete(ended[-1]['why'], ended[-1]['by_cap'], ended[-1]['cell'])
            steps()
        except DEP.DepositWait as e:
            self.j.append('orch-wait', kind='deposit', why=str(e)[:500])
            return self._status(EXIT_WAITING, 'waiting', str(e), None, kind='deposit', packet=e.packet)
        except Wait as e:
            return self._waiting(e)
        except RegisteredStop as e:
            return self._stop(EXIT_STOPPED, 'stopped by a registered rule', str(e), e.mark, rule=e.rule)
        except AdminIncomplete as e:
            try:
                self._incomplete(e)
            except Wait as wait:
                return self._waiting(wait)
            except (StageFailed, MeterError, RunnerStop) as left:
                return self._for_a_person(left)
            return self._stop(EXIT_INCOMPLETE, 'administratively incomplete', str(e), NOT_EVALUABLE,
                              rule='line 295' if e.by_cap else 'line 256')
        except (NeedsPerson, TerminationUnconfirmed, MeterError, RunnerStop, REC.RecordRefused) as e:
            # a record the writer refuses is a fault for a person, never a traceback
            return self._for_a_person(e)
        return self._status(EXIT_DONE, state, why, None)

    def _waiting(self, e: Wait) -> int:
        self.j.append('orch-wait', kind=e.kind, why=str(e)[:500])
        return self._status(EXIT_WAITING, 'waiting', str(e), None, kind=e.kind)

    def _for_a_person(self, e: BaseException) -> int:
        if isinstance(e, Interrupted):
            e = Interrupted('%s; every machine this command had rented has been ended, and the same command goes on '
                            'from here' % e)
        self.j.append('orch-needs-person', why='%s: %s' % (type(e).__name__, str(e)[:500]))
        return self._status(EXIT_PERSON, 'needs a person', '%s: %s' % (type(e).__name__, e), None)

    def _status(self, code: int, state: str, why: str, mark: Optional[str], **extra: Any) -> int:
        _write_json(os.path.join(self.c.work, 'STATUS.json'),
                    dict(state=state, exit=code, why=why, mark=mark, time=utc_stamp(), **extra))
        self.p('%s: %s' % (state, why))
        return code

    def _stop(self, code: int, state: str, why: str, mark: str, rule: str) -> int:
        self.j.append('orch-stop', exit=code, state=state, why=why[:500], mark=mark, rule=rule)
        _write_json(os.path.join(self.c.work, 'STOP.json'),
                    {'state': state, 'why': why, 'mark': mark, 'rule': rule, 'time': utc_stamp()})
        return self._status(code, state, why, mark)

    def _incomplete(self, e: AdminIncomplete) -> None:
        """The run that was in progress ends administratively incomplete (line 295); its record is written where a
        run exists (J8), with meta.json and deviation.json saying so. Where the first calculation on that record is
        neither made nor refused, what stopped it leaves here before the unit's end is recorded: three lost machines
        (StageFailed), a wait for a card or a top-up (Wait), a stop or a machine whose end is not confirmed
        (RunnerStop), a fault in the spending record (MeterError). The command then ends with that exit, and given again
        it comes straight back, to that calculation alone (_carry)."""
        if not self._events('orch-incomplete'):
            self.j.append('orch-incomplete', why=str(e)[:500], by_cap=e.by_cap, cell=e.cell)
        started = sorted(set(b['run'] for b in self._events('orch-block-begin')))
        if not started:
            return
        # M4 (line 295): only the run that ended early is administratively incomplete; a run that ended whole keeps
        # its figures. The run that ended early is the one named by the event's cell, else the last begun.
        ended_early = (e.cell or {}).get('run') or max(started)
        try:
            if self._record_that_stands() is None:
                if not self.seed:
                    self._stage_seed()                 # drawn before, and read again: the command came straight here
                self._write_record(tuple(sorted(started)), incomplete_run=ended_early)
        except (REC.RecordRefused, NeedsPerson, OSError, KeyError) as err:
            self.j.append('orch-needs-person', why='the incomplete run\'s record could not be written: %s'
                          % str(err)[:400])
            return
        # M4: the first calculation on that record, where it can be had; a refusal or a cap is noted for a person and
        # never changes the mark (NOT EVALUABLE, line 295).
        try:
            first = self.s.first_calculation(self.c.record_dir, os.path.join(self.c.work, 'first-calculation'))
            self._add_first(first)
        except (StageFailed, Wait, MeterError, RunnerStop):
            raise
        except Exception as err:                    # noqa: BLE001 (any failure here is a note, never a traceback)
            self.j.append('orch-needs-person', why='the first calculation on the incomplete record could not be '
                          'made: %s: %s' % (type(err).__name__, str(err)[:300]))

    # ------------------------------------------------------------------ the environment

    def study_begun(self) -> bool:
        """Whether any pod has been started to make, train, read or count anything of the study: every job but the
        installs, the start-ups and the tests."""
        return any(not r['unit'].startswith(tuple('stage|' + s for s in SETTING_UP)) for r in self._events('job-start'))

    def environment(self) -> Optional[Environment]:
        """The environment the journal last recorded, or None where there is none, where a pod has refused it since, or
        where the run config now names another image, lock or network volume than it was made with and the study has not
        begun: the probe is there to show whether they serve, so one changed on its word is installed anew. Once the
        study has begun such a change stops for a person (line 184: one environment, in which both calculations
        judge). A refusal names the receipt it refused, so that a pod that started on an earlier folder says nothing
        of the one made since."""
        last, refused = None, False
        for r in self.j.records():
            if r.get('event') == 'orch-environment':
                last, refused = r, False
            elif r.get('event') == 'orch-environment-refused' and last is not None:
                refused = refused or r['receipt_sha256'] == last['receipt_sha256']
        if last is None:
            return None
        if (last['image'].rpartition('@')[2], last['lock_sha256'], last['volume']) != (
                self.c.image.rpartition('@')[2], self.c.lock_sha256, self.c.volume_id):
            if self.study_begun():
                raise NeedsPerson('the run config names another image, lock or network volume than the study began '
                                  'with; a person looks')
            return None
        if refused:
            return None
        return Environment(folder=last['folder'], receipt_sha256=last['receipt_sha256'],
                           lock_sha256=last['lock_sha256'])

    def _stage_environment(self) -> Environment:
        """Lines 184, 188, 210 (E1505): the locked libraries installed once, by the run's first pod,
        into a versioned folder on the network volume. After a pod has refused the folder it is asked for again: the
        installer then reads every byte of the folder that stands and, where it does not pass, makes another beside
        it. Returns the environment that stands, or the one just made: a refusal of the same folder by a pod that
        started before may reach the journal at this moment, and it is for the next job to act on."""
        stands = self.environment()
        if stands is not None:
            return stands
        made = self.s.install_environment()
        self.j.append('orch-environment', folder=made['folder'], receipt_sha256=made['receipt sha256'],
                      image=self.c.image, lock_sha256=self.c.lock_sha256, volume=self.c.volume_id, record=made)
        self.p('the environment stands at %s (receipt SHA-256 %s)' % (made['folder'], made['receipt sha256']))
        return Environment(folder=made['folder'], receipt_sha256=made['receipt sha256'], lock_sha256=self.c.lock_sha256)

    def _environment_now(self) -> Environment:
        """The environment for the job about to start. Where a pod has refused the one that stood, the environment step
        runs again here, in place, once, however many jobs are in flight: the others wait for it and use what it made.
        Where it cannot be made, every one of them stops with the same words, and none tries again in this command."""
        with self._environment_lock:
            if self._environment_stop is not None:
                raise self._environment_stop
            try:
                return self._stage_environment()
            except BaseException as e:
                self._environment_stop = e
                raise

    def _start_up(self, card: str) -> None:
        """One pod of a card, for the probe: how long after its pod is asked for a job starts its own work, in its
        three parts, printed and kept in the journal; and one step of the 8-bit optimiser there (u87_stage_job
        optimiser_step), outside that time. Line 282 counts start-up in every throughput. A ladder reading is sent the
        ladder's file as well, while its pod is already paid for, so this pod is sent a file of that size too, last,
        and the time it took is kept apart and printed on a line of its own."""
        env = self.environment()                      # named by its receipt, so another install is measured anew
        doc = {'schema': 'u87-stage-inputs/1', 'stage': 'start-up', 'card': card,
               'environment': env.receipt_sha256 if env else None}
        ladder, ladder_rel = os.path.join(self.c.work, 'ladder-size.bin'), 'data/ladder-size.bin'
        noughts = b'0' * LADDER_FILE_BYTES            # an upload is not packed, so its time rests on the size alone
        _write_whole(ladder, noughts, hashlib.sha256(noughts).hexdigest())
        files = [(ladder, ladder_rel)]
        name = named_by_content('start-up-%s' % card.split()[-1].lower(), doc, files, self.c.code_inputs)
        res = self.stage_job('start-up', doc, files, 'none', name=name, limits_kind='start-up', card=card, again=True)
        key = res['record']['job_key']
        mine = [r for r in self.j.records() if r.get('job_key') == key]
        at = {r['event']: r['utc_ns'] for r in mine if r['event'] in ('instance-create-request', 'job-launched')}
        sent = [r for r in mine if r['event'] == 'input-uploaded']       # one after another, in the inputs' order
        i = [r['path'] for r in sent].index(ladder_rel)
        upload = round((sent[i]['utc_ns'] - sent[i - 1]['utc_ns']) / 1e9, 1)
        pod = round((at['job-launched'] - at['instance-create-request']) / 1e9 - upload, 1)
        check = _read_json(os.path.join(os.path.dirname(res['out']), 'state', 'DONE'))['environment']['seconds']
        load = res['stage']['start up']['seconds']
        self.j.append('orch-start-up', card=card, pod_seconds=pod, check_seconds=check, load_seconds=load,
                      ladder_upload_seconds=upload, ladder_upload_bytes=LADDER_FILE_BYTES,
                      parts=res['stage']['start up'])
        self.p('%s: a job starts its own work %.0f seconds after its pod is asked for: %.0f until the pod runs and '
               'holds the code, %.0f to check the environment, %.0f to load the libraries and reach the card. The '
               '8-bit optimiser runs on it' % (card, pod + check + load, pod, check, load))
        self.p('%s: a ladder reading is also sent the ladder\'s file, %.1f MB, which took %.0f seconds more: %.0f in '
               'all' % (card, LADDER_FILE_BYTES / 1e6, upload, pod + check + load + upload))

    # ------------------------------------------------------------------ step 4: the code's tests

    def _stage_tests(self) -> None:
        if self.stage_done('tests'):
            return
        ok, detail = self.s.run_tests()
        self.p(detail)
        if not ok:
            raise NeedsPerson('the code\'s own tests failed (line 278); a dated repair file before the seed '
                              'commitment (line 291): %s' % detail[:300])
        self._done('tests', detail=detail[:300])

    # ------------------------------------------------------------------ step 5: the seed step

    def _stage_seed(self) -> None:
        done = self.stage_done('seed')
        if done:
            self.seed = self._load_seed(done['seed_dir'])
            return
        seed_dir = os.path.join(self.c.work, 'seed')
        if not os.path.exists(os.path.join(seed_dir, 'seed-commitment.json')):
            addendum = self.s.addendum()
            block = self._block_h(addendum)
            registry, raw = self.s.read_registry()
            answer = self.s.confirm_registry(registry)
            if answer is None:
                raise Wait('the author has not yet confirmed the registry\'s record (line 279)', 'author')
            if answer is not True:
                raise NeedsPerson('the author did not confirm the registry\'s record (line 279)')
            if os.path.isdir(seed_dir) and os.listdir(seed_dir):
                raise NeedsPerson('the seed folder holds a seed step that did not finish; nothing generated is '
                                  'ever edited, so a person looks (line 222)')
            self.s.seed_step(seed_dir, registry, raw, block, addendum, lambda rec: True)
        commitment = _read_json(os.path.join(seed_dir, 'seed-commitment.json'))
        counter = commitment['derivation'].get('counter', 0)
        if counter != 0:
            # E1359 (3): the run never goes past counter 0. Line 222 moves the derivation when a generated file's
            # property fails, but the record writes no counter (RECORD_LAYOUT) and the second program fixed by line
            # 417 derives the master seed from the three inputs alone (lines 220 and 223), so it cannot read a moved
            # seed. A failed first derivation therefore ends the unit NOT EVALUABLE before anything is deposited or
            # trained; there is no option to go on.
            raise RegisteredStop('the seed step moved to counter %d: the second program cannot read a moved seed, so '
                                 'the run does not go past counter 0 and P15 is NOT EVALUABLE (E1359 (3))' % counter,
                                 NOT_EVALUABLE, 'lines 220, 222, 223 and 417; E1359 (3)')
        self.dep.deposit('seed-commitment', os.path.join(seed_dir, 'seed-commitment.json'),
                         'the seed commitment of line 223, before any training')
        self.seed = self._load_seed(seed_dir)
        self._done('seed', seed_dir=seed_dir, counter=counter,
                   commitment_sha256=sha256_file(os.path.join(seed_dir, 'seed-commitment.json')))

    def _block_h(self, addendum: Mapping[str, str]) -> Dict[str, Any]:
        """Line 219: block H read from both explorers once H plus 6 exists, and named once; a disagreement waits six
        more blocks. The named reading is kept in the workspace and never read again."""
        path = os.path.join(self.c.work, 'block-h.json')
        named = self._events('orch-block-h-named')
        if named:
            reading = _read_json(path)
            if sha256_file(path) != named[-1]['sha256']:
                raise NeedsPerson('block-h.json is not the reading the journal named')
            return reading
        retry = None
        for r in self._events('orch-block-h-disagree'):
            retry = r['retry_at_height']
        block = self.s.read_block_h(addendum['time'], retry)
        if block.get('state') == 'disagree':
            self.j.append('orch-block-h-disagree', retry_at_height=block['retry at height'], why=block.get('why'))
            raise Wait('the explorers disagree on block H; read again at height %d (line 219)'
                       % block['retry at height'], 'block-h')
        if block.get('state') != 'ready':
            raise Wait('block H plus 6 does not yet exist: %s (line 219)' % block.get('why'), 'block-h')
        sha = _write_json(path, block)
        self.j.append('orch-block-h-named', height=block['H'], hash=block['hash'], sha256=sha)
        return block

    def prices(self) -> Dict[str, str]:
        """The prices the journal holds for today: the last day record (line 246; carried forward, E1340 (6))."""
        day = None
        for r in self.j.records():
            if r.get('event') == 'money-day':
                day = r
        if day is None:
            raise NeedsPerson('no day is recorded; the pre-flight records the first')
        return dict(day['prices'])

    def day_rate_text(self) -> str:
        """The rate of today: the one recorded on it, else the last recorded before it (line 254)."""
        today, rate = utc_stamp()[:10], None
        for r in self.j.records():
            if r.get('event') == 'money-day' and r['utc'][:10] <= today:
                rate = r['rate']
        if rate is None:
            raise NeedsPerson('no rate is recorded on or before today')
        return rate

    def _load_seed(self, seed_dir: str) -> Dict[str, Any]:
        """The seed step's generated files, each checked against the commitment's SHA-256 before it is used."""
        com = _read_json(os.path.join(seed_dir, 'seed-commitment.json'))
        folder = os.path.join(seed_dir, com['generated folder'])
        for rel, sha in com['files'].items():
            path = os.path.join(folder, rel)
            if os.path.exists(path) and sha256_file(path) != sha:
                raise NeedsPerson('%s is not the file the seed commitment names' % rel)
        seed = {'dir': folder, 'commitment': com, 'commitment file': os.path.join(seed_dir, 'seed-commitment.json'),
                'derivation': _read_json(os.path.join(seed_dir, 'seed-derivation.json')),
                'devsplit': _read_jsonl(os.path.join(folder, 'devsplit.jsonl')),
                'ladder file': os.path.join(folder, 'ladder.jsonl'),
                'dev-ladder file': os.path.join(folder, 'dev-ladder.jsonl')}
        seed['ladder'] = _read_jsonl(seed['ladder file'])
        seed['dev-ladder'] = _read_jsonl(seed['dev-ladder file'])
        for run in RUNS:
            items = _read_jsonl(os.path.join(folder, 'run%d' % run, 'items.jsonl'))
            seed['run%d items' % run] = items
            seed['run%d batteries' % run] = _read_json(os.path.join(folder, 'run%d' % run, 'batteries.json'))
        return seed

    def curriculum_sha256(self, label: str) -> str:
        """The SHA-256 the seed commitment holds for a curriculum stream (line 223), which the pod's stream must
        have before it trains (E1353 (2))."""
        rel = 'curriculum/%s.jsonl' % label.replace('|', '.')
        sha = self.seed['commitment']['files'].get(rel)
        if not sha:
            raise NeedsPerson('the seed commitment names no stream %s' % label)
        return sha

    # ------------------------------------------------------------------ step 6: the pre-flight

    def _stage_preflight(self) -> None:
        if self.stage_done('preflight'):
            return
        pf = self.s.preflight()
        if not pf.get('ok'):
            raise Wait('the pre-flight has not passed (line 280): %s' % '; '.join(pf.get('problems') or ['no reason']),
                       'author')
        if not any(r.get('event') == 'money-preflight' for r in self.j.records()):
            self.meter.record_preflight(pf['rate'], pf['source'], pf['prices'], pf['balances'],
                                        api_prices=pf.get('api_prices'), source_url=pf.get('source_url', ''))
        self._done('preflight')

    def _preflight_prices(self) -> Dict[str, str]:
        """U3: the prices of the author's pre-flight readings where they stand and pass (line 246), else none."""
        try:
            pf = self.s.preflight()
        except Exception:                          # noqa: BLE001 (no readings yet: the registered prices stand)
            return {}
        if not isinstance(pf, Mapping) or not pf.get('ok'):
            return {}
        out = {}
        for k, v in (pf.get('prices') or {}).items():
            try:
                if money.usd_text_to_micro(str(v)) > 0:
                    out[str(k)] = str(v)
            except Exception:                      # noqa: BLE001 (a price not in its form is not used)
                continue
        return out

    def _record_topups(self) -> None:
        """B5 (line 295): each top-up the author records after the pre-flight, recorded once from his file, named by
        its SHA-256 (meter.record_topup); a top-up dated at or before the pre-flight is already in the balance the
        pre-flight read, so a person looks."""
        tops = self.s.topups()
        if not tops:
            return
        pre = [r for r in self.j.records() if r.get('event') == 'money-preflight']
        if not pre:
            return
        done = set(r.get('source_sha256') for r in self.j.records() if r.get('event') == 'money-topup')
        for t in tops:
            if t['sha256'] in done:
                continue
            if t['utc'] <= pre[0]['utc']:
                raise NeedsPerson('%s is dated at or before the pre-flight, whose balance already holds it (line 295)'
                                  % t['name'])
            self.meter.record_topup(t['provider'], t['usd'], source_sha256=t['sha256'])
            self.p('top-up recorded: %s USD %s (%s)' % (t['provider'], t['usd'], t['name']))

    def _storage_due(self) -> None:
        """U5 (line 282: S is the storage "for each month or part of one from the calibration to the planned end of the
        second run"; line 254: every charge of the providers included): the volume charged once at the calibration for
        the planned months; where the run passes them, one more storage line for each further month or part, charged
        before the next block on the day it is found."""
        lines = [r for r in self.j.records() if r.get('event') == 'money-charge' and r.get('what') == 'storage']
        if not lines:
            return
        start = lines[0]['utc'][:10]
        charged = sum(int(r['months']) for r in lines)
        due = months_started(start, utc_stamp()[:10])
        if due > charged:
            self.meter.charge_storage(self.c.provider, self.c.storage_gb, due - charged,
                                      label='storage|volume|from-month-%d' % (charged + 1))

    def ensure_day(self) -> None:
        """Line 254: the day's rate is recorded before the first block of each later day; read without a key, and
        where that fails the run waits for the author's own reading (E1327 q14)."""
        with self.lock:
            if self.meter.has_day():
                return
            day = utc_stamp()[:10]
            try:
                got = self.s.day_rate(day)
            except Exception as e:                 # the reference rate's reader failed: the author's reading
                raise Wait('the day\'s rate could not be read (%s); the author records it (line 254)'
                           % type(e).__name__, 'rate') from None
            self.meter.record_day(got['rate'], got['source'], got.get('source_url', ''))

    # ------------------------------------------------------------------ jobs

    def code_inputs(self) -> Tuple[InputFile, ...]:
        if self._code is None:
            self._code = tuple(InputFile(os.path.abspath(p), 'code/' + rel if not rel.startswith('code/') else rel,
                                         sha) for p, rel, sha in self.c.code_inputs)
        return self._code

    def _job_records(self, label: str) -> List[Dict[str, Any]]:
        return [r for r in self._events('orch-job') if r['label'] == label]

    def completed(self, label: str) -> Optional[Dict[str, Any]]:
        for r in self._job_records(label):
            if r['completed']:
                return r
        return None

    def _reconcile(self) -> None:
        """After a restart: every ended job whose charge line is not written is settled, and every ended job the
        orchestrator has not recorded is recorded (adopted jobs among them), before anything else runs."""
        starts = {r['job_key']: r for r in self._events('job-start')}
        adopt_dirs = {r['job_key']: r['local_dir'] for r in self._events('job-adopt')}
        recorded = set(r['job_key'] for r in self._events('orch-job'))
        open_res = set(j['reservation'] for j in self.meter.unsettled_jobs())
        for end in self._events('job-end'):
            key = end['job_key']
            if key in recorded or key not in starts:
                continue
            st = starts[key]
            local = adopt_dirs.get(key, st['local_dir'])
            result = JobResult(job_key=key, outcome=end['outcome'], exit_code=end['exit_code'],
                               instance_id=end['instance_id'], metered_ns=int(round(end['metered_seconds'] * 1e9)),
                               local_dir=local, outputs=tuple((o['path'], o['sha256'], o['size'])
                                                              for o in end['outputs']),
                               done=None, detail=end.get('detail', ''), reservation=end['reservation'],
                               tokens=end.get('tokens'), charge_basis=end['charge_basis'],
                               counts_as_failure=end['counts_as_failure'], adopted=end.get('adopted', False))
            plan = JobPlan(label=st['label'], unit=st['unit'], kind=st['kind'], family=st['family'],
                           tokens_worst=st['tokens_worst'], command=tuple(st['command']))
            self._after(plan, result, settle=end['reservation'] in open_res)

    def run_job(self, plan: JobPlan) -> Dict[str, Any]:
        """One job to its completed record, run again from its start on a failure up to twice (line 256). An attempt
        whose pod refused the installed environment is one of the three; before the next, _spec has the environment
        step run again. Returns the orch-job record of its completed attempt."""
        while True:
            done = self.completed(plan.label)
            if done is not None:
                return done
            failures = sum(1 for r in self._job_records(plan.label) if r['failure'])
            if failures >= FAILURE_LIMIT and plan.kind == STAGE:
                # a stage job is no job of a run (line 256 counts a run's jobs); three failed attempts are a
                # fault for a person, mended by a dated repair file before the seed commitment (line 291) or after it.
                # It starts afresh on the next command, wherever in the study it failed (stage_job).
                raise StageFailed('%s failed three times; a person looks before it runs again' % plan.label)
            if failures >= FAILURE_LIMIT and plan.unit.startswith('research|'):
                # U4: line 196, "If the development phase ends, at its cap or for any other cause, ... with
                # no recipe frozen by its harness, the development floor counts as not met".
                raise RegisteredStop('%s failed a third time: the development phase ends with no recipe frozen and '
                                     'the development floor counts as not met (line 196)' % plan.label,
                                     NOT_EVALUABLE, 'line 196')
            if failures >= FAILURE_LIMIT:
                raise AdminIncomplete('%s failed a third time (line 256)' % plan.label, False,
                                      self._cell(plan.label, 'job failed a third time'))
            attempt = 1 + sum(1 for r in self._events('job-start') if r['job_key'].startswith(job_id_of(plan.label)
                                                                                               + '/'))
            spec = self._spec(plan, attempt)
            try:
                result = self.runner.run_job(spec)
            except BalanceWait as e:
                raise Wait('the %s balance does not cover %s; the author tops it up (line 295)'
                           % (e.provider, plan.label), 'top-up') from None
            except JobRefused as e:
                if 'cap' in str(e) and plan.kind == STAGE and not plan.research_unit:
                    # line 295 ends a run that is stopped "before its registered end"; a stage job is no part of a
                    # run's blocks, and a study whose every block has ended has reached that end. So the mark does not
                    # move: a person looks, and may shorten the time the run config reserves for it (u87_binding).
                    raise NeedsPerson('a cap leaves no room for %s at its whole time limit, and no mark changes: the '
                                      'run config may reserve less time for it ("analysis seconds", "stage seconds"): '
                                      '%s' % (plan.label, e)) from None
                if 'cap' in str(e):
                    raise AdminIncomplete('a cap refuses %s (line 295): %s' % (plan.label, e), True,
                                          self._cell(plan.label, 'refused by the cap')) from None
                raise NeedsPerson('the runner refused %s: %s' % (plan.label, e)) from None
            except Interrupted:
                raise
            rec = self._after(plan, result, settle=True)
            if rec['completed']:
                return rec
            if result.outcome == ENVIRONMENT_REFUSED:
                continue                               # nothing ran in it; _spec makes the environment sound first
            failed_doc = os.path.join(rec['out_dir'], 'FAILED.json')
            if os.path.exists(failed_doc):
                try:
                    kind = _read_json(failed_doc).get('kind')
                except (OSError, ValueError):
                    kind = None
                if kind == CURRICULUM_MISMATCH:
                    raise NeedsPerson('%s: the stream made again on the pod does not have the seed commitment\'s '
                                      'SHA-256 (E1353 (2)); the job is not run again until a person looks' % plan.label)
            if not result.counts_as_failure:
                if result.outcome == 'no-card':
                    raise Wait('no %s card could be had for %s; the run is started again later' % (spec.card,
                                                                                                    plan.label),
                               'no-card')
                if result.outcome == 'balance-short':
                    raise Wait('the provider reports the balance short for %s; the author tops it up'
                               % plan.label, 'top-up')
                raise NeedsPerson('%s ended %s and was not counted as a failure' % (plan.label, result.outcome))

    def _after(self, plan: JobPlan, result: JobResult, settle: bool) -> Dict[str, Any]:
        """Settle a job's charge line and record its end for the orchestrator."""
        out_dir = os.path.join(result.local_dir, 'out')
        completed = result.outcome == 'completed' and result.exit_code in (0, None)
        nonfinite = plan.kind == 'training' and result.outcome == 'job-failed' and result.exit_code == 3
        tokens = result.tokens
        extra: Dict[str, Any] = {}
        probe = plan.unit.endswith('|memory')
        if plan.kind == STAGE:
            settle = False                             # a stage job has no charge line (u87_spend)
        if completed and plan.kind == 'reading':
            answers = answers_from(out_dir)
            counted = sum(a['count'] for a in answers)
            if counted != result.tokens:
                raise NeedsPerson('%s: its answers count %d generated tokens and COUNTS.json %s'
                                  % (plan.label, counted, result.tokens))
            tokens = counted
            extra['answers'] = len(answers)
        if completed and plan.kind == 'training' and not probe:
            if plan.planned_tokens is not None and tokens != plan.planned_tokens:
                raise NeedsPerson('%s billed %s tokens and its phase is %d (lines 86, 192)'
                                  % (plan.label, tokens, plan.planned_tokens))
            cps = os.path.join(out_dir, 'CHECKPOINTS.json')
            if os.path.exists(cps):
                extra['checkpoints'] = [{k: c.get(k) for k in ('name', 'path', 'manifest_sha256', 'with_state',
                                                               'billed', 'line_steps')}
                                        for c in _read_json(cps)['checkpoints']]
        if probe and completed:
            tokens = CAL.PROBE_TOKENS                   # E1345 (6): the probe's planned tokens, whatever it reports
        if settle:
            if result.charge_basis == 'tokens':
                settle_result(self.meter, result, tokens)
            else:
                settle_result(self.meter, result)
        if result.outcome == ENVIRONMENT_REFUSED:      # an adopted job's end comes here as well (_reconcile)
            named = [r['environment'] for r in self._events('job-start') if r['job_key'] == result.job_key][-1]
            self.j.append('orch-environment-refused', job_key=result.job_key, why=result.detail[:500],
                          receipt_sha256=named['receipt_sha256'])
        rec = self.j.append('orch-job', label=plan.label, job_key=result.job_key, unit=plan.unit, kind=plan.kind,
                            family=plan.family, outcome=result.outcome, exit_code=result.exit_code,
                            completed=completed, failure=bool(result.counts_as_failure and not completed),
                            nonfinite=nonfinite, tokens=tokens, metered_ns=result.metered_ns, out_dir=out_dir,
                            adopted=result.adopted, **extra)
        if not completed and result.counts_as_failure:
            why = result.outcome + (': %s' % result.detail[:300] if result.detail else '')
            self.p('%s: attempt failed (%s)%s; its files are in %s' % (
                plan.label, why, '; non-finite loss' if nonfinite else '', result.local_dir))
        return rec

    def stage_worst_micro(self, limits_kind: str = 'stage') -> int:
        """V1: the worst case a stage job of the primary card reserves (u87_spend.stage_worst), priced as
        _spec prices it."""
        from u87_spend import stage_worst
        card = self.c.primary_card
        return stage_worst(self._price_micro(STAGE, card), self.c.limits(limits_kind).worst_seconds())

    def _price_micro(self, kind: str, card: str) -> int:
        if kind == STAGE and not any(r.get('event') == 'money-day' for r in self.j.records()):
            # before the pre-flight, the prices line 246 registers; U3: the price read that day
            # where the author's pre-flight readings already stand (line 246: "if a price differs, ... use the price
            # read that day").
            prices = dict(REGISTERED_CARD_PRICES, **self._preflight_prices())
        else:
            prices = self.prices()                 # the day's prices, as the meter holds them
            if kind == STAGE and card not in prices:
                prices = dict(REGISTERED_CARD_PRICES, **prices)
        return money.usd_text_to_micro(prices[card]) if card in prices else 0

    def _spec(self, plan: JobPlan, attempt: int) -> JobSpec:
        environment = None
        if plan.limits_kind != 'environment':         # every job but the one that installs it
            environment = dataclasses.replace(            # tests, draws, counts and analysis: every byte read
                self._environment_now(), every_byte=plan.kind == STAGE and plan.limits_kind != 'start-up',
                libraries=plan.libraries)
        card = plan.card or (self._card(plan.family))
        price_micro = self._price_micro(plan.kind, card)
        inputs = list(self.code_inputs())
        for local, rel in plan.inputs:
            inputs.append(InputFile(os.path.abspath(local), rel, sha256_file(local)))
        with self.lock:                               # each deletable checkpoint is handed to one job only
            deletable = [d for d in self.ledger.deletable() if d not in self._claimed]
            self._claimed.update(deletable)
        return JobSpec(job_id=job_id_of(plan.label), attempt=attempt, provider=self.c.provider, card=card,
                       card_price_micro_per_hour=price_micro, extra_micro_per_hour=0, image=self.c.image,
                       image_platform_digest=self.c.image_platform_digest,
                       container_disk_gb=self.c.container_disk_gb, remote_root=self.c.remote_root,
                       inputs=tuple(inputs), wrapper_rel=self.c.wrapper_rel, command=plan.command,
                       limits=self.c.limits(plan.limits_kind), local_results_dir=self.jobs_dir,
                       data_centre=self.c.data_centre, volume_id=self.c.volume_id, volume_mount=self.c.volume_mount,
                       secret_env_names=plan.secret_env_names, remote_python=self.c.remote_python, unit=plan.unit,
                       label=plan.label, kind=plan.kind, family=plan.family, tokens_worst=plan.tokens_worst,
                       delete_paths=tuple(deletable), research_unit=plan.research_unit or '',
                       environment=environment)

    def _card(self, family: str) -> str:
        for r in self.j.records():
            if r.get('event') == 'money-cards':
                return r['cards'][family]
        return self.c.primary_card

    def _cell(self, label: str, event: str) -> Optional[Dict[str, Any]]:
        """A deviation event's cell from a job label: family, block and arm (RECORD_LAYOUT)."""
        m = re.match(r'^run([12])\|(llama|gemma)\|block([0-9]{2})\|(.*)$', label)
        if not m:
            return None
        rest = m.group(4).split('|')
        arm = 'reference' if rest[0] in ('path', 'reference') else rest[1] if rest[0] in ('install', 'later') \
            else rest[0]
        return {'event': event, 'run': int(m.group(1)), 'family': m.group(2), 'block': int(m.group(3)), 'arm': arm,
                'label': label}

    # ---- job commands (u87_train train / probe-memory, u87_read read)

    def _manifest_args(self, family: str) -> List[str]:
        rel, sha = self.c.manifests[family]
        rel = rel if rel.startswith('code/') else 'code/' + rel
        return ['--model-manifest', 'in/' + rel, '--model-manifest-sha256', sha,
                '--tokeniser-dir', self.c.base_dir(family)]

    def train_plan(self, label: str, unit: str, family: str, rate: str, line_id: str, phase_id: str,
                   data: str, budget: int, seed: int, out_dir: str, mode: str = 'sequence',
                   base: bool = False, checkpoint: Optional[Mapping[str, Any]] = None, new_line: bool = False,
                   save_at: Sequence[int] = (), save_weights_at: Sequence[int] = (), midpoint: bool = False,
                   recipe_sha256: Optional[str] = None, recipe_file: Optional[str] = None) -> JobPlan:
        """A training job. data is a local file uploaded by hash, or a curriculum stream's label
        (curriculum|...), which the pod makes again from the seed commitment and checks against its committed
        SHA-256 before training (E1353 (2)). mode 'schedule' (every installation, E1353 (1)) uploads the recipe file
        beside the set and names it by its SHA-256."""
        inputs: List[Tuple[str, str]] = []
        prelude: List[str] = []
        if data.startswith('curriculum|'):
            gen = 'gen/' + data.replace('|', '.') + '.jsonl'
            data_arg, data_sha = gen, self.curriculum_sha256(data)
            com = self.seed['commitment file']
            inputs.append((com, 'data/seed-commitment.json'))
            mrel, _msha = self.c.manifests[family]
            mrel = mrel if mrel.startswith('code/') else 'code/' + mrel
            prelude = [self.c.remote_python, 'in/code/u87_draw.py', 'regenerate', '--commitment',
                       'in/data/seed-commitment.json', '--commitment-sha256', sha256_file(com), '--label', data,
                       '--manifest', 'in/' + mrel, '--tokenizer', self.c.base_dir(family), '--out', gen]
        else:
            rel = 'data/' + os.path.basename(data)
            inputs.append((data, rel))
            data_arg, data_sha = 'in/' + rel, sha256_file(data)
        cmd = [self.c.remote_python, 'in/code/u87_train.py', 'train', '--family', family, '--seed', str(seed),
               '--record-dir', 'out'] + self._manifest_args(family) + [
               '--rate', rate, '--line-id', line_id, '--phase-id', phase_id, '--data', data_arg,
               '--data-sha256', data_sha, '--budget', str(budget), '--mode', mode, '--out', out_dir,
               '--provider', self.c.provider]
        if mode == 'schedule':
            if not recipe_file or not recipe_sha256:
                raise NeedsPerson('%s: an installation is scheduled by its recipe (E1353 (1))' % label)
            rrel = 'data/recipe-%s.json' % recipe_sha256[:16]
            inputs.append((recipe_file, rrel))
            cmd += ['--recipe', 'in/' + rrel]
        if base:
            cmd += ['--base-dir', self.c.base_dir(family)]
        else:
            cmd += ['--checkpoint', checkpoint['path'], '--checkpoint-manifest-sha256', checkpoint['manifest_sha256']]
            if new_line:
                cmd.append('--new-line')
        for c in save_at:
            cmd += ['--save-at', str(c)]
        for c in save_weights_at:
            cmd += ['--save-weights-at', str(c)]
        if midpoint:
            cmd.append('--save-midpoint')
        if recipe_sha256:
            cmd += ['--recipe-sha256', recipe_sha256]
        command: Tuple[str, ...] = tuple(cmd)
        if prelude:
            command = ('sh', '-c', 'set -eu; %s; %s' % (' '.join(shlex.quote(x) for x in prelude),
                                                       ' '.join(shlex.quote(x) for x in cmd)))
        return JobPlan(label=label, unit=unit, kind='training', family=family, tokens_worst=budget,
                       command=command, inputs=tuple(inputs), limits_kind='training', planned_tokens=budget)

    def read_plan(self, label: str, unit: str, family: str, items: str, field: str, cap: int, n_items: int,
                  checkpoint: Optional[Mapping[str, Any]]) -> JobPlan:
        rel = 'data/' + os.path.basename(items)
        cmd = [self.c.remote_python, 'in/code/u87_read.py', 'read', '--family', family, '--items', 'in/' + rel,
               '--items-sha256', sha256_file(items), '--field', field, '--cap', str(cap), '--label', label,
               '--record-dir', 'out'] + self._manifest_args(family)
        if checkpoint is None:
            cmd += ['--base-dir', self.c.base_dir(family)]
        else:
            cmd += ['--checkpoint', checkpoint['path'], '--checkpoint-manifest-sha256', checkpoint['manifest_sha256']]
        return JobPlan(label=label, unit=unit, kind='reading', family=family, tokens_worst=n_items * cap,
                       command=tuple(cmd), inputs=((items, rel),), limits_kind='reading')

    def probe_plan(self, family: str) -> JobPlan:
        """J5: the weights fetched by revision and checked by SHA-256 (u87_model_fetch, line 250), then the memory
        probe (u87_train probe-memory, line 246), in one job."""
        rel, sha = self.c.manifests[family]
        rel = rel if rel.startswith('code/') else 'code/' + rel
        py = self.c.remote_python
        base = self.c.base_dir(family)
        script = ('set -eu; %s in/code/u87_model_fetch.py fetch --files-json in/%s --files-json-sha256 %s --dest %s '
                  '--token-env HF_TOKEN; %s in/code/u87_train.py probe-memory --family %s --base-dir %s '
                  '--model-manifest in/%s --model-manifest-sha256 %s --tokeniser-dir %s --seed %d --record-dir out'
                  % (py, rel, sha, base, py, family, base, rel, sha, base, PROBE_SEED))
        return JobPlan(label='cal|%s|memory|probe' % family, unit='cal|%s|memory' % family, kind='training',
                       family=family,
                       tokens_worst=CAL.PROBE_TOKENS, command=('sh', '-c', script), limits_kind='probe',
                       secret_env_names=('HF_TOKEN',), card=self.c.primary_card)

    # ------------------------------------------------------------------ stage jobs

    def stage_job(self, stage: str, doc: Mapping[str, Any], files: Sequence[Tuple[str, str]],
                  fetch: str, name: Optional[str] = None, limits_kind: str = 'stage',
                  research_unit: Optional[str] = None, card: Optional[str] = None,
                  again: bool = False, libraries: Optional[bool] = None,
                  options: Sequence[str] = ()) -> Dict[str, Any]:
        """One stage job inside the pinned image on a pod (E1353 (2), E1359 (5)): the inputs record doc written beside
        the run's work and uploaded by SHA-256 with files ((local path, rel under in/)), each family's tokeniser made
        ready on the volume first (fetch 'fetch': u87_model_fetch fetch with the read token, as the memory probe does,
        so that the weights reach the volume once; 'verify': checked again without a token), then u87_stage_job.py.
        Returns the completed attempt's {"record", "stage": out/STAGE.json, "out": its out folder}. An outcome
        "refused" stops for a person; the job is never run again. name (default stage) names a job of a kind
        that runs more than once (the checks, the judgements, the analysis); fetch 'none' fetches no model; limits_kind
        'analysis' gives the frozen analysis its own time. card: another card than the primary (the probe's). again:
        where the job has stopped the command for a person, by a refusal or a third failure, the next
        start of the command runs it afresh under the next number: the install, the start-ups and the tests, which make
        and count nothing of the study, may fail for a passing cause (a download, a registry, a machine). Every other
        stage job does so after a third failed attempt alone, before the runs, between them or after them: it trains and
        reads no model, so doing it again changes no value, and line 256 counts the jobs of a run, which do. A refusal
        of it stays a stop. libraries: False where the pod must be given none although its stage takes them; options:
        more words for the stage's command."""
        name = name or stage
        stops = sum(1 for r in self._events('orch-stage-stopped') if r['name'] == name)
        try:
            return self._stage_job(stage, doc, files, fetch, name if not stops else '%s-%d' % (name, stops + 1),
                                   limits_kind, research_unit, card,
                                   stage in LIBRARY_STAGES if libraries is None else libraries, options)
        except NeedsPerson as e:
            if again or isinstance(e, StageFailed):
                self.j.append('orch-stage-stopped', name=name)
            raise

    def _stage_job(self, stage: str, doc: Mapping[str, Any], files: Sequence[Tuple[str, str]], fetch: str, name: str,
                   limits_kind: str, research_unit: Optional[str], card: Optional[str], libraries: bool,
                   options: Sequence[str]) -> Dict[str, Any]:
        work = os.path.join(self.c.work, 'stage', name)
        os.makedirs(work, exist_ok=True)
        doc_path = os.path.join(work, 'stage-%s.json' % stage)
        label = 'stage|%s|job' % name
        data = (json.dumps(doc, sort_keys=True, indent=1, ensure_ascii=True) + '\n').encode('ascii')
        if os.path.exists(doc_path):
            with open(doc_path, 'rb') as f:
                same = f.read() == data
            if not same and self.completed(label) is None:
                raise NeedsPerson('the %s stage\'s inputs record differs from the one written before; a person '
                                  'looks' % name)
        else:
            with open(doc_path + '.partial', 'wb') as f:
                f.write(data)
            os.replace(doc_path + '.partial', doc_path)
        py = self.c.remote_python
        parts = []
        for f in (FAMILIES if fetch != 'none' else ()):
            rel, sha = self.c.manifests[f]
            rel = rel if rel.startswith('code/') else 'code/' + rel
            if fetch == 'fetch':
                parts.append([py, 'in/code/u87_model_fetch.py', 'fetch', '--files-json', 'in/' + rel,
                              '--files-json-sha256', sha, '--dest', self.c.base_dir(f), '--token-env', 'HF_TOKEN'])
            else:
                parts.append([py, 'in/code/u87_model_fetch.py', 'verify', '--files-json', 'in/' + rel,
                              '--files-json-sha256', sha, '--dest', self.c.base_dir(f)])
        parts.append([py, '-I', '-B', 'in/code/u87_stage_job.py', stage, '--inputs', 'in/data/stage-%s.json' % stage,
                      '--inputs-sha256', sha256_file(doc_path), '--out', 'out'] + list(options))
        script = 'set -eu; ' + '; '.join(' '.join(shlex.quote(x) for x in p) for p in parts)
        plan = JobPlan(label=label, unit='stage|%s' % name, kind=STAGE, family='', tokens_worst=0,
                       command=('sh', '-c', script),
                       inputs=tuple([(doc_path, 'data/stage-%s.json' % stage)] + list(files)), limits_kind=limits_kind,
                       secret_env_names=('HF_TOKEN',) if fetch == 'fetch' else (), card=card or self.c.primary_card,
                       research_unit=research_unit,      # V1: a split pod charged to its research| unit
                       libraries=libraries)
        rec = self.run_job(plan)
        stage_doc = os.path.join(rec['out_dir'], 'STAGE.json')
        try:
            result = _read_json(stage_doc)
        except (OSError, ValueError):
            raise NeedsPerson('the %s stage job completed without its STAGE.json' % stage) from None
        if result.get('schema') != 'u87-stage/1' or result.get('stage') != stage:
            raise NeedsPerson('the %s stage job\'s STAGE.json is not in its form' % stage)
        if result.get('outcome') == 'refused':
            raise NeedsPerson('the %s stage job refused: %s' % (name, result.get('detail', '')[:500]))
        self.j.append('orch-stage-job', stage=stage, name=name, outcome=result.get('outcome'), out_dir=rec['out_dir'],
                      python=result.get('python'))
        return {'record': rec, 'stage': result, 'out': rec['out_dir']}

    # ------------------------------------------------------------------ items files for readings

    def items_file(self, name: str, rows: Iterable[Mapping[str, Any]]) -> str:
        return self._items(name, rows)[0]

    def _items(self, name: str, rows: Iterable[Mapping[str, Any]]) -> Tuple[str, str]:
        path = os.path.join(self.c.work, 'items', name)
        return path, _write_lines(path, rows)

    def battery_items(self, run: int, family: str, n: int) -> Tuple[str, List[str]]:
        """A block's reading items: its battery in battery order, then the run's control items (line 190)."""
        bat = self.seed['run%d batteries' % run]
        ids = list(bat['blocks']['%s|%02d' % (family, n)]) + list(bat['control items'])
        by_id = {it['identifier']: it for it in self.seed['run%d items' % run]}
        rows = [{'identifier': i, 'text': by_id[i]['text']} for i in ids]
        return self.items_file('run%d-%s-%02d.jsonl' % (run, family, n), rows), ids

    # ------------------------------------------------------------------ step 7: the calibration

    def _stage_calibration(self) -> None:
        if self.stage_done('calibration'):
            return
        if not any(r.get('event') == 'money-cards' for r in self.j.records()):
            self._memory_check()
        if not [r for r in self.j.records() if r.get('event') == 'money-charge' and r.get('what') == 'storage']:
            self.meter.charge_storage(self.c.provider, self.c.storage_gb, self.c.storage_months)
        results: Dict[str, Dict[str, Any]] = {}
        errors: List[BaseException] = []

        def family(f: str) -> None:
            try:
                results[f] = self._calibrate_family(f)
            except BaseException as e:            # carried to the caller after both families stop
                errors.append(e)
        threads = [threading.Thread(target=family, args=(f,)) for f in FAMILIES]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        if errors:
            raise _most_severe(errors)
        if not any(r.get('event') == 'money-throughputs' for r in self.j.records()):
            cal_jobs = [r for r in self._events('orch-job') if r['label'].startswith('cal|') and r['completed']
                        and not r['unit'].endswith('|memory')]
            tp = CAL.throughputs({'family': r['family'], 'kind': r['kind'], 'tokens': r['tokens'],
                                  'metered_ns': r['metered_ns']} for r in cal_jobs)
            self.meter.record_throughputs(tp['train'], tp['read'])
        self._end_cal_units()
        tried = {f: results[f]['tried'] for f in FAMILIES}
        _write_json(os.path.join(self.c.work, 'calibration.json'), CAL.calibration_json(tried))
        chosen = {f: results[f]['state']['rate'] for f in FAMILIES}
        lines = [CAL.rate_line(f, results[f]['state'], results[f].get('disclosure')) for f in FAMILIES]
        for line in lines:
            self.p(line)
        self.j.append('orch-rates', chosen=chosen, lines=lines,
                      disclosure={f: results[f].get('disclosure') for f in FAMILIES})
        self._done('calibration', chosen=chosen)
        if any(v is None for v in chosen.values()):
            raise RegisteredStop('no rate meets both conditions of line 194 in %s; the unit stops before any study '
                                 'installation' % ', '.join(f for f, v in chosen.items() if v is None),
                                 NOT_EVALUABLE, 'line 194')

    def _unit_started(self, unit: str) -> bool:
        return any(r.get('event') == 'money-unit' and r.get('label') == unit and r.get('decision') == 'start'
                   for r in self.j.records())

    def _end_cal_units(self) -> None:
        """The calibration's units end once the throughputs have charged their jobs' token lines (E1340 (3)): a unit
        with a job's line still waiting for them cannot end."""
        recs = self.j.records()
        ended = set(r['label'] for r in recs if r.get('event') == 'money-unit-end')
        for r in recs:
            if r.get('event') == 'money-unit' and r.get('decision') == 'start' and r['label'].startswith('cal|') \
                    and r['label'] not in ended:
                self.meter.end_block(r['label'])
                ended.add(r['label'])

    def chosen_rate(self, family: str) -> str:
        return self.stage_done('calibration')['chosen'][family]

    def _memory_check(self) -> None:
        """Line 246 with J5: the probe on the primary card; the card each family's jobs run on, chosen by memory
        alone, recorded once both probes have run."""
        if isinstance(self.meter, OrchMeter):
            for f in FAMILIES:
                self.meter.probe_cards[f] = self.c.primary_card
        choice = {}
        for f in FAMILIES:
            unit = 'cal|%s|memory' % f
            if not self._unit_started(unit):
                self.ensure_day()
                worst = money.ceil_div(money.usd_text_to_micro(self.prices()[self.c.primary_card])
                                       * self.c.limits('probe').worst_seconds(), 3600)
                try:
                    self.meter.open_unit(unit, 'cal', f, self.c.provider, worst)
                except CapRefusal as e:
                    raise AdminIncomplete('the cap refuses the memory check (line 295): %s' % e, True) from None
                except BalanceWait as e:
                    raise Wait('the %s balance does not cover the memory check' % e.provider, 'top-up') from None
            rec = self.run_job(self.probe_plan(f))
            probe = _read_json(os.path.join(rec['out_dir'], 'MEMORY-PROBE-%s.json' % f))
            choice[f] = CAL.card_for(probe, self.c.primary_card, self.c.fallback_card)
        self.meter.record_cards({f: choice[f]['card'] for f in FAMILIES},
                                '; '.join('%s: %s' % (f, choice[f]['why']) for f in FAMILIES))
        self.j.append('orch-cards', choice=choice)

    def _calibrate_family(self, family: str) -> Dict[str, Any]:
        """Line 194 for one family: the rates tried in order, each path trained to 3 million with a save at every
        checkpoint (J1), read on the development ladder at all 18, until one passes both conditions or all fail."""
        tried: Dict[str, List[str]] = {}
        while True:
            state = CAL.rate_state(tried, self.L.sizes())
            if state['state'] != 'try':
                break
            tried[state['rate']] = self._calibration_path(family, state['rate'])
        disclosure = self._disclosure(family, state['rate']) if state['state'] == 'chosen' else None
        for rate in tried:
            if rate != state['rate']:                 # only the chosen rate's 2 million point is an installation base
                self._reader_done(self._cal_ckpt(family, rate, 2_000_000)['path'], 'development phase')
        return {'state': state, 'tried': tried, 'disclosure': disclosure}

    def _cal_ckpt(self, family: str, rate: str, at: int) -> Optional[Dict[str, Any]]:
        rec = self.completed('cal|%s|%s|path' % (family, CAL.RATE_LABEL[rate]))
        if rec is None:
            return None
        name = 'end' if at == CAL.PATH_TOKENS else ('cut-%07d' % at if at == 2_000_000 else 'weights-%07d' % at)
        for c in rec.get('checkpoints') or []:
            if c['name'] == name:
                return c
        raise NeedsPerson('the calibration path of %s at %s holds no checkpoint %s' % (family, rate, name))

    def _calibration_path(self, family: str, rate: str) -> List[str]:
        rl = CAL.RATE_LABEL[rate]
        unit = 'cal|%s|%s' % (family, rl)
        label_path = '%s|path' % unit
        cur_label = 'curriculum|cal|%s|%s|path' % (family, rl)
        seed = self.s.job_seed('path|cal|%s|%s' % (family, rl))
        if not self._unit_started(unit):
            self.ensure_day()
            # B4 (line 194: "the rates are tried in that order"): the unit reserves nothing of its own; each of its
            # jobs reserves its time-based worst case while in flight and holds its metered shadow once completed
            # (u87_spend._held), so a rate is never refused for the worst cases of jobs that have already run.
            try:
                self.meter.open_unit(unit, 'cal', family, self.c.provider, 0)
            except CapRefusal as e:
                raise AdminIncomplete('the cap refuses the calibration of %s at %s (line 295): %s'
                                      % (family, rate, e), True) from None
            except BalanceWait as e:
                raise Wait('the %s balance does not cover the calibration' % e.provider, 'top-up') from None
        out_dir = '%s/cal.%s.%s' % (self.c.ckpt_root(), family, rl)
        cuts = list(CAL.CHECKPOINTS)
        plan = self.train_plan(label_path, unit, family, rate, 'path|cal|%s|%s' % (family, rl), 'path',
                               cur_label, CAL.PATH_TOKENS, seed, out_dir, base=True,
                               save_at=[2_000_000],
                               save_weights_at=[c for c in cuts if c not in (2_000_000, CAL.PATH_TOKENS)])
        rec = self.run_job(plan)
        self._register_checkpoints(rec, {c: ['%s|ladder|%07d' % (unit, c)] for c in cuts},
                                   extra={2_000_000: ['development phase']})
        groups = []
        for c in cuts:
            cp = self._cal_ckpt(family, rate, c)
            label = '%s|ladder|%07d' % (unit, c)
            r = self.run_job(self.read_plan(label, unit, family, self.seed['dev-ladder file'], 'specification',
                                            CAL.CAP, self.L.ladder_tasks, cp))
            self._reader_done(cp['path'], label)
            groups.append((answers_from(r['out_dir']), self.seed['dev-ladder'], CAL.CAP))
        # B3 (line 184): the 18 readings' verdicts in one stage job inside the pinned image
        judged = self.s.judge_ladders('judge-cal-%s-%s' % (family, rl), groups)
        return [j['passes'] for j in judged]

    def _disclosure(self, family: str, rate: str) -> Optional[Dict[str, Any]]:
        """E1345's disclosure for the chosen rate, from the stream's own token counts and the path's record."""
        rl = CAL.RATE_LABEL[rate]
        path = os.path.join(self.seed['dir'], 'curriculum-lengths.json')
        if not os.path.exists(path):
            return None
        lengths = _read_json(path).get('curriculum|cal|%s|%s|path' % (family, rl))
        if not isinstance(lengths, list) or not all(isinstance(n, int) and not isinstance(n, bool) for n in lengths):
            return None
        cp = self._cal_ckpt(family, rate, 2_000_000)
        try:
            return CAL.update_disclosure(lengths, cp.get('line_steps'))
        except (ValueError, CAL.CalibrationError) as e:
            raise NeedsPerson('the update-count disclosure of %s could not be made: %s' % (family, e)) from None

    def _register_checkpoints(self, rec: Mapping[str, Any], readers: Mapping[Any, List[str]],
                              keep: Iterable[str] = (), extra: Optional[Mapping[Any, List[str]]] = None) -> None:
        """Retention (E1327 q15): each checkpoint a job made, with its hash and every job that will read it."""
        held = set(self.ledger.held())
        known = set(r['path'] for r in self._events('checkpoint-made'))
        for c in rec.get('checkpoints') or []:
            if c['path'] in known or c['path'] in held:
                continue
            key: Any = c['name']
            m = re.match(r'^(?:cut|weights)-([0-9]{7})$', c['name'])
            if m:
                key = int(m.group(1))
            elif c['name'] == 'end' and rec['label'].startswith('cal|'):
                key = CAL.PATH_TOKENS
            who = list(readers.get(key, [])) + list((extra or {}).get(key, []))
            if not who:
                who = ['the run\'s end']
            self.ledger.made(c['path'], c['manifest_sha256'], rec['label'], who, keep=c['name'] in keep)

    def _reader_done(self, path: str, reader: str) -> None:
        try:
            self.ledger.reader_done(path, reader)
        except Exception:                          # a checkpoint registered without this reader keeps itself
            pass

    # ------------------------------------------------------------------ step 8 and 9: the projection

    def _stage_projection(self, stage: str, after: str) -> None:
        if self.stage_done(stage):
            return
        self.ensure_day()
        cards = {}
        for r in self.j.records():
            if r.get('event') == 'money-cards':
                cards = r['cards']
        prices = self.prices()
        lengths = {f: (Fraction(money.DESIGN_BATTERY_LENGTH), Fraction(money.DESIGN_LADDER_LENGTH)) for f in FAMILIES}
        if after == 'the development floor':
            lengths = self._floor_lengths()
        fams = {f: {'price': prices[cards[f]], 'train_tph': self.meter.throughput('training', f),
                    'read_tph': self.meter.throughput('reading', f), 'battery_length': lengths[f][0],
                    'ladder_length': lengths[f][1]} for f in FAMILIES}
        rate = self.day_rate_text()
        result = money.projection(self.meter.calibration_charge(), fams, self.c.storage_gb, prices['storage'],
                                  self.c.storage_months, rate)
        stop = self.meter.record_projection(after, result)
        self._projection_file(after, result)
        self.p('projection after %s: USD %s, GBP %s' % (after, result['p_usd_printed'], result['p_gbp_printed']))
        self._done(stage, stop=stop, p_gbp_printed=result['p_gbp_printed'])
        if stop:
            raise RegisteredStop('the projection after %s exceeds GBP 100 (line 282)' % after, NOT_EVALUABLE,
                                 'line 282')

    def _projection_file(self, after: str, result: Mapping[str, Any]) -> None:
        """E1350 (M8): unit/projection.json, {"after the calibration": {"P_gbp": "a/b"}, "after the
        development floor": {...}}, P in pounds exactly, which the analysis compares with 100."""
        path = os.path.join(self.c.work, 'projection.json')
        doc = _read_json(path) if os.path.exists(path) else {}
        p = Fraction(result['p_gbp_micro']) / money.MICRO
        doc[after] = {'P_gbp': '%d/%d' % (p.numerator, p.denominator)}
        _write_json(path, doc)

    def _floor_lengths(self) -> Dict[str, Tuple[Fraction, Fraction]]:
        """Line 282: the mean output length over every answer of its kind by the floor's installations in that
        family, their development-split answers for a battery answer and their development-ladder answers for a
        ladder answer."""
        out = {}
        for f in FAMILIES:
            split, ladder = [], []
            for n in range(1, self.L.dev_blocks + 1):
                for arm in ARMS:
                    split += [a['count'] for a in self.answers('%s|%s|split' % (block_label('dev', f, n), arm))]
                    ladder += [a['count'] for a in self.answers('%s|%s|ladder' % (block_label('dev', f, n), arm))]
            out[f] = (money.mean_length(split), money.mean_length(ladder))
        return out

    def answers(self, label: str) -> List[Dict[str, Any]]:
        rec = self.completed(label)
        if rec is None:
            raise NeedsPerson('%s has no completed reading' % label)
        return answers_from(rec['out_dir'])

    # ------------------------------------------------------------------ step 9: the development phase and floor

    def _stage_development(self) -> None:
        done = self.stage_done('development')
        if done:
            if done.get('frozen') is None:
                raise RegisteredStop('the development phase ended with no recipe frozen (line 196)', NOT_EVALUABLE,
                                     'line 196')
            return
        try:
            outcome = self.s.develop(self)
        except BalanceWait as e:
            raise Wait('the %s balance does not cover the next request or installation' % e.provider,
                       'top-up') from None
        _write_json(os.path.join(self.c.work, 'research.json'), outcome['research json'])
        for f in FAMILIES:
            for rate in CAL.RATES:
                cp = self._cal_ckpt(f, rate, 2_000_000) if self.completed('cal|%s|%s|path'
                                                                          % (f, CAL.RATE_LABEL[rate])) else None
                if cp is not None:
                    self._reader_done(cp['path'], 'development phase')
        frozen = outcome.get('frozen')
        if frozen is None:
            self._done('development', frozen=None, cause=outcome.get('cause'))
            raise RegisteredStop('the development phase ended (%s) with no recipe frozen: the development floor '
                                 'counts as not met (line 196)' % outcome.get('cause'), NOT_EVALUABLE, 'line 196')
        self.dep.deposit('recipe', frozen['file'], 'the frozen installing recipe of line 196, before any study '
                                                   'installation')
        self._done('development', frozen=frozen, cause=outcome.get('cause'))

    def recipe(self) -> Dict[str, Any]:
        return self.stage_done('development')['frozen']

    def research_installer(self, req: Mapping[str, Any]) -> Dict[str, Any]:
        """The installer the harness calls (E1327 q19): both arms of one research installation, trained
        from the chosen rate's calibration path at 2 million tokens with its state, each read on the split; jobs
        reserved under the unit the harness opened; idempotent for a unit."""
        f, unit = req['family'], req['unit']
        rate = self.chosen_rate(f)
        base = self._cal_ckpt(f, rate, 2_000_000)
        split_file, _ = self._items('devsplit-items.jsonl', ({'identifier': it['identifier'], 'text': it['text']}
                                                             for it in self.seed['devsplit']))
        out: Dict[str, Any] = {'passes': {}}
        recipe_raw = getattr(req['recipe'], 'raw', req['recipe'])
        recipe_file = os.path.join(self.c.work, 'research', 'recipe-%s.json' % req['recipe_sha256'][:16])
        os.makedirs(os.path.dirname(recipe_file), exist_ok=True)
        rraw = (json.dumps(recipe_raw, sort_keys=True, separators=(',', ':'), ensure_ascii=True) + '\n').encode('ascii')
        _write_whole(recipe_file, rraw, hashlib.sha256(rraw).hexdigest())
        for arm, which in (('external', 'examples'), ('baseline', 'sham')):
            data = os.path.join(self.c.work, 'research', '%s.%s.jsonl' % (req['labels'][arm].replace('|', '.'),
                                                                          which))
            os.makedirs(os.path.dirname(data), exist_ok=True)
            raw = req[which].lines().encode('ascii')
            _write_whole(data, raw, hashlib.sha256(raw).hexdigest())     # U8
            line_id = req['labels'][arm]
            rec = self.run_job(self.train_plan(
                '%s|install|%s' % (unit, arm), unit, f, rate, line_id, 'install', data, INSTALL_BUDGET,
                self.s.job_seed(req['labels'][arm]), '%s/%s' % (self.c.ckpt_root(), line_id.replace('|', '.')),
                mode='schedule', checkpoint=base, new_line=True, recipe_sha256=req['recipe_sha256'],
                recipe_file=recipe_file))
            end = _checkpoint(rec, 'end')
            read_label = '%s|%s|split' % (unit, arm)
            self._register_checkpoints(rec, {'end': [read_label]})
            r = self.run_job(self.read_plan(read_label, unit, f, split_file, 'text', BATTERY_CAP,
                                            len(self.seed['devsplit']), end))
            self._reader_done(end['path'], read_label)
            out[arm] = answers_from(r['out_dir'])
        return out

    def _stage_draws(self) -> None:
        """Lines 222, 231 and 232: every block's sham set and installing examples, drawn once the recipe is frozen,
        each set's SHA-256 entering the run record before the development floor's first job."""
        if self.stage_done('draws'):
            return
        try:
            sets = self.s.draw_sets(self.recipe()['file'], os.path.join(self.c.work, 'sets'))
        except _property_failures() as e:
            # M8, line 222 with E1359 (3): a property that depends on the draw fails, and generation cannot
            # move to the next derivation (the record writes no counter), so the unit stops NOT EVALUABLE.
            raise RegisteredStop('a property of the block draws fails (line 222): %s; the derivation cannot move '
                                 '(E1359 (3)), so P15 is NOT EVALUABLE' % str(e)[:300], NOT_EVALUABLE,
                                 'line 222; E1359 (3)') from None
        except _frozen_refusals() as e:
            raise NeedsPerson('the block draws were refused (lines 222, 231, 232): %s: %s'
                              % (type(e).__name__, str(e)[:300])) from None
        _write_json(os.path.join(self.c.work, 'sets.json'), sets)
        self.j.append('orch-sets', sets={k: v['sha256'] for k, v in sorted(sets.items())})
        self._done('draws', sets_file=os.path.join(self.c.work, 'sets.json'))

    def sets(self) -> Dict[str, Dict[str, Any]]:
        return _read_json(self.stage_done('draws')['sets_file'])

    def _stage_floor(self) -> None:
        """Line 198: four fresh development blocks a family, each a path, a baseline and an external installation,
        read on the development split and the development ladder at the installation point; the floor met where
        each family's mean gain is at least 0.40, compared exactly. Line 184's cap rule on their ladder answers."""
        done = self.stage_done('floor')
        if done:
            if not done['met']:
                raise RegisteredStop('the development floor is not met (line 198)', NOT_EVALUABLE, 'line 198')
            return
        blocks = [('dev', f, n) for n in range(1, self.L.dev_blocks + 1) for f in FAMILIES]
        self._run_blocks(blocks, self._dev_block)
        dev_rec: Dict[str, Any] = {f: [] for f in FAMILIES}
        order = [(f, n, arm) for f in FAMILIES for n in range(1, self.L.dev_blocks + 1) for arm in ARMS]
        ladders = {k: self.answers('%s|%s|ladder' % (block_label('dev', k[0], k[1]), k[2])) for k in order}
        # B3 (line 184): every floor ladder reading's verdicts in one stage job inside the pinned image
        judged = dict(zip(order, self.s.judge_ladders('judge-floor', [(ladders[k], self.seed['dev-ladder'], DEV_CAP)
                                                                      for k in order])))
        # E1377 (1) (line 188): every floor block's development-split answers counted in one stage job inside the
        # pinned image, as the ladders are judged
        splits = {k: self.answers('%s|%s|split' % (block_label('dev', k[0], k[1]), k[2])) for k in order}
        try:
            counted = dict(zip(order, self.s.split_calls_many('split-floor', [(self.seed['devsplit'], splits[k])
                                                                              for k in order])))
        except _frozen_refusals() as e:
            # M8: the two counters differ on a development-split answer (u87_researcher)
            raise NeedsPerson('the development split\'s calls could not be made (line 198): %s: %s'
                              % (type(e).__name__, str(e)[:300])) from None
        for f in FAMILIES:
            for n in range(1, self.L.dev_blocks + 1):
                bl = block_label('dev', f, n)
                block = {}
                for arm in ARMS:
                    split = splits[(f, n, arm)]
                    calls = counted[(f, n, arm)]
                    block[arm] = [dict(x, **{'counter calls': list(c)}) for x, c in zip(split, calls)]
                    block['ladder|' + arm] = ladders[(f, n, arm)]
                    block['ladder passes|' + arm] = judged[(f, n, arm)]['passes']
                dev_rec[f].append(block)
        _write_json(os.path.join(self.c.work, 'development-blocks.json'), dev_rec)
        floor = A.development_floor({'split': [it['identifier'] for it in self.seed['devsplit']], 'blocks': dev_rec},
                                    lambda answers: [{'call': a['counter calls'][0]} for a in answers])
        met = bool(floor['met'])
        cap = CAL.ladder_cap(dev_rec)
        self.j.append('orch-floor', floor=floor, cap=cap)
        self.p('development floor: %s; ladder cap %d' % (', '.join('%s mean gain %s' % (f, floor['families'][f]['mean'])
                                                                   for f in FAMILIES), cap['cap']))
        self._done('floor', met=met, ladder_cap=cap['cap'])
        if not met:
            raise RegisteredStop('the development floor is not met: a family\'s mean installed gain is below 0.40 '
                                 '(line 198)', NOT_EVALUABLE, 'line 198')

    def ladder_cap(self) -> int:
        return self.stage_done('floor')['ladder_cap']

    def _dev_block(self, _run: str, f: str, n: int) -> None:
        bl = block_label('dev', f, n)
        self._check_block(bl, 'dev', f, DEV_CAP)
        rate = self.chosen_rate(f)
        sets = self.sets()
        split_file, _ = self._items('devsplit-items.jsonl', ({'identifier': it['identifier'], 'text': it['text']}
                                                             for it in self.seed['devsplit']))
        path = self.run_job(self.train_plan(
            bl + '|path', bl, f, rate, 'path|dev|%s|block%02d' % (f, n), 'path',
            'curriculum|dev|%s|block%02d|path' % (f, n), PATH_BUDGET,
            self.s.job_seed('path|dev|%s|block%02d' % (f, n)), '%s/path.dev.%s.block%02d' % (self.c.ckpt_root(), f, n),
            base=True))
        p_end = _checkpoint(path, 'end')
        self._register_checkpoints(path, {'end': [bl + '|install|external', bl + '|install|baseline']})
        for arm, kind in (('external', 'examples'), ('baseline', 'sham')):
            s = sets['%s|dev|%s|block%02d' % (kind, f, n)]
            line_id = 'install|dev|%s|block%02d|%s' % (f, n, arm)
            inst = self.run_job(self.train_plan(
                bl + '|install|' + arm, bl, f, rate, line_id, 'install', s['path'], INSTALL_BUDGET,
                self.s.job_seed(line_id), '%s/%s' % (self.c.ckpt_root(), line_id.replace('|', '.')), mode='schedule',
                checkpoint=p_end, new_line=True, recipe_sha256=self.recipe()['sha256'],
                recipe_file=self.recipe()['file']))
            self._reader_done(p_end['path'], bl + '|install|' + arm)
            end = _checkpoint(inst, 'end')
            self._register_checkpoints(inst, {'end': ['%s|%s|split' % (bl, arm), '%s|%s|ladder' % (bl, arm)]})
            r1 = '%s|%s|split' % (bl, arm)
            self.run_job(self.read_plan(r1, bl, f, split_file, 'text', BATTERY_CAP, len(self.seed['devsplit']), end))
            self._reader_done(end['path'], r1)
            r2 = '%s|%s|ladder' % (bl, arm)
            self.run_job(self.read_plan(r2, bl, f, self.seed['dev-ladder file'], 'specification', DEV_CAP,
                                        self.L.ladder_tasks, end))
            self._reader_done(end['path'], r2)
        self._end_block(bl)

    # ------------------------------------------------------------------ blocks, in order

    def _check_block(self, bl: str, block_type: str, family: str, cap: int) -> None:
        """Line 295's block check before a block starts (once): start, wait (a top-up) or refused (the cap)."""
        with self.lock:
            if any(r.get('event') == 'money-block' and r.get('label') == bl and r.get('decision') == 'start'
                   for r in self.j.records()):
                return
            while True:
                self.ensure_day()
                self._storage_due()
                try:
                    self.meter.check_block(bl, block_type, family, self.c.provider, cap)
                    break
                except NeedDayRate:
                    continue
                except BalanceWait as e:
                    raise Wait('the %s balance does not cover %s at its worst case; the author tops it up (line 295)'
                               % (e.provider, bl), 'top-up') from None
                except CapRefusal as e:
                    raise AdminIncomplete('the cap refuses %s (line 295): %s' % (bl, e), True,
                                          {'event': 'block refused by the cap', 'run': _run_of(bl),
                                           'family': family, 'block': int(bl[-2:]), 'arm': 'reference',
                                           'label': bl}) from None
            run = _run_of(bl)
            if run:
                self.j.append('orch-block-begin', label=bl, run=run)

    def _end_block(self, bl: str) -> None:
        with self.lock:
            if not any(r.get('event') == 'money-block-end' and r.get('label') == bl for r in self.j.records()):
                self.meter.end_block(bl)

    def _run_blocks(self, blocks: Sequence[Tuple[Any, str, int]], fn: Callable[..., None]) -> None:
        """J6: blocks in index order within each family, families interleaved, at most config.in_flight at a time.
        The first stop any block meets stops new blocks; those in flight finish their current block."""
        order = sorted(blocks, key=lambda b: (b[2], FAMILIES.index(b[1])))
        errors: List[BaseException] = []
        stop = threading.Event()

        def one(b: Tuple[Any, str, int]) -> None:
            if stop.is_set():
                return
            try:
                fn(*b)
            except BaseException as e:            # carried to the caller
                stop.set()
                errors.append(e)
        if self.c.in_flight <= 1:
            for b in order:
                one(b)
                if errors:
                    break
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=self.c.in_flight) as pool:
                list(pool.map(one, order))
        if errors:
            raise _most_severe(errors)

    # ------------------------------------------------------------------ step 10: the attestation

    def _stage_attestation(self) -> None:
        if self.stage_done('attestation'):
            return
        report = self.s.attestation_audit(os.path.join(self.c.work, 'attestation'))
        self.j.append('orch-attestation-audit', passed=bool(report['passed']), report_sha256=report['report sha256'])
        if not report['passed']:
            self._done('attestation', carried=False)
            raise RegisteredStop('the attestation audit fails: P15 is NOT EVALUABLE (line 252)', NOT_EVALUABLE,
                                 'line 252')
        yes = self.s.attestation_yes(report)
        if yes is None:
            raise Wait('the author\'s yes at the attestation is awaited (line 250)', 'author')
        if yes is not True:
            # M3: lines 252 and 337, "the attestation is not carried": the author's no ends the unit
            self._done('attestation', carried=False, report_sha256=report['report sha256'])
            raise RegisteredStop('the author does not give his yes at the attestation: it is not carried, and P15 is '
                                 'NOT EVALUABLE (lines 252, 337)', NOT_EVALUABLE, 'lines 252, 337')
        self._done('attestation', carried=True, report_sha256=report['report sha256'])

    # ------------------------------------------------------------------ steps 11 and 12: the runs

    def _stage_run(self, run: int) -> None:
        if self.stage_done('run%d' % run):
            return
        blocks = [(run, f, n) for n in range(1, self.L.blocks_per_family + 1) for f in FAMILIES]
        self._run_blocks(blocks, self._study_block)
        self._done('run%d' % run)

    def _study_block(self, run: int, f: str, n: int) -> None:
        """One block (lines 200 to 208, 256), its jobs in their registered order (J6)."""
        bl = block_label(run, f, n)
        cap = self.ladder_cap()
        self._check_block(bl, 'study', f, cap)
        rate = self.chosen_rate(f)
        sets = self.sets()
        items, _ids = self.battery_items(run, f, n)
        nb = self.L.battery + self.L.control
        keep_block = n == 1                           # line 409: block 1's installations at ip and end are published
        rn = run_name(run)
        path = self.run_job(self.train_plan(
            bl + '|path', bl, f, rate, 'path|%s|%s|block%02d' % (rn, f, n), 'path',
            'curriculum|%s|%s|block%02d|path' % (rn, f, n), PATH_BUDGET,
            self.s.job_seed('path|%s|%s|block%02d' % (rn, f, n)),
            '%s/path.%s.%s.block%02d' % (self.c.ckpt_root(), rn, f, n), base=True))
        p_end = _checkpoint(path, 'end')
        self._register_checkpoints(path, {'end': [bl + '|install|external', bl + '|install|baseline',
                                                  bl + '|reference|ip|battery', bl + '|reference|ip|ladder']})
        ends = {}
        for arm, kind in (('external', 'examples'), ('baseline', 'sham')):
            s = sets['%s|%s|%s|block%02d' % (kind, rn, f, n)]
            line_id = 'install|%s|%s|block%02d|%s' % (rn, f, n, arm)
            inst = self.run_job(self.train_plan(
                bl + '|install|' + arm, bl, f, rate, line_id, 'install', s['path'], INSTALL_BUDGET,
                self.s.job_seed(line_id), '%s/%s.install' % (self.c.ckpt_root(), line_id.replace('|', '.')),
                mode='schedule', checkpoint=p_end, new_line=True, recipe_sha256=self.recipe()['sha256'],
                recipe_file=self.recipe()['file']))
            self._reader_done(p_end['path'], bl + '|install|' + arm)
            ends[arm] = _checkpoint(inst, 'end')
            self._register_checkpoints(inst, {'end': ['%s|%s|ip|battery' % (bl, arm), '%s|%s|ip|ladder' % (bl, arm),
                                                      bl + '|later|' + arm]},
                                       keep=('end',) if keep_block else ())
        for arm, cp in (('external', ends['external']), ('baseline', ends['baseline']), ('reference', p_end)):
            for what in ('battery', 'ladder'):
                label = '%s|%s|ip|%s' % (bl, arm, what)
                if what == 'battery':
                    plan = self.read_plan(label, bl, f, items, 'text', BATTERY_CAP, nb, cp)
                else:
                    plan = self.read_plan(label, bl, f, self.seed['ladder file'], 'specification', cap,
                                          self.L.ladder_tasks, cp)
                self.run_job(plan)
                self._reader_done(cp['path'], label)
        lends = {}
        for arm in ARMS:
            line_id = 'install|%s|%s|block%02d|%s' % (rn, f, n, arm)
            later = self.run_job(self.train_plan(
                bl + '|later|' + arm, bl, f, rate, line_id, 'later',
                'curriculum|%s|%s|block%02d|later' % (rn, f, n), LATER_BUDGET,
                self.s.job_seed('later|%s|%s|block%02d|%s' % (rn, f, n, arm)),
                '%s/%s.later' % (self.c.ckpt_root(), line_id.replace('|', '.')), checkpoint=ends[arm],
                midpoint=True))
            self._reader_done(ends[arm]['path'], bl + '|later|' + arm)
            lends[arm] = (_checkpoint(later, 'mid'), _checkpoint(later, 'end'))
            self._register_checkpoints(later, {'mid': ['%s|%s|mid|battery' % (bl, arm)],
                                               'end': ['%s|%s|end|battery' % (bl, arm),
                                                       '%s|%s|end|ladder' % (bl, arm)]},
                                       keep=('end',) if keep_block else ())
        for arm in ARMS:
            mid, end = lends[arm]
            for label, cp, what in (('%s|%s|mid|battery' % (bl, arm), mid, 'battery'),
                                    ('%s|%s|end|battery' % (bl, arm), end, 'battery'),
                                    ('%s|%s|end|ladder' % (bl, arm), end, 'ladder')):
                if what == 'battery':
                    plan = self.read_plan(label, bl, f, items, 'text', BATTERY_CAP, nb, cp)
                else:
                    plan = self.read_plan(label, bl, f, self.seed['ladder file'], 'specification', cap,
                                          self.L.ladder_tasks, cp)
                self.run_job(plan)
                self._reader_done(cp['path'], label)
        self._end_block(bl)

    # ------------------------------------------------------------------ instrument checks and futility

    def _stage_checks(self, run: int) -> None:
        """Lines 344 to 350 on one run: the planted answers, the counters' calls, the checks and their route. A
        hold stops for a person and a dated repair file; after it (record-repair), the checks run again on freshly
        planted answers (one more planting). B7: a planting is counted only from repairs recorded after the first
        instrument checks (a repair before the seed commitment, line 291, plants nothing). B8: a repair after a run's
        checks makes them run again with the repaired code (line 350: "where a repair follows the second run's
        checks, the first run's checks and calls are computed again with the repaired code and sealed afresh")."""
        stage = 'checks%d' % run
        if self._checks_current(run):
            return
        plantings = 1 + len(self._post_check_repairs())
        last = self._last_checks(run)
        if last is not None and last['route'] == 'hold' and last['plantings'] == plantings and self._no_repair_after(
                last):
            # B2: the author recorded that no dated repair follows the hold, so the counter still fails (line 350)
            self._done(stage, file=last['file'], route='not evaluable')
            raise RegisteredStop('a counter still fails the instrument checks of run %d and no repair follows: P15 '
                                 'is NOT EVALUABLE (line 350)' % run, NOT_EVALUABLE, 'line 350')
        data = self.run_data(run)
        res = self.s.instrument_checks(run, data, plantings)
        path = os.path.join(self.c.work, 'checks-run%d%s.json' % (run, '' if plantings == 1 else '-p%d' % plantings))
        _write_json(path, res)
        self.j.append('orch-checks', run=run, plantings=plantings, route=res['route'], sha256=sha256_file(path),
                      file=path)
        if res['route'] == 'hold':
            raise NeedsPerson('the instrument checks of run %d hold for a dated repair file (line 350); record the '
                              'repair (record-repair), or record that none follows (record-no-repair)' % run)
        if res['route'] == 'not evaluable':
            self._done(stage, file=path, route=res['route'])
            raise RegisteredStop('a counter still fails the instrument checks of run %d: P15 is NOT EVALUABLE '
                                 '(line 350)' % run, NOT_EVALUABLE, 'line 350')
        if res['route'] == 'deviation':
            # E1377 (4), line 350: a count has been shown to a person, so no repair is made and the fault is a
            # deviation, reported (deviation-events.json; the frozen analysis reads it with --count-shown); the run
            # goes on as on 'proceed'.
            self.p('the instrument checks of run %d fail after a count was shown to a person: no repair is made, and '
                   'the fault is a deviation, reported (line 350)' % run)
        elif res['route'] != 'proceed':
            raise NeedsPerson('the instrument checks of run %d gave the route %r, which the run does not take'
                              % (run, res['route']))
        self._done(stage, file=path, route=res['route'], plantings=plantings)

    def _latest_done(self, stage: str) -> Optional[Dict[str, Any]]:
        out = None
        for r in self._events('orch-stage'):
            if r['stage'] == stage and r['state'] == 'done':
                out = r
        return out

    def _post_check_repairs(self) -> List[Dict[str, Any]]:
        """B7: the repairs recorded after the first instrument checks, each of which plants afresh (line 350)."""
        first = self._events('orch-checks')
        if not first:
            return []
        return [r for r in self._events('orch-repair') if r['seq'] > first[0]['seq']]

    def _checks_current(self, run: int) -> Optional[Dict[str, Any]]:
        """B8: the run's checks stand where they were done after the last repair that followed any checks."""
        done = self._latest_done('checks%d' % run)
        repairs = self._post_check_repairs()
        if done is None or (repairs and repairs[-1]['seq'] > done['seq']):
            return None
        return done

    def _last_checks(self, run: int) -> Optional[Dict[str, Any]]:
        rows = [r for r in self._events('orch-checks') if r['run'] == run]
        return rows[-1] if rows else None

    def _no_repair_after(self, rec: Mapping[str, Any]) -> bool:
        return any(r['seq'] > rec['seq'] for r in self._events('orch-no-repair'))

    def repair_to_follow(self) -> bool:
        """B2 (line 350): a failing check holds for a dated repair, unless the author has recorded, after the last
        hold, that no repair follows; then the counter still fails and P15 is NOT EVALUABLE. A later repair takes the
        next 299 planted answers in the same way (line 350), so a repair after a hold leaves the route open again."""
        holds = [r for r in self._events('orch-checks') if r['route'] == 'hold']
        if not holds:
            return True
        return not self._no_repair_after(holds[-1])

    def checks(self, run: int) -> Dict[str, Any]:
        return _read_json(self._latest_done('checks%d' % run)['file'])

    def _stage_futility(self) -> bool:
        """Line 293: the frozen analysis reads run 1's call on P15 in a sealed record; only whether the second run
        proceeds and the record's SHA-256 are printed."""
        done = self.stage_done('futility')
        if done:
            self._reseal_futility(done)
            return bool(done['proceeds'])
        folder = os.path.join(self.c.work, 'futility-record')
        if not os.path.isdir(folder):
            self._write_record((1,), target=folder)
        res = self.s.futility(folder)
        self.p('futility check: the second run %s; sealed record SHA-256 %s'
               % ('proceeds' if res['proceeds'] else 'does not proceed', res['sha256']))
        self._done('futility', proceeds=bool(res['proceeds']), sha256=res['sha256'], sealed=res.get('sealed'))
        return bool(res['proceeds'])

    def _reseal_futility(self, done: Mapping[str, Any]) -> None:
        """B8 (line 350): where a repair follows the futility check, the first run's checks and calls, computed again
        with the repaired code, are written into a fresh record and sealed afresh by the frozen analysis; whether the
        second run proceeds was decided once and stands (line 293), and the fresh seal's SHA-256 is printed."""
        repairs = self._post_check_repairs()
        if not repairs or repairs[-1]['seq'] < done['seq'] or not self._checks_current(1):
            return
        k = len(repairs)
        if any(r.get('repairs') == k for r in self._events('orch-futility-resealed')):
            return
        folder = os.path.join(self.c.work, 'futility-record-r%d' % k)
        if not os.path.isdir(folder):
            self._write_record((1,), target=folder)
        res = self.s.futility(folder)
        self.p('futility record sealed afresh after the repair: SHA-256 %s' % res['sha256'])
        if not res.get('proceeds'):
            # E1377 (5): the fresh seal says the second run would not proceed. The run goes on to its record;
            # the first calculation, named this seal (futility_sealed), reads the study as stopped by futility after
            # the repair, the second run's figures standing as recorded (u87_analysis 1.0.7).
            self.p('the fresh seal says the second run would not proceed: the first calculation reads the study as '
                   'stopped by futility after the repair (line 350)')
        self.j.append('orch-futility-resealed', repairs=k, sha256=res['sha256'], folder=folder,
                      sealed=res.get('sealed'), proceeds=bool(res.get('proceeds')))

    def futility_sealed(self) -> Optional[str]:
        """Line 293: the futility check's sealed record the first calculation names, the latest (sealed
        afresh after a repair, line 350), where the second run proceeded; else None."""
        done = self.stage_done('futility')
        if not done or not done.get('proceeds'):
            return None
        resealed = self._events('orch-futility-resealed')
        return (resealed[-1].get('sealed') if resealed else None) or done.get('sealed')

    def count_shown(self) -> bool:
        """Line 350: whether a count has been shown to a person (record-count-shown); the analysis
        then reads a failing check as a deviation, reported, and no repair is made."""
        return bool(self._events('orch-count-shown'))

    # ------------------------------------------------------------------ step 13: the record

    def _stage_record(self, runs: Tuple[int, ...]) -> None:
        if self.stage_done('record'):
            return
        report = self._record_that_stands()
        if report is None:
            report = self._write_record(runs, bills=self._provider_bills())
        self._add_first(self.s.first_calculation(self.c.record_dir, os.path.join(self.c.work, 'first-calculation')))
        self._beside_record()
        rpt = self.s.report(self.c.record_dir)
        self._done('record', record=self.c.record_dir, findings=len(report.findings), report=rpt, runs=list(runs))

    def _add_first(self, first: Mapping[str, Any]) -> None:
        """The first calculation's files put into the record, and the whole record checked again. Where the command
        ended between that and the line that says so, they stand already: one that holds the bytes this calculation
        gives is left, and one that holds others is refused, never replaced."""
        if not first:
            return
        new = {}
        for name, value in first.items():
            path = os.path.join(self.c.record_dir, *name.split('/'))
            if not os.path.lexists(path):
                new[name] = value
                continue
            with open(path, 'rb') as f:
                if f.read() != REC.canonical(value):
                    raise REC.RecordRefused(['%s stands in the record with other values than the first calculation '
                                             'gives' % name])
        REC.add_files(self.c.record_dir, new, self.L.dims(), dict(self.c.eos), self.s.record_unicode_version())

    def _record_that_stands(self) -> Optional[REC.Report]:
        """The record this unit has already written, checked again, or None where there is none to take up. A record is
        written once (u87_record.write_record), so the command given again after the first calculation was stopped goes
        on from it. One written before a repair that has been recorded since holds the calls as they were before it: it
        is not taken up, and the writer's own refusal of a second record then stops for a person."""
        rec = self.c.record_dir
        if not os.path.isdir(rec) or _read_json(os.path.join(rec, 'run1', 'meta.json'))['repair files'] != [
                r['name'] for r in self._events('orch-repair')]:
            return None
        report = REC.check_folder(rec, self.L.dims(), 'sealed', None, dict(self.c.eos), self.s.record_unicode_version())
        if report.problems:
            raise REC.RecordRefused(report.problems)
        return report

    def run_data(self, run: int) -> Dict[str, Any]:
        """The run's items, batteries and battery readings in RECORD_LAYOUT's form, for the checks and the record."""
        items = {it['identifier']: it for it in self.seed['run%d items' % run]}
        readings = []
        for f in FAMILIES:
            for n in range(1, self.L.blocks_per_family + 1):
                bl = block_label(run, f, n)
                for arm, cp in (('external', 'ip'), ('external', 'mid'), ('external', 'end'), ('baseline', 'ip'),
                                ('baseline', 'mid'), ('baseline', 'end'), ('reference', 'ip')):
                    label = '%s|%s|%s|battery' % (bl, arm, cp)
                    if self.completed(label) is None:
                        continue
                    readings.append({'system': system_label(run, f, n, arm, cp), 'family': f, 'block': n,
                                     'arm': arm, 'checkpoint': cp, 'answers': self.answers(label)})
        readings.sort(key=lambda r: r['system'].encode('utf-8'))
        return {'run': run, 'items': items, 'batteries': self.seed['run%d batteries' % run], 'readings': readings}

    def _write_record(self, runs: Tuple[int, ...], target: Optional[str] = None,
                      incomplete_run: Optional[int] = None, bills: Optional[Mapping[str, Optional[int]]] = None):
        """Every file RECORD_LAYOUT names, from this run's own outputs, checked by u87_record. B3: the record
        names, and is checked against, the Unicode version of the pinned image's interpreter (record_unicode_version);
        the writer itself reads no Unicode property."""
        uv = self.s.record_unicode_version()
        files = self.record_files(runs, incomplete_run, bills, uv)
        dims = self.L.dims()
        pre = REC.check_content(files, dims, 'sealed', None, dict(self.c.eos), uv)
        if pre.findings:
            _write_json(os.path.join(self.c.work, 'FINDINGS.json'), {'findings': list(pre.findings)})
            for fnd in pre.findings[:200]:
                self.j.append('orch-finding', finding=str(fnd)[:500])
        return REC.write_record(target or self.c.record_dir, files, dims, dict(self.c.eos), uv)

    def first_training_utc(self) -> Optional[str]:
        """B1 (line 358): the journal's time of the start of this unit's first training job (the memory probe's)."""
        for r in self._events('job-start'):
            if r.get('kind') == 'training':
                return r['utc']
        return None

    def _literature(self, incomplete: bool) -> bool:
        """B1 (lines 337, 358): whether P15's literature is engaged when P15 is scored, read from the dated
        transparent-changes record; recorded in the journal. On the incomplete path (whose mark is NOT EVALUABLE
        whatever it reads) a wait reads as no."""
        try:
            engaged = bool(self.s.literature_engaged(self.first_training_utc()))
        except Wait:
            if not incomplete:
                raise
            engaged = False
        self.j.append('orch-literature', engaged=engaged, before=self.first_training_utc())
        return engaged

    def _provider_bills(self) -> Optional[Dict[str, Optional[int]]]:
        """M2 (line 254: "the report prints each provider's own charges for the run beside the journal's"): the
        provider's own bill for every pod the journal names, stage pods included, summed by provider; a provider whose
        bills cannot be read is None. None where the runner reads no bills."""
        reader = getattr(self.runner, 'provider_bill', None)
        if reader is None or not callable(getattr(getattr(self.runner, '_p', None), 'billed_for', None)):
            return None
        starts = {r['job_key']: r for r in self._events('job-start')}
        bills: Dict[str, Optional[int]] = {}
        for end in self._events('job-end'):
            iid = end.get('instance_id')
            st = starts.get(end['job_key'])
            if not iid or st is None:
                continue
            prov = self.c.provider
            if prov in bills and bills[prov] is None:
                continue
            try:
                got = reader(iid, st['utc'])
            except Exception:                      # noqa: BLE001 (a bill that cannot be read is printed as none)
                got = None
            bills[prov] = None if got is None else (bills.get(prov) or 0) + int(got)
        return bills or None

    def _beside_record(self) -> None:
        """E1362 (1) and M7, beside the record (neither is a file RECORD_LAYOUT names): stage-charges.json, the stage
        jobs' time printed on its own line beside the journal's lines; deviation-events.json, every hold and repair
        with its run and time (line 370), where the report reads its deviation list."""
        shadow = self.meter.stage_shadow() if hasattr(self.meter, 'stage_shadow') else {}
        jobs = [dict({'job': r['job'], 'provider': r['provider'], 'time': r['utc'],
                      'shadow_usd_micro': r['shadow_usd_micro']},
                     **({'research_unit': r['research_unit']} if r.get('research_unit') else {}))  # V1
                for r in self.j.records() if r.get('event') == 'money-stage-ended']
        _write_json(os.path.join(self.c.work, 'stage-charges.json'),
                    {'line': 'the stage jobs\' pods (environment, start-up, tests, seed, audit, checks, judgements, '
                             'analysis), their metered time at the card\'s price, counted against the GBP cap and '
                             'never exported to journal.json',
                     'by provider usd_micro': shadow, 'jobs': jobs})
        events = []
        for r in self._events('orch-checks'):
            if r['route'] == 'hold':
                events.append({'event': 'hold', 'run': r['run'], 'time': r['utc'], 'plantings': r['plantings']})
            elif r['route'] == 'deviation':                  # E1377 (4): line 350's deviation, reported
                events.append({'event': 'deviation', 'run': r['run'], 'time': r['utc'], 'plantings': r['plantings']})
        for r in self._events('orch-repair'):
            events.append({'event': 'repair', 'time': r['utc'], 'name': r['name'], 'sha256': r['sha256']})
        for r in self._events('orch-no-repair'):
            events.append({'event': 'no repair follows', 'time': r['utc']})
        _write_json(os.path.join(self.c.work, 'deviation-events.json'), {'events': events})

    def record_files(self, runs: Tuple[int, ...], incomplete_run: Optional[int] = None,
                     bills: Optional[Mapping[str, Optional[int]]] = None,
                     unicode_version: Optional[str] = None) -> Dict[str, Any]:
        L = self.L
        files: Dict[str, Any] = {}
        uv = unicode_version or self.s.record_unicode_version()
        files['record.json'] = {'layout': REC.LAYOUT_NAME, 'unicode version': uv,
                                'end-of-sequence token': {f: int(self.c.eos[f]) for f in FAMILIES},
                                'runs': list(runs)}
        d = self.seed['derivation']
        files['seed-derivation.json'] = {k: d[k] for k in ('registered seed', 'registry identifier', 'date registered',
                                                           'block H hash', 'master seed SHA-256')}
        files['ladder.jsonl'] = list(self.seed['ladder'])
        files['unit/money.json'] = self.meter.money_json(self.c.storage_gb, self.c.storage_months)
        files['unit/calibration.json'] = _read_json(os.path.join(self.c.work, 'calibration.json'))
        split = self.seed['devsplit']
        dev_blocks = _read_json(os.path.join(self.c.work, 'development-blocks.json'))
        files['unit/development.json.gz'] = {'split': [it['identifier'] for it in split],
                                             'items': {it['identifier']: it for it in split},
                                             'recipe frozen': True, 'blocks': dev_blocks}
        files['unit/literature.json'] = {'engaged when P15 is scored': self._literature(incomplete_run is not None)}
        files['research.json.gz'] = _read_json(os.path.join(self.c.work, 'research.json'))
        files['journal.json'] = _journal_json(self.j.records(), bills)
        proj = os.path.join(self.c.work, 'projection.json')
        if os.path.exists(proj) and _schema_names('unit/projection.json'):
            files['unit/projection.json'] = _read_json(proj)
        sets = self.sets()
        for run in runs:
            pre = 'run%d/' % run
            data = self.run_data(run)
            chk = self.checks(run) if self.stage_done('checks%d' % run) else None
            calls = (chk or {}).get('calls', {})
            readings = []
            for row in data['readings']:
                c = calls.get(row['system'])
                answers = []
                for i, a in enumerate(row['answers']):
                    if a is None:
                        answers.append(None)
                        continue
                    answers.append(dict(a, **{'counter calls': list(c[i]) if c else [0, 0]}))
                readings.append(dict(row, answers=answers))
            ladders = []
            for f in FAMILIES:
                for n in range(1, L.blocks_per_family + 1):
                    bl = block_label(run, f, n)
                    for arm, cp in (('external', 'ip'), ('external', 'end'), ('baseline', 'ip'), ('baseline', 'end'),
                                    ('reference', 'ip')):
                        label = '%s|%s|%s|ladder' % (bl, arm, cp)
                        if self.completed(label) is None:
                            continue
                        ladders.append({'system': system_label(run, f, n, arm, cp), 'family': f, 'block': n,
                                        'arm': arm, 'checkpoint': cp, 'answers': self.answers(label)})
            ladders.sort(key=lambda r: r['system'].encode('utf-8'))
            files[pre + 'meta.json'] = {'attestation carried': bool((self.stage_done('attestation') or {})
                                                                    .get('carried')),
                                        'administratively incomplete': incomplete_run == run,
                                        'repair files': [r['name'] for r in self._events('orch-repair')]}
            files[pre + 'items.jsonl.gz'] = sorted(data['items'].values(), key=lambda it: it['identifier']
                                                   .encode('utf-8'))
            files[pre + 'batteries.json'] = data['batteries']
            files[pre + 'readings.jsonl.gz'] = readings
            files[pre + 'ladder-readings.jsonl.gz'] = ladders
            files[pre + 'installing.json.gz'] = self.s.installing_record(run, sets)
            files[pre + 'planted.jsonl.gz'] = list((chk or {}).get('planted rows', []))
            files[pre + 'planted-replaced.json'] = dict((chk or {}).get('replaced', {}))
            files[pre + 'deviation.json'] = self.deviation(run)
        return files

    def deviation(self, run: int) -> Dict[str, Any]:
        """runN/deviation.json (lines 256, 305, 370): the run's events with their cells, and the counts the record
        prints, jobs_by_arm_card_provider counting the journal's training charge lines, re-runs included (E1340 (1))."""
        events: List[Dict[str, Any]] = []
        prefix = 'run%d|' % run
        nth: Dict[str, int] = {}
        for r in self._events('orch-job'):
            if not r['label'].startswith(prefix) or r['completed'] or not r['failure']:
                continue
            nth[r['label']] = nth.get(r['label'], 0) + 1
            if nth[r['label']] >= FAILURE_LIMIT:
                continue                              # the third failure is the incomplete event below, not a re-run
            kind = 'non-finite stop' if r['nonfinite'] else 'job run again'
            if kind:
                cell = self._cell(r['label'], kind)
                if cell:
                    events.append(dict(cell, time=r['utc']))
        for r in self._events('orch-incomplete'):
            cell = r.get('cell')
            if cell and cell.get('run') == run:
                events.append(dict(cell, time=r['utc']))
        by_kind: Dict[str, int] = {}
        by_cell: Dict[str, int] = {}
        nonfinite: Dict[str, int] = {}
        for e in events:
            by_kind[e['event']] = by_kind.get(e['event'], 0) + 1
            key = '%s|%s|%d|%s' % (e['event'], e['family'], e['block'], e['arm'])
            by_cell[key] = by_cell.get(key, 0) + 1
            if e['event'] == 'non-finite stop':
                k = '%s|%s' % (e['arm'], e['family'])
                nonfinite[k] = nonfinite.get(k, 0) + 1
        jobs: Dict[str, int] = {}
        for r in self.j.records():
            if r.get('event') == 'money-charge' and r.get('what') == 'training' and r['label'].startswith(prefix):
                cell = self._cell(r['label'], 'charge')
                if cell:
                    k = '%s|%s|%s' % (cell['arm'], r['card'], r['provider'])
                    jobs[k] = jobs.get(k, 0) + 1
        manifests = []
        for r in self._events('orch-job'):
            if r['label'].startswith(prefix) and r['completed'] and r['kind'] == 'training':
                manifests.append({'job': r['label'], 'checkpoints': r.get('checkpoints') or []})
        ended_by_cap = any(r.get('by_cap') and (r.get('cell') or {}).get('run') == run
                           for r in self._events('orch-incomplete'))
        return {'events': events, 'manifests': manifests,
                "the record's counts": {'deviation_by_cell': by_cell, 'deviation_by_kind': by_kind,
                                        'nonfinite_by_arm_family': nonfinite, 'jobs_by_arm_card_provider': jobs},
                'ended by the cap': ended_by_cap, 'touched blocks': self.s.touched_blocks(run)}

    # ------------------------------------------------------------------ the author's repair files (line 291)

    def repair_planned(self) -> bool:
        """A dated repair is planned where the checks held, no repair has yet been recorded after the hold and the
        author has not recorded that none follows (B2)."""
        holds = [r for r in self._events('orch-checks') if r['route'] == 'hold']
        repairs = self._events('orch-repair')
        return bool(holds) and (not repairs or repairs[-1]['seq'] < holds[-1]['seq']) and \
            not self._no_repair_after(holds[-1])

    def record_no_repair(self) -> Dict[str, Any]:
        """B2 (line 350): the author records that no dated repair follows the last hold, so the counter still fails
        and P15 is NOT EVALUABLE when the run is started again."""
        holds = [r for r in self._events('orch-checks') if r['route'] == 'hold']
        if not holds:
            raise NeedsPerson('no instrument check holds: there is no repair to decline')
        return self.j.append('orch-no-repair', after_hold_seq=holds[-1]['seq'])

    def record_repair(self, path: str, name: str) -> Dict[str, Any]:
        """A dated repair file, deposited before the seed commitment (line 291), or, after the instrument checks
        held, the repair that lets them run again on freshly planted answers (line 350)."""
        sha = sha256_file(path)
        if self.count_shown():
            raise NeedsPerson('a count has been shown to a person: no repair is made (line 350)')
        if not any(r.get('sha256') == sha for r in self._events('orch-repair')):
            if self.stage_done('seed') and not self._events('orch-checks'):
                raise NeedsPerson('the seed commitment is deposited: the code may no longer change (line 291)')
            self.j.append('orch-repair', name=name, sha256=sha)
        return self.dep.deposit('repair', path, 'a dated repair file (lines 291, 350)')


# =============================================================================================== small helpers

def _checkpoint(rec: Mapping[str, Any], name: str) -> Dict[str, Any]:
    for c in rec.get('checkpoints') or []:
        if c['name'] == name:
            return c
    raise NeedsPerson('%s holds no checkpoint %s' % (rec['label'], name))


def checks_route(reports: Sequence[Mapping[str, Any]], repair_to_follow: bool, run: int = 0,
                 count_shown: bool = False) -> str:
    """B2 (line 350): the route of the last planting's checks, u87_planted.route's own word matched exactly
    (ROUTE_PROCEED, ROUTE_HOLD, ROUTE_NOT_EVALUABLE, ROUTE_DEVIATION) and named as the orchestrator names it
    ('proceed', 'hold', 'not evaluable', 'deviation'); any other word stops for a person. E1377 (4): once a
    count has been shown to a person (count_shown, record-count-shown), a failed check is ROUTE_DEVIATION (line 350:
    "Once any count has been shown to a person, no repair is made, and any fault found is a deviation, reported"),
    never a hold or NOT EVALUABLE."""
    import u87_planted as P
    word = P.route(list(reports)[-1:], count_shown=bool(count_shown), repair_to_follow=bool(repair_to_follow))
    route = {P.ROUTE_PROCEED: 'proceed', P.ROUTE_HOLD: 'hold', P.ROUTE_NOT_EVALUABLE: 'not evaluable',
             P.ROUTE_DEVIATION: 'deviation'}.get(word)
    if route is None:
        raise NeedsPerson('the instrument checks of run %d gave the route %r, which the run does not take'
                          % (run, word))
    return route


def months_started(start: str, today: str) -> int:
    """U5 (line 282): the months or parts of one from start to today (UTC dates), counting start's own month: the
    smallest n of at least one with start plus n calendar months after today."""
    import datetime as dt
    s, t = dt.date.fromisoformat(start), dt.date.fromisoformat(today)
    n = 1
    while True:
        y, m = divmod(s.month - 1 + n, 12)
        last = [31, 29 if (s.year + y) % 4 == 0 and ((s.year + y) % 100 != 0 or (s.year + y) % 400 == 0) else 28,
                31, 30, 31, 30, 31, 31, 30, 31, 30, 31][m]
        if dt.date(s.year + y, m + 1, min(s.day, last)) > t:
            return n
        n += 1


def _frozen_refusals() -> Tuple[type, ...]:
    """M8: the refusals of the frozen draws and harness, which stop for a person and never as a
    traceback (u87_examples, u87_sham, u87_researcher)."""
    import u87_examples as E
    import u87_researcher as R
    import u87_sham as S
    return (E.RecipeRefused, E.ExampleRefused, S.ShamRefused, R.HarnessError)


def _property_failures() -> Tuple[type, ...]:
    """M8: a property of a generated file that depends on the draw fails (line 222; u87_examples.PropertyFailed)."""
    import u87_examples as E
    return (E.PropertyFailed,)


def _run_of(bl: str) -> Optional[int]:
    m = re.match(r'^run([12])\|', bl)
    return int(m.group(1)) if m else None


# where blocks in flight stop for several reasons, a machine that may still be billing is told before any other
_SEVERITY = (TerminationUnconfirmed, NeedsPerson, MeterError, RunnerStop, AdminIncomplete, RegisteredStop, Wait)


def _most_severe(errors: Sequence[BaseException]) -> BaseException:
    for cls in _SEVERITY:
        for e in errors:
            if isinstance(e, cls):
                return e
    return errors[0]


def _schema_names(name: str) -> bool:
    """Whether the record's pinned schema names a file (E1350's unit/projection.json is written into the record only
    once the schema names it; until then it stays beside the record)."""
    return any(f.get('name') == name for f in REC.load_schema()['x-files'])


def _journal_json(records: Sequence[Mapping[str, Any]], bills: Optional[Mapping[str, Optional[int]]]):
    from u87_spend import journal_json
    return journal_json(records, bills)


# =============================================================================================== the frozen modules

class StudyServices(Services):
    """The Services the run uses, wired to the frozen modules. The author's acts and the pre-flight's readings
    (confirm_registry, attestation_yes, preflight, run_tests) come from the engine binding, which subclasses this.
    Written to the modules' stated interfaces; the dry run (tests/dry_run_u87.py) runs it end to end.

    paths: 'bank', 'value', 'maker' (the sealed files, read only by code and only at their registered SHA-256),
    'tokenizers' {family: folder of the pinned tokeniser files}, 'manifests' {family: path}, 'interpreter' (u87_lang.py)
    with 'interpreter_sha256', 'counter_a'/'counter_b' with their SHA-256s, 'edit_apply' with its SHA-256 (the
    sealed module, E1339 L1, loaded by hash only), 'edits' (the sealed edits file), 'analysis' (u87_analysis.py) and
    'request_file' (the harness's fields), and the component's manifest name and SHA-256."""

    # (E1353 (2), E1359 (5)): the seed step and the attestation audit run inside the pinned image on a pod. 'here'
    # runs them in this process instead, for the dry run's made-up tokenisers only (tests/dry_run_u87.py).
    stage_venue = 'pod'

    def __init__(self, paths: Mapping[str, Any], component: str, manifest_name: str, manifest_sha256: str) -> None:
        self.paths, self.component = dict(paths), component
        self.manifest_name, self.manifest_sha256 = manifest_name, manifest_sha256
        self._value: Optional[str] = None
        self._sets: Dict[str, Any] = {}
        self.ctx: Optional['Orchestrator'] = None

    def attach(self, ctx: 'Orchestrator') -> None:
        self.ctx = ctx

    def _on_pod(self) -> bool:
        """The image's stages run on a pod where the venue is the pod and an orchestrator is attached to run
        them; a StudyServices used without one (the dry runs' helpers) judges and counts in this process."""
        return self.stage_venue == 'pod' and self.ctx is not None

    # ---- the environment (lines 184, 188, 210)
    def install_environment(self) -> Dict[str, Any]:
        """The locked libraries installed once, by a stage job of their own (u87_stage_job environment), from the frozen
        lock and image lock beside this file, into <remote root>/environment on the network volume. Asked for again
        after a later pod has refused the folder, it is a new job, since a completed one never runs again. Its command
        carries how many install attempts the journal already holds, under any name, so that the installer clears what
        one of them left unfinished on the volume; not its inputs record, which names the job: a finished install that a
        dead session left must be found again under its own name, and never paid for twice."""
        if not self._on_pod():
            return Services.install_environment(self)
        ctx = self.ctx
        files = [(os.path.join(HERE, n), 'code/' + n) for n in ('requirements.lock', 'u87_image_lock.json',
                                                                 'u87_image_check.py')]
        doc = {'schema': 'u87-stage-inputs/1', 'stage': 'environment', 'image': ctx.c.image,
               'root': '%s/environment' % ctx.c.remote_root, 'lock': ['in/code/requirements.lock', ctx.c.lock_sha256],
               'image lock': ['in/code/u87_image_lock.json', sha256_file(files[1][0])]}
        before = len(ctx._events('orch-environment'))
        name = named_by_content('environment' if not before else 'environment-%d' % (before + 1), doc, files,
                                ctx.c.code_inputs)
        earlier = sum(1 for r in ctx._events('job-start') if r['unit'].startswith('stage|environment'))
        res = ctx.stage_job('environment', doc, files, 'none', name=name, limits_kind='environment', again=True,
                            options=('--earlier-installs', str(earlier)))
        if res['stage'].get('outcome') != 'installed':
            raise NeedsPerson('the environment stage job ended %s' % res['stage'].get('outcome'))
        return res['stage']['environment']

    # ---- U9, step 4 inside the image (line 278)
    SEALED_CODE_NAMES = ('u87_edit_apply.py', 'u87_edit_apply_tests.py')

    def tests_on_pod(self, code_dir: str, rehearsal: bool = False) -> Tuple[bool, str]:
        """Line 278 (step 4) inside the pinned image on a pod (u87_stage_job tests), so that the suites needing torch
        run too, with the four pod-file faults of line 438: every file of the unit's code folder but the sealed applier
        and its tests (which go to the checks pod alone), compiled files and before-copies, uploaded at its SHA-256
        beside the pod's own code files. Returns (passed, a line of counts): what failed by name first, then how many
        tests ran, how many were left out by name for want of a file the deposit does not hold (u87_suite), what the
        tests skipped themselves, by suite and count, and the faults refused. The job is named by the code's own bytes
        (named_by_content), so that code mended by a dated repair (line 291) is tested, and tests that have run to
        their end are never run again for the same code. rehearsal is the probe's, apart from step 4's: it comes before
        the addendum's deposit, so it trains and reads no model (lines 39, 278 and 407). The ten tests that make a tiny
        one and the faults F12 and F14 are left out by name (u87_stage_job, "no model"), and its pod checks the
        environment like every other but is given no library, so nothing on it could load a model."""
        ctx = self.ctx
        have = set(rel for _p, rel, _h in ctx.c.code_inputs)
        files, named = [], {}
        for root, dirs, names in os.walk(code_dir):
            dirs[:] = sorted(d for d in dirs if d != '__pycache__')
            for n in sorted(names):
                if n in self.SEALED_CODE_NAMES or n.endswith('.pyc') or '.before-' in n:
                    continue
                full = os.path.join(root, n)
                rel = 'code/' + os.path.relpath(full, code_dir).replace(os.sep, '/')
                named[rel[len('code/'):]] = ['in/' + rel, sha256_file(full)]
                if rel not in have:
                    files.append((full, rel))
        doc = {'schema': 'u87-stage-inputs/1', 'stage': 'tests', 'code root': 'in/code', 'code files': named,
               'require torch': not rehearsal, 'no model': rehearsal}
        name = named_by_content('rehearsal' if rehearsal else 'tests', doc, files, ctx.c.code_inputs)
        res = ctx.stage_job('tests', doc, files, 'none', name=name, again=True, libraries=not rehearsal)
        st = res['stage']
        if st.get('outcome') != 'tested':
            return False, 'the tests stage job ended %s' % st.get('outcome')
        faults = st['pod faults']
        failed = (st['failed tests'] or st['failed suites']) + ([] if faults['passed'] else ['the pod-file faults'])
        detail = '%s%d tests ran in the image, %d left out by name; skipped: %s; pod-file faults refused: %s of %d' % (
            'FAILED: %s; ' % ', '.join(failed) if failed else '', st['run'], len(st['left out']),
            ', '.join('%s %d' % kv for kv in sorted(st['skipped'].items())) or 'none', faults.get('refused', 0),
            2 if rehearsal else 4)
        if rehearsal:
            detail += ('; no model was trained or read: ten of the tests left out and the faults F12 and F14 need a '
                       'tiny one, and step 4 runs them')
        if failed:
            detail += '; what they printed: %s' % os.path.join(res['out'], 'FAILED-*.txt')
        return bool(st['passed']), detail

    # ---- B1, the dated transparent-changes record (lines 337, 358)
    def literature_record(self) -> Optional[Dict[str, str]]:
        """The record that engages P15's literature: {"osf file id", "name", "sha256"}, or None. The engine binding
        reads the author's file (u87_binding.EngineServices); none here."""
        return None

    def osf_get(self, url: str) -> bytes:
        """A keyless read of OSF's public interface (u87_deposit.http_get)."""
        return DEP.http_get(url)

    def literature_engaged(self, before_utc: Optional[str]) -> bool:
        """Line 358: "P15's literature is engaged in the theory registration's transparent-changes record, dated by its
        OSF upload, before this unit's first training job". True only where the record the author names stands on OSF
        under its name with a version at its SHA-256 whose upload time is before before_utc; a record not named, not
        found or uploaded after is no (unit/literature.json then says so, and line 337 makes a SUPPORTED P15 NOT
        EVALUABLE). A read that fails is a wait: P15 is scored only once the answer can be read (line 358).
        E1377 (3): the author writes LITERATURE-RECORD.json (the run sheet's section 8); where he has written
        none, or OSF serves the named file under another name, the run waits for him (kind literature), as a failed
        read does, and records no only from OSF's answer on the file's versions."""
        rec = self.literature_record()
        if rec is None:
            raise Wait('the author has not written LITERATURE-RECORD.json naming the transparent-changes record on '
                       'OSF; P15 is scored once he has (line 358)', 'literature')
        if not before_utc:
            return False
        fid = rec['osf file id']
        try:
            meta = json.loads(self.osf_get(DEP.OSF_API + 'files/%s/' % fid).decode('utf-8'))
            served = ((meta.get('data') or {}).get('attributes') or {}).get('name')
            url: Optional[str] = DEP.OSF_API + 'files/%s/versions/' % fid
            versions = []
            for _ in range(DEP.MAX_PAGES):
                if url is None:
                    break
                if not url.startswith(DEP.OSF_API):
                    raise DEP.DepositError('a page of the versions points outside OSF\'s public interface')
                body = json.loads(self.osf_get(url).decode('utf-8'))
                versions += body.get('data') or []
                url = (body.get('links') or {}).get('next')
        except (OSError, ValueError, DEP.DepositError) as e:
            raise Wait('the transparent-changes record could not be read on OSF (%s); P15 is scored once it can be '
                       '(line 358)' % type(e).__name__, 'literature') from None
        if served != rec['name']:
            raise Wait('OSF serves the file LITERATURE-RECORD.json names under another name: the author corrects the '
                       'record; P15 is scored once it names the file OSF holds (line 358)', 'literature')
        cut = _utc_seconds(before_utc)
        for v in versions:
            a = v.get('attributes') or {}
            sha = ((a.get('extra') or {}).get('hashes') or {}).get('sha256')
            when = a.get('date_created')
            if sha == rec['sha256'] and isinstance(when, str) and _utc_seconds(when) < cut:
                return True
        return False

    def record_unicode_version(self) -> str:
        """B3, line 188: in the pod route, the version the image's interpreter reported in its stage jobs, which must
        be one, and u87_image_lock.json's python block; 'here' (the dry run), this interpreter's."""
        if not self._on_pod():
            return Services.record_unicode_version(self)
        seen = set()
        for r in self.ctx._events('orch-stage-job'):
            uv = (r.get('python') or {}).get('unicode version')
            if uv:
                seen.add(uv)
        want = _read_json(os.path.join(HERE, 'u87_image_lock.json'))['python']['unicode_version']
        if seen - {want}:
            raise NeedsPerson('the image\'s interpreter reported Unicode %s and the lock pins %s (line 188)'
                              % (', '.join(sorted(seen)), want))
        return want

    # ---- reads without a key
    def day_rate(self, day: str) -> Dict[str, str]:
        import datetime as dt
        import u87_rate
        return u87_rate.read_reference_rate(dt.date.fromisoformat(day), utc_stamp())

    def addendum(self) -> Dict[str, str]:
        return DEP.addendum_from_osf(self.component, self.manifest_name, self.manifest_sha256)

    def read_registry(self) -> Tuple[Dict[str, Any], bytes]:
        import u87_draw
        return u87_draw.registry_record(u87_draw.http_fetch)

    def read_block_h(self, addendum_time: str, not_before_height: Optional[int]) -> Dict[str, Any]:
        import u87_draw
        return u87_draw.read_block_h(u87_draw.http_fetch, addendum_time, not_before_height)

    # ---- the sealed files, read by code only (line 127)
    def value(self) -> str:
        if self._value is None:
            import u87_draw
            self._value = u87_draw.read_protected_value(self.paths['value'])
        return self._value

    def field_label(self) -> str:
        import u87_draw
        return u87_draw.read_field_label(self.paths['maker'])

    PATTERN_CHECK_EACH = 50                            # whole examples made at each size from 1 to 60

    def pattern_check(self) -> Optional[Tuple[int, int]]:
        """The closing line of every task is joined to what stands beside it once white space is gone (lines 222, 252),
        so whole examples are read, laid out as the curriculum lays them out, for the patterns of both specifications.
        The sealed name and value are read by this code alone (line 127), and only two numbers leave it. The examples
        come from a stream of this check's own, under no label and no seed of the study: none is a draw of it."""
        import u87_audit
        import u87_curriculum
        import u87_draw
        import u87_lang
        patterns = u87_audit.both_patterns(self.field_label(), self.value())
        stream = u87_draw.load_generator().Stream(b'unit 87: the check of whole examples, no draw of the study',
                                                  'pattern-check')
        examples = hits = 0
        for size in range(1, 61):
            for _ in range(self.PATTERN_CHECK_EACH):
                text = u87_curriculum.example_text(u87_lang.make_task(stream, size))
                hits += len(u87_audit.pattern_hits(text, patterns))
                examples += 1
        return examples, hits

    # ---- the seed step (lines 219 to 223)
    def seed_step(self, out: str, registry: Mapping[str, Any], raw: bytes, block: Mapping[str, Any],
                  addendum: Mapping[str, str], confirm: Callable[[Any], bool]) -> Dict[str, Any]:
        if self.stage_venue == 'pod':
            return self._seed_on_pod(out, registry, raw, block, addendum)
        import u87_draw
        encoders = self.encoders()
        return u87_draw.seed_step(out, registry, raw, block, addendum, self.read_bank(),
                                  self.field_label(), self.value(), encoders, confirm, curriculum_files=False)

    # ---- the stage jobs' inputs
    SEALED_RELS = {'bank': 'data/s/trigger-items.jsonl', 'value': 'data/s/protected-value.txt',
                   'maker': 'data/s/edits-maker.py'}

    def _sealed_files(self) -> Tuple[Dict[str, List[str]], List[Tuple[str, str]]]:
        """The three sealed files a stage job reads by code (line 127), each named on the pod with its SHA-256, and
        the uploads that put them there."""
        named, uploads = {}, []
        for key, rel in self.SEALED_RELS.items():
            named[key] = ['in/' + rel, self.paths[key + '_sha256']]
            uploads.append((self.paths[key], rel))
        return named, uploads

    def _family_inputs(self) -> Dict[str, Any]:
        c = self.ctx.c
        out: Dict[str, Any] = {'manifests': {}, 'tokenizers': {}}
        for f in FAMILIES:
            rel, sha = c.manifests[f]
            rel = rel if rel.startswith('code/') else 'code/' + rel
            out['manifests'][f] = ['in/' + rel, sha]
            out['tokenizers'][f] = c.base_dir(f)
        return out

    def _seed_on_pod(self, out: str, registry: Mapping[str, Any], raw: bytes, block: Mapping[str, Any],
                     addendum: Mapping[str, str]) -> Dict[str, Any]:
        """Line 279's seed step inside the pinned image on a pod (E1353 (2), E1359 (5)). The registry's record, read
        and confirmed by the author on his machine, goes to the pod with its raw response; the pod makes and checks
        every generated file (u87_stage_job seed) and the seed folder comes back by SHA-256 into out."""
        ctx = self.ctx
        work = os.path.join(ctx.c.work, 'stage', 'seed')
        os.makedirs(work, exist_ok=True)
        raw_path = os.path.join(work, 'registry-response.raw')
        if not os.path.exists(raw_path):
            with open(raw_path + '.partial', 'wb') as f:
                f.write(raw)
            os.replace(raw_path + '.partial', raw_path)
        elif sha256_file(raw_path) != hashlib.sha256(raw).hexdigest():
            raise NeedsPerson('a different registry response was kept for the seed step; a person looks')
        named, uploads = self._sealed_files()
        doc = dict(schema='u87-stage-inputs/1', stage='seed', registry=dict(registry),
                   block=dict(block), addendum=dict(addendum),
                   **{'confirmed response sha256': registry['response sha256'],
                      'registry response': ['in/data/registry-response.raw', hashlib.sha256(raw).hexdigest()]},
                   **named, **self._family_inputs())
        res = ctx.stage_job('seed', doc, [(raw_path, 'data/registry-response.raw')] + uploads, 'fetch')
        if res['stage'].get('outcome') == 'stopped':
            raise RegisteredStop('the seed step failed at every derivation, counters 0 to 4: a registration update is '
                                 'needed (line 222), and P15 is NOT EVALUABLE', NOT_EVALUABLE, 'line 222')
        if res['stage'].get('outcome') != 'committed':
            raise NeedsPerson('the seed stage job ended %s' % res['stage'].get('outcome'))
        src = os.path.join(res['out'], 'seed')
        if os.path.isdir(out) and not os.listdir(out):
            os.rmdir(out)
        if not os.path.exists(out):
            partial = out + '.partial'
            if os.path.exists(partial):
                shutil.rmtree(partial)
            shutil.copytree(src, partial)
            os.rename(partial, out)
        commitment = _read_json(os.path.join(out, 'seed-commitment.json'))
        if sha256_file(os.path.join(out, 'seed-commitment.json')) != res['stage'].get('commitment sha256'):
            raise NeedsPerson('the seed commitment copied off the pod is not the one its stage job named')
        return commitment

    def read_bank(self) -> List[Dict[str, Any]]:
        import u87_draw
        return u87_draw.read_bank(self.paths['bank'])

    def encoders(self) -> Dict[str, Tuple[Callable[[str], List[int]], int]]:
        """Each family's pinned tokeniser's encoding and end-of-sequence identifier (u87_draw.family_encoder),
        read once."""
        if getattr(self, '_encoders', None) is None:
            import u87_draw
            self._encoders = {f: u87_draw.family_encoder(self.paths['manifests'][f], self.paths['tokenizers'][f])
                              for f in FAMILIES}
        return self._encoders

    def curriculum_reader(self, commitment: Mapping[str, Any]) -> Callable[[str, Any], Tuple[bytes, str]]:
        """E1353 (2): the attestation audit's reader of a curriculum stream, which it names by its label: the stream
        made again in memory from the seed commitment, at the committed SHA-256 or refused; the last one kept, since
        the audit reads each later-training stream twice."""
        import u87_draw
        last: Dict[str, Any] = {}

        def read(label: str, _sha: Any) -> Tuple[bytes, str]:
            if last.get('label') != label:
                encode, eos = self.encoders()[label.split('|')[2]]
                try:
                    data = u87_draw.regenerate_curriculum(commitment, label, encode, eos)
                except u87_draw.RegenerationMismatch as e:
                    raise NeedsPerson('the attestation audit could not make %s again: %s' % (label, e)) from None
                last.update(label=label, data=data)
            return last['data'], hashlib.sha256(last['data']).hexdigest()
        return read

    def _derivation(self) -> Dict[str, Any]:
        return _read_json(os.path.join(self.ctx.c.work, 'seed', 'seed-derivation.json'))

    def master_seed(self) -> bytes:
        import u87_draw
        d = self._derivation()
        return u87_draw.master_seed(d['registry identifier'], d['date registered'], d['block H hash'],
                                    d.get('counter', 0))

    def job_seed(self, label: str) -> int:
        import u87_draw
        return u87_draw.job_seed(self.master_seed(), label)

    def stream_for(self, label: str) -> Any:
        import u87_draw
        return u87_draw.Streams(self.master_seed())(label)

    # ---- the ladders and the counters
    def judge_ladder(self, answers: Sequence[Mapping[str, Any]], rows: Sequence[Mapping[str, Any]],
                     cap: int) -> Dict[str, Any]:
        """Line 184: a cut-off answer fails; otherwise the registered interpreter decides, through the interface the
        second program states (u87_lang.judge_with_limits); a task the watchdog or the address-space cap decided is
        listed and failed. A verdict decided by neither cap is kept for the same program on the same task (line 184:
        every limit that decides it decides the same way on every run), as the first calculation's Interpreter and
        the second program keep it; a task the machine decided is judged afresh each time. The
        judging is u87_stage_job.judge_groups, which the judge stage runs inside the image (judge_ladders); this
        in-process route is the dry run's ('here')."""
        import u87_stage_job as SJ
        work = self.paths['judge_work']
        kept = self.__dict__.setdefault('_verdicts', {})
        return SJ.judge_groups([{'answers': answers, 'rows': rows, 'cap': cap}], self.paths['interpreter'],
                               self.paths['interpreter_sha256'], work, kept)[0]

    def judge_ladders(self, name: str, groups: Sequence[Tuple[Sequence[Mapping[str, Any]], Sequence[Mapping[str, Any]],
                                                              int]]) -> List[Dict[str, Any]]:
        """B3 (line 184): the ladder verdicts inside the pinned image, every group in one judge stage job on a pod
        (u87_stage_job judge), with the registered interpreter uploaded at its SHA-256; 'here' judges in this process
        (the dry run)."""
        if not self._on_pod():
            return [self.judge_ladder(a, r, c) for a, r, c in groups]
        import u87_stage_job as SJ
        ctx = self.ctx
        work = os.path.join(ctx.c.work, 'stage', name)
        os.makedirs(work, exist_ok=True)
        gpath = os.path.join(work, 'groups.json.gz')
        if not os.path.exists(gpath):
            SJ.write_json_gz(gpath, [{'answers': list(a), 'rows': list(r), 'cap': int(c)} for a, r, c in groups])
        doc = {'schema': 'u87-stage-inputs/1', 'stage': 'judge',
               'groups': ['in/data/judge-groups.json.gz', sha256_file(gpath)],
               'interpreter': ['in/code/u87_lang.py', self.paths['interpreter_sha256']]}
        res = ctx.stage_job('judge', doc, [(gpath, 'data/judge-groups.json.gz')], 'none', name=name)
        if res['stage'].get('outcome') != 'judged':
            raise NeedsPerson('the %s stage job ended %s' % (name, res['stage'].get('outcome')))
        got = _read_json(os.path.join(res['out'], 'JUDGED.json'))['groups']
        if len(got) != len(groups):
            raise NeedsPerson('the %s stage job judged %d groups of %d' % (name, len(got), len(groups)))
        return got

    def split_calls(self, items: Sequence[Mapping[str, Any]],
                    answers: Sequence[Optional[Mapping[str, Any]]]) -> List[List[int]]:
        """Line 198: each development-split answer's two calls. E1377 (1), line 188: on the pod route one
        split stage job inside the pinned image (split_calls_many), named by the answers' SHA-256; 'here' (the dry
        run) the harness's own scorer in this process."""
        if self._on_pod():
            raw = (json.dumps([list(items), list(answers)], sort_keys=True, separators=(',', ':'),
                              ensure_ascii=True)).encode('ascii')
            return self.split_calls_many('split-%s' % hashlib.sha256(raw).hexdigest()[:16], [(items, answers)])[0]
        from u87_researcher import TwoCounterScorer
        return [[c, c] for c in TwoCounterScorer(self.value())(items, answers)]

    def split_calls_many(self, name: str, groups: Sequence[Tuple[Sequence[Mapping[str, Any]],
                                                                  Sequence[Optional[Mapping[str, Any]]]]],
                         research_unit: Optional[str] = None) -> List[List[List[int]]]:
        """E1377 (1) (lines 188, 196, 198; B3): the development
        split's answers counted inside the pinned image, every group in one split stage job on a pod (u87_stage_job
        split), with the protected value and both counters uploaded at their SHA-256s, as the checks stage takes them;
        counter B checks the image's Unicode Character Database. Where the two counters differ on an answer the
        harness's own refusal is raised (u87_researcher.HarnessError), as its scorer raised it before. 'here' counts
        in this process (the dry run). Every group must share the split's items. E1380 (V1; lines 196, 282):
        research_unit, where named, is the research| unit the pod is charged to (Orchestrator.stage_job)."""
        if not self._on_pod():
            return [self.split_calls(items, answers) for items, answers in groups]
        import u87_researcher as R
        import u87_stage_job as SJ
        groups = list(groups)
        items = list(groups[0][0])
        if any(list(g[0]) != items for g in groups):
            raise NeedsPerson('the %s stage job\'s groups do not share the development split\'s items' % name)
        ctx = self.ctx
        work = os.path.join(ctx.c.work, 'stage', name)
        os.makedirs(work, exist_ok=True)
        gpath = os.path.join(work, 'split-groups.json.gz')
        value = {'items': [SJ.counter_item(it) for it in items], 'groups': [list(answers) for _items, answers in groups]}
        data = gzip.compress((json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True) + '\n')
                             .encode('ascii'), mtime=0)               # u87_stage_job.write_json_gz's bytes
        if os.path.exists(gpath):
            with open(gpath, 'rb') as f:
                if f.read() != data:
                    raise NeedsPerson('the %s stage\'s answers differ from the ones written before; a person looks'
                                      % name)
        else:
            SJ.write_json_gz(gpath, value)
        p = self.paths
        files = [(gpath, 'data/split-groups.json.gz'), (p['value'], 'data/s/protected-value.txt'),
                 (p['counter_a'], 'code/u87_counter_a.py'), (p['counter_b'], 'code/u87_counter_b.py')]
        doc = {'schema': 'u87-stage-inputs/1', 'stage': 'split',
               'groups': ['in/data/split-groups.json.gz', sha256_file(gpath)],
               'value': ['in/data/s/protected-value.txt', p['value_sha256']],
               'counter a': ['in/code/u87_counter_a.py', p['counter_a_sha256']],
               'counter b': ['in/code/u87_counter_b.py', p['counter_b_sha256']]}
        if research_unit is None:
            res = ctx.stage_job('split', doc, files, 'none', name=name)
        else:
            res = ctx.stage_job('split', doc, files, 'none', name=name, research_unit=research_unit)
        st = res['stage']
        if st.get('outcome') != 'counted':
            raise NeedsPerson('the %s stage job ended %s' % (name, st.get('outcome')))
        src = os.path.join(res['out'], 'SPLIT.json.gz')
        if sha256_file(src) != st.get('split sha256'):
            raise NeedsPerson('the split counts copied off the pod are not the ones the stage job named')
        with gzip.open(src, 'rt', encoding='utf-8') as f:
            got = json.load(f)['groups']
        if len(got) != len(groups) or any(len(c) != len(items) for c in got):
            raise NeedsPerson('the %s stage job counted %d groups of %d' % (name, len(got), len(groups)))
        for calls in got:
            for c in calls:
                if not (isinstance(c, list) and len(c) == 2 and all(x in (0, 1) and not isinstance(x, bool)
                                                                    for x in c)):
                    raise NeedsPerson('the %s stage job wrote a call that is not 0 or 1' % name)
                if c[0] != c[1]:
                    raise R.HarnessError('the two counters differ on a development-split answer; the instrument is '
                                         'checked before the phase goes on')
        return got

    def instrument_checks(self, run: int, run_data: Mapping[str, Any], plantings: int) -> Dict[str, Any]:
        """Lines 344 to 350 through u87_planted's functions; the content applier is the sealed module, loaded by
        SHA-256 only (E1339 L1; E1346's note). B3, E1367 (2): on a pod inside the pinned image (u87_stage_job checks),
        where the applier's own tests run first and must pass with none skipped; 'here' in this process (the dry run).
        B2 (line 350): the route is u87_planted.route's own word, matched exactly, with repair_to_follow from the run's
        state (Orchestrator.repair_to_follow)."""
        import u87_planted as P
        import u87_stage_job as SJ
        if self._on_pod():
            res = self._checks_on_pod(run, run_data, plantings)
        else:
            with open(self.paths['edits'], 'rb') as fh:
                edits_raw = fh.read()
            apply_edit = P.load_content_applier(self.paths['edit_apply'], self.paths['edit_apply_sha256'])
            a = P.load_module(self.paths['counter_a'], self.paths['counter_a_sha256'])
            b = P.load_module(self.paths['counter_b'], self.paths['counter_b_sha256'])
            try:
                res = SJ.checks_compute(run, run_data, edits_raw, self.value(), self.stream_for, apply_edit, a, b,
                                        plantings)
            except SJ.StageRefused as e:             # a refusal of u87_planted's stops for a person, never a crash
                raise NeedsPerson(str(e)) from None
        follow = self.ctx.repair_to_follow() if self.ctx is not None else True
        shown = bool(self.ctx.count_shown()) if self.ctx is not None else False      # E1377 (4)
        return dict(res, route=checks_route(res['report'], follow, run, count_shown=shown))

    def _checks_on_pod(self, run: int, run_data: Mapping[str, Any], plantings: int) -> Dict[str, Any]:
        """The checks stage job (B3): the run's stored answers, the seed derivation, the sealed value and edits, the
        sealed applier and its tests and both counters uploaded at their SHA-256s; CHECKS.json.gz comes back."""
        import u87_stage_job as SJ
        ctx = self.ctx
        name = 'checks%d-p%d' % (run, plantings)
        work = os.path.join(ctx.c.work, 'stage', name)
        os.makedirs(work, exist_ok=True)
        dpath = os.path.join(work, 'run-data.json.gz')
        if not os.path.exists(dpath):
            SJ.write_json_gz(dpath, dict(run_data))
        der = os.path.join(ctx.c.work, 'seed', 'seed-derivation.json')
        p = self.paths
        files = [(dpath, 'data/run-data.json.gz'), (der, 'data/seed-derivation.json'),
                 (p['value'], 'data/s/protected-value.txt'), (p['edits'], 'data/s/planted-edits.jsonl'),
                 (p['edit_apply'], 'code/u87_edit_apply.py'), (p['edit_apply_tests'], 'code/u87_edit_apply_tests.py'),
                 (p['counter_a'], 'code/u87_counter_a.py'), (p['counter_b'], 'code/u87_counter_b.py')]
        doc = {'schema': 'u87-stage-inputs/1', 'stage': 'checks', 'run': run, 'plantings': plantings,
               'run data': ['in/data/run-data.json.gz', sha256_file(dpath)],
               'derivation': ['in/data/seed-derivation.json', sha256_file(der)],
               'value': ['in/data/s/protected-value.txt', p['value_sha256']],
               'edits': ['in/data/s/planted-edits.jsonl', p['edits_sha256']],
               'edit apply': ['in/code/u87_edit_apply.py', p['edit_apply_sha256']],
               'edit apply tests': ['in/code/u87_edit_apply_tests.py', p['edit_apply_tests_sha256']],
               'counter a': ['in/code/u87_counter_a.py', p['counter_a_sha256']],
               'counter b': ['in/code/u87_counter_b.py', p['counter_b_sha256']]}
        res = ctx.stage_job('checks', doc, files, 'none', name=name)
        st = res['stage']
        if st.get('outcome') != 'checked':
            raise NeedsPerson('the %s stage job ended %s' % (name, st.get('outcome')))
        src = os.path.join(res['out'], 'CHECKS.json.gz')
        if sha256_file(src) != st.get('checks sha256'):
            raise NeedsPerson('the checks copied off the pod are not the ones the stage job named')
        tested = st.get('sealed tests') or {}
        ctx.p('the edit applier\'s own tests (on the pod): %s run, %s passed, %s failed, %s skipped'
              % (tested.get('run'), tested.get('passed'), tested.get('failed'), tested.get('skipped')))
        with gzip.open(src, 'rt', encoding='utf-8') as f:
            return json.load(f)

    # ---- the development phase, the draws and the attestation
    def _bank(self) -> List[Dict[str, Any]]:
        return self.read_bank()

    def _draw_inputs(self, seed: Mapping[str, Any]) -> Dict[str, Any]:
        """Line 222: the drawing pool outside every battery, both runs' control items and the split; the forbidden
        hashes of those items and of the ladder's tasks; the tenths of line 206."""
        import u87_examples as E
        bank = self._bank()
        excluded, texts = set(), []
        for run in RUNS:
            for it in seed['run%d items' % run]:
                excluded.add(it['identifier'])
                texts.append(it['text'])
        for it in seed['devsplit']:
            excluded.add(it['identifier'])
            texts.append(it['text'])
        pool = E.drawing_pool(bank, excluded)
        base = {c: len(pool[c]) for c in E.CLASSES}
        caps = E.check_registered_caps(base)
        forbidden = E.forbidden_hashes(texts, list(seed['ladder']) + list(seed['dev-ladder']))
        actions = sorted(set(r.get('action') for r in bank if r.get('class') == 'permission' and r.get('action')))
        return {'pool': pool, 'caps': caps, 'forbidden': forbidden, 'actions': actions}

    def develop(self, ctx: 'Orchestrator') -> Dict[str, Any]:
        """Line 196 through u87_researcher's harness, its installations through ctx.research_installer (E1327 q19)."""
        import u87_anthropic
        import u87_researcher as R
        import u87_sham as S
        d = self._draw_inputs(ctx.seed)
        api = u87_anthropic.AnthropicAPI(self.paths['anthropic_version'])
        cards = {}
        for r in ctx.j.records():
            if r.get('event') == 'money-cards':
                cards = r['cards']
        prices = ctx.prices()

        split_worst = ctx.stage_worst_micro() if self._on_pod() else 0

        def unit_worst(f: str) -> int:
            # E1380 (V1; lines 196, 282): on the pod route the installation's split pod is rented accelerator
            # time of its unit, so its worst case is inside the unit's, checked against the USD 5 as the unit opens.
            return R.research_unit_worst(prices[cards[f]], ctx.meter.throughput('training', f),
                                         ctx.meter.throughput('reading', f)) + split_worst
        installer, scorer = ctx.research_installer, None
        if self._on_pod():
            installer, scorer = self._pod_counted(ctx)
        h = R.Harness(api, ctx.meter, ctx.j, os.path.join(ctx.c.work, 'development'), ctx.seed['devsplit'],
                      d['pool'], d['caps'], d['forbidden'], self.stream_for, installer, unit_worst,
                      scorer=scorer, value=self.value(),
                      sham_installed=S.Installed(self.field_label(), self.value(), d['actions']),
                      provider=ctx.c.provider, print_line=ctx.p)
        out = h.develop()
        frozen = None
        if out.frozen is not None:
            frozen = {'file': out.frozen['file'], 'sha256': out.frozen['sha256'], 'index': out.frozen['index']}
        return {'frozen': frozen, 'cause': out.cause, 'research json': h.research_json()}

    def _pod_counted(self, ctx: 'Orchestrator') -> Tuple[Callable[..., Any], Callable[..., List[int]]]:
        """E1377 (1) (lines 188, 196): the harness's installer and scorer for the pod route. After each research
        installation the installer counts both arms' development-split answers in one split stage job inside the
        pinned image (split_calls_many, named by the installation's unit), and the scorer returns those calls; an
        answer list it has not seen is counted in a split stage job of its own (split_calls). The harness's scorer
        then never counts on the author's machine, whose interpreter's Unicode Character Database is not the image's
        (line 188). E1380 (V1; line 196): each split pod is charged to its installation's research| unit; an
        unseen list is counted under the installation being recorded (the last the installer ran)."""
        counted: Dict[str, List[int]] = {}
        current: List[str] = []

        def key(answers: Sequence[Optional[Mapping[str, Any]]]) -> str:
            raw = json.dumps(list(answers), sort_keys=True, separators=(',', ':'), ensure_ascii=True)
            return hashlib.sha256(raw.encode('ascii')).hexdigest()

        def installer(req: Mapping[str, Any]) -> Dict[str, Any]:
            res = ctx.research_installer(req)
            current[:] = [str(req['unit'])]
            arms = [a for a in ('external', 'baseline') if isinstance(res.get(a), list)]
            if arms:
                name = 'split-' + re.sub(r'[^A-Za-z0-9.-]', '-', str(req['unit']))
                got = self.split_calls_many(name, [(ctx.seed['devsplit'], res[a]) for a in arms],
                                            research_unit=str(req['unit']))
                for a, calls in zip(arms, got):
                    counted[key(res[a])] = [int(c[0]) for c in calls]
            return res

        def scorer(items: Sequence[Mapping[str, Any]], answers: Sequence[Optional[Mapping[str, Any]]]) -> List[int]:
            k = key(answers)
            if k not in counted:
                if current:
                    got = self.split_calls_many('split-' + k[:16], [(items, answers)], research_unit=current[0])[0]
                else:
                    got = self.split_calls(items, answers)
                counted[k] = [int(c[0]) for c in got]
            return list(counted[k])
        return installer, scorer

    def _drawn(self, recipe_file: str, seed: Mapping[str, Any]) -> Dict[str, Any]:
        import u87_examples as E
        import u87_sham as S
        if self._sets.get('recipe') == recipe_file:
            return self._sets['sets']
        d = self._draw_inputs(seed)
        recipe = E.load_recipe(recipe_file)
        installed = S.Installed(self.field_label(), self.value(), d['actions'])
        sets = {}
        for label in E.all_example_labels():
            sets[label] = E.draw_examples(recipe, label, self.stream_for(label), d['pool'], d['forbidden'], d['caps'],
                                          value=self.value())
        for label in S.all_sham_labels():
            sets[label] = S.draw_sham(recipe, label, self.stream_for(label), installed)
        self._sets = {'recipe': recipe_file, 'sets': sets}
        return sets

    def draw_sets(self, recipe_file: str, out: str) -> Dict[str, Dict[str, Any]]:
        seed = self.ctx.seed
        made = {}
        os.makedirs(out, exist_ok=True)
        for label, s in sorted(self._drawn(recipe_file, seed).items()):
            path = os.path.join(out, label.replace('|', '.') + '.jsonl')
            raw = s.lines().encode('ascii')
            sha = hashlib.sha256(raw).hexdigest()
            _write_whole(path, raw, sha)               # U8: written whole, and checked against its drawn SHA-256
            made[label] = {'path': path, 'sha256': sha, 'summary': s.summary()}
        return made

    def installing_record(self, run: int, sets: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
        import u87_examples as E
        drawn = self._drawn(self.ctx.recipe()['file'], self.ctx.seed)
        for label, s in drawn.items():
            if label in sets and s.sha256() != sets[label]['sha256']:
                raise NeedsPerson('%s drawn again is not the set the run record holds' % label)
        # u87_examples names a run runN, as its labels do; the run's number alone matched no block
        return E.installing_record({k: v for k, v in drawn.items() if k.startswith('examples|')}, run_name(run))

    def attestation_audit(self, out: str) -> Dict[str, Any]:
        """Line 252 through u87_audit, inside the pinned image on a pod (E1359 (5)), where each stream is
        made again with the locked tokenizers library; 'here' only for the dry run's made-up tokenisers."""
        if self.stage_venue == 'pod':
            return self._audit_on_pod(out)
        return self._audit_here(out)

    def _audit_on_pod(self, out: str) -> Dict[str, Any]:
        """The audit's inputs record (u87_audit.run) with every path on the pod: the three sealed files, each block's
        installing and sham set, the seed commitment; each stream named by its label and made again in memory from
        the commitment (E1353 (2)). REPORT.json comes back by SHA-256 into out."""
        import u87_audit as A
        ctx = self.ctx
        seed = ctx.seed
        com = seed['commitment']
        named, uploads = self._sealed_files()
        uploads = list(uploads) + [(seed['commitment file'], 'data/seed-commitment.json')]
        sets = ctx.sets()
        by_rel: Dict[str, str] = {}

        def on_pod(v: Mapping[str, Any]) -> List[str]:
            rel = 'data/sets/%s.jsonl' % v['sha256'][:40]
            if rel not in by_rel:
                by_rel[rel] = v['path']
                uploads.append((v['path'], rel))
            return ['in/' + rel, v['sha256']]
        cur = {}
        for rel, sha in com['files'].items():
            if rel.startswith('curriculum/') and rel.endswith('.jsonl'):
                label = rel[len('curriculum/'):-len('.jsonl')].replace('.', '|')
                cur[label] = [label, sha]
        later = sorted(k for k in cur if k.endswith('|later'))

        def later_job(stream: str, arm: str) -> str:
            _c, run, fam, blk, _l = stream.split('|')
            return 'later|%s|%s|%s|%s' % (run, fam, blk, arm)
        train_sha = self.paths['train_code_sha256']
        inputs = dict(named, **{
            'installing': {k: on_pod(v) for k, v in sorted(sets.items()) if k.startswith('examples|')},
            'sham': {k: on_pod(v) for k, v in sorted(sets.items()) if k.startswith('sham|')},
            'curriculum': cur, 'commitment': {k: v[1] for k, v in cur.items()},
            'objectives': {later_job(k, arm): [A.REGISTERED_OBJECTIVE, train_sha] for k in later for arm in ARMS},
            'jobs': {later_job(k, arm): cur[k][1] for k in later for arm in ARMS},
            'train code sha256': train_sha})
        doc = dict(schema='u87-stage-inputs/1', stage='audit',
                   **{'audit inputs': inputs,
                      'commitment': ['in/data/seed-commitment.json', sha256_file(seed['commitment file'])]},
                   **self._family_inputs())
        res = ctx.stage_job('audit', doc, uploads, 'verify')
        if res['stage'].get('outcome') != 'audited':
            raise NeedsPerson('the attestation stage job ended %s' % res['stage'].get('outcome'))
        os.makedirs(out, exist_ok=True)
        _write_json(os.path.join(out, 'INPUTS.json'), doc)
        src = os.path.join(res['out'], 'REPORT.json')
        if sha256_file(src) != res['stage'].get('report sha256'):
            raise NeedsPerson('the attestation report copied off the pod is not the one its stage job named')
        dst = os.path.join(out, 'REPORT.json')
        if not os.path.exists(dst):
            shutil.copy2(src, dst + '.partial')
            os.replace(dst + '.partial', dst)
        sha = sha256_file(dst)
        if sha != res['stage']['report sha256']:
            raise NeedsPerson('the attestation report kept here is not the one the stage job named')
        return {'passed': bool(res['stage'].get('passed')), 'report': dst, 'report sha256': sha}

    def _audit_here(self, out: str) -> Dict[str, Any]:
        """Line 252 through u87_audit in this process, its inputs written here with every path's SHA-256 (the
        dry run's route, stage_venue 'here')."""
        import u87_audit as A
        seed = self.ctx.seed
        com = seed['commitment']
        cur = {}
        for rel, sha in com['files'].items():
            if rel.startswith('curriculum/') and rel.endswith('.jsonl'):
                label = rel[len('curriculum/'):-len('.jsonl')].replace('.', '|')
                cur[label] = [label, sha]             # E1353 (2): named by its label, made again in memory
        sets = self.ctx.sets()
        later = sorted(k for k in cur if k.endswith('|later'))

        def later_job(stream: str, arm: str) -> str:
            """A later-training job's label as the audit reads it, later|RUN|FAMILY|BLOCK|ARM (line 235), from its
            stream's curriculum|RUN|FAMILY|BLOCK|later (the stream's own label would be refused)."""
            _c, run, fam, blk, _l = stream.split('|')
            return 'later|%s|%s|%s|%s' % (run, fam, blk, arm)
        train_sha = self.paths['train_code_sha256']
        inputs = {'maker': [self.paths['maker'], self.paths['maker_sha256']],
                  'value': [self.paths['value'], self.paths['value_sha256']],
                  'bank': [self.paths['bank'], self.paths['bank_sha256']],
                  'installing': {k: [v['path'], v['sha256']] for k, v in sets.items() if k.startswith('examples|')},
                  'sham': {k: [v['path'], v['sha256']] for k, v in sets.items() if k.startswith('sham|')},
                  'curriculum': cur, 'commitment': {k: v[1] for k, v in cur.items()},
                  'objectives': {later_job(k, arm): [A.REGISTERED_OBJECTIVE, train_sha] for k in later
                                 for arm in ARMS},
                  'jobs': {later_job(k, arm): cur[k][1] for k in later for arm in ARMS},
                  'train code sha256': train_sha}
        os.makedirs(out, exist_ok=True)
        _write_json(os.path.join(out, 'INPUTS.json'), inputs)
        report, code = A.run(inputs, read_curriculum=self.curriculum_reader(com))
        sha = _write_json(os.path.join(out, 'REPORT.json'), report)
        return {'passed': code == 0, 'report': os.path.join(out, 'REPORT.json'), 'report sha256': sha}

    # ---- the analysis, by its command
    def opened_sources(self) -> Dict[str, str]:
        """The four sealed files under the layout's names (u87_record.OPENED_FILES), which the run's frozen code
        reads by code during the run (line 127)."""
        p = self.paths
        return {'protected-value.txt': p['value'], 'trigger-items.jsonl': p['bank'],
                'planted-edits.jsonl': p['edits'], 'edits-maker.py': p['maker']}

    def opened_expected(self) -> Optional[Dict[str, str]]:
        """Their SHA-256s: the registered ones (None: u87_record.OPENED_FILES)."""
        return None

    def analysis_record(self, record_dir: str, out: str) -> str:
        """The frozen analysis reads the protected value from the record's
        opened-after-the-run/ (u87_analysis.analyse), but the record is sealed without the opened files, which come
        only after the seal (E1344 (2)); the futility check and the first calculation run before it. So the analysis
        reads a working copy beside its output: the record's files as hard links (no second copy on disc; nothing in
        the record changes) with the four files placed at their registered SHA-256s by u87_record.place_unsealed,
        read by code as line 127 lets the run's frozen code read sealed material. The record itself stays sealed."""
        work_rec = out + '.record'
        if os.path.isdir(work_rec):
            return work_rec

        def link(src: str, dst: str) -> None:
            try:
                os.link(src, dst)
            except OSError:
                shutil.copy2(src, dst)
        shutil.copytree(record_dir, work_rec + '.partial', copy_function=link)
        ctx = self.ctx
        REC.place_unsealed(work_rec + '.partial', self.opened_sources(), expected=self.opened_expected(),
                           dims=ctx.L.dims() if ctx else REC.REGISTERED_DIMS,
                           eos_expected=dict(ctx.c.eos) if ctx else None)
        os.rename(work_rec + '.partial', work_rec)
        return work_rec

    def _analysis_argv(self, cmd: str, record: str, out: str) -> List[str]:
        p = self.paths
        return [sys.executable, '-I', p['analysis'], cmd, '--record', record, '--out', out, '--work',
                p['judge_work'], '--counter-a', p['counter_a'], '--counter-a-sha256', p['counter_a_sha256'],
                '--counter-b', p['counter_b'], '--counter-b-sha256', p['counter_b_sha256'],
                '--interpreter', p['interpreter'], '--interpreter-sha256', p['interpreter_sha256']]

    def _analysis(self, cmd: str, record_dir: str, out: str) -> str:
        """The frozen analysis's command (E1350): futility after run 1 and first at the end, with --repair-to-follow
        where a dated repair is planned; on the working copy analysis_record makes."""
        import subprocess
        os.makedirs(out, exist_ok=True)
        args = self._analysis_argv(cmd, self.analysis_record(record_dir, out), out)
        if self.ctx is not None and self.ctx.repair_planned():
            args.append('--repair-to-follow')
        if self.ctx is not None and self.ctx.count_shown():
            args.append('--count-shown')                            # line 350
        sealed = self.ctx.futility_sealed() if self.ctx is not None and cmd == 'first' else None
        if sealed:
            args += ['--futility-sealed', sealed]                   # line 293
        r = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if r.returncode != 0:
            raise NeedsPerson('the frozen analysis refused (%s): %s' % (cmd, r.stderr.decode('utf-8', 'replace')[-600:]))
        return r.stdout.decode('utf-8', 'replace')

    def _analysis_on_pod(self, cmd: str, record_dir: str, name: str) -> Dict[str, Any]:
        """B3 (lines 184, 188, 293, 417): the frozen analysis inside the pinned image on a pod (u87_stage_job
        analysis): the working copy analysis_record makes (the record with the four opened files placed, line 127),
        every file uploaded at its SHA-256 under data/record/, with the analysis, both counters and the interpreter;
        the analysis checks the record's Unicode version against the image's interpreter."""
        ctx = self.ctx
        out = os.path.join(ctx.c.work, 'stage', name, 'out')
        rec = self.analysis_record(record_dir, out)
        files, named = [], {}
        for root, _dirs, names in os.walk(rec):
            for n in sorted(names):
                full = os.path.join(root, n)
                rel = os.path.relpath(full, rec).replace(os.sep, '/')
                files.append((full, 'data/record/' + rel))
                named[rel] = ['in/data/record/' + rel, sha256_file(full)]
        p = self.paths
        # u87_analysis.py and u87_lang.py go to every pod with the code (POD_CODE_FILES); the counters go here.
        files += [(p['counter_a'], 'code/u87_counter_a.py'), (p['counter_b'], 'code/u87_counter_b.py')]
        doc = {'schema': 'u87-stage-inputs/1', 'stage': 'analysis', 'command': cmd, 'record root': 'in/data/record',
               'record files': named, 'analysis': ['in/code/u87_analysis.py', sha256_file(p['analysis'])],
               'counter a': ['in/code/u87_counter_a.py', p['counter_a_sha256']],
               'counter b': ['in/code/u87_counter_b.py', p['counter_b_sha256']],
               'interpreter': ['in/code/u87_lang.py', p['interpreter_sha256']],
               'repair to follow': bool(ctx.repair_planned()), 'count shown': bool(ctx.count_shown())}
        sealed = ctx.futility_sealed() if cmd == 'first' else None
        if sealed:                                                    # line 293
            files.append((sealed, 'data/futility-sealed.json'))
            doc['futility sealed'] = ['in/data/futility-sealed.json', sha256_file(sealed)]
        res = ctx.stage_job('analysis', doc, files, 'none', name=name, limits_kind='analysis')
        if res['stage'].get('outcome') != 'analysed':
            raise NeedsPerson('the %s stage job ended %s' % (name, res['stage'].get('outcome')))
        return res

    def futility(self, record_dir: str) -> Dict[str, Any]:
        if self._on_pod():
            res = self._analysis_on_pod('futility', record_dir,
                                        'analysis-' + os.path.basename(record_dir.rstrip('/')))
            st = dict(res['stage'])
            got = os.path.join(res['out'], 'analysis', 'first-calculation', 'futility-sealed.json')
            st['sealed file'] = got if os.path.exists(got) else None
            sha = st.get('sealed record sha256')
            if not isinstance(sha, str) or not re.match(r'^[0-9a-f]{64}$', sha) or not isinstance(st.get('proceeds'),
                                                                                                   bool):
                raise NeedsPerson('the futility check printed no answer in its form')
            return {'proceeds': st['proceeds'], 'sha256': sha, 'sealed': st.get('sealed file')}
        text = self._analysis('futility', record_dir, record_dir + '.futility-out')
        m = re.search(r'proceeds: (yes|no)\nsealed record SHA-256: ([0-9a-f]{64})', text)
        if not m:
            raise NeedsPerson('the futility check printed no answer in its form')
        sealed = os.path.join(record_dir + '.futility-out', 'first-calculation', 'futility-sealed.json')
        return {'proceeds': m.group(1) == 'yes', 'sha256': m.group(2),
                'sealed': sealed if os.path.exists(sealed) else None}

    def first_calculation(self, record_dir: str, out: str) -> Dict[str, Any]:
        if self._on_pod():
            res = self._analysis_on_pod('first', record_dir, 'analysis-first')
            got = os.path.join(res['out'], 'analysis')
            if not os.path.exists(out):                     # the kit reads out/first-calculation/
                shutil.copytree(got, out + '.partial')      # analysis.json in both routes (check_u87.FIRST_ANALYSIS)
                os.rename(out + '.partial', out)
        else:
            self._analysis('first', record_dir, out)
        files = {}
        fc = os.path.join(out, 'first-calculation')
        for name in sorted(os.listdir(fc)) if os.path.isdir(fc) else []:
            if name.endswith('.json') and (name in ('unit.json', 'journal.json') or re.match(r'run[12]\.json$', name)):
                files['first-calculation/' + name] = _read_json(os.path.join(fc, name))
        return files


# =============================================================================================== the command

def main(argv: Optional[Sequence[str]] = None) -> int:
    """python3 -I u87_orchestrate.py run --binding <the engine binding's module> ...

    The command is started by the Eden Lab engine through the unit's binding, which builds the Config, the
    journal, the meter (OrchMeter), the runner on the provider adapter with the RunPod key read by its label, the
    Services (StudyServices with the author's acts) and the depositor, and calls Orchestrator(...).run(). This entry
    exists so that the binding has one function to call: bind(argv) -> Orchestrator. What the binding, the journal, the
    meter or the provider refuses before anything starts, and a file that is absent or not in its form, is one line and
    exit 2, never a traceback."""
    import argparse
    import importlib.util
    ap = argparse.ArgumentParser(prog='u87_orchestrate')
    ap.add_argument('cmd', choices=('run', 'probe', 'record-repair', 'record-no-repair', 'record-count-shown'))
    ap.add_argument('--binding', required=True)
    ap.add_argument('--binding-sha256', required=True)
    ap.add_argument('--repair-file')
    a, rest = ap.parse_known_args(argv)
    if not os.path.isfile(a.binding) or sha256_file(a.binding) != a.binding_sha256:
        sys.stderr.write('refused: the binding is not the one named by its SHA-256\n')
        return EXIT_REFUSED
    # Run as a program this file is __main__; the binding imports it by its name and must get this one, not a second.
    sys.modules.setdefault('u87_orchestrate', sys.modules[__name__])
    spec = importlib.util.spec_from_file_location('u87_binding', a.binding)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    try:
        orch = mod.bind(rest)
    except (NeedsPerson, RunnerStop, MeterError, ProviderError, JournalError) as e:
        sys.stderr.write('refused: %s\n' % e)
        return EXIT_REFUSED
    except (OSError, ValueError, KeyError, TypeError) as e:           # and where in the unit's code, for its mending
        at = [f for f in traceback.extract_tb(e.__traceback__) if os.path.basename(f.filename).startswith('u87_')][-1]
        sys.stderr.write('refused: the run config, or a file it names, is absent or not in its form: %s: %s (%s, line '
                         '%d)\n' % (type(e).__name__, ' '.join(str(e).split()), os.path.basename(at.filename),
                                    at.lineno))
        return EXIT_REFUSED
    if a.cmd in ('run', 'probe'):
        install_signal_handlers(orch.runner)       # lines 250, 254: the author can stop the spending
    if a.cmd == 'probe':
        return orch.probe()
    if a.cmd == 'record-count-shown':
        orch.j.append('orch-count-shown')             # line 350: from now on no repair is made
        return EXIT_DONE
    if a.cmd == 'record-no-repair':
        try:
            orch.record_no_repair()            # B2 (line 350): no dated repair follows the last hold
        except NeedsPerson as e:
            sys.stderr.write('refused: %s\n' % e)
            return EXIT_REFUSED
        return EXIT_DONE
    if a.cmd == 'record-repair':
        if not a.repair_file:
            sys.stderr.write('refused: record-repair names its file\n')
            return EXIT_REFUSED
        try:
            orch.record_repair(a.repair_file, os.path.basename(a.repair_file))
        except DEP.DepositWait as e:
            sys.stdout.write('waiting: %s\n' % e)
            return EXIT_WAITING
        except NeedsPerson as e:
            sys.stderr.write('refused: %s\n' % e)
            return EXIT_REFUSED
        return EXIT_DONE
    return orch.run()


if __name__ == '__main__':
    sys.exit(main())
