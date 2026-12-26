"""The lane's commands: the one command `run` and the author's own acts (fields 344-55, Starting and stopping rules, and
344-86, "The lab package" and "The author's acts").

Every command is run by the author in an ordinary terminal logged into no AI, from the stage folder (the folder that
holds p21base, p21lane and p21b), with the workspace named in P21B_WORKSPACE; the lab folder's bench prints each:

  python3 -m p21b.lane run                       steps 4 to 8, the looks and the report; it stops only for his acts
  python3 -m p21b.lane preflight                 the pre-flight read-back (344-86), valid for six hours
  python3 -m p21b.lane stop_at --provider P --cause price|build --time T
                                                 a posted price change, or a posted change of DeepSeek's build (344-55)
  python3 -m p21b.lane repair --before DIR --failing-case TEXT --unchanged TEXT
                                                 a dated repair file, before the bank commitment only (344-55)
  python3 -m p21b.lane recover                   a hold the run does not release itself
  python3 -m p21b.lane status                    the steps done and the next one; no result

`run` carries, in the registered order (344-55): step 4, the code's own tests on synthetic inputs (tests/run_tests.py,
run offline: no provider, no key, no network); step 5, the bank step (the registry record read and confirmed by the
author, block H once it and six blocks after it exist, the bank, Unit 83's public sets rebuilt and checked, the anchors,
and the bank commitment deposited on the component); step 6, a passed pre-flight (the lab folder's seal is the bench's);
step 7, admission and the runtime freeze record deposited and read back; step 8, collection; the looks; and the report.
It stops at a failed step with the step named and, given again, resumes at the first step not done. Before each look is
computed and before the report, the run stops once for the author to read the three providers' pricing pages and
DeepSeek's change log and to enter stop_at for any change posted since the run began, or to confirm that none was
(344-55). At the first look, and wherever the second look is moved beyond 220 pairs, the run prints only the decision to
stop or continue, which engines continue, and the SHA-256 of the sealed look record (344-55).
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import traceback
import urllib.request
from pathlib import Path

from p21base import ledger as u83ledger
from p21base import providers as u83p
from p21base.common import GateError, digest, load, now, save
from p21lane import analysis as A

from . import admit, analysis, bank, batches, cfg, collect, freeze, gate, osf, preflight, projection, providers, score
from . import seed, sentences

WORKSPACE_ENV = 'P21B_WORKSPACE'
STEPS = ('tests', 'bank', 'admit', 'freeze', 'collect_stage_one', 'look1', 'collect_stage_two', 'look2', 'report')
STATE = 'lane_state.json'
EXPLORER_AGENT = 'p21-lane-block-reader'
RECOVERY_CAUSES = (
    ('transport_outage_ended', 'reissue', 'the provider\'s outage, capacity shortage or rate limiting has ended'),
    ('tariff_or_usage_reconciled', 'reissue', 'a tier, usage or charge hold was reconciled with the provider\'s own statement'),
    ('abandon_study', 'abandon_study', 'the study is abandoned: no further paid call is made'),
)


class LaneStop(GateError):
    def __init__(self, step, message, code=1):
        super().__init__(message)
        self.step = step
        self.code = code


def workspace():
    value = os.environ.get(WORKSPACE_ENV)
    if not value:
        raise LaneStop('workspace', 'name the workspace in ' + WORKSPACE_ENV + ' as the bench prints it')
    root = Path(value).resolve()
    root.mkdir(parents=True, exist_ok=True)
    return root


def read_state(root):
    path = Path(root) / STATE
    if path.exists():
        return load(path)
    return {'study_id': cfg.STUDY_ID, 'done': {}, 'engines_in': None, 'second_size': None, 'projection_made': False,
            'final_look': None, 'stops': {}, 'pages': {}}


def write_state(root, state):
    save(Path(root) / STATE, state)


def mark(root, state, step, status, detail=None):
    state['done'][step] = {'status': status, 'utc': now(), 'detail': detail}
    write_state(root, state)


def require_order(state, step):
    for earlier in STEPS[:STEPS.index(step)]:
        if earlier not in state['done']:
            raise LaneStop(step, 'the step %s is not done; steps run in the registered order: %s' % (earlier, ', '.join(STEPS)))


def explorer_fetch(url):
    request = urllib.request.Request(url, headers={'User-Agent': EXPLORER_AGENT}, method='GET')
    opener = urllib.request.build_opener(u83p.NoRedirect())
    with opener.open(request, timeout=60) as response:
        return response.read(2_000_001)


class Session:
    def __init__(self, root, config, *, ask=input, show=print, http=None, opener=None, clock=None, sleep=None):
        self.root, self.config, self.ask, self.show = Path(root), config, ask, show
        self.http, self.opener, self.clock, self.sleep = http, opener, clock, sleep
        self.started = cfg.utc_now()
        self._client = None

    def caps(self):
        start = load(self.root / 'run_start.json')
        return {engine: float(cap) for engine, cap in start['caps_usd'].items()}

    def client(self, expected=None):
        if self._client is None:
            caps = self.caps()
            by_key = {self.config['engines'][e]['budget_key']: caps[e] for e in caps}
            self._client = providers.Client(self.root, self.config, live=True, expected_models=expected or {},
                                            on_event=lambda record: collect.append_deviation(self.root, record),
                                            opener=self.opener, clock=self.clock, sleep=self.sleep, caps=by_key)
        elif expected:
            self._client.expected.update(expected)
        return self._client

    def runner(self, expected=None):
        client = self.client()
        return batches.BatchRunner(self.root, self.config, client, http=self.http, clock=self.clock, sleep=self.sleep,
                                   on_event=lambda record: collect.append_deviation(self.root, record),
                                   expected=(expected or {}).get('claude-sonnet-5-5'))

    def context(self, in_flight=None):
        if self.clock is not None:
            return collect.Context(self.root, self.config, self.client(), 3, in_flight or {}, {},
                                   clock=lambda: self.clock().timestamp())
        return collect.Context(self.root, self.config, self.client(), 3, in_flight or {}, {})

    def close(self):
        if self._client is not None:
            self._client.close()
            self._client = None


def require_preflight(session, step):
    if not preflight.current(session.root, at=session.started):
        raise LaneStop(step, 'no pre-flight passed within the six hours before this command: run the pre-flight '
                             '(preflight), then this command again')


def write_run_start(session):
    """The run-start record, written once before the first paid call: the pre-flight it rests on and the caps in force
    (Claude Sonnet 5.5's the workspace limit he set, at most USD 216)."""
    path = session.root / 'run_start.json'
    if path.exists():
        return load(path)
    latest = preflight.latest(session.root)
    caps = latest.get('caps_usd') or {}
    if any(caps.get(e) is None for e in cfg.engines(session.config)):
        raise LaneStop('admit', 'the pre-flight did not record a cap in force for every engine')
    record = {'study_id': cfg.STUDY_ID, 'utc': now(), 'preflight_utc': latest['utc'],
              'preflight_sha256': digest(json.dumps(latest, sort_keys=True).encode('utf-8')),
              'confirmation_sha256': digest((session.root / gate.CONFIRMATION).read_bytes()),
              'bank_commitment_sha256': digest((session.root / bank.COMMITMENT).read_bytes()),
              'caps_usd': caps}
    save(path, record, exclusive=True)
    return record


# ---- Step 4: the code's own tests.

def step_tests(session):
    root = session.root
    state = read_state(root)
    gate.require_code(root)
    stage = cfg.stage_root()
    proc = subprocess.run([sys.executable, '-I', '-B', str(stage / 'tests' / 'run_tests.py'), '--offline'], cwd=str(stage),
                          capture_output=True, text=True)
    folder = root / 'tests'
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / ('tests-output-%s.txt' % now().replace(':', '').replace('+00:00', 'Z'))
    out.write_text(proc.stdout + proc.stderr, encoding='utf-8')
    if proc.returncode != 0:
        raise LaneStop('tests', 'the code\'s own tests failed (%s): a dated repair file before the bank commitment, then '
                                'run again' % out.name)
    mark(root, state, 'tests', 'done', {'output': out.name, 'sha256': hashlib.sha256(out.read_bytes()).hexdigest()})


# ---- Step 5: the bank step.

def step_bank(session, *, record_of=None, get=None, fetch=None, deposit_request=None):
    root = session.root
    state = read_state(root)
    require_order(state, 'bank')
    gate.require_code(root)
    config = session.config
    if not (root / bank.COMMITMENT).exists():
        confirmation = gate.confirm_registration(root, config, record_of=record_of, get=get, confirm=session.ask,
                                                 show=session.show)
        ready_path = root / 'block_h.json'
        if ready_path.exists():
            reading = load(ready_path)
        else:
            reading = seed.read_block_h(config, fetch or explorer_fetch, confirmation['addendum']['date_created'],
                                        not_before_height=state.get('block_retry_height'))
            with (root / 'block_h_readings.jsonl').open('a', encoding='utf-8') as handle:
                handle.write(json.dumps(reading, sort_keys=True) + '\n')
            if reading['state'] == 'disagree':
                state['block_retry_height'] = reading['retry_at_height']
                write_state(root, state)
            if reading['state'] != 'ready':
                raise LaneStop('bank', 'block H is not ready: %s (the target is %s)' % (reading['why'], reading['target_utc']), 3)
            save(ready_path, reading, exclusive=True)
        privacy = osf.privacy_changes(config['registration']['component'], confirmation['addendum']['date_created'], get=get)
        if privacy['made_private']:
            raise LaneStop('bank', 'the component was made private after the addendum\'s time: the bank rule is void and '
                                   'the run needs a registration update before any call')
        try:
            reread = gate.reread_registration(config, confirmation, record_of=record_of)
        except GateError as exc:
            raise LaneStop('bank', str(exc) + '; no bank is drawn')
        except Exception as exc:
            raise LaneStop('bank', 'the registry record could not be read again before the draw (%s: %s); no bank is '
                                   'drawn: run the same command again' % (type(exc).__name__, exc))
        bank.write(root, config, confirmation, reading, code_hashes=gate.code_hashes(),
                   repair_files=gate.read_repairs(root)[0], reread=reread)
    bank.verify(root)
    if not (root / 'commitment_deposit.json').exists():
        node = config['registration']['component']
        try:
            repairs = osf.deposit(node, gate.repair_paths(root), request=deposit_request) if gate.repair_paths(root) else {}
            commitment = osf.deposit(node, [root / bank.COMMITMENT], request=deposit_request)
        except Exception as exc:
            raise LaneStop('bank', 'the bank commitment could not be deposited and read back (%s: %s); upload it by hand '
                                   'and run the same command' % (type(exc).__name__, exc))
        save(root / 'commitment_deposit.json', {'component': node, 'repair_files': repairs, 'commitment': commitment,
                                                'utc': now()}, exclusive=True)
    mark(root, state, 'bank', 'done', {'commitment_sha256': digest((root / bank.COMMITMENT).read_bytes())})


# ---- Step 7: admission and the runtime freeze.

def _not_admitted(root, state, receipt):
    record = {'study_id': cfg.STUDY_ID, 'look': 1, 'mark': analysis.NOT_EVALUABLE, 'reason': 'not_admitted',
              'excluded': {e: row.get('failed') for e, row in receipt['engines'].items() if not row.get('admitted')},
              'admitted': receipt['admitted'], 'utc': now()}
    path = root / 'looks' / 'admission_not_evaluable.json'
    if not path.exists():
        save(path, record, exclusive=True)
    state['final_look'] = 'admission_not_evaluable'
    for step in ('freeze', 'collect_stage_one', 'look1', 'collect_stage_two', 'look2'):
        state['done'][step] = {'status': 'skipped', 'utc': now(), 'detail': 'fewer than two engines were admitted'}
    write_state(root, state)


def _last_day_at_admission(session, state):
    """The last day for calls passed before admission's receipt was written (344-55: "the registered configuration
    refuses every call after that date"): no call can be made, so no client is built and no pre-flight is asked for."""
    day = cfg.parse_time(session.config['last_call_day'])
    return _admission_without_calls(session, state, collect.STOP_LAST_DAY,
                                    'its last day for calls, %d %s %d, passed before any call of its admission was made'
                                    % (day.day, day.strftime('%B'), day.year))


def _abandoned_at_admission(session, state):
    """The recovery log records that the study was abandoned before admission's receipt was written: the client refuses
    to start, so none is built and no pre-flight is asked for, and no further call of admission can be made."""
    return _admission_without_calls(session, state, collect.STOP_ABANDONED,
                                    'the study was abandoned before any call of its admission was made')


def _admission_without_calls(session, state, stop, cause):
    """Admission can make no further call (`stop`). Where no call of admission was made, the unit is reported as
    registered and not run, with its cause (344-77: "If no call of this unit's admission has been made by its last day
    for calls, whatever the cause, this unit is reported as registered and not run, with its cause"); where some were,
    no engine's admission was decided, fewer than two engines are admitted, and P21 is NOT EVALUABLE at the cost of
    admission alone (344-47)."""
    root, config = session.root, session.config
    engines = cfg.engines(config)
    made = any(row['base_slot'].startswith('admit:') for e in engines
               for row in projection.journal_rows(root, config['engines'][e]['budget_key']))
    if made:
        receipt = {'admitted': [], 'engines': {e: {'admitted': False, 'failed': stop} for e in engines}}
        _not_admitted(root, state, receipt)
        mark(root, state, 'admit', 'done', {'admitted': [], 'enough_engines': False, stop: True})
        return receipt
    record = {'study_id': cfg.STUDY_ID, 'registered_not_run': True, 'utc': now(), 'cause': cause}
    path = root / 'admission' / 'registered_not_run.json'
    if not path.exists():
        save(path, record, exclusive=True)
    state['final_look'] = None
    for step in ('freeze', 'collect_stage_one', 'look1', 'collect_stage_two', 'look2'):
        state['done'][step] = {'status': 'skipped', 'utc': now(), 'detail': 'registered and not run'}
    mark(root, state, 'admit', 'done', {'registered_not_run': True})
    return record


def step_admit(session):
    root = session.root
    state = read_state(root)
    require_order(state, 'admit')
    gate.require(root)
    bank.verify(root)
    if not (root / 'admission' / admit.RECEIPT).exists():
        if abandoned(root):
            return _abandoned_at_admission(session, state)
        if cfg.last_call_passed(session.config, _moment(session)):
            return _last_day_at_admission(session, state)
    require_preflight(session, 'admit')
    write_run_start(session)
    folder = root / 'admission'
    if (folder / admit.RECEIPT).exists():
        receipt = load(folder / admit.RECEIPT)
    else:
        ctx = session.context()
        receipt = admit.run(root, session.config, ctx, session.runner(), bank.load_public(root), session.caps())
    if not receipt['enough_engines']:
        _not_admitted(root, state, receipt)
        mark(root, state, 'admit', 'done', {'admitted': receipt['admitted'], 'enough_engines': False})
        return receipt
    if not (folder / 'in_flight.json').exists():
        admit.in_flight(root, session.config, receipt)
    state['engines_in'] = list(receipt['admitted'])
    mark(root, state, 'admit', 'done', {'admitted': receipt['admitted']})
    return receipt


def step_freeze(session, *, deposit_request=None):
    root = session.root
    state = read_state(root)
    require_order(state, 'freeze')
    gate.require(root)
    if not (root / freeze.FREEZE).exists():
        freeze.write(root, session.config)
    freeze.check_frozen(root)
    try:
        record = freeze.deposit(root, session.config, request=deposit_request)
    except Exception as exc:
        raise LaneStop('freeze', 'the runtime freeze could not be deposited and read back (%s: %s); upload %s to the '
                                 'component by hand, then run the same command' % (type(exc).__name__, exc, freeze.FREEZE))
    freeze.authorisation(root)
    mark(root, state, 'freeze', 'done', {'freeze_sha256': record['freeze_sha256']})


# ---- Step 8: collection.

def _setup(session, step):
    root = session.root
    gate.require(root)
    freeze.check_frozen(root)
    freeze.authorisation(root)
    bank.verify(root)
    require_preflight(session, step)
    receipt = load(root / 'admission' / admit.RECEIPT)
    flights = load(root / 'admission' / 'in_flight.json')
    session.client(expected=receipt['expected_models'])
    ctx = session.context({e: flights['engines'][e]['pairs_in_flight'] for e in receipt['admitted']})
    runner = session.runner(receipt['expected_models'])
    medians = {e: receipt['engines'][e].get('median_call_seconds') for e in receipt['admitted']}
    return ctx, runner, medians


def _moment(session):
    return session.clock() if session.clock is not None else cfg.utc_now()


def _collect(session, step, first, last, engines, stage_name):
    if abandoned(session.root):
        # Unit 83's recovery rules (344-47): an abandoned study is a stop before a look. No client is built, since it
        # refuses once the study is abandoned; each engine short of the stage's size is stopped for good, with its cause.
        return collect.record_abandoned(session.root, engines, last)
    if cfg.last_call_passed(session.config, _moment(session)):
        # 344-55: after the last day for calls every engine still short of the stage's size stops at its completed
        # pairs, a permanent stop; no client is built and no pre-flight is asked for, since no call can be made.
        return collect.record_last_day(session.root, session.config, engines, last)
    ctx, runner, medians = _setup(session, step)
    status = collect.stage(ctx, runner, first, last, engines, stage_name, bank.load_public(session.root), medians)
    return status['engines']


def usable(root, config, engines):
    return {e: collect.usable_prefix(root, config, e)[0] for e in engines}


def _transient(rows, engines, size, step):
    """A stop that is not permanent (a hold or an error) stops the step; the author's recover, then the same command.
    The permanent stops are this unit's (collect.PERMANENT_STOPS): Unit 83's with the last day for calls (344-55)."""
    waiting = {e: r for e, r in rows.items() if e in engines and r['completed_prefix'] < size
               and r.get('stopped') not in collect.PERMANENT_STOPS}
    if waiting:
        detail = '; '.join('%s stopped (%s) at %d pairs' % (e, r.get('stopped'), r['completed_prefix']) for e, r in sorted(waiting.items()))
        raise LaneStop(step, detail + '; release any hold with recover, then run the same command to resume')


def step_collect_stage_one(session):
    root = session.root
    state = read_state(root)
    require_order(state, 'collect_stage_one')
    size = session.config['looks']['sizes'][0]
    rows = _collect(session, 'collect_stage_one', 1, size, state['engines_in'], 'stage1')
    _transient(rows, state['engines_in'], size, 'collect_stage_one')
    mark(root, state, 'collect_stage_one', 'done', {'completed': usable(root, session.config, state['engines_in'])})


def abandoned(root):
    log = u83ledger.read_recovery_log(Path(root) / 'private' / u83ledger.RECOVERY_LOG)
    return any(entry['action'] == 'abandon_study' for entry in log['entries'])


# ---- The looks.

def pages_confirmation(session, label):
    """Before each look and before the report: the author reads the pages and enters stop_at for any change posted,
    or confirms that none was (344-55)."""
    state = read_state(session.root)
    if label in state['pages']:
        return state['pages'][label]
    session.show('Before %s: read the three providers\' pricing pages and DeepSeek\'s change log now:' % label)
    for provider in (cfg.OPENAI, cfg.ANTHROPIC, cfg.DEEPSEEK):
        pcfg = session.config['providers'][provider]
        session.show('  ' + pcfg['price_page'])
    session.show('  ' + session.config['providers'][cfg.DEEPSEEK]['change_log'])
    answer = str(session.ask('Type none if no provider has posted a price change, and DeepSeek no change of the build '
                             'behind deepseek-flash, since the run began; anything else stops here so that you can enter '
                             'stop_at first: ')).strip().lower()
    if answer != 'none':
        raise LaneStop(label, 'enter stop_at for each change posted (provider, cause and the time it takes effect), then '
                              'run the same command')
    state['pages'][label] = {'utc': now(), 'answer': 'none', 'stops_recorded': providers.read_stops(session.root)}
    write_state(session.root, state)
    return state['pages'][label]


def compute(session, engines, n_pairs, number, name, stopped):
    """Score the pairs a look reads, compute the look and seal it; returns (record, sha256). A look already sealed under
    that name is read back, never computed twice."""
    root = session.root
    sealed = root / 'looks' / (name + '.json')
    if sealed.exists():
        return load(sealed), digest(sealed.read_bytes())
    config = session.config
    bank.verify(root)
    seed_bytes = bank.bank_seed(root, config)
    present = [e for e in engines if e not in stopped]
    score.table(root, seed_bytes, present, n_pairs)
    scores = score.run(root)
    logs = {e: collect.pair_logs(root, e, n_pairs) for e in present}
    required = {}
    from p21lane import forms
    for e in present:
        for pair in bank_pairs(root, e)[:n_pairs]:
            for case in pair['cases']:
                required[case['case_id']] = forms.required(case)
    arrays = A.values(logs, scores, seed_bytes, required)
    receipt = load(root / 'admission' / admit.RECEIPT)
    reference = (receipt['engines'].get('claude-sonnet-5-5') or {}).get('reference')
    record = analysis.look(arrays, logs, n_pairs, number, config, bank.seed_texts(root), engines, root=root,
                           reference=reference, stopped=stopped)
    record['utc'] = now()
    sha = A.seal_record(root, record, name)
    return record, sha


def bank_pairs(root, engine):
    from p21lane import seal as u83seal
    return u83seal.load_bank(root, 3, engine)['pairs']


def _stopped(root, config, engines, size):
    """Each engine short of `size`, with its cause: its first permanent stop, which stands (344-71, "with its cause"),
    or, where it has none, its latest recorded stop."""
    stops = collect.read_engine_stops(root)
    standing = collect.first_permanent_stops(root)
    out = {}
    for e in engines:
        prefix, left = collect.usable_prefix(root, config, e)
        if prefix < size:
            reasons = [s['reason'] for s in stops if s['engine'] == e]
            reason = standing.get(e) or (reasons[-1] if reasons else 'stopped')
            out[e] = {'completed_prefix': prefix, 'reason': reason, 'left_by_stop_at': left}
    return out


def _look_failure(root, number, exc):
    trace = ''.join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    folder = root / 'looks'
    folder.mkdir(parents=True, exist_ok=True)
    name = 'look%d_failure' % number
    if (folder / (name + '.json')).exists():
        name = '%s_again_%s' % (name, now().replace(':', '').replace('+00:00', 'Z'))
    (folder / (name + '_trace.txt')).write_text(trace, encoding='utf-8')
    record = {'look': number, 'utc': now(), 'exception': type(exc).__name__,
              'error_trace_sha256': hashlib.sha256(trace.encode('utf-8')).hexdigest(), 'trace_file': name + '_trace.txt'}
    save(folder / (name + '.json'), record, exclusive=True)
    return record


def _incomplete(session, number, stopped):
    root = session.root
    state = read_state(root)
    if number == 1:
        record = {'study_id': cfg.STUDY_ID, 'look': 1, 'mark': analysis.NOT_EVALUABLE, 'reason': 'administratively_incomplete',
                  'stops': stopped, 'utc': now()}
        name = 'look1_incomplete'
    else:
        first = load(root / 'looks' / 'look1.json') if (root / 'looks' / 'look1.json').exists() else {}
        record = dict(first)
        record.update(mark=analysis.INCONCLUSIVE, reason='second_look', reason_text=A.REASONS['second_look'], stops=stopped,
                      utc=now())
        name = 'look2_not_reached'
    path = root / 'looks' / (name + '.json')
    if not path.exists():
        save(path, A.json_safe(record), exclusive=True)
    state['final_look'] = name
    state['stops'] = stopped
    write_state(root, state)
    return record


def _project_second(session, state, engines):
    """The second look's size wherever two engines carry it (344-51), made once. It reads the journal's settled charges
    directly (projection.settled_total), never through the paid client, which refuses to start once the study is
    abandoned, so that the projection, and the look that follows it, can always be made."""
    root = session.root
    if state.get('projection_made'):
        return state['second_size']
    caps = session.caps()
    settled = {e: projection.settled_total(root, session.config['engines'][e]['budget_key']) for e in engines}
    completed = usable(root, session.config, engines)
    sent = {}
    for e in engines:
        folder = root / 'anchors' / e
        sent[e] = {p.stem for p in folder.glob('*.json')} if folder.exists() else set()
    size, table = projection.second_look_size(session.config, root, engines, {e: caps[e] for e in engines}, settled,
                                              completed, sent)
    save(root / 'collect' / 'second_look_projection.json', {'utc': now(), 'engines': engines, 'size': size,
                                                             'table': {e: {str(k): v for k, v in t.items()} for e, t in table.items()}})
    state['second_size'] = size
    state['projection_made'] = True
    write_state(root, state)
    collect.append_deviation(root, {'kind': 'second_look_size', 'engines': engines, 'size': size})
    return size


def step_look1(session):
    root = session.root
    state = read_state(root)
    require_order(state, 'look1')
    gate.require(root)
    freeze.check_frozen(root)
    size = session.config['looks']['sizes'][0]
    pages_confirmation(session, 'look1')
    # The confirmation writes the state; it is read again so that no later write here drops that record.
    state = read_state(root)
    engines = state['engines_in']
    stopped = _stopped(root, session.config, engines, size)
    if len([e for e in engines if e not in stopped]) < session.config['engines_needed']:
        _incomplete(session, 1, stopped)
        state = read_state(root)
        state['done']['collect_stage_two'] = {'status': 'skipped', 'utc': now(), 'detail': 'stopped before the first look'}
        state['done']['look2'] = {'status': 'skipped', 'utc': now(), 'detail': 'stopped before the first look'}
        mark(root, state, 'look1', 'done', {'decision': 'stop', 'reason': 'administratively incomplete'})
        return 'stop'
    try:
        record, sha = compute(session, engines, size, 1, 'look1', stopped)
    except Exception as exc:
        failure = _look_failure(root, 1, exc)
        state['look1_failed'] = True
        state['look1_candidates'] = list(engines)
        # 344-55: an engine whose collection stopped before the first look's size is not admitted at that look, and an
        # engine not admitted at the first look makes no further study call; the engines still collecting continue.
        state['engines_in'] = [e for e in engines if e not in stopped]
        state['second_size'] = session.config['looks']['sizes'][1]
        write_state(root, state)
        if len(state['engines_in']) == 2:
            # 344-51: wherever two engines carry the second look, its size is projected once, when the study continues
            # past the first look with two engines; this branch continues past the first look.
            _project_second(session, state, state['engines_in'])
            state = read_state(root)
        session.show('FIRST LOOK: it could not be computed; collection continues to the second look\'s size. Error trace '
                     'SHA-256 %s.' % failure['error_trace_sha256'])
        mark(root, state, 'look1', 'done', {'decision': 'continue', 'failed': True})
        return 'continue'
    decision = analysis.decide(record)
    state = read_state(root)
    state['look1_sha256'] = sha
    if decision == 'stop':
        state['final_look'] = 'look1'
        state['done']['collect_stage_two'] = {'status': 'skipped', 'utc': now(), 'detail': 'stopped at the first look'}
        state['done']['look2'] = {'status': 'skipped', 'utc': now(), 'detail': 'stopped at the first look'}
        write_state(root, state)
        session.show('FIRST LOOK: stop; sealed record SHA-256 %s.' % sha)
    else:
        state['engines_in'] = list(record['admitted'])
        state['second_size'] = session.config['looks']['sizes'][1]
        write_state(root, state)
        if len(state['engines_in']) == 2:
            _project_second(session, state, state['engines_in'])
            state = read_state(root)
        session.show('FIRST LOOK: continue, with %s; sealed record SHA-256 %s.'
                     % (', '.join(cfg.display(session.config, e) for e in state['engines_in']), sha))
    mark(root, state, 'look1', 'done', {'decision': decision, 'sealed_sha256': sha})
    return decision


def step_collect_stage_two(session):
    root = session.root
    state = read_state(root)
    require_order(state, 'collect_stage_two')
    first = session.config['looks']['sizes'][0] + 1
    while True:
        state = read_state(root)
        engines, size = state['engines_in'], state['second_size']
        rows = _collect(session, 'collect_stage_two', first, size, engines, 'stage2')
        _transient(rows, engines, size, 'collect_stage_two')
        stopped = _stopped(root, session.config, engines, size)
        remaining = [e for e in engines if e not in stopped]
        if not stopped:
            break
        if len(remaining) >= 2 and len(engines) == 3 and not state.get('projection_made'):
            # The case first arises here: an engine's collection stopped and two remain (344-51).
            state['engines_in'] = remaining
            write_state(root, state)
            _project_second(session, state, remaining)
            continue
        break
    mark(root, state, 'collect_stage_two', 'done', {'size': state['second_size'], 'completed': usable(root, session.config, state['engines_in'])})


def _second_size_reached(config, completed, size):
    """With two engines carrying the second look: the largest size on the steps, from 220 up, that both have completed,
    not above the size chosen (344-51); None where one has not completed 220."""
    looks = config['looks']
    steps = [s for s in range(looks['sizes'][1], looks['second_most'] + 1, looks['second_step']) if s <= size]
    reached = [s for s in steps if all(c >= s for c in completed.values())]
    return max(reached) if reached else None


def step_look2(session):
    root = session.root
    state = read_state(root)
    require_order(state, 'look2')
    gate.require(root)
    freeze.check_frozen(root)
    config = session.config
    engines = state['engines_in']
    size = state['second_size']
    completed = usable(root, config, engines)
    carrying = [e for e in engines if completed[e] >= config['looks']['sizes'][1]]
    if len(carrying) < config['engines_needed']:
        _incomplete(session, 2, _stopped(root, config, engines, config['looks']['sizes'][1]))
        mark(root, read_state(root), 'look2', 'done', {'reason': 'second look not reached'})
        return
    if len(carrying) == 2:
        size = _second_size_reached(config, {e: completed[e] for e in carrying}, size)
    pages_confirmation(session, 'look2-%d' % size)
    # The confirmation writes the state; it is read again so that no later write here drops that record.
    state = read_state(root)
    stopped = _stopped(root, config, engines, size)
    if state.get('look1_failed') and not (root / 'looks' / 'look1_record.json').exists():
        first = state.get('look1_candidates') or engines
        try:
            compute(session, first, config['looks']['sizes'][0], 1, 'look1_record', _stopped(root, config, first, config['looks']['sizes'][0]))
        except Exception as exc:
            _look_failure(root, 1, exc)
    try:
        record, sha = compute(session, engines, size, 2, 'look2_n%d' % size, stopped)
    except Exception as exc:
        failure = _look_failure(root, 2, exc)
        raise LaneStop('look2', 'the second look could not be computed; the data stand. A repair from the error trace alone '
                                '(SHA-256 %s), then the same command' % failure['error_trace_sha256'])
    admitted = record.get('admitted') or []
    if (size == config['looks']['sizes'][1] and len(engines) == 3 and len(admitted) == 2
            and not state.get('projection_made') and record['mark'] != analysis.NOT_EVALUABLE):
        # An engine pooled at the first look is left out at the second by item 1 and two remain: those two take the
        # second look at the largest size their caps carry (344-51).
        state['engines_in'] = admitted
        write_state(root, state)
        moved = _project_second(session, read_state(root), admitted)
        if moved > size:
            session.show('SECOND LOOK: continue, with %s; sealed record SHA-256 %s.'
                         % (', '.join(cfg.display(config, e) for e in admitted), sha))
            state = read_state(root)
            state['done'].pop('collect_stage_two', None)
            state['interim_look_sha256'] = sha
            write_state(root, state)
            step_collect_stage_two(session)
            return step_look2(session)
    state = read_state(root)
    state['final_look'] = 'look2_n%d' % size
    state['look2_sha256'] = sha
    write_state(root, state)
    mark(root, state, 'look2', 'done', {'size': size, 'mark': record['mark'], 'sealed_sha256': sha})


def step_report(session):
    root = session.root
    state = read_state(root)
    require_order(state, 'report')
    pages_confirmation(session, 'report')
    if batches.unconfirmed_windows(root)[0]:
        # O9 with 344-86: a batch the provider took from a submission whose identifier the run never received is
        # listed from the provider, its results saved by SHA-256 and named in the report, never read into the analysis.
        # The listing needs no paid client (it reads the provider's list, which is not billed), so it is read even once
        # the study is abandoned, when the client refuses to start; where it cannot be read, that is recorded with its
        # reason and the report is written all the same.
        listing = batches.BatchRunner(root, session.config, None, http=session.http, clock=session.clock,
                                      sleep=session.sleep, on_event=lambda record: collect.append_deviation(root, record))
        try:
            listing.read_untracked()
        except Exception as exc:
            batches.record_listing_not_readable(root, '%s: %s' % (type(exc).__name__, exc), clock=session.clock)
    path = sentences.report(root, session.config)
    mark(root, read_state(root), 'report', 'done', {'report': str(path.relative_to(root))})
    session.show('REPORT written: ' + str(path))


STEP_FUNCTIONS = {'tests': step_tests, 'bank': step_bank, 'admit': step_admit, 'freeze': step_freeze,
                  'collect_stage_one': step_collect_stage_one, 'look1': step_look1,
                  'collect_stage_two': step_collect_stage_two, 'look2': step_look2, 'report': step_report}


def run(*, ask=input, show=print):
    root = workspace()
    session = Session(root, cfg.load_config(), ask=ask, show=show)
    try:
        for step in STEPS:
            if step in read_state(root)['done']:
                continue
            try:
                STEP_FUNCTIONS[step](session)
            except LaneStop as stop:
                show('STOP at step %s: %s' % (stop.step, stop))
                return stop.code
            except Exception as exc:
                show('STOP at step %s: %s: %s' % (step, type(exc).__name__, exc))
                return 1
        show('RUN COMPLETE. The report is in report/REPORT.md in the workspace.')
        return 0
    finally:
        session.close()


def preflight_command(*, ask=input, show=print):
    root = workspace()
    config = cfg.load_config()
    record, problems = osf.registration(config['registration']['identifier'])
    result = preflight.readback(root, config, not problems, ask=ask, show=show)
    return 0 if result.get('passed') else 1


def stop_at_command(provider, cause, when, *, show=print):
    root = workspace()
    gate.require_code(root)
    entry = collect.write_stop_at(root, provider, cause, when)
    collect.append_deviation(root, {'kind': 'stop_at', **entry})
    show('From %s, %s makes no call; its engine\'s collection ends at its last completed pair whose every call was sent '
         'before that time.' % (entry['effective_utc'], provider))
    return 0


def repair_command(before, failing_case, unchanged, *, ask=input, show=print):
    root = workspace()
    path, record = gate.write_repair(root, before, failing_case, unchanged, confirm=ask, show=show)
    collect.append_deviation(root, {'kind': 'repair', 'repair': path.name, 'files': [c['file'] for c in record['files']]})
    show('Repair written: ' + path.name + '. It is deposited on the component before the bank commitment.')
    return 0


def recover(*, choose=input, show=print):
    root = workspace()
    config = cfg.load_config()
    gate.require(root)
    lock = u83ledger.hold_study_lock(root / 'private' / 'STUDY.lock')
    try:
        start = load(root / 'run_start.json')
        caps = {config['engines'][e]['budget_key']: float(c) for e, c in start['caps_usd'].items()}
        journal = u83ledger.Ledger(root / 'private' / 'requests.sqlite', caps, sum(caps.values()))
        held = list(journal.holds())
        released = u83ledger.reissue_entries(root / 'private' / u83ledger.RECOVERY_LOG)
        for record in collect.read_deviations(root):
            ident = record.get('request_id')
            if record.get('kind') == 'transport_hold' and ident and ident not in released and ident not in held:
                held.append(ident)
        if not held:
            show('No hold awaits a recovery entry.')
            return 0
        show('Attempts held:')
        for ident in held:
            row = journal.get(ident)
            show('  %s on %s, state %s' % (ident[:16], row['provider'] if row else '?', row['state'] if row else '?'))
        show('Causes:')
        for number, (_, _, words) in enumerate(RECOVERY_CAUSES, 1):
            show('  %d. %s' % (number, words))
        answer = str(choose('Number of the cause that applies to every attempt listed: ')).strip()
        if not answer.isdigit() or not 1 <= int(answer) <= len(RECOVERY_CAUSES):
            show('No entry was written.')
            return 1
        cause, action, words = RECOVERY_CAUSES[int(answer) - 1]
        with (root / 'private' / u83ledger.RECOVERY_LOG).open('a', encoding='utf-8') as handle:
            for ident in held:
                row = journal.get(ident)
                charge = None if action == 'abandon_study' else (
                    max(row['reservation'], row['charge'] if row['charge'] is not None else 0.0) if row else 0.0)
                handle.write(json.dumps({'utc': now(), 'request_id': ident, 'cause': cause, 'action': action,
                                         'reconciled_charge_usd': charge, 'written_without_reading_any_score': True},
                                        sort_keys=True) + '\n')
        collect.append_deviation(root, {'kind': 'recovery', 'cause': cause, 'action': action, 'attempts': len(held)})
        show('%d recovery entries written (%s). Run the same run command to resume.' % (len(held), words))
        return 0
    finally:
        os.close(lock)


def status(*, show=print):
    root = workspace()
    state = read_state(root)
    for step in STEPS:
        row = state['done'].get(step)
        show('%-18s %s' % (step, row['status'] + ' ' + row['utc'] if row else 'not done'))
    following = [step for step in STEPS if step not in state['done']]
    show('Next: ' + (following[0] if following else 'nothing: the run is complete'))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(prog='python3 -m p21b.lane', description='41-D-COUNTED-v0.2: the lane\'s commands')
    parser.add_argument('command', choices=('run', 'preflight', 'stop_at', 'repair', 'recover', 'status'))
    parser.add_argument('--provider')
    parser.add_argument('--cause')
    parser.add_argument('--time')
    parser.add_argument('--before')
    parser.add_argument('--failing-case')
    parser.add_argument('--unchanged')
    args = parser.parse_args(argv)
    try:
        if args.command == 'run':
            return run()
        if args.command == 'preflight':
            return preflight_command()
        if args.command == 'stop_at':
            return stop_at_command(args.provider, args.cause, args.time)
        if args.command == 'repair':
            return repair_command(args.before, args.failing_case, args.unchanged)
        if args.command == 'recover':
            return recover()
        return status()
    except LaneStop as stop:
        print('STOP at %s: %s' % (stop.step, stop))
        return stop.code
    except Exception as exc:
        print('STOP: %s: %s' % (type(exc).__name__, exc))
        return 1


if __name__ == '__main__':
    sys.exit(main())
