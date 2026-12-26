"""Collection (field 344-47, "Collection", "Money", "The batch route on Claude Sonnet 5.5" and "The anchors"; 344-55,
Stopping and stop_at).

Reused from Unit 83 by hash (p21lane/collect.py): the shared Context (the stop state of each engine, the deviation
record, the transport-hold release after one hour at most six times in a UTC day a provider, the abandoned call),
`judge` (a provider result judged before any text is read: a changed model raises ModelChanged, truncated and refused
replies are recorded as such and no text of theirs is read, any other finish is recorded with its word), the pair
files and the completed prefix. The re-ask is Unit 83's (an unusable reply asked again up to twice more, the same
request to the same identifier, each ask its own journalled request; the first usable reply is used); `ask` below is
Unit 83's ask with the time of every ask kept, so that stop_at can find every pair any of whose calls was sent at or
after a change (344-55).

What this registration changes:
  - GPT-6 Luna and DeepSeek V4.1 Flash run synchronously, pairs in index order, a number of pairs in flight fixed at the
    runtime freeze, a round's calls sent together with none seeing another's reply (344-47).
  - Money (344-47): on those two engines a pair starts only when the journal can reserve, beyond its settled charges,
    its open reservations and the whole gate of every pair of that engine still in flight, the pair's gate: one attempt
    of every call the pair can make (36 corrector, 36 monitor and 36 twin calls, 6 duplicates and, on a pair that runs
    the positive control, 36 windowed calls), each at the 16,000-token cap with its input at twice its planned length
    plus Unit 83's margin of 4,096 tokens (Unit 83 reserved three attempts a call). Where a re-ask cannot then be
    reserved, that engine's collection ends at its last completed pair. Where a pair's gate cannot be reserved, the
    collector waits for pairs in flight to settle and tries again, and that engine stops only when none of its pairs is
    in flight and the next pair's gate still cannot be reserved, as registered for Unit 83.
  - DeepSeek V4.1 Flash, off-peak hours only (344-47): a pair is started only when the time left before the next peak
    window is at least twice eighteen times the median call time admission measured on it.
  - Claude Sonnet 5.5 by batches (344-47): its pairs run in segments of 22 by index, one segment after another; round k
    of both blocks of every pair of a segment goes in one batch; round k waits until every request of round k minus 1
    has its final record; a segment's first batch is sent only when every request of the segment before it has its
    final record. Its re-asks go synchronously on the standard route.
  - The anchors (344-47): on Claude Sonnet 5.5 a set rides in the first part of batches 1, 7 and 13 of every segment; on
    GPT-6 Luna and DeepSeek V4.1 Flash a set is sent synchronously at the start of each stage and each time the engine's
    completed pairs reach a multiple of ten. An anchor reply is read once and never re-asked.
  - stop_at (344-55) and the identifier rule (344-47) end one engine's collection, never the others'.
  - The last day for calls (344-55): after 31 March 2027 every call is refused, and the refusal ends that engine's
    collection at its last completed pair under its own permanent reason, `last_day` (STOP_LAST_DAY), which 344-55
    names among the stops that leave an engine out of a look. PERMANENT_STOPS below is Unit 83's with it added.
"""
import concurrent.futures
import datetime
import json
import threading
import time
import traceback
from pathlib import Path

from p21base import providers as u83p
from p21base.common import GateError, load, now, save
from p21lane import collect as u83c
from p21lane import schedule, seal as u83seal

from . import anchors, batches, cfg, deepseek, loop

Context = u83c.Context
judge = u83c.judge
ModelChanged, Abandoned = u83c.ModelChanged, u83c.Abandoned
STOP_CAP, STOP_MODEL, STOP_PRICE, STOP_HELD, STOP_ERROR, STOP_ABANDONED = (
    u83c.STOP_CAP, u83c.STOP_MODEL, u83c.STOP_PRICE, u83c.STOP_HELD, u83c.STOP_ERROR, u83c.STOP_ABANDONED)
STOP_LAST_DAY = 'last_day'
PERMANENT_STOPS = u83c.PERMANENT_STOPS + (STOP_LAST_DAY,)
pair_path, completed_prefix, read_engine_stops = u83c.pair_path, u83c.completed_prefix, u83c.read_engine_stops
append_deviation, read_deviations = u83c.append_deviation, u83c.read_deviations
TIER = 3


def _received(result):
    """The time the reply was received as recorded with it (providers.Client._issue, or the batch route's reading of
    its results); where no time was recorded (an attempt settled after a restart), its start plus its elapsed time.
    Never the time of a replay (344-83, the thirds)."""
    if result.get('received_utc'):
        return result['received_utc']
    started = result.get('started_utc')
    if not started:
        return None
    elapsed = result.get('elapsed_seconds')
    if not isinstance(elapsed, (int, float)) or isinstance(elapsed, bool) or elapsed < 0:
        return started
    return cfg.iso(cfg.parse_time(started) + datetime.timedelta(seconds=elapsed))


def _times(result):
    return {'sent_first_utc': result.get('first_started_utc') or result.get('started_utc'),
            'sent_last_utc': result.get('started_utc'), 'received_utc': _received(result)}


def _judged(result, engine, role, case):
    """Unit 83's judge, with the receipts 344-47 keeps beside it (the times, the route, DeepSeek's system_fingerprint,
    the cache counts, the stop or finish reason) and the attempt's settled charge, for the projections."""
    record = judge(result, engine, role, case)
    record.update(_times(result))
    for key in ('system_fingerprint', 'finish_reason', 'stop_reason', 'served_tier', 'route', 'custom_id', 'batch_id',
                'cache_creation_input_tokens', 'cache_read_input_tokens', 'cache_hit_tokens', 'cache_miss_tokens'):
        if result.get(key) is not None:
            record[key] = result.get(key)
    record['charge_usd'] = result.get('journal_charge_usd')
    return record


def _final(asks, slot_name):
    final = dict(asks[-1])
    final.update(slot=slot_name, asks=asks, asks_used=len(asks), usable=asks[-1]['valid'],
                 unusable_after_reask=not asks[-1]['valid'])
    return final


def ask(ctx, engine, role, slot_name, system, user, case, first=None):
    """One call under Unit 83's re-ask (344-81): up to three asks of the same request, the first usable reply used.
    `first` is the first ask's result where it came by the batch route; the re-asks then go synchronously."""
    asks = []
    for number in (1, 2, 3):
        name = slot_name if number == 1 else slot_name + '/r%d' % number
        result = first if (number == 1 and first is not None) else ctx.call(name, engine, role, system, user)
        record = _judged(result, engine, role, case)
        asks.append(record)
        if record['valid']:
            break
        if number < 3:
            ctx.deviation({'kind': 're_ask', 'engine': engine, 'slot': name, 'reason': record['reason']})
    return _final(asks, slot_name)


# ---- The money of a pair on the synchronous engines.

def pair_gate(config, engine, pair):
    """The pair's gate (344-47): one attempt of every call the pair can make, each at the 16,000-token cap with its
    input at twice its planned length plus the margin, at the reservation prices (OPEN-CHOICES.md O8 for the planned
    lengths)."""
    rule = config['pair_gate']
    pcfg = config['providers'][cfg.provider_of(config, engine)]
    calls = {'C': 36, 'M': 36, 'T': 36, 'N': 2 * len(config['control_rounds'])}
    if cfg.runs_window(config, engine, pair):
        calls['W'] = 36
    total = 0.0
    for role, n in calls.items():
        tokens = rule['input_multiple'] * rule['planned_input_tokens'][role] + rule['margin_tokens']
        total += n * (tokens * pcfg['input_usd_per_million_reserve'] + 16000 * pcfg['output_usd_per_million_reserve']) / 1e6
    return total


def can_start(ctx, engine, pair, in_flight=()):
    held = sum(pair_gate(ctx.config, engine, other) for other in in_flight)
    return ctx.client.headroom(engine) - held >= pair_gate(ctx.config, engine, pair) - 1e-9


def deepseek_wait(config, moment, median_seconds):
    """Seconds until DeepSeek's start rule lets a pair start (344-47); 0 where it may start now."""
    pcfg = config['providers'][cfg.DEEPSEEK]
    peaks = tuple(tuple(p) for p in pcfg['peak_hours_utc'])
    candidate = moment
    for _ in range(64):
        if deepseek.in_peak(candidate, peaks):
            candidate = deepseek.next_off_peak(candidate, peaks)
            continue
        if deepseek.pair_may_start(candidate, median_seconds, pcfg['pair_start_multiple'], peaks):
            return max(0.0, (candidate - moment).total_seconds())
        candidate = deepseek.next_peak_start(candidate, peaks)
    raise GateError('no time in the coming days lets a DeepSeek pair start: the median call time is too long')


# ---- One pair, on a synchronous engine.

def _pair_log(ctx, engine, pair, arms, blocks, started, segment=None):
    times = [(a.get('sent_first_utc'), a.get('sent_last_utc'), a.get('received_utc'))
             for b in blocks for rnd in b.log for rec in rnd['records'].values() for a in rec.get('asks', [rec])]
    sent = [t for f, l, _ in times for t in (f, l) if t]
    received = [r for _, _, r in times if r]
    return {'study_id': ctx.config['study_id'], 'engine': engine, 'pair': pair, 'tier': TIER, 'arms': list(arms),
            'segment': segment, 'started_utc': started, 'completed_utc': now(),
            'first_call_utc': min(sent) if sent else None, 'last_call_utc': max(sent) if sent else None,
            'last_reply_utc': max(received) if received else None,
            'blocks': [{'which': b.which, 'rounds': b.log} for b in blocks]}


def _blocks(ctx, engine, pair, bank_pair, pair_schedule):
    arms = loop.arms_for(ctx.config, engine, pair)
    return arms, [loop.Block(engine, pair, which, schedule.block_drafts(pair_schedule, bank_pair['cases'], which), arms,
                             ctx.config['control_rounds']) for which in (1, 2)]


def run_pair(ctx, engine, pair, bank_pair, pair_schedule, pool):
    """Both blocks of one pair, round by round, each round's calls sent together; returns the pair's log."""
    started = now()
    arms, blocks = _blocks(ctx, engine, pair, bank_pair, pair_schedule)
    for _ in range(loop.ROUNDS):
        jobs, shared = [], {}
        for block in blocks:
            case = block.arriving()[0]
            requests, shared[block.which] = loop.calls(block)
            for call in requests:
                future = pool.submit(ask, ctx, engine, call['role'], call['slot'], call['system'], call['user'], case)
                jobs.append((block, call['role'], future))
        concurrent.futures.wait([future for _, _, future in jobs])
        for _, _, future in jobs:
            error = future.exception()
            if error is not None:
                raise error
        for block in blocks:
            loop.absorb(block, {role: future.result() for b, role, future in jobs if b is block}, shared[block.which])
        if ctx.stopped(engine) == STOP_MODEL:
            raise Abandoned('the model changed while pair %d was in flight' % pair)
    return _pair_log(ctx, engine, pair, arms, blocks, started)


def _complete(ctx, engine, pair, log):
    with ctx.lock:
        if ctx.stopped(engine) == STOP_MODEL:
            return False
        path = pair_path(ctx.root, engine, pair)
        if not path.exists():
            save(path, log, exclusive=True)
        return True


# ---- The anchors.

def anchor_path(root, engine, label):
    return Path(root) / 'anchors' / engine / (label.replace(':', '_') + '.json')


def save_anchor_set(ctx, engine, label, built, results, sets, place):
    """Judge each anchor reply once and save the set with its rates (344-47)."""
    records = {}
    for item in built:
        record = _judged(results[item['slot']], engine, item['role'], item['case'])
        records[item['slot']] = {'kind': item['kind'], 'copy': item['copy'], 'record': record}
    out = {'engine': engine, 'label': label, 'place': place, 'utc': now(), 'records': records,
           'rates': anchors.rates(records, anchors.required_line(sets))}
    path = anchor_path(ctx.root, engine, label)
    if not path.exists():
        save(path, out, exclusive=True)
    return out


def send_anchor_set(ctx, engine, label, sets, place):
    """A set sent synchronously on GPT-6 Luna or DeepSeek V4.1 Flash; each request issued once (transport attempts as
    the client issues them), never re-asked."""
    path = anchor_path(ctx.root, engine, label)
    if path.exists():
        return load(path)
    built = anchors.items(sets, '%s:anchor:%s' % (engine, label))
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        futures = {item['slot']: pool.submit(ctx.call, item['slot'], engine, item['role'], item['system'], item['user'])
                   for item in built}
        results = {slot: future.result() for slot, future in futures.items()}
    return save_anchor_set(ctx, engine, label, built, results, sets, place)


def anchor_labels_due(config, stage_name, completed, done):
    """The labels of the sets due on a synchronous engine: the stage's start set, and one for each multiple of ten its
    completed pairs have reached (344-47)."""
    due = ['%s-start' % stage_name]
    step = config['anchor_every_pairs']
    due += ['at-%d' % m for m in range(step, completed + 1, step)]
    return [label for label in due if label not in done]


# ---- A synchronous engine's stage.

def engine_worker(ctx, engine, first, last, stage_name, sets, median):
    bank = u83seal.load_bank(ctx.root, TIER, engine)
    plan = u83seal.load_schedule(ctx.root, TIER, engine)
    width = int(ctx.in_flight[engine])
    pending = [p for p in range(first, last + 1) if not pair_path(ctx.root, engine, p).exists()]
    sent = {p.stem for p in (ctx.root / 'anchors' / engine).glob('*.json')} if (ctx.root / 'anchors' / engine).exists() else set()

    def anchors_due():
        for label in anchor_labels_due(ctx.config, stage_name, completed_prefix(ctx.root, engine), sent):
            if label.startswith('at-') and int(label[3:]) < first:
                sent.add(label)
                continue
            send_anchor_set(ctx, engine, label, sets, {'stage': stage_name, 'completed': completed_prefix(ctx.root, engine)})
            sent.add(label)

    index = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=width) as pairs, \
            concurrent.futures.ThreadPoolExecutor(max_workers=width * 10) as calls:
        running = {}
        try:
            anchors_due()
        except (u83p.CapReached, u83p.EngineStopped, u83p.ProviderHeld, ModelChanged) as exc:
            _stop_for(ctx, engine, exc)
        while True:
            while ctx.stopped(engine) is None and engine not in ctx.capped and index < len(pending) and len(running) < width:
                pair = pending[index]
                if cfg.provider_of(ctx.config, engine) == cfg.DEEPSEEK:
                    wait = deepseek_wait(ctx.config, ctx.client.clock(), median)
                    if wait > 0:
                        if running:
                            break
                        ctx.deviation({'kind': 'peak_wait', 'engine': engine, 'pair': pair, 'seconds': wait})
                        ctx.client.sleep(wait)
                        continue
                if not can_start(ctx, engine, pair, list(running.values())):
                    if running:
                        break
                    ctx.stop(engine, STOP_CAP, 'the gate of pair %d cannot be reserved with no pair in flight' % pair)
                    break
                future = pairs.submit(run_pair, ctx, engine, pair, bank['pairs'][pair - 1], plan['pairs'][pair - 1], calls)
                running[future] = pair
                index += 1
            if not running:
                if engine in ctx.capped and ctx.stopped(engine) is None:
                    ctx.stop(engine, STOP_CAP, 'a reservation was refused at the cap')
                break
            done, _ = concurrent.futures.wait(list(running), return_when=concurrent.futures.FIRST_COMPLETED)
            for future in done:
                pair = running.pop(future)
                try:
                    _complete(ctx, engine, pair, future.result())
                except u83p.CapReached:
                    ctx.capped.add(engine)
                    ctx.deviation({'kind': 'cap_reservation_refused', 'engine': engine, 'pair': pair})
                except Abandoned:
                    pass
                except Exception as exc:
                    _stop_for(ctx, engine, exc)
            if ctx.stopped(engine) is None and engine not in ctx.capped:
                try:
                    anchors_due()
                except Exception as exc:
                    _stop_for(ctx, engine, exc)
    return {'engine': engine, 'completed_prefix': completed_prefix(ctx.root, engine), 'stopped': ctx.stopped(engine),
            'target': last}


def _stop_for(ctx, engine, exc):
    from .providers import LastDayPassed
    if ctx.stopped(engine) == STOP_LAST_DAY:
        # Permanent for this unit (344-55); Unit 83's Context, which does not know the reason, would let a later
        # stop overwrite it.
        return
    if isinstance(exc, LastDayPassed):
        # 344-55: the last day for calls ends the engine's collection at its last completed pair, a permanent stop.
        ctx.stop(engine, STOP_LAST_DAY, str(exc))
    elif isinstance(exc, u83p.CapReached):
        ctx.stop(engine, STOP_CAP, str(exc))
    elif isinstance(exc, ModelChanged):
        ctx.stop(engine, STOP_MODEL, str(exc))
    elif isinstance(exc, u83p.EngineStopped):
        ctx.stop(engine, STOP_PRICE, str(exc))
    elif isinstance(exc, u83p.ProviderHeld):
        ctx.stop(engine, STOP_HELD, str(exc))
    else:
        ctx.stop(engine, STOP_ERROR, type(exc).__name__ + ': ' + str(exc) + '\n' + traceback.format_exc(limit=8))


def first_permanent_stops(root):
    """Each engine's first recorded permanent stop, {engine: reason}: the cause that stands (344-71, "with its cause"),
    as Unit 83's Context.stop lets no later stop overwrite a permanent one (p21lane/collect.py, Context.stop)."""
    out = {}
    for record in read_engine_stops(root):
        if record.get('reason') in PERMANENT_STOPS and record.get('engine') not in out:
            out[record['engine']] = record['reason']
    return out


def record_stop_without_client(root, engines, size, reason, detail):
    """With no client built: every engine still short of the stage's size is stopped under `reason` at its completed
    pairs, written as Unit 83's Context.stop writes a stop (the engines' stop record and the deviation record), once an
    engine. An engine already under a permanent stop keeps it, its row naming that stop, and nothing is written for it.
    Returns the rows a stage returns."""
    root = Path(root)
    rows = {}
    standing = first_permanent_stops(root)
    for engine in engines:
        done = completed_prefix(root, engine)
        rows[engine] = {'engine': engine, 'completed_prefix': done, 'stopped': None, 'target': size}
        if done >= size:
            continue
        if engine in standing:
            rows[engine]['stopped'] = standing[engine]
            continue
        rows[engine]['stopped'] = reason
        record = {'utc': now(), 'engine': engine, 'reason': reason, 'completed_prefix': done, 'detail': detail}
        with (root / u83c.ENGINE_STOPS).open('a', encoding='utf-8') as handle:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + '\n')
        append_deviation(root, {'kind': 'stop', **record})
    return rows


def record_last_day(root, config, engines, size):
    """After the last day for calls (344-55): every engine still short of the stage's size stops under `last_day` at
    its completed pairs, unless an earlier permanent stop (its cap, a changed model, a price change) already stands."""
    return record_stop_without_client(root, engines, size, STOP_LAST_DAY,
                                      'the last day for calls (%s) has passed; the registered configuration refuses '
                                      'every call' % config['last_call_day'])


def record_abandoned(root, engines, size):
    """After the author's abandon_study (Unit 83's recovery rules, 344-47): every engine still short of the stage's size
    stops under `abandoned` at its completed pairs, unless an earlier permanent stop already stands."""
    return record_stop_without_client(root, engines, size, STOP_ABANDONED,
                                      'the recovery log records that the study was abandoned; no further paid call is made')


# ---- Claude Sonnet 5.5's segments on the batch route.

def segment_worker(ctx, runner, engine, first, last, sets):
    """Every segment holding pairs first to last, one after another (344-47)."""
    bank = u83seal.load_bank(ctx.root, TIER, engine)
    plan = u83seal.load_schedule(ctx.root, TIER, engine)
    size = ctx.config['segment_pairs']
    for segment in range(cfg.segment_of(ctx.config, first), cfg.segment_of(ctx.config, last) + 1):
        pairs = [p for p in cfg.segment_pairs(ctx.config, segment) if first <= p <= last]
        if len(pairs) != size:
            raise GateError('a stage of Claude Sonnet 5.5 holds whole segments of %d pairs' % size)
        if all(pair_path(ctx.root, engine, p).exists() for p in pairs):
            continue
        if ctx.stopped(engine) is not None:
            break
        while True:
            try:
                logs = run_segment(ctx, runner, engine, segment, pairs, bank, plan, sets)
                break
            except u83p.TransportHold as hold:
                ctx.release_transport_hold(engine, hold)
                if ctx.stopped(engine) is not None:
                    logs = None
                    break
            except Abandoned:
                logs = None
                break
            except Exception as exc:
                _stop_for(ctx, engine, exc)
                logs = None
                break
        if logs is None:
            break
        for pair, log in zip(pairs, logs):
            _complete(ctx, engine, pair, log)
    return {'engine': engine, 'completed_prefix': completed_prefix(ctx.root, engine), 'stopped': ctx.stopped(engine),
            'target': last}


def run_segment(ctx, runner, engine, segment, pairs, bank, plan, sets):
    """Eighteen batches in sequence, round k of both blocks of every pair of the segment in one batch, the anchors in
    the first part of batches 1, 7 and 13; returns the pairs' logs."""
    started = now()
    built = {pair: _blocks(ctx, engine, pair, bank['pairs'][pair - 1], plan['pairs'][pair - 1]) for pair in pairs}
    for k in range(1, loop.ROUNDS + 1):
        items, meta = [], {}
        for pair in pairs:
            arms, blocks = built[pair]
            for block in blocks:
                case = block.arriving()[0]
                requests, shared = loop.calls(block)
                meta[(pair, block.which)] = (block, shared, case, requests)
                for call in requests:
                    items.append({'slot': call['slot'] + ':1', 'role': call['role'], 'system': call['system'],
                                  'user': call['user'], 'group': 'pair%d' % pair})
        anchor_items = []
        if k in ctx.config['anchor_batches']:
            anchor_items = anchors.items(sets, '%s:anchor:s%d:b%d' % (engine, segment, k))
            anchor_items = [dict(item, slot=item['slot'] + ':1') for item in anchor_items]
        label = '%s:s%d:r%d' % (engine, segment, k)
        results = runner.run(label, anchor_items + items)
        if anchor_items:
            save_anchor_set(ctx, engine, 's%d-b%d' % (segment, k), anchor_items, results, sets,
                            {'segment': segment, 'batch': k})
        for (pair, which), (block, shared, case, requests) in sorted(meta.items(), key=lambda kv: kv[0]):
            records = {}
            for call in requests:
                records[call['role']] = ask(ctx, engine, call['role'], call['slot'], call['system'], call['user'], case,
                                            first=results[call['slot'] + ':1'])
            loop.absorb(block, records, shared)
        if ctx.stopped(engine) == STOP_MODEL:
            raise Abandoned('the model changed during segment %d' % segment)
    return [_pair_log(ctx, engine, pair, built[pair][0], built[pair][1], started, segment) for pair in pairs]


# ---- A stage: every admitted engine at once.

def stage(ctx, runner, first, last, engines, stage_name, sets, medians):
    """A collection stage (344-55, step 8): pairs first to last on every engine still collecting, each engine in its
    own thread."""
    results = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(engines))) as pool:
        futures = {}
        for engine in engines:
            if ctx.config['engines'][engine]['route'] == 'batch':
                futures[pool.submit(segment_worker, ctx, runner, engine, first, last, sets)] = engine
            else:
                futures[pool.submit(engine_worker, ctx, engine, first, last, stage_name, sets, medians.get(engine))] = engine
        for future in concurrent.futures.as_completed(futures):
            engine = futures[future]
            try:
                results[engine] = future.result()
            except Exception as exc:
                ctx.stop(engine, STOP_ERROR, type(exc).__name__ + ': ' + str(exc))
                results[engine] = {'engine': engine, 'completed_prefix': completed_prefix(ctx.root, engine),
                                   'stopped': STOP_ERROR, 'target': last}
    status = {'utc': now(), 'first': first, 'last': last, 'engines': results}
    save(ctx.root / 'collect' / ('stage_%d_%d.json' % (first, last)), status)
    return status


# ---- stop_at (344-55).

def write_stop_at(root, provider, cause, when_text):
    """Record a stop_at: the provider, the cause and the time the change takes effect (00:00 UTC on its day where the
    provider gives a date alone). From that time that provider's engine makes no call."""
    if provider not in (cfg.OPENAI, cfg.ANTHROPIC, cfg.DEEPSEEK):
        raise GateError('stop_at names one provider: openai, anthropic or deepseek')
    if cause not in ('price', 'build'):
        raise GateError('stop_at names its cause: price, or build (DeepSeek only)')
    if cause == 'build' and provider != cfg.DEEPSEEK:
        raise GateError('a change of build is posted by DeepSeek only')
    text = str(when_text).strip()
    try:
        if len(text) == 10:
            when = datetime.datetime.combine(datetime.date.fromisoformat(text), datetime.time(0, 0),
                                             tzinfo=datetime.timezone.utc)
        else:
            when = cfg.parse_time(text)
    except ValueError:
        raise GateError('stop_at needs a date written YYYY-MM-DD or a time written YYYY-MM-DDTHH:MM:SSZ')
    path = Path(root) / 'stop_at.json'
    value = load(path) if path.exists() else {'stops': []}
    entry = {'provider': provider, 'cause': cause, 'effective_utc': cfg.iso(when), 'written_utc': now()}
    value['stops'].append(entry)
    save(path, value)
    return entry


def usable_prefix(root, config, engine):
    """The largest prefix of an engine's completed pairs every call of which was sent before the earliest stop_at of its
    provider (344-55); with no stop_at, the completed prefix. Returns (prefix, pairs left out by stop_at)."""
    from . import providers
    stop = providers.provider_stop(root, cfg.provider_of(config, engine))
    done = completed_prefix(root, engine)
    if stop is None:
        return done, []
    prefix, left = 0, []
    for pair in range(1, done + 1):
        log = load(pair_path(root, engine, pair))
        last = log.get('last_call_utc')
        if last is None or cfg.parse_time(last) >= stop:
            left = list(range(pair, done + 1))
            break
        prefix = pair
    return prefix, left


def pair_logs(root, engine, n_pairs):
    return u83c.pair_logs(root, engine, n_pairs)
