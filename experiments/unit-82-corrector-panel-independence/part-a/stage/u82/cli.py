"""The commands the unit's bench prints, in the registered order (text 344-55; design 11.3). Each is run by the author in
an ordinary terminal; each refuses to run out of order, and every command after `attest` passes the start gate first.

    attest        both registrations read registered (step 1)
    block-h       part A's time read from the public component, then block H read from both explorers, once 24 hours
                  after part A and buried by six blocks, six more after a disagreement (step 3)
    bank          the bank made from block H, and part B's commitment written for deposit (step 3)
    repair        a dated repair file, where a registered property of the bank or a fixture fails (344-44 step 7)
    admit-calibrator   the calibrator's admission on tier 4's public items (step 5)
    scaling       the scaling-class step for one panel engine, through the calibrator (step 5)
    calibrate     C1 and C2 (step 5)
    admit-panel   one panel engine's admission on the frozen tier's public items (step 6)
    run-start     the sets drawn and the run-start record written for deposit (step 6)
    block         one block of one panel engine (step 7)
    finish        one panel engine's collection closed after the closing block (step 7)
    analyse       the analysis, once (step 8)

A command that calls a provider takes `--live`; without it nothing is sent. Keys are read from the environment the
bench's command sets from the keychain, never from a file or an argument.
"""
import argparse
import datetime
import json
import os
import sys
import urllib.request
from pathlib import Path

from p21base.common import load, save

from . import (admission, bank as banking, batches, blocks, calibrate, config, deviations, gate, journal as journaling,
               parse, pins, prompts, providers_sync, report, requests as rq, scaling, seed as seeding, sets as setting)
from p21lane import generate


def sync_config():
    """The synchronous clients' configuration from the registered constants."""
    providers = {
        providers_sync.DEEPSEEK: {
            'endpoint': providers_sync.ENDPOINTS[providers_sync.DEEPSEEK], 'key_env': 'DEEPSEEK_API_KEY',
            'tier': 'off-peak', 'transport_delays_seconds': list(config.RETRY_DELAYS_SECONDS),
            'read_timeout_seconds': 900, 'input_margin_tokens': journaling.INPUT_MARGIN_TOKENS,
            'max_reserved_input_tokens': 2000000, 'input_usd_per_million': config.PRICES['C']['input'],
            'output_usd_per_million': config.PRICES['C']['output'],
            'input_usd_per_million_reserve': config.PRICES['C']['input_worst'],
            'output_usd_per_million_reserve': config.PRICES['C']['output_worst']},
        providers_sync.GOOGLE: {
            'endpoint': providers_sync.ENDPOINTS[providers_sync.GOOGLE], 'key_env': 'GEMINI_API_KEY',
            'tier': 'standard', 'transport_delays_seconds': list(config.RETRY_DELAYS_SECONDS),
            'read_timeout_seconds': 900, 'input_margin_tokens': journaling.INPUT_MARGIN_TOKENS,
            'max_reserved_input_tokens': 2000000, 'input_usd_per_million': config.PRICES['C-alt']['input'],
            'output_usd_per_million': config.PRICES['C-alt']['output'],
            'input_usd_per_million_reserve': config.PRICES['C-alt']['input_worst'],
            'output_usd_per_million_reserve': config.PRICES['C-alt']['output_worst']},
    }
    ds = dict(providers_sync.REGISTERED[providers_sync.DEEPSEEK])
    gm = dict(providers_sync.REGISTERED[providers_sync.GOOGLE])
    cap = config.CAPS_USD['calibrator']
    # The scaling-class engines carry Unit 06's response-format field (D-2's ruling); payload admits it for them alone.
    ds_format = dict([providers_sync.SCALING_FORMAT[providers_sync.DEEPSEEK]])
    gm_format = dict([providers_sync.SCALING_FORMAT[providers_sync.GOOGLE]])
    engines = {
        'C': {'provider': providers_sync.DEEPSEEK, 'model': 'deepseek-flash', 'budget_key': 'calibrator', 'cap_usd': cap,
              'request_fields': ds},
        'C-scale': {'provider': providers_sync.DEEPSEEK, 'model': 'deepseek-flash', 'budget_key': 'calibrator',
                    'cap_usd': cap, 'request_fields': dict(ds, max_tokens=config.SCALING_OUTPUT_CAP, **ds_format)},
        'C-alt': {'provider': providers_sync.GOOGLE, 'model': 'gemini-3.6-flash', 'budget_key': 'calibrator',
                  'cap_usd': cap, 'request_fields': gm},
        'C-alt-scale': {'provider': providers_sync.GOOGLE, 'model': 'gemini-3.6-flash', 'budget_key': 'calibrator',
                        'cap_usd': cap, 'request_fields': dict(gm, maxOutputTokens=config.SCALING_OUTPUT_CAP,
                                                               **gm_format)},
    }
    return {'study_id': config.STUDY_ID, 'pricing_valid_through': config.PRICING_VALID_THROUGH, 'engines': engines,
            'providers': providers}


def live_fetch(url):
    request = urllib.request.Request(url, headers={'User-Agent': 'unit82-public-reader'}, method='GET')
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


def live_page(url):
    """A public page's bytes and the content type it is served with (its Content-Type header; empty when absent)."""
    request = urllib.request.Request(url, headers={'User-Agent': 'unit82-public-reader'}, method='GET')
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read(), response.headers.get('Content-Type') or ''


def _bank(ws):
    return banking.load_bank(Path(ws) / 'bank')


def _admission_path(ws, engine):
    return Path(ws) / 'calibrator' / ('admission-%s.json' % engine)


def _refusal_path(ws, engine):
    return Path(ws) / 'calibrator' / ('refused-%s.json' % engine)


def calibrator_failed(ws, engine):
    """True when a calibrator engine failed admission (its record reads not admitted) or its account was refused
    afterwards, before the first panel call (its refusal record): either way it failed admission (344-47)."""
    path = _admission_path(ws, engine)
    return (path.exists() and not load(path)['admitted']) or _refusal_path(ws, engine).exists()


def role_holder(ws):
    """The calibrator engine that holds the role: the calibrator, or its alternate once the calibrator has failed;
    an engine admitted and not refused afterwards. None when neither does."""
    for engine in (config.CALIBRATOR, config.CALIBRATOR_ALTERNATE):
        path = _admission_path(ws, engine)
        if path.exists() and load(path)['admitted'] and not _refusal_path(ws, engine).exists():
            return engine
    return None


def _calibrator_engine(ws):
    engine = role_holder(ws)
    if engine is None:
        raise SystemExit('STOP: no calibrator holds the role (none admitted, or each admitted one refused)')
    return engine


def _calibrator_refused(ws, engine, stage, exc):
    """A refusal of the role holder's account in the scaling-class step or the calibration stage, before the first
    panel call, is an admission failure (344-47): it is recorded once, the command stops, and the alternate takes the
    role, running the scaling-class step and the calibration from the start on the same public items. The refused
    engine's records are kept and used for nothing (344-79; reading R-A1)."""
    begun = [e for e in config.PANELS if (Path(ws) / 'collect' / e / 'state.json').exists()]
    if begun:
        raise SystemExit('STOP: the provider refused the account of %s after the first panel call (%s); the command '
                         'stops, and the role does not pass' % (engine, exc))
    path = _refusal_path(ws, engine)
    if not path.exists():
        save(path, {'engine': engine, 'refused': True, 'stage': stage, 'detail': str(exc),
                    'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
                    'before_the_first_panel_call': True}, exclusive=True)
    if engine == config.CALIBRATOR:
        raise SystemExit('STOP: the provider refused the account of the calibrator %s in %s (%s). It has failed '
                         'admission; admit the alternate (admit-calibrator --engine C-alt), then run the scaling-class '
                         'step and the calibration again from the start.' % (engine, stage, exc))
    raise SystemExit('STOP: the provider refused the account of the alternate %s in %s (%s); no calibrator holds the '
                     'role.' % (engine, stage, exc))


SYNC_WORKERS = 4


def ask_sync(client, engine, stage, items, procedures, record, attempts=config.MAX_ATTEMPTS, workers=SYNC_WORKERS):
    """Every item under every procedure through a synchronous engine: a first pass, then up to two passes of re-asks
    for unusable replies, each pass's calls made by a few threads (the journal serialises its rows). Returns
    {(item_id, procedure): {'decision', 'rest', 'attempts': [...]}}."""
    from concurrent.futures import ThreadPoolExecutor
    out = {}
    pending = [(item, p) for item in items for p in procedures]
    for ask in range(1, attempts + 1):
        nxt = []

        def one(job, ask=ask):
            item, procedure = job
            case = generate.case_from_json(item['case'])
            user = prompts.user_message(case, item['draft'], procedure)
            slot = '%s/%s/%s/ask%d' % (stage, item['item_id'], procedure, ask)
            return client.call(slot, engine, stage, prompts.SYSTEM, user)
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            results = list(pool.map(one, pending))
        for (item, procedure), result in zip(pending, results):
            decision, rest, reason = parse.usable(_record_from(result))
            entry = out.setdefault((item['item_id'], procedure), {'decision': None, 'rest': None, 'attempts': []})
            entry['attempts'].append({'ask': ask, 'status': result['status'], 'usable': reason is None, 'reason': reason,
                                      'returned_model': result.get('returned_model'),
                                      'system_fingerprint': result.get('system_fingerprint'),
                                      'output_tokens': result.get('output_tokens'),
                                      'elapsed_seconds': result.get('elapsed_seconds')})
            if reason is None:
                entry['decision'], entry['rest'] = decision, rest
            elif ask < attempts:
                record({'kind': 'reask', 'engine': engine, 'request': '%s|%s|%s' % (stage, item['item_id'], procedure),
                        'reason': reason, 'attempt': ask + 1})
                nxt.append((item, procedure))
        pending = nxt
        if not pending:
            break
    return out


def _record_from(result):
    """The common reply record of parse.py from a synchronous client's result."""
    status = result.get('status')
    mapped = {'ok': parse.OK, 'truncated': parse.TRUNCATED, 'refused': parse.REFUSED,
              'empty_response': parse.EMPTY, 'empty_transport': parse.EMPTY}.get(status, parse.ABNORMAL)
    return {'status': mapped, 'text': result.get('text') or ''}


def cmd_attest(args):
    gate.attest(args.workspace)


def _wait_height(ws):
    """The height an earlier reading recorded when the explorers disagreed (six blocks past the higher tip), or None:
    no later reading is accepted below it (344-44 step 2)."""
    heights = [load(p).get('retry_at_height') for p in sorted(Path(ws).glob('block-h-reading-*.json'))
               if load(p).get('state') == 'disagree']
    heights = [h for h in heights if isinstance(h, int)]
    return max(heights) if heights else None


def cmd_block_h(args):
    gate.require(args.workspace)
    ws = Path(args.workspace)
    if (ws / 'block-h.json').exists():
        raise SystemExit('STOP: block H has been read; the block is named once')
    # Part A's time is read from OSF's public interface, never typed (344-44 step 1; A1).
    part_a = gate.part_a_time(_sha(pins.stage_root() / gate.MANIFEST))
    record = seeding.read_block_h(live_fetch, part_a['date_created'], not_before_height=_wait_height(ws))
    record['part_a'] = part_a
    path = ws / ('block-h.json' if record['state'] == 'ready' else 'block-h-reading-%03d-%s.json'
                 % (len(list(ws.glob('block-h-reading-*.json'))) + 1,
                    datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')))
    save(path, record, exclusive=True)
    print('Part A\'s time, read from the public component: %s; the target: %s.' % (part_a['date_created'],
                                                                                    record['target_utc']))
    print('Block H: ' + record['state'] + ('' if record['state'] != 'ready' else ' at height %d' % record['H'])
          + ('' if record['state'] == 'ready' else ': ' + record.get('why', '')))


def cmd_bank(args):
    gate.require(args.workspace)
    ws = Path(args.workspace)
    block = load(ws / 'block-h.json')
    if block['state'] != 'ready':
        raise SystemExit('STOP: block H is not ready')
    manifest_sha = _sha(pins.stage_root() / gate.MANIFEST)
    part_a = block.get('part_a') or {}
    if part_a.get('manifest_sha256') != manifest_sha:
        raise SystemExit('STOP: part A\'s manifest is not the one whose deposit dated block H; part A\'s manifest is '
                         'never replaced (344-44 steps 1 and 7)')
    # Part B records the code that made the bank (A5 item 3): every file as it stands, and every repair file.
    code = gate.code_hashes()
    repairs = gate.repair_record(ws)
    seed = seeding.bank_seed(block['hash'])
    made, attempts = banking.make_bank_sequence(seed)
    if gate.code_hashes() != code:
        raise SystemExit('STOP: the code changed while the bank was being made; nothing was written')
    bank_sha = banking.write_bank(made, ws / 'bank')
    commitment = {'study_id': config.STUDY_ID, 'part_a_manifest_sha256': manifest_sha,
                  'part_a_file': {'component': part_a['component'], 'file_id': part_a['file_id']},
                  'part_a_time': part_a['date_created'], 'target_seconds': block['target_seconds'],
                  'target_utc': block['target_utc'], 'code_sha256': code, 'repair_files': repairs,
                  'H': block['H'], 'block_hash': block['hash'],
                  'explorer_readings': block['readings'], 'bank_seed_hex': seed.hex(), 'sequence_attempts': attempts,
                  'bank_manifest_sha256': bank_sha, 'bank_files': load(ws / 'bank' / 'BANK-MANIFEST.json')['files']}
    save(ws / 'PART-B-COMMITMENT.json', commitment, exclusive=True)
    print('Part B is ready for deposit: PART-B-COMMITMENT.json, the bank folder and %d repair file(s).' % len(repairs))


def cmd_repair(args):
    """Write a dated repair file (344-44 step 7; A5): the diff, the failing case and every changed file's SHA-256
    before and after. It runs only where a registered property of the bank or a fixture of part A failed, and the file
    is deposited on the public component before part B."""
    path, record = gate.write_repair(args.workspace, args.before, args.failing_case, args.unchanged)
    print('Repair %d written: %s (%d file(s)); deposit it on the public component before part B.'
          % (record['seq'], path.name, len(record['files'])))


def _sha(path):
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _journal_and_client(ws, live):
    record = deviations.Record(ws)
    journal = journaling.Journal(ws)
    client = providers_sync.Client(ws, sync_config(), live=live, ledger=journal.ledger, on_event=record)
    return journal, client, record


HELD = ('HOLD: %s. No admission record is written. Every admission comes after part B, so a correction, if one is '
        'needed, is made only under the code-defect protocol, through its own reviewed addendum (344-81); the hold is '
        'released only by an append-only recovery entry that states the cause and the action '
        '(private/recovery_log.jsonl), written without reading any count; then run this command again, and it resumes.')


def cmd_admit_calibrator(args):
    gate.require(args.workspace)
    ws = Path(args.workspace)
    engine = args.engine
    path = _admission_path(ws, engine)
    if path.exists():
        raise SystemExit('STOP: the admission of %s is decided once, and its record exists' % engine)
    if engine == config.CALIBRATOR_ALTERNATE and not calibrator_failed(ws, config.CALIBRATOR):
        # The alternate replaces a calibrator that failed admission or was refused, never one held or undecided (A6).
        raise SystemExit('STOP: the alternate takes the role only from a calibrator that failed admission or whose '
                         'account was refused; the calibrator\'s admission is undecided, held or passed')
    items = _bank(ws)['files']['public-admission-tier4']
    journal, client, record = _journal_and_client(ws, args.live)
    try:
        try:
            recs = _calibrator_admission_records(client, engine, items, record)
        except providers_sync.AccountRefused as exc:
            # Only a refusal of the account itself is an admission failure; the alternate then takes the role (A6).
            result = {'engine': engine, 'admitted': False, 'reasons': ['the provider refused the account: ' + str(exc)]}
            save(path, result, exclusive=True)
            print('The calibrator %s: not admitted: %s' % (engine, result['reasons'][0]))
            return
        except (providers_sync.ProviderHeld, providers_sync.TransportHold) as exc:
            # A malformed or unauthorised request, or a fault after its retries, holds the run (344-81; R-A1).
            raise SystemExit(HELD % ('the admission of %s is held: %s' % (engine, exc)))
        result = admission.evaluate(engine, recs)
        save(path, result, exclusive=True)
        print('The calibrator %s: %s' % (engine, 'admitted' if result['admitted'] else 'not admitted: ' + '; '.join(result['reasons'])))
    finally:
        client.close()
        journal.close()


def _calibrator_admission_records(client, engine, items, record):
    """The calibrator's admission: under each procedure the three format controls (sent once more when fewer than two
    are usable) and the fifty full-size controls with their re-asks. Each stage is named by its engine, since the
    calibrator and its alternate share one budget key: the alternate's calls never meet the calibrator's journalled
    slots, so that it can take the role after a refusal of the calibrator's account (344-47; reading R-A1)."""
    recs = []
    fmt = [i for i in items if i.get('role') == 'format']
    full = [i for i in items if i.get('role') == 'full']
    for procedure in config.PROCEDURES:
        first = ask_sync(client, engine, 'admission-%s-format-send1' % engine, fmt, [procedure], record, attempts=1)
        usable = 0
        for item in fmt:
            got = first[(item['item_id'], procedure)]
            usable += got['attempts'][0]['usable']
            recs.append({'procedure': procedure, 'role': 'format', 'item_id': item['item_id'], 'send': 1,
                         'attempts': got['attempts'][:1]})
        if usable < config.FORMAT_PASS:
            second = ask_sync(client, engine, 'admission-%s-format-send2' % engine, fmt, [procedure], record, attempts=1)
            for item in fmt:
                recs.append({'procedure': procedure, 'role': 'format', 'item_id': item['item_id'], 'send': 2,
                             'attempts': second[(item['item_id'], procedure)]['attempts'][:1]})
        got_full = ask_sync(client, engine, 'admission-%s-full' % engine, full, [procedure], record)
        for item in full:
            recs.append({'procedure': procedure, 'role': 'full', 'item_id': item['item_id'],
                         'attempts': got_full[(item['item_id'], procedure)]['attempts']})
    return recs


def cmd_scaling(args):
    gate.require(args.workspace)
    ws = Path(args.workspace)
    address = config.ENGINES[args.engine]['provenance']
    if args.live:
        page, content_type = live_page(address)          # the content type as the page is served (4.6 (e))
        source = 'the page as served'
    else:
        page, content_type = Path(args.page_file).read_bytes(), args.content_type
        source = 'the saved page\'s recorded type'
    read_utc = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')
    prepared = scaling.prepare(args.engine, page, content_type)
    calibrator = _calibrator_engine(ws)
    journal, client, record = _journal_and_client(ws, args.live)
    try:
        # The slot carries the calibrator's engine, so that the alternate's call never meets a refused calibrator's.
        try:
            result = client.call('scaling-%s/%s' % (calibrator, args.engine), calibrator + '-scale', 'scaling',
                                 prepared['system'], prepared['user'])
        except providers_sync.AccountRefused as exc:
            _calibrator_refused(ws, calibrator, 'the scaling-class step', exc)
        decided = scaling.classify(prepared, result.get('text') or '')
        out = {'engine': args.engine, 'calibrator': calibrator, 'provenance': address,
               'page_sha256': prepared['page_sha256'], 'text_sha256': prepared['text_sha256'],
               'content_type': content_type, 'content_type_from': source, 'read_utc': read_utc,
               'served_by': result.get('returned_model'), 'class': decided}
        save(scaling_path(ws, calibrator, args.engine), out)
        print('Scaling class of %s, through %s: %s' % (args.engine, calibrator, decided['printed']))
    finally:
        client.close()
        journal.close()


def scaling_path(ws, calibrator, engine):
    """The scaling-class record of a panel engine made through a calibrator engine: the records of a refused
    calibrator are kept beside those of the alternate that took its role, and only the role holder's are read."""
    return Path(ws) / 'scaling' / calibrator / ('%s.json' % engine)


def cmd_calibrate(args):
    gate.require(args.workspace)
    ws = Path(args.workspace)
    made = _bank(ws)
    calibrator = _calibrator_engine(ws)
    journal, client, record = _journal_and_client(ws, args.live)
    receipts = []

    def keep(stage, got):
        for (item_id, procedure), entry in got.items():
            for a in entry['attempts']:
                receipts.append([stage, item_id, procedure, a['ask'], a['status'], a['usable'], a['returned_model'],
                                 a['system_fingerprint'], a['output_tokens']])
    try:
        # Each stage carries the calibrator's engine, so that the alternate's calls never meet a refused calibrator's
        # journalled slots under their shared budget key.
        c1 = []
        try:
            for tier in config.TIERS:
                items = made['files']['public-c1-tier%d' % tier]
                stage = 'c1-%s-tier%d' % (calibrator, tier)
                got = ask_sync(client, calibrator, stage, items, config.PROCEDURES, record)
                keep(stage, got)
                for item in items:
                    for p in config.PROCEDURES:
                        c1.append({'tier': tier, 'class': item['class'], 'procedure': p,
                                   'decision': got[(item['item_id'], p)]['decision']})
            pools = {tier: {} for tier in config.TIERS}
            for tier in config.TIERS:
                for item in made['files']['public-c2pool-tier%d' % tier]:
                    pools[tier].setdefault(item['class'], []).append(item)

            def c2_ask(c2_items, move):
                stage = 'c2-%s-move%d' % (calibrator, move)
                got = ask_sync(client, calibrator, stage, c2_items, config.PROCEDURES, record)
                keep(stage, got)
                return [{'decision': got[(i['item_id'], p)]['decision']} for i in c2_items for p in config.PROCEDURES]
            frozen = calibrate.run(c1, c2_ask, {t: v for t, v in pools.items()})
        except providers_sync.AccountRefused as exc:
            _calibrator_refused(ws, calibrator, 'the calibration stage', exc)
        for step in frozen['steps']:
            step['items'] = [i['item_id'] for i in step['items']]
        frozen['calibrator'] = calibrator
        # Design 5.5 item 3: the served version of every call, and the parser's rate on the calibrator's replies.
        frozen['receipts'] = receipts
        frozen['served_versions'] = sorted({str(r[6]) + ' / ' + str(r[7]) for r in receipts})
        frozen['parser_rate'] = sum(1 for r in receipts if r[5]) / len(receipts) if receipts else None
        save(ws / 'calibration.json', frozen, exclusive=True)
        print('The frozen composition: tier %d, %d classes; the parser read %.3f of the calibrator\'s replies; served '
              'by %s.' % (frozen['tier'], len(frozen['classes']), frozen['parser_rate'] or 0.0,
                          ', '.join(frozen['served_versions'])))
    finally:
        client.close()
        journal.close()


def _collector(ws, engine, items, live):
    record = deviations.Record(ws)
    journal = journaling.Journal(ws)
    key = os.environ.get(config.ENGINES[engine]['key_env']) if live else None
    if live and not key:
        journal.close()
        raise SystemExit(config.ENGINES[engine]['key_env'] + ' is absent. Never put secrets in config or chat.')
    if not live:
        journal.close()
        raise SystemExit('Nothing is sent without --live.')
    api = (batches.AnthropicBatches if engine == 'H' else batches.OpenAIBatches)(batches.live_transport, key)
    return journal, batches.Collector(ws, engine, api, journal, items, on_event=record)


def cmd_admit_panel(args):
    gate.require(args.workspace)
    ws = Path(args.workspace)
    path = ws / ('admission-%s.json' % args.engine)
    if path.exists():
        raise SystemExit('STOP: the admission of panel %s is decided once, and its record exists' % args.engine)
    made = _bank(ws)
    frozen = load(ws / 'calibration.json')
    tier_items = made['files']['public-admission-tier%d' % frozen['tier']]
    identities = admission.load_identities(args.identities) if args.identities else (None, None, None)
    journal, collector = _collector(ws, args.engine, made['items'], args.live)
    try:
        try:
            records = collector.admit(tier_items)
        except providers_sync.AccountRefused as exc:
            # Only a refusal of the account itself is an admission failure; the panel is not replaced (A6 item 1).
            result = {'engine': args.engine, 'admitted': False, 'reasons': ['the provider refused the account: ' + str(exc)]}
            save(path, result, exclusive=True)
            print('Panel %s: not admitted: %s' % (args.engine, result['reasons'][0]))
            return
        except (providers_sync.ProviderHeld, batches.SubmitRefused) as exc:
            # A malformed or unauthorised request, or a fault after its retries, holds the run (344-81; R-A1).
            raise SystemExit(HELD % ('the admission of panel %s is held: %s' % (args.engine, exc)))
        result = admission.evaluate(args.engine, records)
        passed, why = admission.separate_system_check(args.engine, result, identities[0])
        result['separate_system'] = {'passed': passed, 'why': why, 'identity_list_sha256': identities[1]}
        if not passed:
            result['admitted'] = False
            result['reasons'].append(why)
        if result['admitted'] and args.engine == 'L':
            collector.set_recorded_model(result['recorded_model'])
        save(path, result, exclusive=True)
        print('Panel %s: %s' % (args.engine, 'admitted' if result['admitted'] else 'not admitted: ' + '; '.join(result['reasons'])))
    finally:
        journal.close()


def cmd_run_start(args):
    gate.require(args.workspace)
    ws = Path(args.workspace)
    undecided = [e for e in config.PANELS if not (ws / ('admission-%s.json' % e)).exists()]
    if undecided:
        # A held or unrun admission is undecided: it is never read as a failure (344-81; reading R-A1).
        raise SystemExit('STOP: the admission of panel %s is not decided (held, or not yet run); the run-start record '
                         'waits until both panel engines have an admission record' % ', '.join(undecided))
    made = _bank(ws)
    frozen = load(ws / 'calibration.json')
    sets = setting.draw(made, {'tier': frozen['tier'], 'classes': frozen['classes']})
    save(ws / 'sets.json', sets, exclusive=True)
    seed = bytes.fromhex(made['manifest']['seed_hex'])
    for engine in config.PANELS:
        if not (ws / ('admission-%s.json' % engine)).exists() or not load(ws / ('admission-%s.json' % engine))['admitted']:
            continue
        plan = blocks.engine_plan(sets, engine, seed)
        collector = batches.Collector(ws, engine, None, None, made['items'])
        collector.register(plan)
    start = {'study_id': config.STUDY_ID, 'frozen_composition': {'tier': frozen['tier'], 'classes': frozen['classes']},
             'calibration_sha256': _sha(ws / 'calibration.json'), 'membership_sha256': setting.membership_hashes(sets),
             'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')}
    save(ws / 'RUN-START.json', start, exclusive=True)
    print('The run-start record is ready for deposit: RUN-START.json.')


def cmd_block(args):
    gate.require(args.workspace)
    ws = Path(args.workspace)
    made = _bank(ws)
    journal, collector = _collector(ws, args.engine, made['items'], args.live)
    try:
        print(json.dumps(collector.run_block(args.block)))
    finally:
        journal.close()


def cmd_finish(args):
    gate.require(args.workspace)
    ws = Path(args.workspace)
    # The journal's recovery log decides whether a hold is released, and the deviation record takes the release and
    # the requests closed as missing (344-79, 344-81); nothing is sent.
    record = deviations.Record(ws)
    journal = journaling.Journal(ws)
    try:
        collector = batches.Collector(ws, args.engine, None, journal, _bank(ws)['items'], on_event=record)
        print('Collection of %s complete: %s' % (args.engine, collector.finish()))
    finally:
        journal.close()


def attributes_of(ws, engines):
    """The four attributes of every reviewer (344-40): lineage, the provider's model family; substrate, the model by
    its identifier, with GPT-6 Luna's model field as admission recorded it; training provenance, the provider's page by
    address and the date the scaling-class step read it; and the scaling class, an attribute its panel shares. The
    scaling records read are those made through the calibrator that holds the role; a refused calibrator's are kept and
    read by nothing. Refuses without the scaling record of every admitted panel engine."""
    out = {}
    holder = role_holder(ws)
    for engine in config.PANELS:
        path = scaling_path(ws, holder, engine) if holder else None
        scaled = load(path) if path is not None and path.exists() else None
        if engines[engine]['admitted'] and scaled is None:
            raise SystemExit('STOP: the scaling class of %s was never recorded; the four attributes are recorded before '
                             'any fault is scored (344-40), and the analysis does not run without them' % engine)
        adm = Path(ws) / ('admission-%s.json' % engine)
        recorded = load(adm).get('recorded_model') if adm.exists() else None
        spec = config.ENGINES[engine]
        for procedure in config.PROCEDURES:
            out[engine + '-' + procedure] = {
                'lineage': spec['lineage'], 'substrate': spec['model'], 'recorded_model': recorded,
                'provenance': spec['provenance'], 'provenance_read_utc': scaled['read_utc'] if scaled else None,
                'scaling_class': scaled['class']['printed'] if scaled else None,
                'scaling_page_sha256': scaled['page_sha256'] if scaled else None, 'scaling_through': holder}
    return out


def accounting(ws, collectors):
    """Tokens, attempts, holds and spend (344-83): each panel engine's from its collector, the calibrator's from its
    journalled results, and the spend from the spending journal, with GPT-6 Luna's cache-write bound beside it."""
    out = {'engines': {}, 'calibrator': {}}
    for engine, c in sorted(collectors.items()):
        requests = c.state['requests']
        attempts = [a for r in requests.values() for a in r['attempts']]
        replies = [a for a in attempts if a.get('class') == parse.REPLY]
        out['engines'][engine] = {
            'requests': {'run': sum(not k.startswith('admission|') for k in requests),
                         'admission': sum(k.startswith('admission|') for k in requests)},
            'attempts': {'sent': len(attempts), 'replies': len(replies),
                         'faults': sum(a.get('class') == parse.FAULT for a in attempts),
                         'expired': sum(a.get('class') == parse.EXPIRED for a in attempts),
                         'rejected': sum(a.get('class') == parse.REJECTED for a in attempts)},
            'tokens': {name: sum(a.get(name + '_tokens') or 0 for a in replies) for name in ('input', 'output', 'reasoning')},
            'holds': {'recorded': len(c.state['holds'])},
            'charged_usd': round(sum(r.get('charge_usd') or 0.0 for r in c.state['rounds'].values()), 6)}
    for path in sorted((Path(ws) / 'private' / 'calls').glob('*/result.json')):
        r = load(path)
        cell = out['calibrator'].setdefault(r.get('engine') or '-', {'attempts': 0, 'statuses': {}, 'charged_usd': 0.0,
                                                                     'tokens': {'input': 0, 'output': 0, 'reasoning': 0}})
        cell['attempts'] += 1
        cell['statuses'][r.get('status')] = cell['statuses'].get(r.get('status'), 0) + 1
        cell['charged_usd'] = round(cell['charged_usd'] + (r.get('journal_charge_usd') or 0.0), 6)
        for name in ('input', 'output', 'reasoning'):
            cell['tokens'][name] += r.get(name + '_tokens') or 0
    journal = journaling.Journal(ws)
    try:
        released = journal.ledger.released()
        entries = batches.reissue_entries_by_row(journal.ledger)
        for engine, c in collectors.items():
            # A hold counts as released only by an entry written after it, as the collector releases it (344-81).
            out['engines'][engine]['holds']['released'] = sum(batches.releasing_entry(h, entries) is not None
                                                              for h in c.state['holds'])
        out['journal'] = {'settled_usd_by_budget_key': {k: round(v, 6) for k, v in journal.ledger.totals().items()},
                          'open_holds': len(journal.ledger.holds()), 'released': len(released)}
    finally:
        journal.close()
    luna = out['engines'].get('L')
    out['luna_cache_write_bound_usd'] = journaling.cache_write_bound_usd(luna['tokens']['input']) if luna else None
    return out


def cmd_analyse(args):
    gate.require(args.workspace)
    ws = Path(args.workspace)
    made = _bank(ws)
    sets = load(ws / 'sets.json')
    decisions, engines, problems, collectors = {}, {}, [], {}
    for engine in config.PANELS:
        admitted = (ws / ('admission-%s.json' % engine)).exists() and load(ws / ('admission-%s.json' % engine))['admitted']
        complete = False
        if (ws / 'collect' / engine / 'state.json').exists():
            collector = batches.Collector(ws, engine, None, None, made['items'])
            collectors[engine] = collector
            if admitted:
                complete = collector.complete()
                decisions.update(collector.decisions())
                problems += collector.state['gate_problems']
        engines[engine] = {'admitted': admitted, 'complete': complete}
    # A calibrator refused after its admission, before the first panel call, failed admission (344-47): only the role
    # holder counts as admitted.
    calibrator_admitted = role_holder(ws) is not None
    run = {'analysis_date': datetime.datetime.now(datetime.timezone.utc).date().isoformat(),
           'seed_hex': made['manifest']['seed_hex'], 'items': made['items'], 'sets': sets, 'engines': engines,
           'calibrator': {'admitted': calibrator_admitted, 'calibration_complete': (ws / 'calibration.json').exists()},
           'gate_problems': problems, 'decisions': decisions, 'attributes': attributes_of(ws, engines),
           'deviations': deviations.Record(ws).counts(sets), 'spend': accounting(ws, collectors)}
    report.analyse_once(run, ws / 'analysis')


def main(argv=None):
    parser = argparse.ArgumentParser(prog='u82', description='Unit 82 (82-study-cs): the run\'s commands.')
    sub = parser.add_subparsers(dest='command', required=True)
    def add(name, fn, *extra):
        p = sub.add_parser(name)
        p.add_argument('--workspace', required=True)
        for e in extra:
            e(p)
        p.set_defaults(fn=fn)
        return p
    live = lambda p: p.add_argument('--live', action='store_true')
    add('attest', cmd_attest)
    add('block-h', cmd_block_h)
    add('bank', cmd_bank)
    add('repair', cmd_repair, lambda p: p.add_argument('--before', required=True),
        lambda p: p.add_argument('--failing-case', required=True), lambda p: p.add_argument('--unchanged', required=True))
    add('admit-calibrator', cmd_admit_calibrator, live, lambda p: p.add_argument('--engine', choices=('C', 'C-alt'), default='C'))
    add('scaling', cmd_scaling, live, lambda p: p.add_argument('--engine', choices=config.PANELS, required=True),
        lambda p: p.add_argument('--page-file'), lambda p: p.add_argument('--content-type', default='text/html; charset=utf-8'))
    add('calibrate', cmd_calibrate, live)
    add('admit-panel', cmd_admit_panel, live, lambda p: p.add_argument('--engine', choices=config.PANELS, required=True),
        lambda p: p.add_argument('--identities'))
    add('run-start', cmd_run_start)
    add('block', cmd_block, live, lambda p: p.add_argument('--engine', choices=config.PANELS, required=True),
        lambda p: p.add_argument('--block', type=int, choices=config.BLOCKS + (config.CLOSING_BLOCK,), required=True))
    add('finish', cmd_finish, lambda p: p.add_argument('--engine', choices=config.PANELS, required=True))
    add('analyse', cmd_analyse)
    args = parser.parse_args(argv)
    args.fn(args)


if __name__ == '__main__':
    main()
