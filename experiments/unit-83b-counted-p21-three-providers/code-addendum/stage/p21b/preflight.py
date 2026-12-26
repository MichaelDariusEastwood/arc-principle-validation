"""The author's pre-flight (fields 344-47 and 344-86, "The lab package" and "The author's acts"; 344-55, step 6).

Run only by the author's own command, in a terminal logged into no AI, after the registration reads registered and
before admission. Before the first call, the run reads the pre-flight through each provider's own interface where one
allows it, and the author reads the rest: for each provider, the key read from his keychain by its label (set into the
environment by the lab folder's command) and never shown, the model string served, the balance and the provider-side
spend limit, and the pages of 344-47 read on the day.
  - Anthropic: the key and claude-sonnet-5-5 from the provider's model-retrieval interface; the workspace spend limit,
    which he reads and types. It must equal the registered value (344-47): USD 216, or, where USD 216 with a fifth
    added for tax and exchange would exceed his limit of GBP 200 at the exchange rate he reads, the largest whole dollar
    within GBP 200 at that rate (T4-research's ruling on OPEN-CHOICES.md O25, 9 November 2026: the text fixes one value
    at each rate, not a ceiling). That limit is then Claude Sonnet 5.5's cap in the journal and in admission's
    projection.
  - OpenAI: the key and gpt-6-luna from the model-retrieval interface; the project spend limit, which must be USD 15,
    and automatic reload off, which he reads and confirms.
  - DeepSeek: the key and deepseek-flash from the provider's list of models; the prepaid balance from its balance
    interface, which must be USD 54 to the cent, the cap, topped up only to it; the build its models and pricing page
    names for deepseek-flash, read by code from the page (deepseek.build_check) and shown, which must be the registered
    DeepSeek-V4.1-Flash-1017, and the published-weights page of that build, which must name it.
  A provider-side limit or balance below the registered cap would make the provider refuse calls before the journal's
  cap, a path the registration does not give, so each must equal its cap (344-47: the caps are enforced "on each
  provider's side as well"). These equalities bind the pre-flight on which the run-start record rests, before the
  first paid call. A later pre-flight (the run asks for one within six hours before each command that may call)
  finds the caps fixed in the run-start record: the Anthropic workspace limit must still equal the cap in force there
  and the OpenAI project limit USD 15, while DeepSeek's prepaid balance falls as the run spends and must be positive
  and no more than the cap, never topped up again.
  - The pages of 344-47, read on the day: the run opens nothing by itself; it names each page and its registered facts,
    and he answers whether the page shows them. A changed price, or another build named for deepseek-flash, stops the run
    before it starts: a registration update, never a repair (344-47).
A read-back counts for six hours. No key, account identifier or retrieved page is written; each page read by code is
recorded by its SHA-256 only.
"""
import datetime
import json
import math
import os
import urllib.error
import urllib.request
from pathlib import Path

from p21base import providers as u83p
from p21base.common import load, now, save

from . import cfg, deepseek, providers

VALID_HOURS = 6
USER_AGENT = 'p21-lane-preflight'
PAGE_AGENT = 'p21-lane-page-reader'


def _get(url, headers, opener=None):
    request = urllib.request.Request(url, headers=headers, method='GET')
    opener = opener or urllib.request.build_opener(u83p.NoRedirect())
    with opener.open(request, timeout=60) as response:
        return response.status, response.read(5_000_001)


def model_readback(config, engine, *, get=None):
    """(key valid, model served, detail) from the provider's model interface; the key is read here only."""
    provider = cfg.provider_of(config, engine)
    pcfg = config['providers'][provider]
    secret = os.environ.get(pcfg['key_env'])
    if not secret:
        return False, False, pcfg['key_env'] + ' is not set'
    headers = providers.headers_for(provider, secret, pcfg)
    url = pcfg['model_endpoint'] + ('' if provider == cfg.DEEPSEEK else engine)
    try:
        status, raw = (get or _get)(url, headers)
        body = json.loads(raw)
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403):
            return False, False, 'the key was refused (HTTP %d)' % exc.code
        if exc.code == 404:
            return True, False, 'the model string is not served (HTTP 404)'
        return False, False, 'HTTP %d' % exc.code
    except Exception as exc:
        return False, False, 'no reply: ' + type(exc).__name__
    if provider == cfg.DEEPSEEK:
        names = [row.get('id') for row in (body.get('data') or []) if isinstance(row, dict)]
        return True, engine in names, 'the list names ' + ', '.join(str(n) for n in names)
    served = isinstance(body, dict) and body.get('id') == engine
    return True, served, 'the interface returned ' + str(body.get('id') if isinstance(body, dict) else None)


def deepseek_balance(config, *, get=None):
    pcfg = config['providers'][cfg.DEEPSEEK]
    secret = os.environ.get(pcfg['key_env'])
    if not secret:
        return {'available': False, 'usd': None, 'detail': pcfg['key_env'] + ' is not set'}
    try:
        status, raw = (get or _get)(pcfg['balance_endpoint'], providers.headers_for(cfg.DEEPSEEK, secret, pcfg))
        out = deepseek.balance(json.loads(raw))
    except Exception as exc:
        return {'available': False, 'usd': None, 'detail': 'no reply: ' + type(exc).__name__}
    out['detail'] = 'read from the balance interface'
    return out


def read_page(url, *, get=None):
    """A public page, read without a key and with a neutral client name: (bytes, its SHA-256) or (None, None)."""
    import hashlib
    try:
        status, raw = (get or _get)(url, {'User-Agent': PAGE_AGENT})
    except Exception:
        return None, None
    return raw, hashlib.sha256(raw).hexdigest()


def anthropic_limit(config, usd_per_gbp):
    """The largest whole dollar within the author's GBP 200 at the rate he reads with a fifth added (344-47), never above
    the registered USD 216."""
    money = config['money']
    within = math.floor(money['anthropic_gbp_limit'] * usd_per_gbp / money['tax_and_exchange_multiple'] + 1e-9)
    return int(min(config['engines']['claude-sonnet-5-5']['cap_usd'], within))


def _yes(ask, question):
    return str(ask(question + ' Type yes or no: ')).strip().lower() == 'yes'


def _number(ask, question):
    text = str(ask(question)).strip().replace(',', '')
    try:
        value = float(text)
    except ValueError:
        return None
    return value if value >= 0 and math.isfinite(value) else None


PAGE_FACTS = {
    cfg.OPENAI: ('GPT-6 Luna on the flex tier at USD 0.05 and 0.25 a million input and output tokens; the bare name '
                 'gpt-6-luna with no dated snapshot', ('price_page', 'model_page')),
    cfg.ANTHROPIC: ('Claude Sonnet 5.5 at USD 2 and 10 a million input and output tokens, half on the batch route (1 and '
                    '5); cache writes at 1.25 times and reads at 0.05 times the input price; every model identifier a '
                    'pinned snapshot', ('price_page', 'model_page')),
    cfg.DEEPSEEK: ('deepseek-flash at USD 0.15 a million input tokens on a cache miss, 0.003 on a hit and 0.60 output '
                   'off-peak, and 0.30 and 1.20 at peak; peak 01:00 to 04:00 and 06:00 to 10:00 UTC on weekdays; no '
                   'change of build or price posted in its change log', ('price_page', 'change_log')),
}


def readback(root, config, registry_ok, *, ask=input, show=print, get=None, page_get=None):
    """The pre-flight. Returns the record and writes it under preflight/."""
    root = Path(root)
    results = {'utc': now(), 'providers': {}, 'passed': False, 'registry_ok': bool(registry_ok)}
    stamp = results['utc'].replace(':', '').replace('+00:00', 'Z')
    if not registry_ok:
        results['refused'] = 'the registration does not read registered and public: no key was read'
        save(root / 'preflight' / ('readback-%s.json' % stamp), results, exclusive=True)
        show('PRE-FLIGHT FAILED: ' + results['refused'])
        return results
    passed = True
    caps = {}
    start = root / 'run_start.json'
    fixed = load(start)['caps_usd'] if start.exists() else None
    results['first_preflight'] = fixed is None
    for engine in cfg.engines(config):
        spec = config['engines'][engine]
        provider = spec['provider']
        pcfg = config['providers'][provider]
        show('')
        show('%s (%s):' % (cfg.display(config, engine), provider))
        valid, served, detail = model_readback(config, engine, get=get)
        show('  key valid: %s; model %s served: %s (%s)' % ('yes' if valid else 'no', engine, 'yes' if served else 'no', detail))
        row = {'key_valid': valid, 'model_served': served, 'detail': detail}
        if provider == cfg.ANTHROPIC:
            if fixed is None:
                rate = _number(ask, '  The exchange rate you read today, US dollars to one pound: ')
                allowed = anthropic_limit(config, rate) if rate else None
                show('  the workspace spend limit to set: USD %s (USD 216, or the largest whole dollar within GBP 200 '
                     'with a fifth added)' % (allowed if allowed is not None else 'not computed'))
            else:
                rate = None
                allowed = int(round(float(fixed[engine])))
                show('  the workspace spend limit in force since the run began: USD %d' % allowed)
            limit = _number(ask, '  The workspace spend limit you set, in whole US dollars: ')
            ok = allowed is not None and allowed > 0 and limit is not None and limit == allowed
            row.update(usd_per_gbp=rate, limit_allowed_usd=allowed, limit_set_usd=limit, limit_ok=ok)
            caps[engine] = float(limit) if ok else None
        elif provider == cfg.OPENAI:
            limit = _number(ask, '  The project spend limit you set, in US dollars: ')
            reload_off = _yes(ask, '  Is automatic reload off?')
            ok = limit is not None and limit == spec['cap_usd'] and reload_off
            row.update(limit_set_usd=limit, automatic_reload_off=reload_off, limit_ok=ok)
            caps[engine] = float(spec['cap_usd']) if ok else None
        else:
            balance = deepseek_balance(config, get=get)
            usd = balance['usd']
            if fixed is None:
                held = usd is not None and round(usd, 2) == round(spec['cap_usd'], 2)
            else:
                held = usd is not None and 0 < usd <= spec['cap_usd'] + 1e-9
            ok = balance['available'] and held
            show('  the prepaid balance: %s (topped up only to the cap of USD %.2f%s)'
                 % (usd, spec['cap_usd'], ', which it must equal before the first call' if fixed is None else ''))
            topped = _yes(ask, '  Was the balance topped up only to the cap of USD 54, and never topped up since?')
            row.update(balance=balance, topped_up_only_to_cap=topped, limit_ok=ok and topped)
            caps[engine] = float(spec['cap_usd']) if ok and topped else None
            page, sha = read_page(pcfg['price_page'], get=page_get)
            build = deepseek.build_check(page or b'', spec['served_build']) if page is not None else {'build': None, 'matches': False}
            weights_page, wsha = read_page(pcfg['weights_page'], get=page_get)
            weights = deepseek.weights_check(weights_page or b'', spec['served_build']) if weights_page is not None else {'named': False}
            show('  the build the page names for deepseek-flash: %s (registered %s)' % (build.get('build'), spec['served_build']))
            show('  the published weights of %s: %s' % (spec['served_build'], 'named on their page' if weights.get('named') else 'not found'))
            row.update(build=build, price_page_sha256=sha, weights=weights, weights_page_sha256=wsha)
            row['limit_ok'] = row['limit_ok'] and build.get('matches') is True and weights.get('named') is True
        facts, pages = PAGE_FACTS[provider]
        show('  the registered facts: ' + facts)
        for name in pages:
            show('  read: ' + pcfg[name])
        pages_ok = _yes(ask, '  Do these pages, read today, show exactly these facts?')
        row['pages_as_registered'] = pages_ok
        row['read_utc'] = now()
        row['passed'] = all((valid, served, row['limit_ok'], pages_ok))
        results['providers'][provider] = row
        passed = passed and row['passed']
    results['caps_usd'] = caps
    results['last_call_day_ok'] = not cfg.last_call_passed(config)
    results['passed'] = passed and results['last_call_day_ok']
    save(root / 'preflight' / ('readback-%s.json' % stamp), results, exclusive=True)
    show('')
    show('PRE-FLIGHT ' + ('PASSED' if results['passed'] else 'FAILED: the run does not start'))
    return results


def latest(root):
    folder = Path(root) / 'preflight'
    if not folder.exists():
        return None
    paths = sorted(folder.glob('readback-*.json'))
    return load(paths[-1]) if paths else None


def current(root, at=None):
    """Whether a pre-flight passed within the six hours before `at` (now by default)."""
    record = latest(root)
    if record is None or not record.get('passed') or not record.get('registry_ok'):
        return False
    when = cfg.parse_time(record['utc'])
    moment = at or cfg.utc_now()
    return datetime.timedelta(0) <= moment - when <= datetime.timedelta(hours=VALID_HOURS)
