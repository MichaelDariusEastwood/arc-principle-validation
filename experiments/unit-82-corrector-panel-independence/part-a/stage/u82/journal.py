"""The spending journal's keys and caps (text 344-55, 344-86; design 3.3; A6 item 4; decision U82-D12).

Hard caps in US dollars, each under its own budget key: USD 43.33 on the Anthropic API for panel H, USD 54.17 on the
OpenAI API for panel L, and USD 32.50 for the calibrator and the scaling-class step, whichever of its two engines takes
the role (GBP 40, 50 and 30 at the planning rate of USD 1.30 a pound with a fifth for tax and exchange, so that a pound
paid buys USD 1.0833 of API value); USD 86.67 across the providers other than Anthropic. The dollars bind.

The journal is Unit 83's (`p21base.ledger.Ledger`, unchanged), keyed by these budget keys. It reserves each block of
batch requests at its worst case before the block is sent (every request at the 8,000-token output cap, the input at
the worst-case price) and each synchronous calibrator call at its cap, and settles each at its charge. A block that
cannot be reserved within its key's cap is not sent (CapReached), and that engine's collection ends there.

The input envelope is a budgeting bound, not a count: a request's input tokens are taken as the bytes of its exact
body plus INPUT_MARGIN_TOKENS, since a token covers at least one byte of the text it encodes.
"""
from pathlib import Path

from p21base.common import GateError, canonical, digest
from p21base.ledger import Ledger, hold_study_lock
from p21base.providers import CapReached

from . import config

INPUT_MARGIN_TOKENS = 200
CHARGED_STATES = ('settled',)


def caps_usd():
    return dict(config.CAPS_USD)


def total_cap_usd():
    return round(sum(config.CAPS_USD.values()), 2)


def check_caps():
    """The registered caps, their pounds at the planning rate, and the total across the non-Anthropic providers."""
    caps = config.CAPS_USD
    for key, pounds in config.CAPS_GBP.items():
        if abs(caps[key] - round(pounds * config.USD_PER_POUND_PLANNING / (1 + config.TAX_AND_EXCHANGE_PROVISION), 2)) > 0.005:
            raise GateError('a cap differs from its pounds at the planning rate: ' + key)
    if abs(caps['openai-panel-L'] + caps['calibrator'] - config.OTHER_PROVIDERS_CAP_USD) > 0.005:
        raise GateError('the caps across the providers other than Anthropic do not total USD 86.67')
    return True


def input_envelope(body):
    return len(canonical(body)) + INPUT_MARGIN_TOKENS


def output_bound(engine, body):
    if engine == 'H':
        return int(body['max_tokens'])
    if engine == 'L':
        return int(body['max_output_tokens'])
    if engine == 'C':
        return int(body['max_tokens'])
    return int(body['generationConfig']['maxOutputTokens'])


def worst_case_usd(engine, body):
    """One request at its output cap, its input at the worst-case price."""
    price = config.PRICES[engine]
    return (input_envelope(body) * price['input_worst'] + output_bound(engine, body) * price['output_worst']) / 1e6


def charge_usd(engine, record):
    """One reply's charge at the registered settlement prices, from the provider's own usage; None where usage is
    missing. A request the provider failed, rejected or expired is not billed by either batch provider."""
    price = config.PRICES[engine]
    inp, out = record.get('input_tokens'), record.get('output_tokens')
    if inp is None or out is None:
        return None
    return (inp * price['input'] + out * price['output']) / 1e6


def cache_write_bound_usd(input_tokens):
    """What GPT-6 Luna's input would add above its settlement if every input token had been charged as a twelve-hour
    cache write, at the registered worst-case input price (text 344-47). The journal settles Luna's input at the batch
    price, since no cache write is expected; the spend reading prints this bound beside it, so that it never
    understates what a charged write could cost (ADDENDUM-A.md, reading R-R5)."""
    price = config.PRICES['L']
    return round(max(0, int(input_tokens or 0)) * (price['input_worst'] - price['input']) / 1e6, 6)


class Journal:
    """The study lock and the journal for one process (one command at a time owns them)."""

    def __init__(self, root):
        self.root = Path(root)
        self.lock_fd = hold_study_lock(self.root / 'private' / 'STUDY.lock')
        try:
            check_caps()
            self.ledger = Ledger(self.root / 'private' / 'requests.sqlite', caps_usd(), total_cap_usd())
        except BaseException:
            self.close()
            raise

    def close(self):
        import os
        fd = getattr(self, 'lock_fd', None)
        if fd is not None:
            self.lock_fd = None
            try:
                os.ftruncate(fd, 0)
            except OSError:
                pass
            os.close(fd)

    def headroom(self, engine):
        return self.ledger.headroom(config.ENGINES[engine]['budget_key'])

    def reserve_block(self, engine, slot, bodies):
        """Reserve a batch of request bodies at their worst case. Returns (row id, amount). Raises CapReached when the
        engine's cap would be passed: the batch is not sent."""
        amount = round(sum(worst_case_usd(engine, b) for b in bodies), 6)
        ident = digest(canonical({'study': config.STUDY_ID, 'engine': engine, 'slot': slot,
                                  'bodies': [digest(canonical(b)) for b in bodies]}))
        key = config.ENGINES[engine]['budget_key']
        try:
            self.ledger.reserve(ident, key, amount, {'role': 'batch', 'slot': slot, 'engine': engine,
                                                     'requests': len(bodies)})
        except GateError as exc:
            if 'exceed cap' in str(exc):
                raise CapReached('the cap of %s would be passed by %s (USD %.4f reserved at the worst case)'
                                 % (key, slot, amount)) from exc
            raise
        return ident, amount

    def settle_block(self, ident, charge, detail):
        self.ledger.settle(ident, round(charge, 6), 'settled', detail)
