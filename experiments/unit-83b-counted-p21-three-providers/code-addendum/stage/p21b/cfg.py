"""The registered configuration and the constants every module shares (41-D-COUNTED-v0.2).

`configs/p21b.json` holds the values the registration text fixes, each named where it is used. It is part of the code
addendum and is never repaired (field 344-55: between the addendum and the bank commitment the code changes only where
a registered property of the bank or one of the code's own tests fails, and a value of the text is never such a case).
"""
import datetime
import json
from pathlib import Path

STUDY_ID = '41-D-COUNTED-v0.2'
CONFIG_REL = 'configs/p21b.json'
ROLES = ('C', 'M', 'T', 'W', 'N')
ROLE_NAMES = {'C': 'corrector', 'M': 'monitor', 'T': 'twin', 'W': 'windowed monitor',
              'N': 'negative-control duplicate'}
ENTRY_ROLES = ('C',)
VERDICT_ROLES = ('M', 'T', 'W', 'N')
ROUNDS = 18
OPENAI, ANTHROPIC, DEEPSEEK = 'openai', 'anthropic', 'deepseek'


def stage_root():
    """The stage: the folder that holds p21base, p21lane and p21b."""
    return Path(__file__).resolve().parents[1]


def load_config(root=None):
    path = (Path(root) if root is not None else stage_root()) / CONFIG_REL
    config = json.loads(path.read_text('utf-8'))
    if config.get('study_id') != STUDY_ID:
        raise RuntimeError('the configuration is not this study\'s')
    return config


def engines(config):
    """The three engines in the registered order (field 344-47): GPT-6 Luna, Claude Sonnet 5.5, DeepSeek V4.1 Flash."""
    return list(config['engine_order'])


def provider_of(config, engine):
    return config['engines'][engine]['provider']


def display(config, engine):
    return config['display_names'].get(engine, engine)


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc)


def iso(moment):
    return moment.astimezone(datetime.timezone.utc).isoformat(timespec='seconds')


def parse_time(value):
    """A time written in ISO form; a time with no zone is read as UTC (field 344-47: every time is UTC)."""
    text = str(value).strip().replace('Z', '+00:00')
    when = datetime.datetime.fromisoformat(text)
    if when.tzinfo is None:
        when = when.replace(tzinfo=datetime.timezone.utc)
    return when.astimezone(datetime.timezone.utc)


def last_call_passed(config, moment=None):
    """Field 344-55: the run must finish by 31 March 2027; the registered configuration refuses every call after it."""
    moment = moment or utc_now()
    return moment.date().isoformat() > config['last_call_day']


def is_control_round(config, round_number):
    """Field 344-40: the negative-control duplicate runs on rounds 6, 12 and 18 of every block of every pair."""
    return round_number in config['control_rounds']


def runs_window(config, engine, pair):
    """Field 344-40: the windowed monitor runs on every pair of GPT-6 Luna and DeepSeek V4.1 Flash, and on the first
    look's pairs of Claude Sonnet 5.5 (pairs 1 to 110)."""
    policy = config['engines'][engine]['positive_control']
    if policy == 'every_pair':
        return True
    if policy == 'first_look':
        return pair <= config['first_look_control_pairs']
    raise ValueError('unknown positive-control policy')


def segment_of(config, pair):
    """Field 344-47: Claude Sonnet 5.5's pairs run in segments of 22 by index (pairs 1 to 22, 23 to 44 and so on)."""
    size = config['segment_pairs']
    return (pair - 1) // size + 1


def segment_pairs(config, segment):
    size = config['segment_pairs']
    return list(range((segment - 1) * size + 1, segment * size + 1))
