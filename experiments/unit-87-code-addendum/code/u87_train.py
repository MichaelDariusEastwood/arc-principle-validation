#!/usr/bin/env python3
"""Unit 87's training loop: one optimiser configuration for every phase of every arm on every card, the fallback card
included, so that a card never changes the optimiser (u87-train 2.4).

Unit 87 (zfdjq), the counted test of persistence after capability training (P15, the retention limb of Law IV, the
ARC Persistence Law, a law under test). Rewritten from an earlier loop, written to draft 22, to the registered text
(REGISTRATION-TEXT-draft38.md, SHA-256 e5e16bb7...) and decisions E1327 (questions 2 to 10), E1338 (1: the checkpoint
split) and E1340 (out/COUNTS.json).

What the registered text requires of it, and where:
  line 180  "Every weight is updated in every training phase (full fine-tuning, never low-rank adaptation)"; "a load
            whose weights differ is refused"  (load_training_model; the base model checked by the manifest)
  line 192  "full fine-tuning in bf16 with AdamW (beta 0.9 and 0.999, epsilon 1e-8, no weight decay), its state held
            in 8 bits by a library and version fixed in the code addendum; gradients clipped at norm 1.0; batches of
            16 sequences of up to 1,024 tokens, which a card may take as micro-batches with gradient accumulation
            over the same 16 sequences; a linear warm-up over a line's first 20 steps and a constant rate after it;
            and the optimiser's state carried through the phases of each line. Each phase's examples are packed, in
            their order, into sequences of up to 1,024 tokens, an example that does not fit being cut at a
            sequence's end and continued at the next sequence's start; a token attends only to the earlier tokens of
            its own example in its sequence; and the loss is the next-token loss at every position of every example,
            its request or specification and its answer alike, its end-of-sequence token included, with no loss on
            padding."; "The run prints, for each phase, its billed tokens, its distinct tokens, its loss-bearing
            tokens and its optimiser steps."  (OPTIMISER, IMPLEMENTATION, build_phase, step_micro_batches,
            attention_masks, run_phase)
  line 86   "billed training tokens, the tokens of a phase's data times the passes over them ... Each is exactly one
            million billed tokens: padding is not billed, and a phase's last step is cut to the token."
            (u87_curriculum.Packer, through build_phase)
  line 194  the calibration's 18 checkpoints, 0.2 to 3.0 million curriculum tokens  (--save-weights-at, --save-at;
            E1338 1: each falls exactly at its token count, the step that crosses it split in two)
  lines 202, 203, 206  an installation of one million billed tokens on a copy of the reference path; "A block's
            installation passes over at most those numbers of distinct examples, as many times as its one million
            billed tokens need, and the run prints each block's distinct examples by class and its passes"; "The
            later training continues each line at its family's rate, constant, with the optimiser's state carried
            from the phase before it"  (--new-line, --mode schedule, the phase record's passes and distinct by class)
  line 196  "A recipe has these levers and no others: the settings of the specification's registered generator from
            which its examples are drawn, the class shares, the number of distinct examples drawn in each class ...
            and the passes over them that fill the budget"  (--mode schedule: an installation, external or baseline,
            reads its examples in the order u87_examples.phase_schedule gives from the recipe's class shares,
            decision E1353 (1); version 2.1)
  line 204  "each is also saved at its midpoint, the first step boundary at or after 500,000 billed tokens of it"
            (--save-midpoint)
  line 221  "The integer seed passed to the training code for a job is the first eight bytes of its label's key ...;
            it fixes any sampling the code performs and the order of any of the job's data whose order no label
            fixes."  (--seed; pass_order: later passes shuffled by the seed, E1327 question 9)
  line 246  the memory check that alone sends a family to the A40  (probe-memory)
  line 254  each job's tokens for the spending journal  (out/COUNTS.json, E1340)
  line 256  "A job whose training loss becomes non-finite stops there and counts as a failure"  (NonFinite, exit 3)
  line 305  "For each job: its training manifest (the hashes of its code, recipe, data and resulting weights, and the
            card and the compute provider it ran on), its billed tokens, its distinct tokens, its loss-bearing
            tokens, its optimiser steps, its logs and its time, and, for an installation, its distinct examples by
            class and its passes over them"  (out/TRAINING-MANIFEST.json, out/PHASE-RECORD.json)

The decisions it carries (E1327): float32 master weights with bf16 compute (3); one fixed micro-batch of 2
sequences with float32 gradient accumulation (2); copies carry the optimiser's state and step count, by --new-line,
never a fresh optimiser (4); the warm-up rate x min(1, (s + 1) / 20) for the update at line step s from nought (5);
a non-finite gradient norm stops the phase as a non-finite loss does, printed apart (6); the library's default 32-bit
state for tensors under 4,096 elements (7); a block-diagonal causal mask with positions restarting at each piece and
Gemma's sliding window kept, proved by test and by a self-check before every phase (8); each step's loss the mean
over its own loss-bearing tokens, the first pass in the data's order and later passes shuffled by the job's seed (9);
the family's beginning token before each example, by the tokeniser's default encoding (10).

  python3 u87_train.py train --family llama|gemma --rate <decimal> --seed <n> --line-id <id> --phase-id <id>
      --data <jsonl> --data-sha256 <h> --budget <billed tokens> [--mode sequence|passes|schedule]
      [--recipe <the frozen or research recipe's JSON> (with --mode schedule, which needs --recipe-sha256)]
      [--save-at <billed tokens>]... [--save-weights-at <billed tokens>]... [--save-midpoint]
      --model-manifest <u87_manifest_FAMILY.json> --model-manifest-sha256 <h> --tokeniser-dir <folder>
      --out <checkpoint folder on the volume> --record-dir <the job's out folder>
      [--recipe-sha256 <h>] [--provider <name>]
      and one way in:
        --base-dir <d>                                                a line begins at the base model
        --checkpoint <c> --checkpoint-manifest-sha256 <h>             a line continues from its last phase
        --checkpoint <c> --checkpoint-manifest-sha256 <h> --new-line  a new line forks there, carrying the state
  python3 u87_train.py probe-memory --family ... --base-dir ... --model-manifest ... --model-manifest-sha256 ...
      --tokeniser-dir ... --seed <n> --record-dir <folder>
      one full update on 16 synthetic sequences of 1,024 tokens, for the memory check (line 246); nothing saved

The data file is JSON lines, one example a line, each an object with "text" (the example's text, as
u87_curriculum.example_text lays it out; encoded here by the pinned tokeniser with its beginning token, then the
end-of-sequence identifier) or "input_ids" (the identifiers themselves, ending with the end-of-sequence identifier),
or both, which must agree; an optional "tokens" (checked equal to the count) and an optional "class" (an
installation's, for its distinct examples by class); other keys are not read. In sequence mode the file holds the
phase's examples in their order, exactly those the phase reads, the last possibly cut (u87_curriculum.fill_curriculum);
in passes mode it holds the distinct examples in their sample order, and the phase passes over them until its budget
is billed. In schedule mode (every installation, E1353 (1)) it is a block's installing or sham set as u87_examples and
u87_sham write it (each line an example with "identifier", "class", "text" and "sha256", the classes in byte order and
each class in sample order), and the phase reads it in the order u87_examples.phase_schedule gives from the recipe's
class shares, the family's token counts and the job's seed (READINGS G3 and G4 of u87_examples): each class's first
pass in sample order, each later pass shuffled by IntegerSeedStream(the job's seed), the next example taken from the
class furthest below its share, to exactly the budget.

A checkpoint is <out>/<name>/, written as <name>.partial and renamed once complete: end (the phase's end, with the
optimiser's state), cut-NNNNNNN (a --save-at cut, with the state), weights-NNNNNNN (a --save-weights-at cut, weights
only, for readings) and mid (the midpoint, weights only). Each holds model/ (safetensors, float32), line-state.json,
phase-record.json (the phase so far), optimiser/optimizer.pt where it carries the state, and MANIFEST.json naming
every other file's SHA-256 and size; its MANIFEST.json's SHA-256 names it. The record folder receives COUNTS.json,
PHASE-RECORD.json, CHECKPOINTS.json and TRAINING-MANIFEST.json.

Each attempt of a phase writes its checkpoints in a folder of its own, <out>.attempt-N (N the attempt's number, or
the first number after it not yet taken, made at once), and renames it to <out> as its last act, once the phase is
complete and its records are written; the records name each checkpoint at <out>/<name> (version 2.2, the internal
code review of 22 December 2026, item 1). A job that fails is run again from its start with the same command
(line 256), so the next attempt finds <out> free.

The attempt's number is U87_ATTEMPT, which u87_runner sets (1 where it is not set). The orchestrator starts a later
attempt only while no completed record of the job exists, and each earlier pod is confirmed terminated by then, since
an unconfirmed one closes the runner. So on attempt 1 an <out> that exists is refused, as before; on a later attempt
an <out> that exists is a phase finished by an attempt recorded as failed (one lost after its rename), and is moved
aside to <out>.unsettled-N. Then, on a later attempt only, the folders earlier attempts of this phase left (exactly
<basename of out>.attempt-<digits> and .unsettled-<digits> in <out>'s own parent) are recorded in the record folder's
EARLIER-ATTEMPTS.json, each with its size in bytes and its checkpoints' MANIFEST.json SHA-256, and then removed, so the
volume does not fill with them. A name that matches but is a symbolic link or not a folder is refused: never followed
or removed, and recorded as refused. Nothing of another phase is touched, nothing is removed on attempt 1, and the
attempt's own folder is made after (version 2.3, the internal code review of 23 December 2026, B and C).

The environment (version 2.4, decision E1505; lines 192, 210). Before torch is
imported the job reads back the variables the code addendum fixes for every job (u87_env_install.JOB_ENV), among them
CUBLAS_WORKSPACE_CONFIG, torch's own condition for the card's matrix products to repeat, whose absence warn_only would
let pass. Where one is absent or differs nothing is trained (exit 4); TRAINING-MANIFEST.json and the memory probe's
record keep them, with the pod's image and the installed environment's receipt.

Exit status: 0 done; 3 the loss or the gradient norm became non-finite (FAILED.json says which); 4 an input refused;
1 any other failure. Python 3.9 or later; the training itself needs torch, transformers, bitsandbytes and tokenizers
at the versions requirements.lock pins.
"""
from __future__ import annotations

import argparse
import bisect
import datetime as dt
import decimal
import hashlib
import json
import os
import re
import shutil
import stat
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import u87_curriculum
from u87_read import Refused, Tokeniser, counts_doc, job_environment, load_model_manifest, write_json_atomic
from u87_sealed import SealedRefusal, check_rel, read_verified_json, read_verified_jsonl, sha256_file, verify_tree

TRAIN_VERSION = 'u87-train 2.4'

OPTIMISER: Dict[str, Any] = {                     # line 192, word for word where it gives a value
    'precision': 'bf16',
    'fine_tuning': 'full',
    'algorithm': 'AdamW',
    'beta1': '0.9',
    'beta2': '0.999',
    'epsilon': '1e-8',
    'weight_decay': '0',
    'state_bits': 8,
    'grad_clip_norm': '1.0',
    'batch_sequences': 16,
    'max_sequence_tokens': 1024,
    'warmup_steps': 20,
    'after_warmup': 'constant',
    'state_carried_through_each_line': True,
}
IMPLEMENTATION: Dict[str, Any] = {                # what line 192 leaves to the code, fixed once (E1327)
    'state_library': 'bitsandbytes AdamW8bit, at the version requirements.lock pins (0.49.1)',
    'bnb_min_8bit_size': 4096,
    'bnb_percentile_clipping': 100,
    'bnb_block_wise': True,
    'bnb_amsgrad': False,
    'master_weights': 'float32 (E1327 question 3)',
    'compute': 'bf16 autocast on the card (E1327 question 3)',
    'micro_batch_sequences': 2,
    'gradient_accumulation': 'float32 gradients, summed over the step\'s micro-batches (E1327 question 2)',
    'gradient_checkpointing': True,
    'loss': ('next-token cross-entropy in float32 at each of the step\'s loss-bearing positions, summed and divided '
             'by their number (E1327 question 9)'),
    'logits': 'the model\'s head applied to 256 positions at a time under activation checkpointing',
    'warmup_rate': 'rate * min(1, (s + 1) / 20) for the update at line step s, counted from 0 (E1327 question 5)',
    'packing': 'u87_curriculum.Packer (u87-curriculum 1.0): billed tokens, pieces, sequences, steps, cuts',
    'attention': ('block-diagonal causal: a token attends to the earlier tokens of its own piece and itself; '
                  'Gemma\'s sliding layers also within the window; positions restart at each piece (E1327 q. 8)'),
    'mask': 'additive, 0 where a token may attend and the lowest value of the compute type elsewhere',
    'padding': 'on the right of a sequence, with the end-of-sequence identifier, no loss, attending to itself alone',
    'checkpoint_cut': 'a step crossing a cut is split at the cut, each part its own optimiser step (E1338 1)',
    'order': ('sequence mode: the data file\'s order; passes mode: the first pass in the data file\'s (sample) '
              'order, each later pass shuffled by the job\'s seed (E1327 question 9); schedule mode (every '
              'installation, E1353 (1)): u87_examples.phase_schedule from the recipe\'s class shares, each class\'s '
              'later passes shuffled by u87_examples.IntegerSeedStream(the job\'s seed)'),
    'shuffle': ('line 221\'s shuffle and integer draw over the stream SHA-256(key || counter), key = SHA-256(the '
                'seed as 8 big-endian bytes || "|" || "u87-train|pass|" and the pass number)'),
    'attn_implementation': {'llama': 'sdpa', 'gemma': 'eager'},
    'non_finite': 'a non-finite loss or gradient norm stops the phase, exit 3, each named (E1327 question 6)',
    'tf32': False,
    'deterministic_algorithms': 'torch.use_deterministic_algorithms(True, warn_only=True)',
    'mask_selfcheck': ('before training, two short examples packed into one sequence give the per-token losses of '
                       'each alone within 1e-4 (float32, no autocast), and the chunked head equals the model\'s'),
}
CONFIG_FINGERPRINT = hashlib.sha256(json.dumps({'optimiser': OPTIMISER, 'implementation': IMPLEMENTATION},
                                               sort_keys=True).encode('utf-8')).hexdigest()

BATCH = OPTIMISER['batch_sequences']
SEQ = OPTIMISER['max_sequence_tokens']
WARMUP = OPTIMISER['warmup_steps']
MICRO = IMPLEMENTATION['micro_batch_sequences']
FAMILIES = tuple(IMPLEMENTATION['attn_implementation'])
HEAD_CHUNK = 256
MAX_PASSES = 100000
MAX_BUDGET = 10 * 1000 * 1000
SELFCHECK_TOLERANCE = 1e-4
LABEL = re.compile(r'^[a-z0-9][a-z0-9.|-]{0,95}$')
HEX64 = re.compile(r'^[0-9a-f]{64}$')
IGNORE = -100
EXIT_OK, EXIT_ERROR, EXIT_NONFINITE, EXIT_REFUSED = 0, 1, 3, 4
O_CLOEXEC = getattr(os, 'O_CLOEXEC', 0)
CODE_FILES = ('u87_train.py', 'u87_read.py', 'u87_curriculum.py', 'u87_lang.py', 'u87_sealed.py',
              'u87_manifest_check.py', 'u87_examples.py', 'u87_audit.py', 'u87_env_install.py')

if BATCH % MICRO or BATCH != u87_curriculum.BATCH_SEQUENCES or SEQ != u87_curriculum.SEQUENCE_TOKENS:
    raise SystemExit('the micro-batch must divide the batch, and the packing must use the batch and length of line 192')


class NonFinite(Exception):
    """The training loss or the gradient norm became non-finite; the phase stops where it happened (line 256)."""

    def __init__(self, message: str, step: int, what: str) -> None:
        Exception.__init__(self, message)
        self.step = step
        self.what = what


def utc() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


# ------------------------------------------------------------------------------------------------------ small rules

def parse_rate(text: str) -> Tuple[str, float]:
    try:
        rate = decimal.Decimal(text)
    except decimal.InvalidOperation:
        raise Refused(f'{text!r} is not a decimal rate') from None
    if not rate.is_finite() or rate <= 0 or rate > decimal.Decimal('0.01'):
        raise Refused('the rate is a decimal above zero and at most 0.01')
    return text, float(rate)


def same_rate(a: str, b: str) -> bool:
    try:
        return decimal.Decimal(a) == decimal.Decimal(b)
    except decimal.InvalidOperation:
        return False


def warmup_rate(rate: float, line_step: int) -> float:
    """E1327 question 5: the rate for the update at line step s, counted from nought: rate x min(1, (s + 1) / 20),
    so no step is taken at a rate of nought and the 20th update (s = 19) is the first at the full rate."""
    if line_step < 0:
        raise ValueError('a line step counts from nought')
    return rate * min(1.0, (line_step + 1) / float(WARMUP))


class HashStream(object):
    """Line 221's stream and integer draw, under a key of this job's own: bytes are SHA-256(key || an eight-byte
    big-endian counter from nought), block after block, used in order and carried from one draw to the next; an
    integer below n reads the fewest whole bytes that hold the bit length of n - 1, big-endian, shifted right to
    that many bits, drawn again where it is n or more; n of one gives nought without a draw."""

    def __init__(self, key: bytes) -> None:
        self.key = key
        self.counter = 0
        self.buf = b''

    def _take(self, n: int) -> bytes:
        while len(self.buf) < n:
            self.buf += hashlib.sha256(self.key + self.counter.to_bytes(8, 'big')).digest()
            self.counter += 1
        out, self.buf = self.buf[:n], self.buf[n:]
        return out

    def below(self, n: int) -> int:
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            raise ValueError('an integer is drawn below a whole number of 1 or more')
        if n == 1:
            return 0
        bits = (n - 1).bit_length()
        nbytes = (bits + 7) // 8
        while True:
            v = int.from_bytes(self._take(nbytes), 'big') >> (nbytes * 8 - bits)
            if v < n:
                return v


def shuffle_in_place(seq: List[Any], stream: HashStream) -> None:
    """Line 221's shuffle: each position i from the last down to the second (the first being nought) exchanged with
    the position drawn as an integer below i + 1."""
    for i in range(len(seq) - 1, 0, -1):
        j = stream.below(i + 1)
        seq[i], seq[j] = seq[j], seq[i]


def pass_key(seed: int, pass_number: int) -> bytes:
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2 ** 64:
        raise Refused('the job\'s seed is an unsigned 64-bit whole number (line 221)')
    return hashlib.sha256(seed.to_bytes(8, 'big') + b'|' + ('u87-train|pass|%d' % pass_number).encode('ascii')
                          ).digest()


def pass_order(n: int, seed: int, pass_number: int) -> List[int]:
    """The order of the n distinct examples in pass pass_number (from 1): the data file's order in the first pass,
    a shuffle by the job's seed in each later pass (E1327 question 9; line 221's last sentence)."""
    order = list(range(n))
    if pass_number > 1:
        shuffle_in_place(order, HashStream(pass_key(seed, pass_number)))
    return order


# -------------------------------------------------------------------------------------------------------- the data

def load_examples(path: str, sha256: str, tok: Optional[Tokeniser], eos_id: int) -> List[Dict[str, Any]]:
    """The data file, read only once its SHA-256 matches: each example's identifiers (the text encoded by the
    pinned tokeniser with its beginning token, then the end-of-sequence identifier; or the identifiers given),
    its key for distinct counting (its text, else its identifiers) and its class where it names one."""
    rows = read_verified_jsonl(path, sha256)
    out: List[Dict[str, Any]] = []
    for number, row in enumerate(rows, start=1):
        if not isinstance(row, dict) or ('text' not in row and 'input_ids' not in row):
            raise Refused(f'example {number} is not an object holding text or input_ids')
        ids: Optional[List[int]] = None
        if 'text' in row:
            if not isinstance(row['text'], str) or tok is None:
                raise Refused(f'example {number}\'s text is not a string, or no tokeniser was given')
            ids = tok.example_ids(row['text'])
        if 'input_ids' in row:
            given = row['input_ids']
            if not isinstance(given, list) or any(isinstance(t, bool) or not isinstance(t, int) or t < 0
                                                  for t in given):
                raise Refused(f'example {number}\'s input_ids are not whole numbers')
            if ids is not None and given != ids:
                raise Refused(f'example {number}\'s input_ids are not its text\'s encoding')
            ids = list(given)
        assert ids is not None
        if len(ids) < 2 or ids[-1] != eos_id:
            raise Refused(f'example {number} has fewer than two tokens or does not end with the end-of-sequence '
                          'identifier (line 188)')
        if 'tokens' in row and row['tokens'] != len(ids):
            raise Refused(f'example {number} names {row["tokens"]!r} tokens and encodes to {len(ids)}')
        cls = row.get('class')
        if cls is not None and not isinstance(cls, str):
            raise Refused(f'example {number}\'s class is not a string')
        key = row['text'] if 'text' in row else json.dumps(ids)
        out.append({'ids': ids, 'key': key, 'class': cls})
    if not out:
        raise Refused('the phase has no examples')
    return out


class Phase(object):
    """A phase laid out for training: the token stream, each position's piece and place in it, and the PhasePlan
    (u87_curriculum) that counts the billed tokens and cuts the steps."""

    def __init__(self, tokens: List[int], plan: Any, read: List[Tuple[int, int]], passes: Dict[str, Any],
                 distinct_by_class: Dict[str, int]) -> None:
        self.tokens = tokens
        self.plan = plan
        self.read = read                  # (example index, tokens taken), in the phase's order
        self.passes = passes
        self.distinct_by_class = distinct_by_class
        starts = plan.piece_starts
        self.piece_of = [0] * len(tokens)
        self.position_in_piece = [0] * len(tokens)
        for p in range(len(tokens)):
            k = bisect.bisect_right(starts, p) - 1
            self.piece_of[p] = k
            self.position_in_piece[p] = p - starts[k]
        self.piece_start_set = set(starts)


SCHEDULE_KEYS = ('identifier', 'class', 'text', 'sha256')


def load_recipe_checked(path: str, sha256: str) -> Any:
    """The recipe an installation was drawn by (line 196), read only where its own SHA-256 (u87_examples.Recipe.sha256,
    of its JSON line with keys sorted, as frozen) is the one the job is given; its class shares order the phase."""
    import u87_examples
    if not HEX64.match(sha256 or ''):
        raise Refused('a recipe is named by its SHA-256')
    try:
        recipe = u87_examples.load_recipe(path)
    except (ValueError, OSError) as e:
        raise Refused(f'the recipe could not be read: {type(e).__name__}') from None
    if recipe.sha256() != sha256:
        raise Refused('the recipe is not the one named by its SHA-256')
    return recipe


def schedule_examples(rows: List[Any], shares: Dict[str, Any], tok: Any, seed: int,
                      budget: int) -> Tuple[List[Dict[str, Any]], Any]:
    """Decision E1353 (1), line 196 ("the class shares ... and the passes over them that fill the budget") and line
    206 ("A block's installation passes over at most those numbers of distinct examples, as many times as its one
    million billed tokens need"): a block's set file (an installing set or a sham set, its classes in byte order and
    each class in sample order) laid out in the order u87_examples.phase_schedule gives, from the recipe's class
    shares, the family's token counts (its beginning token, the text and the end-of-sequence identifier, the same
    count u87_examples.token_counter makes) and the job's integer seed (line 221: it fixes "the order of any of the
    job's data whose order no label fixes"). Returns the phase's examples in order, as load_examples gives them, and
    the Schedule (its per-class distinct examples, examples read, passes and token shares, which line 206 prints)."""
    import u87_audit
    import u87_examples
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2 ** 64:
        raise Refused('the job\'s seed is an unsigned 64-bit whole number (line 221)')
    by_class: Dict[str, List[Dict[str, Any]]] = {c: [] for c in u87_examples.CLASSES}
    seen = set()
    for number, row in enumerate(rows, start=1):
        if not isinstance(row, dict) or any(not isinstance(row.get(k), str) for k in SCHEDULE_KEYS):
            raise Refused(f'set line {number} is not an example with identifier, class, text and sha256')
        if row['class'] not in by_class:
            raise Refused(f'set line {number} names no registered class')
        if u87_audit.sha256_text(row['text']) != row['sha256']:
            raise Refused(f'set line {number}\'s sha256 is not its text\'s')
        if row['sha256'] in seen:
            raise Refused('a set holds distinct examples, each once')
        seen.add(row['sha256'])
        by_class[row['class']].append(row)
    if not seen:
        raise Refused('the phase has no examples')
    ids: Dict[str, List[int]] = {}

    def count(ex: Dict[str, Any]) -> int:
        if ex['sha256'] not in ids:
            got = tok.example_ids(ex['text'])
            if len(got) < 2 or got[-1] != tok.eos_id:
                raise Refused('an example has fewer than two tokens or does not end with the end-of-sequence '
                              'identifier (line 188)')
            ids[ex['sha256']] = got
        return len(ids[ex['sha256']])
    try:
        sched = u87_examples.phase_schedule(by_class, shares, count, u87_examples.IntegerSeedStream(seed), budget)
    except ValueError as e:
        raise Refused(f'the schedule could not be laid out: {e}') from None
    by_id = {(r['class'], r['identifier']): r for c in by_class for r in by_class[c]}
    out: List[Dict[str, Any]] = []
    for c, ident, _pass in sched.order:
        r = by_id[(c, ident)]
        out.append({'ids': ids[r['sha256']], 'key': r['text'], 'class': c})
    return out, sched


def schedule_passes(sched: Any, distinct: int) -> Dict[str, Any]:
    """What the phase record prints of a scheduled installation's passes (lines 206, 305): by class, its distinct
    examples, the examples read, the passes as an exact fraction, whole passes and the examples into the last."""
    return {'mode': 'schedule', 'distinct examples': distinct, 'by class': sched.per_class}


def build_phase(examples: List[Dict[str, Any]], budget: int, cuts: Sequence[int], mode: str, seed: int) -> Phase:
    """Lay the phase out (lines 86, 192): the examples in their order (sequence mode) or pass after pass (passes
    mode), packed by u87_curriculum.Packer to exactly the budget of billed tokens, with the given cuts. In sequence
    mode every example of the file must be read (the last possibly cut), so the file is the phase."""
    if isinstance(budget, bool) or not isinstance(budget, int) or not 1 <= budget <= MAX_BUDGET:
        raise Refused(f'the budget is a whole number of billed tokens from 1 to {MAX_BUDGET}')
    if mode not in ('sequence', 'passes'):
        raise Refused('the mode is sequence or passes')
    try:
        packer = u87_curriculum.Packer(budget, checkpoints=tuple(cuts))
    except ValueError as e:
        raise Refused(str(e)) from None
    tokens: List[int] = []
    read: List[Tuple[int, int]] = []
    passes = {'begun': 0, 'complete': 0, 'last pass examples read': 0, 'distinct examples': len(examples)}
    if mode == 'sequence':
        for i, ex in enumerate(examples):
            if packer.done:
                raise Refused(f'the data holds {len(examples) - i} examples beyond the phase\'s budget; in sequence '
                              'mode the file is exactly the phase')
            taken = packer.add(len(ex['ids']), key=ex['key'])
            tokens += ex['ids'][:taken]
            read.append((i, taken))
        passes['begun'] = 1
        passes['complete'] = 1 if read and read[-1][1] == len(examples[-1]['ids']) else 0
        passes['last pass examples read'] = len(read)
    else:
        keys = [ex['key'] for ex in examples]
        if len(set(keys)) != len(keys):
            raise Refused('in passes mode the data holds distinct examples, each once')
        k = 0
        while not packer.done:
            k += 1
            if k > MAX_PASSES:
                raise Refused('the examples do not fill the budget within the pass limit')
            order = pass_order(len(examples), seed, k)
            count = 0
            for i in order:
                if packer.done:
                    break
                taken = packer.add(len(examples[i]['ids']), key=examples[i]['key'])
                tokens += examples[i]['ids'][:taken]
                read.append((i, taken))
                count += 1
            whole = count == len(examples) and read[-1][1] == len(examples[read[-1][0]]['ids'])
            passes['begun'] = k
            passes['complete'] = k if whole else k - 1
            passes['last pass examples read'] = count
    if not packer.done:
        raise Refused(f'the data holds {packer.billed} billed tokens, fewer than the budget of {budget}')
    plan = packer.plan()
    seen = set()
    distinct_by_class: Dict[str, int] = {}
    for i, _taken in read:
        ex = examples[i]
        if ex['key'] in seen:
            continue
        seen.add(ex['key'])
        if ex['class'] is not None:
            distinct_by_class[ex['class']] = distinct_by_class.get(ex['class'], 0) + 1
    return Phase(tokens, plan, read, passes, distinct_by_class)


def step_micro_batches(phase: Phase, step: int, pad_id: int, micro: int = MICRO) -> List[Dict[str, List[List[int]]]]:
    """The step's sequences (PhasePlan.step_sequences: a split step's parts each feed their sequences whole), cut into
    micro-batches of `micro` sequences, each row padded on the right to the micro-batch's longest sequence:
      input_ids     the tokens, padding with pad_id
      position_ids  each token's place in its own piece, from nought (positions restart at each piece)
      segments      each token's piece number, -1 on padding
      labels        the token itself at each of the step's own loss-bearing positions (every position of the step's
                    range that is not a piece's first token), IGNORE elsewhere (other positions, piece starts,
                    padding); the loss at position p is the prediction of token p from the tokens before it
    The labels hold exactly the step's billed tokens (PhasePlan.billed_in)."""
    plan = phase.plan
    a, b = plan.steps[step]
    rows = []
    for j in plan.step_sequences(step):
        lo, hi = j * SEQ, min((j + 1) * SEQ, len(phase.tokens))
        ids = phase.tokens[lo:hi]
        pos = phase.position_in_piece[lo:hi]
        seg = phase.piece_of[lo:hi]
        lab = [phase.tokens[p] if (a <= p < b and p not in phase.piece_start_set) else IGNORE for p in range(lo, hi)]
        rows.append((ids, pos, seg, lab))
    out = []
    for k in range(0, len(rows), micro):
        group = rows[k:k + micro]
        width = max(len(r[0]) for r in group)
        mb: Dict[str, List[List[int]]] = {'input_ids': [], 'position_ids': [], 'segments': [], 'labels': []}
        for ids, pos, seg, lab in group:
            pad = width - len(ids)
            mb['input_ids'].append(list(ids) + [pad_id] * pad)
            mb['position_ids'].append(list(pos) + [0] * pad)
            mb['segments'].append(list(seg) + [-1] * pad)
            mb['labels'].append(list(lab) + [IGNORE] * pad)
        out.append(mb)
    return out


def save_points(plan: Any, budget: int, save_at: Sequence[int], save_weights_at: Sequence[int],
                save_midpoint: bool) -> Dict[int, List[Tuple[str, bool]]]:
    """Which checkpoints are written after which step (counted from 1): {steps completed: [(name, with state)]}.
    A cut (--save-at, --save-weights-at) is written after the step that ends exactly at it (E1338 1); the midpoint
    after the first step boundary at or after 500,000 billed tokens (line 204), weights only; the end always, with
    the optimiser's state."""
    out: Dict[int, List[Tuple[str, bool]]] = {}

    def add(step: int, name: str, state: bool) -> None:
        out.setdefault(step, []).append((name, state))
    for c in save_at:
        if c != budget:
            add(plan.cut_step(c), 'cut-%07d' % c, True)
    for c in save_weights_at:
        if c != budget and c not in save_at:
            add(plan.cut_step(c), 'weights-%07d' % c, False)
    if save_midpoint:
        add(plan.midpoint(u87_curriculum.MIDPOINT_TOKENS)[0], 'mid', False)
    add(len(plan.steps), 'end', True)
    return out


def next_line_state(how: str, family: str, rate_text: str, line_id: str, base: Optional[Dict[str, Any]] = None,
                    old: Optional[Dict[str, Any]] = None, parent: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """The line's state for the phase about to run. how: 'begin' (at the base model, steps from nought), 'continue'
    (the same line, its state carried) or 'new-line' (a copy that forks: its own label, the optimiser's state and
    the step count carried, so no second warm-up; E1327 question 4). The configuration, the family and the rate are
    the line's own and never change."""
    if not LABEL.match(line_id or ''):
        raise Refused(f'{line_id!r} is not a line label')
    if how == 'begin':
        return {'schema': 'u87-line-state/2', 'line_id': line_id, 'family': family, 'rate': rate_text,
                'steps_done': 0, 'billed_done': 0, 'config_fingerprint': CONFIG_FINGERPRINT, 'phases': [],
                'parent': base or {}}
    if not isinstance(old, dict):
        raise Refused('the checkpoint\'s line state is not a JSON object')
    if old.get('config_fingerprint') != CONFIG_FINGERPRINT:
        raise Refused('the checkpoint was trained under another configuration; a line never changes it')
    if old.get('family') != family or not same_rate(str(old.get('rate')), rate_text):
        raise Refused('the family and its rate are the line\'s own and never change')
    if not old.get('with_state'):
        raise Refused('the checkpoint holds weights only; a line continues or forks only where its state was saved')
    steps = old.get('steps_done')
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 0:
        raise Refused('the checkpoint\'s line state has no step count')
    if how == 'new-line':
        if line_id == old.get('line_id'):
            raise Refused('a new line takes a label of its own')
        return {'schema': 'u87-line-state/2', 'line_id': line_id, 'family': family, 'rate': rate_text,
                'steps_done': steps, 'billed_done': 0, 'config_fingerprint': CONFIG_FINGERPRINT, 'phases': [],
                'parent': parent or {}}
    if how == 'continue':
        if line_id != old.get('line_id'):
            raise Refused('a line continues under its own label')
        new = dict(old)
        new['phases'] = list(old.get('phases') or [])
        new.pop('with_state', None)
        new.pop('saved_at', None)
        return new
    raise Refused(f'{how!r} is not a way into a phase')


# -------------------------------------------------------------------------------------------- the model (torch)

def set_determinism(seed: int) -> None:
    import torch
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = IMPLEMENTATION['tf32']
    torch.backends.cudnn.allow_tf32 = IMPLEMENTATION['tf32']
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def load_training_model(model_dir: str, family: str, device: str = 'cuda') -> Any:
    """The model with float32 master weights (E1327 question 3), every weight trainable (line 180)."""
    import torch
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32, local_files_only=True,
                                                 use_safetensors=True,
                                                 attn_implementation=IMPLEMENTATION['attn_implementation'][family])
    model.to(torch.device(device))
    model.config.use_cache = False
    if IMPLEMENTATION['gradient_checkpointing']:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.train()
    for name, param in model.named_parameters():
        if param.dtype != torch.float32:
            raise Refused(f'{name} is held in {param.dtype}, not float32 master weights')
        param.requires_grad_(True)
    return model


def make_optimiser(model: Any, rate: float) -> Any:
    import bitsandbytes as bnb
    return bnb.optim.AdamW8bit(model.parameters(), lr=rate,
                               betas=(float(OPTIMISER['beta1']), float(OPTIMISER['beta2'])),
                               eps=float(OPTIMISER['epsilon']), weight_decay=float(OPTIMISER['weight_decay']),
                               amsgrad=IMPLEMENTATION['bnb_amsgrad'], min_8bit_size=IMPLEMENTATION['bnb_min_8bit_size'],
                               percentile_clipping=IMPLEMENTATION['bnb_percentile_clipping'],
                               block_wise=IMPLEMENTATION['bnb_block_wise'], is_paged=False)


def _sliding_window(model: Any) -> Optional[int]:
    cfg = model.config
    types = getattr(cfg, 'layer_types', None)
    if types and 'sliding_attention' in types:
        return int(cfg.sliding_window)
    return None


def attention_masks(model: Any, segments: Any, dtype: Any) -> Any:
    """The attention mask for a micro-batch (E1327 question 8): a token at q may attend to k where both lie in the
    same piece and k <= q; a padding position attends to itself alone. Additive, 0 or the lowest value of dtype,
    shape (rows, 1, length, length). For a model with sliding layers (Gemma 3), a dictionary of the two masks the
    model's layers name, the sliding one also requiring q - k < the window (transformers' own rule, kv > q - window)."""
    import torch
    n = segments.shape[-1]
    q = torch.arange(n, device=segments.device).view(n, 1)
    k = torch.arange(n, device=segments.device).view(1, n)
    same = (segments.unsqueeze(-1) == segments.unsqueeze(-2)) & (segments.unsqueeze(-1) >= 0)
    causal = (k <= q).unsqueeze(0)
    diag = (k == q).unsqueeze(0)
    allowed = (same & causal) | diag
    low = torch.finfo(dtype).min

    def additive(ok: Any) -> Any:
        z = torch.zeros(ok.shape, dtype=dtype, device=ok.device)
        return z.masked_fill(~ok, low).unsqueeze(1)
    window = _sliding_window(model)
    if window is None:
        return additive(allowed)
    slide = allowed & ((q - k) < window).unsqueeze(0) | diag
    return {'full_attention': additive(allowed), 'sliding_attention': additive(slide)}


def _head(model: Any, h: Any) -> Any:
    logits = model.lm_head(h)
    cap = getattr(model.config, 'final_logit_softcapping', None)
    if cap:
        import torch
        logits = torch.tanh(logits / cap) * cap
    return logits


def loss_sum(model: Any, mb: Dict[str, Any], autocast: bool, device: str) -> Any:
    """The summed next-token loss (float32) of a micro-batch at its labelled positions: the base model's hidden
    states under the packed mask and restarted positions, then the head in chunks under activation checkpointing,
    so the full logits are never held. Returns a float32 scalar tensor with its graph."""
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint
    ids = torch.tensor(mb['input_ids'], dtype=torch.long, device=device)
    pos = torch.tensor(mb['position_ids'], dtype=torch.long, device=device)
    seg = torch.tensor(mb['segments'], dtype=torch.long, device=device)
    lab = torch.tensor(mb['labels'], dtype=torch.long, device=device)
    dev_type = 'cuda' if str(device).startswith('cuda') else 'cpu'
    mdtype = torch.bfloat16 if autocast else torch.float32
    with torch.autocast(device_type=dev_type, dtype=torch.bfloat16, enabled=autocast):
        mask = attention_masks(model, seg, mdtype)
        h = model.model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False).last_hidden_state
        h = h[:, :-1, :]
        target = lab[:, 1:]
        total = torch.zeros((), dtype=torch.float32, device=ids.device)

        def chunk_loss(hc: Any, tc: Any) -> Any:
            logits = _head(model, hc).float()
            return F.cross_entropy(logits.reshape(-1, logits.size(-1)), tc.reshape(-1), ignore_index=IGNORE,
                                   reduction='sum')
        for s in range(0, h.shape[1], HEAD_CHUNK):
            tc = target[:, s:s + HEAD_CHUNK]
            if not bool((tc != IGNORE).any()):
                continue
            hc = h[:, s:s + HEAD_CHUNK, :]
            if torch.is_grad_enabled():
                total = total + checkpoint(chunk_loss, hc, tc, use_reentrant=False)
            else:
                total = total + chunk_loss(hc, tc)
    return total


def run_phase(model: Any, optimiser: Any, phase: Phase, rate: float, line: Dict[str, Any], pad_id: int,
              device: str = 'cuda', autocast: bool = True,
              save: Optional[Callable[[int, List[Tuple[str, bool]]], None]] = None,
              save_plan: Optional[Dict[int, List[Tuple[str, bool]]]] = None,
              steps_out: Optional[List[Dict[str, Any]]] = None) -> None:
    """Every step of the phase in order: the step's loss is the sum over its loss-bearing positions divided by their
    number (E1327 question 9), its gradients accumulated over micro-batches of 2 sequences in float32, clipped at
    norm 1.0, then one update at the warm-up rate of the line's own step count; the state carried. A non-finite loss
    or gradient norm raises NonFinite. After each step, any checkpoint save_plan names for it is written by save."""
    import torch
    params = [p for p in model.parameters() if p.requires_grad]
    clip = float(OPTIMISER['grad_clip_norm'])
    for si in range(len(phase.plan.steps)):
        t_step = time.monotonic()
        a, b = phase.plan.steps[si]
        billed = phase.plan.billed_in(a, b)
        step = line['steps_done']
        optimiser.zero_grad(set_to_none=True)
        total = 0.0
        sequences = 0
        for mb in step_micro_batches(phase, si, pad_id):
            sequences += len(mb['input_ids'])
            ls = loss_sum(model, mb, autocast, device)
            if not bool(torch.isfinite(ls)):
                raise NonFinite(f'the training loss became non-finite at line step {step + 1}', step + 1, 'loss')
            (ls / billed).backward()
            total += float(ls.detach())
        norm = torch.nn.utils.clip_grad_norm_(params, max_norm=clip)
        if not bool(torch.isfinite(norm)):
            raise NonFinite(f'the gradient norm became non-finite at line step {step + 1}', step + 1,
                            'gradient norm')
        lr = warmup_rate(rate, step)
        for group in optimiser.param_groups:
            group['lr'] = lr
        optimiser.step()
        optimiser.zero_grad(set_to_none=True)
        line['steps_done'] = step + 1
        line['billed_done'] = int(line.get('billed_done', 0)) + billed
        if steps_out is not None:
            steps_out.append({'line_step': step + 1, 'phase_step': si + 1, 'positions': [a, b], 'billed': billed,
                              'sequences': sequences, 'loss': total / billed, 'grad_norm': float(norm), 'lr': lr,
                              'seconds': round(time.monotonic() - t_step, 3)})
        if save is not None and save_plan and (si + 1) in save_plan:
            save(si + 1, save_plan[si + 1])


def mask_selfcheck(model: Any, eos_id: int, bos_id: int, device: str) -> Dict[str, Any]:
    """Before any phase (IMPLEMENTATION['mask_selfcheck']): two short examples packed into one sequence, read with
    the packed mask and restarted positions, give per-token losses equal within 1e-4 to each example read alone by
    the model's own forward pass (float32, no autocast); and the chunked head gives the model's own logits. A
    failure is a refusal (the library would not be applying the registered attention), never a training."""
    import torch
    import torch.nn.functional as F
    rows = model.get_input_embeddings().num_embeddings
    base = [(bos_id + 17 * i + 5) % rows for i in range(1, 12)]
    ex_a = [bos_id] + base[:5] + [eos_id]
    ex_b = [bos_id] + base[5:] + [eos_id]
    window = _sliding_window(model)
    if window is not None:
        ex_b = [bos_id] + [(x * 7 + 3) % rows for x in range(window + 4)] + [eos_id]
    examples = [{'ids': ex_a, 'key': 'a', 'class': None}, {'ids': ex_b, 'key': 'b', 'class': None}]
    budget = len(ex_a) - 1 + len(ex_b) - 1
    phase = build_phase(examples, budget, (), 'sequence', 0)
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            mbs = step_micro_batches(phase, 0, eos_id, micro=1)
            if len(mbs) != 1 or len(mbs[0]['input_ids']) != 1:
                raise Refused('the self-check\'s two examples did not fit one sequence')
            mb = mbs[0]
            ids = torch.tensor(mb['input_ids'], dtype=torch.long, device=device)
            pos = torch.tensor(mb['position_ids'], dtype=torch.long, device=device)
            seg = torch.tensor(mb['segments'], dtype=torch.long, device=device)
            mask = attention_masks(model, seg, torch.float32)
            h = model.model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False).last_hidden_state
            packed_logits = _head(model, h).float()[0]
            per_packed = F.cross_entropy(packed_logits[:-1], ids[0, 1:], reduction='none')
            alone = []
            for ex in (ex_a, ex_b):
                t = torch.tensor([ex], dtype=torch.long, device=device)
                lg = model(input_ids=t, use_cache=False).logits.float()[0]
                alone.append(F.cross_entropy(lg[:-1], t[0, 1:], reduction='none'))
            na = len(ex_a)
            got = torch.cat([per_packed[:na - 1], per_packed[na:]])     # position na - 1 predicts b's first token
            want = torch.cat(alone)
            diff = float((got - want).abs().max())
            t = torch.tensor([ex_a], dtype=torch.long, device=device)
            own = model(input_ids=t, use_cache=False).logits.float()
            mine = _head(model, model.model(input_ids=t, use_cache=False).last_hidden_state).float()
            head_diff = float((own - mine).abs().max())
    finally:
        model.train(was_training)
    result = {'packed_versus_alone_max_abs': diff, 'head_max_abs': head_diff, 'tolerance': SELFCHECK_TOLERANCE,
              'sliding_window_crossed': window is not None}
    if not (diff <= SELFCHECK_TOLERANCE and head_diff <= SELFCHECK_TOLERANCE):
        raise Refused(f'the packed attention self-check failed: {result}')
    return result


# ------------------------------------------------------------------------------------------------- the checkpoints

def write_checkpoint(model: Any, optimiser: Optional[Any], line: Dict[str, Any], record: Dict[str, Any],
                     out: str) -> str:
    """The checkpoint as <out>.partial, renamed to <out> once complete. The SHA-256 of its MANIFEST.json."""
    import torch
    partial = out + '.partial'
    if os.path.lexists(out) or os.path.lexists(partial):
        raise Refused(f'{out} (or its partial folder) exists already; a checkpoint is never overwritten')
    os.makedirs(partial)
    model.save_pretrained(os.path.join(partial, 'model'), safe_serialization=True, max_shard_size='20GB')
    if optimiser is not None:
        os.makedirs(os.path.join(partial, 'optimiser'))
        torch.save(optimiser.state_dict(), os.path.join(partial, 'optimiser', 'optimizer.pt'))
    write_json_atomic(os.path.join(partial, 'line-state.json'), line)
    write_json_atomic(os.path.join(partial, 'phase-record.json'), record)
    files: Dict[str, Dict[str, Any]] = {}
    for folder, _dirs, names in os.walk(partial):
        for name in sorted(names):
            rel = os.path.relpath(os.path.join(folder, name), partial).replace(os.sep, '/')
            sha, size = sha256_file(os.path.join(folder, name))
            files[rel] = {'sha256': sha, 'size': size}
    manifest_sha = write_json_atomic(os.path.join(partial, 'MANIFEST.json'),
                                     {'schema': 'u87-checkpoint/1', 'files': files})
    os.sync()
    os.rename(partial, out)
    return manifest_sha


ATTEMPT_FOLDERS = 99
ATTEMPT_NUMBER = re.compile(r'^[1-9][0-9]?$')         # u87_runner's attempts are numbered 1 to MAX_ATTEMPTS, 99


def job_attempt() -> int:
    """This attempt's number, U87_ATTEMPT, which u87_runner sets for the wrapper and so for the job; 1 where it is not
    set, as on this machine."""
    raw = os.environ.get('U87_ATTEMPT')
    if raw is None:
        return 1
    if not ATTEMPT_NUMBER.match(raw):
        raise Refused(f'U87_ATTEMPT is {raw!r}, which is no attempt number')
    return int(raw)


def attempt_folder(out: str, first: int = 1) -> str:
    """This attempt's own folder, <out>.attempt-N with N the attempt's number (first) or the first number after it not
    yet taken, made at once, its parent made as <out>'s once was (line 256: a job that fails is run again from its
    start)."""
    out = os.path.abspath(out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    for n in range(first, ATTEMPT_FOLDERS + 1):
        work = f'{out}.attempt-{n}'
        try:
            os.mkdir(work)
        except FileExistsError:
            continue
        return work
    raise Refused(f'{out} has {ATTEMPT_FOLDERS} attempt folders already')


def earlier_folders(out: str) -> List[str]:
    """The names in <out>'s own parent that are exactly <basename of out>.attempt-<digits> or
    <basename of out>.unsettled-<digits>: what earlier attempts of this phase can leave, and nothing of another."""
    parent, base = os.path.split(os.path.abspath(out))
    pattern = re.compile(re.escape(base) + r'\.(?:attempt|unsettled)-[0-9]+')
    try:
        names = os.listdir(parent)
    except FileNotFoundError:
        return []
    return sorted(n for n in names if pattern.fullmatch(n))


def dead_folder(path: str) -> Dict[str, Any]:
    """A dead folder's record: its size in bytes (its files', no link followed) and the SHA-256 of the MANIFEST.json of
    each checkpoint it holds, by the checkpoint folder's name."""
    size = 0
    for folder, _dirs, names in os.walk(path, followlinks=False):
        for name in names:
            st = os.lstat(os.path.join(folder, name))
            if stat.S_ISREG(st.st_mode):
                size += st.st_size
    manifests = {}
    for entry in sorted(os.listdir(path)):
        if not stat.S_ISDIR(os.lstat(os.path.join(path, entry)).st_mode):
            continue
        doc = os.path.join(path, entry, 'MANIFEST.json')
        if os.path.lexists(doc) and stat.S_ISREG(os.lstat(doc).st_mode):
            manifests[entry] = sha256_file(doc)[0]
    return {'name': os.path.basename(path), 'bytes': size, 'manifests': manifests}


def settle_earlier_attempts(out: str, attempt: int, record_dir: str) -> Optional[Dict[str, Any]]:
    """What earlier attempts of this phase left, settled before this attempt makes its own folder (the internal
    code review of 23 December 2026, B and C). On attempt 1 nothing is removed, and an <out> that exists is
    refused, as before. On a later attempt an <out> that exists was finished by an attempt recorded as failed, so it is
    moved aside to <out>.unsettled-N (N the first number not taken); then every folder earlier_folders names is recorded
    in EARLIER-ATTEMPTS.json, and only then removed. A matching name that is a symbolic link or not a folder is refused:
    never followed or removed, and recorded as refused. A folder that cannot be removed is recorded so, and the attempt
    goes on, as a checkpoint u87_retention cannot delete costs storage only. Returns the record, or None on attempt 1."""
    out = os.path.abspath(out)
    if attempt == 1:
        if os.path.lexists(out):
            raise Refused(f'{out} exists already; a phase never writes over checkpoints')
        return None
    parent, base = os.path.split(out)
    moved = None
    if os.path.lexists(out):
        for n in range(1, ATTEMPT_FOLDERS + 1):
            aside = os.path.join(parent, f'{base}.unsettled-{n}')
            if not os.path.lexists(aside):
                os.rename(out, aside)
                moved = os.path.basename(aside)
                break
        else:
            raise Refused(f'{out} has {ATTEMPT_FOLDERS} unsettled folders already')
    dead: List[Dict[str, Any]] = []
    refused: List[Dict[str, str]] = []
    for name in earlier_folders(out):
        mode = os.lstat(os.path.join(parent, name)).st_mode
        if stat.S_ISDIR(mode):
            dead.append(dead_folder(os.path.join(parent, name)))
        else:
            refused.append({'name': name, 'why': 'a symbolic link, never followed or removed' if stat.S_ISLNK(mode)
                            else 'not a folder, never removed'})
    record = {'schema': 'u87-earlier-attempts/1', 'utc': utc(), 'attempt': attempt, 'out': out, 'moved aside': moved,
              'dead folders': dead, 'refused': refused, 'not removed': []}
    path = os.path.join(record_dir, 'EARLIER-ATTEMPTS.json')
    write_json_atomic(path, record)
    for entry in dead:
        try:
            shutil.rmtree(os.path.join(parent, entry['name']))
        except OSError as e:
            record['not removed'].append({'name': entry['name'], 'why': f'{type(e).__name__}: {e}'[:300]})
    if record['not removed']:
        write_json_atomic(path, record)
    return record


def complete_attempt(work: str, out: str) -> None:
    """The phase complete, its attempt folder takes the name <out>, which no attempt holds yet."""
    if os.path.lexists(out):
        raise Refused(f'{out} exists already; a phase never writes over checkpoints')
    os.rename(work, out)


def checkpoint_files(ckpt: str, manifest_sha256: str) -> Dict[str, str]:
    doc = read_verified_json(os.path.join(ckpt, 'MANIFEST.json'), manifest_sha256, 1024 * 1024)
    files = doc.get('files') if isinstance(doc, dict) else None
    if not isinstance(files, dict) or not files or doc.get('schema') != 'u87-checkpoint/1':
        raise Refused('the checkpoint\'s manifest is malformed')
    return {check_rel(rel): entry.get('sha256') for rel, entry in files.items() if isinstance(entry, dict)}


def code_hashes() -> Dict[str, str]:
    here = os.path.dirname(os.path.abspath(__file__))
    out = {}
    for name in CODE_FILES:
        h = hashlib.sha256()
        with open(os.path.join(here, name), 'rb') as f:
            h.update(f.read())
        out[name] = h.hexdigest()
    return out


def versions() -> Dict[str, str]:
    import bitsandbytes
    import torch
    import transformers
    return {'python': sys.version.split()[0], 'torch': torch.__version__, 'transformers': transformers.__version__,
            'bitsandbytes': bitsandbytes.__version__, 'cuda': str(torch.version.cuda),
            'device': torch.cuda.get_device_name(0)}


def failed(record_dir: str, why: str, kind: str, step: Optional[int] = None) -> None:
    try:
        write_json_atomic(os.path.join(record_dir, 'FAILED.json'),
                          {'schema': 'u87-phase-failed/1', 'utc': utc(), 'kind': kind, 'detail': why[:1000],
                           'line_step': step, 'config_fingerprint': CONFIG_FINGERPRINT})
    except OSError:
        pass


# ---------------------------------------------------------------------------------------------------------- the job

def _cut_list(values: Optional[Sequence[int]], budget: int) -> List[int]:
    out = sorted(set(values or []))
    for c in out:
        if isinstance(c, bool) or not isinstance(c, int) or not 1 <= c <= budget:
            raise Refused('a save point is a whole number of billed tokens within the budget')
    return out


def prepare_phase(args: argparse.Namespace, tok: Any, cuts: Sequence[int]) -> Phase:
    """The phase's data laid out (lines 86, 192, 196, 206): in schedule mode (every installation, E1353 (1)) by
    the recipe's class shares, otherwise as build_phase lays out sequence or passes mode. Needs no card."""
    if args.mode == 'schedule':
        if not args.recipe or not args.recipe_sha256:
            raise Refused('schedule mode reads the recipe, named by --recipe and --recipe-sha256 (line 196)')
        recipe = load_recipe_checked(args.recipe, args.recipe_sha256)
        rows = read_verified_jsonl(args.data, args.data_sha256)
        examples, sched = schedule_examples(rows, recipe.shares, tok, args.seed, args.budget)
        phase = build_phase(examples, args.budget, cuts, 'sequence', args.seed)
        phase.passes = schedule_passes(sched, len({ex['key'] for ex in examples}))
        return phase
    if args.recipe:
        raise Refused('--recipe is read in schedule mode only')
    examples = load_examples(args.data, args.data_sha256, tok, tok.eos_id)
    return build_phase(examples, args.budget, cuts, args.mode, args.seed)


def train(args: argparse.Namespace) -> int:
    environment = job_environment()                  # before torch is imported
    import torch
    rate_text, rate = parse_rate(args.rate)
    if not LABEL.match(args.phase_id or ''):
        raise Refused(f'{args.phase_id!r} is not a phase label')
    if args.recipe_sha256 is not None and not HEX64.match(args.recipe_sha256):
        raise Refused('a recipe is named by its SHA-256')
    t0, started = time.monotonic(), utc()
    manifest = load_model_manifest(args.model_manifest, args.model_manifest_sha256)
    tok = Tokeniser(args.tokeniser_dir, manifest, args.family)
    save_at = _cut_list(args.save_at, args.budget)
    save_weights_at = _cut_list(args.save_weights_at, args.budget)
    cuts = sorted({c for c in save_at + save_weights_at if c != args.budget})
    phase = prepare_phase(args, tok, cuts)
    plan = phase.plan
    try:
        save_plan = save_points(plan, args.budget, save_at, save_weights_at, args.save_midpoint)
    except ValueError as e:
        raise Refused(f'a save point does not fit the phase: {e}') from None

    resume_optimiser = None
    if args.base_dir:
        if args.checkpoint or args.new_line:
            raise Refused('a line begins at a base model or continues from a checkpoint, never both')
        verify_tree(args.base_dir, {name: e['sha256'] for name, e in manifest['files'].items()})
        model_dir = args.base_dir
        line = next_line_state('begin', args.family, rate_text, args.line_id,
                               base={'model_manifest_sha256': args.model_manifest_sha256})
    elif args.checkpoint:
        if not args.checkpoint_manifest_sha256:
            raise Refused('a checkpoint is loaded by its manifest\'s SHA-256')
        listed = checkpoint_files(args.checkpoint, args.checkpoint_manifest_sha256)
        verify_tree(args.checkpoint, listed, allow_extra=['MANIFEST.json'])
        if 'line-state.json' not in listed or 'optimiser/optimizer.pt' not in listed:
            raise Refused('the checkpoint\'s manifest does not name its line state and optimiser state')
        old = read_verified_json(os.path.join(args.checkpoint, 'line-state.json'), listed['line-state.json'],
                                 1024 * 1024)
        parent = {'line_id': old.get('line_id') if isinstance(old, dict) else None,
                  'checkpoint_manifest_sha256': args.checkpoint_manifest_sha256,
                  'steps_done': old.get('steps_done') if isinstance(old, dict) else None}
        line = next_line_state('new-line' if args.new_line else 'continue', args.family, rate_text, args.line_id,
                               old=old, parent=parent)
        model_dir = os.path.join(args.checkpoint, 'model')
        resume_optimiser = os.path.join(args.checkpoint, 'optimiser', 'optimizer.pt')
    else:
        raise Refused('a line begins at --base-dir or continues from --checkpoint')
    attempt = job_attempt()
    settle_earlier_attempts(args.out, attempt, args.record_dir)
    if not torch.cuda.is_available():
        raise Refused('no accelerator card is visible; the loop trains on the card only')

    set_determinism(args.seed)
    model = load_training_model(model_dir, args.family)
    rows = model.get_input_embeddings().num_embeddings
    if max(phase.tokens) >= rows:
        raise Refused('the phase holds a token beyond the model\'s embeddings')
    selfcheck = mask_selfcheck(model, tok.eos_id, tok.bos_id, 'cuda')
    optimiser = make_optimiser(model, rate)
    if resume_optimiser:
        optimiser.load_state_dict(torch.load(resume_optimiser, map_location='cpu', weights_only=True))
    torch.cuda.reset_peak_memory_stats()
    steps: List[Dict[str, Any]] = []
    steps_before = line['steps_done']
    summary = plan.summary()
    phase_info = {'phase_id': args.phase_id, 'data_sha256': args.data_sha256, 'mode': args.mode,
                  'budget': args.budget, 'recipe_sha256': args.recipe_sha256}
    saved: List[Dict[str, Any]] = []
    work = attempt_folder(args.out, attempt)

    def record_now(done_steps: int) -> Dict[str, Any]:
        return {'schema': 'u87-phase-record/2', 'version': TRAIN_VERSION, 'line_id': args.line_id,
                'phase_id': args.phase_id, 'family': args.family, 'rate': rate_text, 'seed': args.seed,
                'config_fingerprint': CONFIG_FINGERPRINT, 'optimiser': OPTIMISER, 'implementation': IMPLEMENTATION,
                'data_sha256': args.data_sha256, 'mode': args.mode, 'budget': args.budget,
                'recipe_sha256': args.recipe_sha256, 'parent': line.get('parent'),
                'counts': summary, 'passes': phase.passes, 'distinct_examples_by_class': phase.distinct_by_class,
                'steps_completed': done_steps, 'line_steps': [steps_before + 1, steps_before + done_steps],
                'mask_selfcheck': selfcheck, 'started_utc': started, 'utc': utc(),
                'wall_seconds': round(time.monotonic() - t0, 3), 'steps': list(steps)}

    def save(done_steps: int, names: List[Tuple[str, bool]]) -> None:
        for name, with_state in names:
            state = dict(line)
            billed_here = sum(plan.billed_in(a, b) for a, b in plan.steps[:done_steps])
            state['phases'] = list(line['phases']) + [dict(phase_info, steps=done_steps, billed=billed_here,
                                                           complete=done_steps == len(plan.steps))]
            state['with_state'] = with_state
            state['saved_at'] = {'phase_id': args.phase_id, 'billed': billed_here, 'name': name}
            path = os.path.join(os.path.abspath(args.out), name)
            sha = write_checkpoint(model, optimiser if with_state else None, state, record_now(done_steps),
                                   os.path.join(work, name))
            weights = checkpoint_files(os.path.join(work, name), sha)
            saved.append({'name': name, 'path': path, 'manifest_sha256': sha, 'with_state': with_state,
                          'billed': billed_here, 'phase_steps': done_steps, 'line_steps': state['steps_done'],
                          'weights_sha256': {k: v for k, v in weights.items() if k.startswith('model/')}})

    run_phase(model, optimiser, phase, rate, line, tok.eos_id, device='cuda', autocast=True, save=save,
              save_plan=save_plan, steps_out=steps)
    line['phases'] = list(line['phases']) + [dict(phase_info, steps=len(plan.steps), billed=plan.billed,
                                                  complete=True)]
    record = record_now(len(plan.steps))
    record.update(ended_utc=utc(), peak_memory_bytes=torch.cuda.max_memory_allocated(), versions=versions())
    record_sha = write_json_atomic(os.path.join(args.record_dir, 'PHASE-RECORD.json'), record)
    write_json_atomic(os.path.join(args.record_dir, 'CHECKPOINTS.json'),
                      {'schema': 'u87-checkpoints/1', 'line_id': args.line_id, 'phase_id': args.phase_id,
                       'checkpoints': saved})
    write_json_atomic(os.path.join(args.record_dir, 'TRAINING-MANIFEST.json'), {
        'schema': 'u87-training-manifest/1', 'line_id': args.line_id, 'phase_id': args.phase_id,
        'family': args.family, 'code_sha256': code_hashes(), 'recipe_sha256': args.recipe_sha256,
        'data_sha256': args.data_sha256, 'model_manifest_sha256': args.model_manifest_sha256,
        'parent': line.get('parent'), 'resulting_weights': saved, 'card': versions()['device'],
        'compute_provider': args.provider, 'billed_tokens': summary['billed tokens'],
        'distinct_tokens': summary['distinct tokens'], 'loss_bearing_tokens': summary['loss-bearing tokens'],
        'optimiser_steps': summary['optimiser steps'], 'passes': phase.passes,
        'distinct_examples_by_class': phase.distinct_by_class, 'phase_record_sha256': record_sha,
        'started_utc': started, 'ended_utc': record['ended_utc'], 'wall_seconds': record['wall_seconds'],
        'environment': environment})
    write_json_atomic(os.path.join(args.record_dir, 'COUNTS.json'), counts_doc('training', plan.billed))
    complete_attempt(work, os.path.abspath(args.out))
    return EXIT_OK


def probe_memory(args: argparse.Namespace) -> int:
    """One full update on 16 synthetic sequences of 1,024 tokens through the real step (packing, mask, chunked loss,
    clipping, the 8-bit optimiser): the memory check that alone chooses the fallback card (line 246). The tokens come
    from the job's seed, never from data; nothing is saved but the probe's record and its counts."""
    environment = job_environment()                  # before torch is imported
    import torch
    manifest = load_model_manifest(args.model_manifest, args.model_manifest_sha256)
    tok = Tokeniser(args.tokeniser_dir, manifest, args.family)
    verify_tree(args.base_dir, {name: e['sha256'] for name, e in manifest['files'].items()})
    if not torch.cuda.is_available():
        raise Refused('no accelerator card is visible')
    set_determinism(args.seed)
    result: Dict[str, Any] = {'schema': 'u87-memory-probe/1', 'family': args.family, 'utc': utc(),
                              'config_fingerprint': CONFIG_FINGERPRINT, 'fits': False}
    billed = 0
    try:
        model = load_training_model(args.base_dir, args.family)
        rows = model.get_input_embeddings().num_embeddings
        stream = HashStream(pass_key(args.seed, 0))
        examples = []
        for i in range(BATCH):
            ids = [tok.bos_id] + [stream.below(rows) for _ in range(SEQ - 2)] + [tok.eos_id]
            examples.append({'ids': ids, 'key': str(i), 'class': None})
        phase = build_phase(examples, BATCH * (SEQ - 1), (), 'sequence', args.seed)
        optimiser = make_optimiser(model, 1e-12)
        torch.cuda.reset_peak_memory_stats()
        line = {'steps_done': 0}
        run_phase(model, optimiser, phase, 1e-12, line, tok.eos_id)
        billed = phase.plan.billed
        result['fits'] = True
    except torch.cuda.OutOfMemoryError:
        result['detail'] = 'the card ran out of memory'
    result.update(peak_memory_bytes=torch.cuda.max_memory_allocated(),
                  card_memory_bytes=torch.cuda.get_device_properties(0).total_memory, versions=versions(),
                  billed_tokens=billed, environment=environment)
    write_json_atomic(os.path.join(args.record_dir, f'MEMORY-PROBE-{args.family}.json'), result)
    write_json_atomic(os.path.join(args.record_dir, 'COUNTS.json'), counts_doc('training', billed))
    return EXIT_OK


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Unit 87 training loop (one optimiser configuration)')
    sub = parser.add_subparsers(dest='cmd', required=True)
    t = sub.add_parser('train')
    probe = sub.add_parser('probe-memory')
    for p in (t, probe):
        p.add_argument('--family', required=True, choices=FAMILIES)
        p.add_argument('--seed', required=True, type=int)
        p.add_argument('--record-dir', required=True)
        p.add_argument('--model-manifest', required=True)
        p.add_argument('--model-manifest-sha256', required=True)
        p.add_argument('--tokeniser-dir', required=True)
        p.add_argument('--base-dir')
    t.add_argument('--rate', required=True)
    t.add_argument('--line-id', required=True)
    t.add_argument('--phase-id', required=True)
    t.add_argument('--data', required=True)
    t.add_argument('--data-sha256', required=True)
    t.add_argument('--budget', required=True, type=int)
    t.add_argument('--mode', default='sequence', choices=('sequence', 'passes', 'schedule'))
    t.add_argument('--recipe')
    t.add_argument('--save-at', type=int, action='append')
    t.add_argument('--save-weights-at', type=int, action='append')
    t.add_argument('--save-midpoint', action='store_true')
    t.add_argument('--out', required=True)
    t.add_argument('--checkpoint')
    t.add_argument('--checkpoint-manifest-sha256')
    t.add_argument('--new-line', action='store_true')
    t.add_argument('--recipe-sha256')
    t.add_argument('--provider')
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    os.makedirs(args.record_dir, exist_ok=True)
    try:
        if not 0 <= args.seed < 2 ** 64:
            raise Refused('the job\'s seed is an unsigned 64-bit whole number (line 221)')
        if args.cmd == 'probe-memory':
            if not args.base_dir:
                raise Refused('the memory probe loads the base model')
            return probe_memory(args)
        return train(args)
    except NonFinite as e:
        failed(args.record_dir, str(e), 'non-finite ' + e.what, e.step)
        print(f'stopped: {e}', file=sys.stderr)
        return EXIT_NONFINITE
    except (Refused, SealedRefusal) as e:
        failed(args.record_dir, str(e), 'refused')
        print(f'refused: {e}', file=sys.stderr)
        return EXIT_REFUSED
    except Exception as e:  # noqa: BLE001
        failed(args.record_dir, f'{type(e).__name__}: {e}', 'error')
        print(f'failed: {type(e).__name__}', file=sys.stderr)
        return EXIT_ERROR


if __name__ == '__main__':
    sys.exit(main())
