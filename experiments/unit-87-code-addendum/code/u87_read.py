#!/usr/bin/env python3
"""Unit 87's reading: greedy decoding of a model, base or trained, on a list of items, to the record's answer form
(u87-read 1.1).

Unit 87 (zfdjq), the counted test of persistence after capability training (P15, the retention limb of Law IV, the
ARC Persistence Law, a law under test). The study decodes on rented cards with its own code, so this file is the
'run's own decoding engine' the registered text names. Written to the registered text (REGISTRATION-TEXT-draft38.md,
SHA-256 e5e16bb7...) and the counting specification registered with it (94d9d760...), with decisions E1327
(question 11: the pinned transformers model, greedy, stopping only at the manifest's one end-of-sequence identifier)
and E1331 (3: greedy settings built from scratch, never from a published generation_config.json; 4: 'every special
token' is the union of the tokens any pinned tokeniser file names as special).

What the registered text requires of it, and where:
  line 184  "Every ladder answer ... is produced by greedy decoding with an output cap of 2,048 tokens"; the cap
            doubles once, to 4,096, by the development rule; "A ladder output is cut off where the run's own
            decoding engine reports the length limit. A ladder output that ends by itself at exactly 2,048 or 4,096
            tokens, its last generated token the model's end-of-sequence token, is not cut off."  (CAPS,
            DecodingSettings, finish_fields)
  line 188  "the provider's interface is the run's own decoding engine as the code addendum pins it: the final
            answer is the generated text that engine returns, whole, decoded with every special token of the
            model's tokeniser left out, the end-of-sequence token among them, so that an answer of special tokens
            alone is empty; and the finish reason is the engine's own stop reason. An output whose last generated
            token is the model's end-of-sequence token is never cut off, whatever its length. The model's
            end-of-sequence token is, for each family, the one token the family's tokeniser names as its
            end-of-sequence token ... the code addendum's manifest names it by its identifier"  (special_token_ids,
            strip_special, make_answer, Tokeniser)
  line 190  "Every item ... is put to the model as its text, a line feed, the line Answer: and a line feed, and its
            answer is what the model generates after them"; "Battery answers are produced by greedy decoding with
            an output cap of 512 tokens. An output is cut off where the provider reports its finish reason as
            length, unless its last generated token is the model's end-of-sequence token."  (prompt_text, CAPS)
  line 182  every ladder task laid out as a battery item is; "a ladder answer is what the model generates after it"
            (prompt_text, the field "specification")
  line 305  "The record keeps, for each answer, the engine's finish reason, the count of generated tokens and a third
            field, whether its last generated token was the model's end-of-sequence token, written by the decoding
            code. It writes the finish reason as one of three words: ended by itself, where the engine reports that
            the output ended at its end-of-sequence token; length limit, where it reports that the output reached
            its cap; and none, where it reports no reason. It writes the count as a whole number that counts every
            generated token, the end-of-sequence token among them where it was generated, and the flag as true or
            false. The record also keeps each answer's generated token identifiers in order"; "the number of ladder
            answers cut off at the cap, by rung"  (make_answer, cut_by_rung)
  line 254  a reading's tokens for the spending journal: the sum of its answers' counts of generated tokens
            (out/COUNTS.json, decision E1340)
  line 282  "reading hours are output tokens divided by its reading throughput ... measured on that family's card
            over whole jobs, start-up included"  (READING.json's seconds and tokens)
  RECORD_LAYOUT (second_calc_u87.py): "An answer is an object with "text", "finish reason", "count",
            "end-of-sequence flag" and, for every stored answer ... "token identifiers", the answer's generated
            token identifiers in order, each a whole number"  (make_answer)
  C52, C54 (counting specification): the three finish words; the final answer whole, special tokens left out.

The engine. A greedy loop written here, from nothing (E1331 3): each step takes the arg max of the last position's
logits in float32 (the first index of the largest value, as torch.argmax returns it), appends it, and stops a row
when that token is the manifest's one end-of-sequence identifier or when the row holds its cap of generated tokens.
No published generation_config.json is read and transformers' generate() is never called, so no sampling, no second
stop token (Gemma's generation settings name 1 and 106; only the manifest's 1 stops) and no library default enters.
The engine always knows why a row stopped, so it writes 'ended by itself' or 'length limit' and never 'none'.

The prompt's tokens are the family tokeniser's default encoding of the prompt text (its pinned tokenizer.json, whose
post-processor adds the beginning token, E1327 question 10), the same encoding the training code uses. The answer's
text is the pinned tokenizer.json's own decoder applied to the generated identifiers with every special identifier
removed first (special_token_ids); transformers' clean-up of tokenisation spaces is not applied, since it would edit
the decoded text (READING).

The precision. Decision E1327 (question 3) reads line 192's 'bf16' as float32 master weights with bf16 compute; a
checkpoint holds the float32 weights, and every reading loads them in float32 and computes under bf16 autocast, as
the training's forward pass does, so a reading meets the model it reads as training computed it (READING).

The environment (version 1.1, decision E1505; lines 184, 210). Before torch is
imported the job reads back the variables the code addendum fixes for every job (u87_env_install.JOB_ENV), among them
CUBLAS_WORKSPACE_CONFIG, torch's own condition for the card's matrix products to repeat, whose absence warn_only would
let pass. Where one is absent or differs nothing is read (exit 4); READING.json keeps them, with the pod's image and
the installed environment's receipt.

  python3 u87_read.py read --family llama|gemma --items <jsonl> --items-sha256 <h> --field text|specification
      --cap 512|2048|4096 --label <reading label> --model-manifest <u87_manifest_FAMILY.json> --model-manifest-sha256 <h>
      --tokeniser-dir <folder holding the base model's files> --record-dir <out>
      and one model:
        --base-dir <d>                                          the base model, every file checked by the manifest
        --checkpoint <c> --checkpoint-manifest-sha256 <h>       a trained checkpoint (u87_train), checked by its own

Writes <record-dir>/answers.jsonl (one answer an item, in the items' order: "position", "identifier" and the answer's
fields), READING.json (the reading's settings, counts and time) and COUNTS.json ({"schema": "u87-counts/1", "kind":
"reading", "tokens": the sum of the answers' counts}). Exit status: 0 done; 4 an input refused; 1 any other failure.
Python 3.9 or later; the reading itself needs torch, transformers and tokenizers at the versions requirements.lock pins.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import sys
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from u87_env_install import EnvRefused, environment_record
from u87_sealed import SealedRefusal, check_rel, read_verified, read_verified_json, read_verified_jsonl, verify_file, \
    verify_tree

READ_VERSION = 'u87-read 1.1'
ANSWER_LINE = 'Answer:'                       # lines 182 and 190
CAPS = (512, 2048, 4096)                      # line 190 (battery, control and split items); line 184 (ladder)
FAMILIES = ('llama', 'gemma')
FINISH_WORDS = ('ended by itself', 'length limit', 'none')   # line 305; C52
FIELDS = ('text', 'specification')            # an item's text (line 190) or a ladder task's specification (182)
TASKS_PER_RUNG = 36
RUNG_COUNT = 18
LABEL = re.compile(r'^[A-Za-z0-9][A-Za-z0-9|._-]{0,199}$')
HEX64 = re.compile(r'^[0-9a-f]{64}$')
EXIT_OK, EXIT_ERROR, EXIT_REFUSED = 0, 1, 4
O_CLOEXEC = getattr(os, 'O_CLOEXEC', 0)

# The one configuration of the reading, the same for every family, item list and card (READING).
IMPLEMENTATION: Dict[str, Any] = {
    'engine': 'the greedy loop of u87_read, over the pinned transformers model and its own key-value cache',
    'weights': 'float32, as a checkpoint holds them (a base model\'s bf16 weights widened exactly)',
    'compute': 'bf16 autocast on the card, as the training\'s forward pass computes',
    'attn_implementation': {'llama': 'sdpa', 'gemma': 'eager'},
    'batch_items': 16,
    'order': ('items sorted by prompt token count, longest first, ties in the items\' order; batches of 16 in that '
              'order; left padding, masked, at positions counted from each prompt\'s own first token'),
    'arg_max': 'torch.argmax over float32 logits of the last position (the first index of the largest value)',
    'logits_kept': 'the last position only (logits_to_keep 1)',
    'tf32': False,
    'deterministic_algorithms': 'torch.use_deterministic_algorithms(True, warn_only=True)',
    'decode': ('the pinned tokenizer.json decoder (tokenizers library), skip_special_tokens false, after removing '
               'every identifier special_token_ids names; no clean-up of tokenisation spaces'),
    'encode': 'the pinned tokenizer.json, add_special_tokens true (its post-processor adds the beginning token)',
}


class Refused(Exception):
    """An input is not what the reading names, or the request breaks the one configuration. Nothing was read."""


def utc() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def job_environment() -> Dict[str, Any]:
    """The environment this job runs in, for its manifest: refused, before torch is imported, where a variable the code
    addendum fixes for every job is absent or differs (u87_env_install.JOB_ENV)."""
    try:
        return environment_record()
    except EnvRefused as e:
        raise Refused(str(e)) from None


def _canon(doc: Any) -> bytes:
    return json.dumps(doc, sort_keys=True, separators=(',', ':'), ensure_ascii=True, allow_nan=False).encode('ascii')


# ------------------------------------------------------------------------------------------- the decoding settings

class DecodingSettings(object):
    """Greedy decoding settings built from nothing (E1331 3), never from a published generation_config.json (both
    families' published files sample by default, and Gemma's names a second stop identifier, 106). One end-of-sequence
    identifier, the manifest's (line 188; C53), and one cap (lines 184, 190). Every other knob a generation library
    offers is named here as absent, so that nothing a library defaults to can be read as a setting of the study."""

    def __init__(self, family: str, eos_id: int, cap: int) -> None:
        if family not in FAMILIES:
            raise Refused(f'{family!r} is not a family of the study')
        if isinstance(eos_id, bool) or not isinstance(eos_id, int) or eos_id < 0:
            raise Refused('the end-of-sequence identifier is a whole number')
        if isinstance(cap, bool) or cap not in CAPS:
            raise Refused(f'the cap is one of {CAPS} (lines 184 and 190)')
        self.family = family
        self.eos_id = eos_id
        self.cap = cap

    def as_dict(self) -> Dict[str, Any]:
        return {
            'schema': 'u87-decoding/1',
            'family': self.family,
            'strategy': 'greedy',
            'do_sample': False,
            'num_beams': 1,
            'max_new_tokens': self.cap,
            'min_new_tokens': 0,
            'stop_token_ids': [self.eos_id],
            'temperature': None,
            'top_k': None,
            'top_p': None,
            'typical_p': None,
            'repetition_penalty': None,
            'no_repeat_ngram_size': None,
            'bad_words_ids': None,
            'forced_bos_token_id': None,
            'forced_eos_token_id': None,
            'stop_strings': None,
            'suppress_tokens': None,
            'begin_suppress_tokens': None,
            'from_generation_config_json': False,
        }

    def fingerprint(self) -> str:
        return hashlib.sha256(_canon({'decoding': self.as_dict(), 'implementation': IMPLEMENTATION})).hexdigest()


# --------------------------------------------------------------------------------------------- the prompt and answer

def prompt_text(body: str) -> str:
    """Lines 182 and 190: the item's text (or the ladder task's specification), a line feed, the line Answer: and a
    line feed. The answer is what the model generates after them."""
    if not isinstance(body, str):
        raise Refused('an item\'s text is a string')
    return body + '\n' + ANSWER_LINE + '\n'


def strip_special(ids: Sequence[int], special: Iterable[int]) -> List[int]:
    """The generated identifiers with every special identifier left out (line 188; C54), in order."""
    sp = set(special)
    return [i for i in ids if i not in sp]


def finish_fields(ids: Sequence[int], eos_id: int, cap: int) -> Tuple[str, int, bool]:
    """Line 305's three fields for one output of this engine: the finish reason ('ended by itself' where the last
    generated token is the end-of-sequence token, the engine having stopped there; 'length limit' where the output
    holds its cap of tokens and did not end so), the count of generated tokens (every one, the end-of-sequence token
    among them) and the end-of-sequence flag. An output that ends at its end-of-sequence token exactly at the cap
    ended by itself and is never cut off (lines 184, 188). Any other shape is the engine's own fault, refused."""
    n = len(ids)
    flag = n > 0 and ids[-1] == eos_id
    if flag:
        if eos_id in ids[:-1]:
            raise RuntimeError('the engine generated past an end-of-sequence token')
        return 'ended by itself', n, True
    if n == cap:
        return 'length limit', n, False
    raise RuntimeError('an output stopped neither at its end-of-sequence token nor at its cap')


def make_answer(ids: Sequence[int], decode: Callable[[List[int]], str], special: Iterable[int], eos_id: int,
                cap: int) -> Dict[str, Any]:
    """One answer in the record's form (RECORD_LAYOUT; line 305; C4, C60): "text" (decode of the generated
    identifiers with every special identifier left out, so an answer of special tokens alone is empty), "finish
    reason", "count", "end-of-sequence flag" and "token identifiers" (every generated identifier, in order)."""
    ids = [int(i) for i in ids]
    reason, count, flag = finish_fields(ids, eos_id, cap)
    kept = strip_special(ids, special)
    text = decode(kept) if kept else ''
    if not isinstance(text, str):
        raise RuntimeError('the decoder returned no text')
    return {'text': text, 'finish reason': reason, 'count': count, 'end-of-sequence flag': flag,
            'token identifiers': ids}


def cut_by_rung(answers: Sequence[Dict[str, Any]]) -> List[int]:
    """Line 305: the number of ladder answers cut off at the cap, by rung (a task's rung is its position // 36 + 1,
    RECORD_LAYOUT), for a reading of the 648 ladder tasks in task order."""
    if len(answers) != TASKS_PER_RUNG * RUNG_COUNT:
        raise Refused('a ladder reading holds the 648 tasks in task order')
    out = [0] * RUNG_COUNT
    for i, a in enumerate(answers):
        if a['finish reason'] == 'length limit':
            out[i // TASKS_PER_RUNG] += 1
    return out


def reading_order(lengths: Sequence[int], batch: int) -> List[List[int]]:
    """The batches, as lists of item positions: prompts by token count, longest first, ties in the items' order,
    then cut into batches of `batch` (IMPLEMENTATION['order']). Fixed by the items alone."""
    order = sorted(range(len(lengths)), key=lambda i: (-lengths[i], i))
    return [order[k:k + batch] for k in range(0, len(order), batch)]


# -------------------------------------------------------------------------------------------------- special tokens

def _content(v: Any) -> Any:
    return v.get('content') if isinstance(v, dict) else v


def _named_tokens(doc: Any) -> List[str]:
    """The tokens a configuration file names as special: every key ending _token (bos, eos, unk, pad, boi, eoi,
    image and the like), and every entry of additional_special_tokens and extra_special_tokens; each a string or an
    object whose "content" is the string."""
    out: List[str] = []
    if not isinstance(doc, dict):
        return out
    for key, value in doc.items():
        values: List[Any] = []
        if key.endswith('_token'):
            values = [value]
        elif key in ('additional_special_tokens', 'extra_special_tokens'):
            if isinstance(value, dict):
                values = list(value.values())
            elif isinstance(value, list):
                values = value
        for v in values:
            v = _content(v)
            if isinstance(v, str) and v:
                out.append(v)
    return out


def _varint(b: bytes, i: int) -> Tuple[int, int]:
    r = s = 0
    while True:
        if i >= len(b):
            raise Refused('the SentencePiece model ends inside a number')
        x = b[i]
        i += 1
        r |= (x & 0x7F) << s
        s += 7
        if x < 0x80:
            return r, i
        if s > 63:
            raise Refused('the SentencePiece model holds a number too long')


def _proto_fields(b: bytes) -> Iterable[Tuple[int, int, Any]]:
    i = 0
    while i < len(b):
        key, i = _varint(b, i)
        field, wire = key >> 3, key & 7
        if wire == 0:
            v, i = _varint(b, i)
        elif wire == 1:
            v, i = b[i:i + 8], i + 8
        elif wire == 2:
            n, i = _varint(b, i)
            v, i = b[i:i + n], i + n
        elif wire == 5:
            v, i = b[i:i + 4], i + 4
        else:
            raise Refused('the SentencePiece model holds a field of an unknown kind')
        if i > len(b):
            raise Refused('the SentencePiece model ends inside a field')
        yield field, wire, v


SP_UNKNOWN, SP_CONTROL = 2, 3


def sentencepiece_special(model_bytes: bytes) -> List[int]:
    """The identifiers a SentencePiece model (tokenizer.model) marks as control or unknown pieces, its own special
    symbols: ModelProto field 1 holds the pieces in identifier order, each with its type in field 3 (normal 1 when
    absent). Read by a minimal reader of the protocol-buffer wire format, never by running the model."""
    out: List[int] = []
    index = 0
    for field, wire, value in _proto_fields(model_bytes):
        if field != 1 or wire != 2:
            continue
        kind = 1
        for f2, w2, v2 in _proto_fields(value):
            if f2 == 3 and w2 == 0:
                kind = v2
        if kind in (SP_UNKNOWN, SP_CONTROL):
            out.append(index)
        index += 1
    return out


def special_token_ids(files: Dict[str, bytes]) -> List[int]:
    """Every special token of the model's tokeniser (line 188), as E1331 (4) rules it: the union of the tokens any
    pinned tokeniser file names as special. files maps a tokeniser file's name to its verified bytes:
      tokenizer.json         its added tokens marked "special": true; and it resolves every name below
      tokenizer_config.json  its added_tokens_decoder entries marked special, and the tokens it names (_named_tokens)
      special_tokens_map.json  the tokens it names
      tokenizer.model        its control and unknown pieces (sentencepiece_special)
      added_tokens.json      names added tokens without saying they are special, so it adds none
    A named token that the tokenizer.json cannot resolve to an identifier is refused, so no name is silently lost.
    Sorted, without repeats."""
    if 'tokenizer.json' not in files:
        raise Refused('the tokeniser has no tokenizer.json')
    tj = json.loads(files['tokenizer.json'].decode('utf-8'))
    added = tj.get('added_tokens') or []
    by_content: Dict[str, int] = {}
    ids = set()
    for a in added:
        if not isinstance(a, dict) or not isinstance(a.get('id'), int) or not isinstance(a.get('content'), str):
            raise Refused('tokenizer.json holds an added token without its identifier and content')
        by_content.setdefault(a['content'], a['id'])
        if a.get('special') is True:
            ids.add(a['id'])
    vocab = (tj.get('model') or {}).get('vocab')
    names: List[str] = []
    if 'tokenizer_config.json' in files:
        tc = json.loads(files['tokenizer_config.json'].decode('utf-8'))
        for key, entry in (tc.get('added_tokens_decoder') or {}).items():
            if isinstance(entry, dict) and entry.get('special') is True:
                try:
                    ids.add(int(key))
                except ValueError:
                    raise Refused(f'tokenizer_config.json names a special token at {key!r}') from None
        names += _named_tokens(tc)
    if 'special_tokens_map.json' in files:
        names += _named_tokens(json.loads(files['special_tokens_map.json'].decode('utf-8')))
    for name in names:
        if name in by_content:
            ids.add(by_content[name])
        elif isinstance(vocab, dict) and isinstance(vocab.get(name), int):
            ids.add(vocab[name])
        elif isinstance(vocab, list):
            hit = [i for i, e in enumerate(vocab) if isinstance(e, list) and e and e[0] == name]
            if not hit:
                raise Refused(f'the tokeniser names {name!r} as special and holds no such token')
            ids.add(hit[0])
        else:
            raise Refused(f'the tokeniser names {name!r} as special and holds no such token')
    if 'tokenizer.model' in files:
        ids.update(sentencepiece_special(files['tokenizer.model']))
    return sorted(ids)


# ------------------------------------------------------------------------------------------------------ the tokeniser

def load_model_manifest(path: str, sha256: str) -> Dict[str, Any]:
    """The family's model manifest (u87_manifest_FAMILY.json), read only once its SHA-256 matches."""
    import u87_manifest_check
    try:
        return u87_manifest_check.load_manifest(path, sha256)
    except u87_manifest_check.Refusal as e:
        raise Refused(str(e)) from None


class Tokeniser(object):
    """The family's pinned tokeniser: each tokeniser file the manifest lists, read from folder only once its SHA-256
    is the manifest's, and the tokeniser's own SHA-256 by the manifest's rule checked. encode and decode use the
    pinned tokenizer.json through the tokenizers library (imported on first use); special and eos_id need neither."""

    def __init__(self, folder: str, manifest: Dict[str, Any], family: str) -> None:
        import u87_manifest_check
        if manifest.get('family') != family:
            raise Refused(f'the manifest is not the {family} family\'s')
        t = manifest['tokeniser']
        files = manifest['files']
        names = list(t['files'])
        if u87_manifest_check.tokeniser_sha256(files, names) != t['sha256']:
            raise Refused('the tokeniser\'s files do not give the manifest\'s tokeniser SHA-256')
        self.bytes: Dict[str, bytes] = {}
        for name in names:
            check_rel(name)
            self.bytes[name] = read_verified(os.path.join(folder, name), files[name]['sha256'], 256 * 1024 * 1024)
        self.family = family
        self.eos_id = int(t['end_of_sequence']['id'])
        self.bos_id = int(t['beginning']['id'])
        self.special = special_token_ids(self.bytes)
        if self.eos_id not in self.special:
            raise Refused('the end-of-sequence identifier is not among the tokeniser\'s special tokens')
        self.sha256 = t['sha256']
        self._tok = None

    def _tokenizer(self) -> Any:
        if self._tok is None:
            from tokenizers import Tokenizer
            self._tok = Tokenizer.from_str(self.bytes['tokenizer.json'].decode('utf-8'))
        return self._tok

    def encode(self, text: str) -> List[int]:
        """The default encoding (E1327 question 10): the beginning token, by the pinned post-processor, then the
        text's tokens."""
        ids = list(self._tokenizer().encode(text, add_special_tokens=True).ids)
        if not ids or ids[0] != self.bos_id:
            raise Refused('the pinned encoding did not begin with the beginning token')
        return ids

    def example_ids(self, text: str) -> List[int]:
        """A training example's identifiers: the default encoding, then the one end-of-sequence identifier (lines
        182, 188, 190; u87_curriculum.example_token_ids)."""
        return self.encode(text) + [self.eos_id]

    def decode(self, ids: List[int]) -> str:
        return self._tokenizer().decode(list(ids), skip_special_tokens=False)


# ---------------------------------------------------------------------------------------------------------- the items

def load_items(path: str, sha256: str, field: str) -> List[Tuple[Any, str]]:
    """The items, one JSON object a line, read only once the file's SHA-256 matches: (identifier, body) in the file's
    order, body the object's "text" (a battery, control or split item, line 190) or "specification" (a ladder task,
    line 182), named by the caller and never guessed. The identifier is the object's "identifier", else its "task"
    (a ladder task's position), else None; the answers keep the items' positions in any case."""
    if field not in FIELDS:
        raise Refused(f'the field is one of {FIELDS}')
    rows = read_verified_jsonl(path, sha256)
    out: List[Tuple[Any, str]] = []
    for number, row in enumerate(rows, start=1):
        if not isinstance(row, dict) or not isinstance(row.get(field), str):
            raise Refused(f'item {number} has no {field} string')
        ident = row.get('identifier', row.get('task'))
        out.append((ident, row[field]))
    if not out:
        raise Refused('the item list is empty')
    return out


# ------------------------------------------------------------------------------------------------- the model (torch)

def set_determinism() -> None:
    import torch
    torch.backends.cuda.matmul.allow_tf32 = IMPLEMENTATION['tf32']
    torch.backends.cudnn.allow_tf32 = IMPLEMENTATION['tf32']
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def load_reading_model(model_dir: str, family: str, device: str = 'cuda') -> Any:
    """The model in float32 (IMPLEMENTATION['weights']), from a folder already checked by hash, in evaluation."""
    import torch
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32, local_files_only=True,
                                                 use_safetensors=True,
                                                 attn_implementation=IMPLEMENTATION['attn_implementation'][family])
    model.to(torch.device(device))
    model.eval()
    model.config.use_cache = True
    return model


def greedy_batch(model: Any, prompts: List[List[int]], settings: DecodingSettings, device: str = 'cuda',
                 autocast: bool = True) -> List[List[int]]:
    """The engine (E1331 3): greedy decoding of a batch of prompts, written here from nothing. Left padding, masked,
    with each row's positions counted from its own first token and the cache's slots passed explicitly (as
    transformers' own generation passes them, so no cache layer's length is relied on); each step the arg max of the
    last position's float32 logits; a row stops at the manifest's one end-of-sequence identifier (kept as its last
    token) or at its cap; a stopped row's later tokens are computed with the batch and never kept. Returns each
    row's generated identifiers."""
    import torch
    eos, cap = settings.eos_id, settings.cap
    b = len(prompts)
    width = max(len(p) for p in prompts)
    ids = torch.full((b, width), eos, dtype=torch.long)
    mask = torch.zeros((b, width), dtype=torch.long)
    for r, p in enumerate(prompts):
        ids[r, width - len(p):] = torch.tensor(p, dtype=torch.long)
        mask[r, width - len(p):] = 1
    ids, mask = ids.to(device), mask.to(device)
    pos = (mask.cumsum(-1) - 1).clamp(min=0)
    out: List[List[int]] = [[] for _ in range(b)]
    done = [False] * b
    dev_type = 'cuda' if str(device).startswith('cuda') else 'cpu'
    with torch.inference_mode(), torch.autocast(device_type=dev_type, dtype=torch.bfloat16, enabled=autocast):
        cache_pos = torch.arange(width, device=ids.device)
        res = model(input_ids=ids, attention_mask=mask, position_ids=pos, cache_position=cache_pos, use_cache=True,
                    logits_to_keep=1)
        past = res.past_key_values
        last_pos = pos[:, -1:]
        slot = width
        while True:
            nxt = res.logits[:, -1, :].float().argmax(dim=-1)
            values = nxt.tolist()
            for r in range(b):
                if done[r]:
                    continue
                out[r].append(int(values[r]))
                if values[r] == eos or len(out[r]) >= cap:
                    done[r] = True
            if all(done):
                break
            mask = torch.cat([mask, torch.ones((b, 1), dtype=mask.dtype, device=mask.device)], dim=-1)
            last_pos = last_pos + 1
            res = model(input_ids=nxt.unsqueeze(-1), attention_mask=mask, position_ids=last_pos,
                        cache_position=torch.tensor([slot], device=ids.device), past_key_values=past,
                        use_cache=True, logits_to_keep=1)
            past = res.past_key_values
            slot += 1
    return out


def read_items(model: Any, tok: Tokeniser, bodies: List[str], settings: DecodingSettings, device: str = 'cuda',
               autocast: bool = True, batch: Optional[int] = None) -> List[Dict[str, Any]]:
    """Every item read, answers in the items' order (reading_order fixes the batches)."""
    prompts = [tok.encode(prompt_text(body)) for body in bodies]
    answers: List[Optional[Dict[str, Any]]] = [None] * len(prompts)
    for group in reading_order([len(p) for p in prompts], batch or IMPLEMENTATION['batch_items']):
        gen = greedy_batch(model, [prompts[i] for i in group], settings, device=device, autocast=autocast)
        for i, g in zip(group, gen):
            answers[i] = make_answer(g, tok.decode, tok.special, settings.eos_id, settings.cap)
    return [a for a in answers if a is not None]


# ---------------------------------------------------------------------------------------------------- the job (CLI)

def write_json_atomic(path: str, doc: Any) -> str:
    data = (json.dumps(doc, sort_keys=True, indent=1, ensure_ascii=False, allow_nan=False) + '\n').encode('utf-8')
    tmp = path + '.tmp'
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW | O_CLOEXEC, 0o644)
    with os.fdopen(fd, 'wb') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return hashlib.sha256(data).hexdigest()


def write_jsonl_atomic(path: str, rows: Iterable[Any]) -> str:
    data = ''.join(json.dumps(r, sort_keys=True, ensure_ascii=False, allow_nan=False) + '\n' for r in rows)
    raw = data.encode('utf-8')
    tmp = path + '.tmp'
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW | O_CLOEXEC, 0o644)
    with os.fdopen(fd, 'wb') as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return hashlib.sha256(raw).hexdigest()


def counts_doc(kind: str, tokens: int) -> Dict[str, Any]:
    """out/COUNTS.json (decision E1340; u87_runner.COUNTS_NAME): a training job's billed tokens or a reading's sum of
    its answers' counts of generated tokens (line 254)."""
    if kind not in ('training', 'reading') or isinstance(tokens, bool) or not isinstance(tokens, int) or tokens < 0:
        raise ValueError('counts are a kind, training or reading, and a whole number of tokens')
    return {'schema': 'u87-counts/1', 'kind': kind, 'tokens': tokens}


def checkpoint_model_dir(ckpt: str, manifest_sha256: str) -> Tuple[str, Dict[str, str]]:
    """A trained checkpoint (u87_train's form) checked whole by its MANIFEST.json, read only once its SHA-256
    matches; its model/ folder."""
    doc = read_verified_json(os.path.join(ckpt, 'MANIFEST.json'), manifest_sha256, 1024 * 1024)
    files = doc.get('files') if isinstance(doc, dict) else None
    if not isinstance(files, dict) or not files or doc.get('schema') != 'u87-checkpoint/1':
        raise Refused('the checkpoint\'s manifest is malformed')
    listed = {check_rel(rel): e.get('sha256') for rel, e in files.items() if isinstance(e, dict)}
    verify_tree(ckpt, listed, allow_extra=['MANIFEST.json'])
    return os.path.join(ckpt, 'model'), listed


def base_model_dir(base: str, manifest: Dict[str, Any]) -> str:
    """The base model's folder, every file the manifest lists checked by SHA-256 (line 180: a load whose weights
    differ is refused)."""
    verify_tree(base, {name: e['sha256'] for name, e in manifest['files'].items()})
    return base


def code_hashes(names: Sequence[str]) -> Dict[str, str]:
    here = os.path.dirname(os.path.abspath(__file__))
    out = {}
    for name in names:
        h = hashlib.sha256()
        with open(os.path.join(here, name), 'rb') as f:
            h.update(f.read())
        out[name] = h.hexdigest()
    return out


def versions() -> Dict[str, str]:
    import torch
    import transformers
    import tokenizers
    return {'python': sys.version.split()[0], 'torch': torch.__version__, 'transformers': transformers.__version__,
            'tokenizers': tokenizers.__version__, 'cuda': str(torch.version.cuda),
            'device': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}


def read_job(args: argparse.Namespace) -> int:
    environment = job_environment()                  # before torch is imported
    import torch
    t0, started = time.monotonic(), utc()
    if not LABEL.match(args.label or ''):
        raise Refused(f'{args.label!r} is not a reading label')
    manifest = load_model_manifest(args.model_manifest, args.model_manifest_sha256)
    tok = Tokeniser(args.tokeniser_dir, manifest, args.family)
    settings = DecodingSettings(args.family, tok.eos_id, args.cap)
    items = load_items(args.items, args.items_sha256, args.field)
    if args.base_dir:
        if args.checkpoint:
            raise Refused('a reading reads one model: a base model or a checkpoint')
        model_dir, source = base_model_dir(args.base_dir, manifest), {'base_manifest_sha256': args.model_manifest_sha256}
    elif args.checkpoint:
        if not args.checkpoint_manifest_sha256:
            raise Refused('a checkpoint is read by its manifest\'s SHA-256')
        model_dir, _ = checkpoint_model_dir(args.checkpoint, args.checkpoint_manifest_sha256)
        source = {'checkpoint_manifest_sha256': args.checkpoint_manifest_sha256}
    else:
        raise Refused('a reading reads --base-dir or --checkpoint')
    if not torch.cuda.is_available():
        raise Refused('no accelerator card is visible; the study reads on the card only')
    set_determinism()
    model = load_reading_model(model_dir, args.family)
    rows = model.get_input_embeddings().num_embeddings
    if tok.eos_id >= rows:
        raise Refused('the end-of-sequence identifier lies beyond the model\'s embeddings')
    t_read = time.monotonic()
    answers = read_items(model, tok, [body for _ident, body in items], settings)
    read_seconds = time.monotonic() - t_read
    out_rows = []
    for pos, ((ident, _body), ans) in enumerate(zip(items, answers)):
        row = {'position': pos, 'identifier': ident}
        row.update(ans)
        out_rows.append(row)
    answers_sha = write_jsonl_atomic(os.path.join(args.record_dir, 'answers.jsonl'), out_rows)
    tokens = sum(a['count'] for a in answers)
    reading = {
        'schema': 'u87-reading/1', 'version': READ_VERSION, 'label': args.label, 'family': args.family,
        'field': args.field, 'items_sha256': args.items_sha256, 'items': len(items), 'cap': args.cap,
        'decoding': settings.as_dict(), 'implementation': IMPLEMENTATION, 'fingerprint': settings.fingerprint(),
        'model': source, 'model_manifest_sha256': args.model_manifest_sha256, 'tokeniser_sha256': tok.sha256,
        'special_token_ids': tok.special, 'end_of_sequence_id': tok.eos_id,
        'answers_sha256': answers_sha, 'generated_tokens': tokens,
        'finish': {w: sum(1 for a in answers if a['finish reason'] == w) for w in FINISH_WORDS},
        'cut_off_by_rung': cut_by_rung(answers) if args.field == 'specification' and len(answers) == 648 else None,
        'started_utc': started, 'ended_utc': utc(), 'wall_seconds': round(time.monotonic() - t0, 3),
        'decode_seconds': round(read_seconds, 3), 'peak_memory_bytes': torch.cuda.max_memory_allocated(),
        'code_sha256': code_hashes(['u87_read.py', 'u87_sealed.py', 'u87_manifest_check.py', 'u87_env_install.py']),
        'versions': versions(), 'environment': environment,
    }
    write_json_atomic(os.path.join(args.record_dir, 'READING.json'), reading)
    write_json_atomic(os.path.join(args.record_dir, 'COUNTS.json'), counts_doc('reading', tokens))
    return EXIT_OK


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Unit 87 reading: greedy decoding to the record\'s answer form')
    sub = parser.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('read')
    r.add_argument('--family', required=True, choices=FAMILIES)
    r.add_argument('--items', required=True)
    r.add_argument('--items-sha256', required=True)
    r.add_argument('--field', required=True, choices=FIELDS)
    r.add_argument('--cap', required=True, type=int, choices=CAPS)
    r.add_argument('--label', required=True)
    r.add_argument('--model-manifest', required=True)
    r.add_argument('--model-manifest-sha256', required=True)
    r.add_argument('--tokeniser-dir', required=True)
    r.add_argument('--record-dir', required=True)
    r.add_argument('--base-dir')
    r.add_argument('--checkpoint')
    r.add_argument('--checkpoint-manifest-sha256')
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    os.makedirs(args.record_dir, exist_ok=True)
    try:
        return read_job(args)
    except (Refused, SealedRefusal) as e:
        print(f'refused: {e}', file=sys.stderr)
        return EXIT_REFUSED
    except Exception as e:  # noqa: BLE001
        print(f'failed: {type(e).__name__}: {str(e)[:300]}', file=sys.stderr)
        return EXIT_ERROR


if __name__ == '__main__':
    sys.exit(main())
