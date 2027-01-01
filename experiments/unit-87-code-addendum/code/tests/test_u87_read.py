#!/usr/bin/env python3
"""Tests of u87_read (pass H). The torch-free parts run anywhere (standard library only): the decoding settings
object, the prompt layout, the finish fields, the answer form, special-token stripping and the union of special
tokens, the tokeniser's verification, the items and the counts. The decoding engine's tests need torch and
transformers and are skipped where they are absent (this Mac); pass O runs them inside the pinned image, on tiny
randomly initialised models built from configurations (no weights downloaded)."""
import hashlib
import importlib.util
import json
import os
import shutil
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
sys.path.insert(0, CODE)

import u87_read as ur  # noqa: E402

HAVE_TORCH = importlib.util.find_spec('torch') is not None and importlib.util.find_spec('transformers') is not None
TORCH_SKIP = 'torch and transformers are not installed here; pass O runs this inside the pinned image'
PINNED = os.path.join(CODE, '..', 'scratch', 'u87-pass-b', 'check')


def read_bytes(path):
    with open(path, 'rb') as f:
        return f.read()


def read_json(path):
    return json.loads(read_bytes(path).decode('utf-8'))


def write(folder, name, data):
    path = os.path.join(folder, name)
    with open(path, 'wb') as f:
        f.write(data)
    return hashlib.sha256(data).hexdigest(), len(data)


def made_up_tokeniser(folder, family='llama', eos=(5, '<eos>'), bos=(4, '<bos>'), extra_special=()):
    """A made-up tokeniser folder and its manifest (the shape of pass B's u87-model-manifest/1)."""
    added = [{'id': 0, 'content': '<pad>', 'special': True}, {'id': bos[0], 'content': bos[1], 'special': True},
             {'id': eos[0], 'content': eos[1], 'special': True}, {'id': 9, 'content': '<plain>', 'special': False}]
    added += [{'id': i, 'content': c, 'special': True} for i, c in extra_special]
    tj = {'added_tokens': added, 'model': {'type': 'BPE', 'vocab': {'a': 10, 'b': 11, '<img>': 12}}}
    tc = {'bos_token': bos[1], 'eos_token': eos[1], 'image_token': '<img>',
          'added_tokens_decoder': {str(a['id']): {'content': a['content'], 'special': a['special']} for a in added}}
    sm = {'bos_token': {'content': bos[1]}, 'eos_token': {'content': eos[1]}}
    files = {}
    for name, doc in (('tokenizer.json', tj), ('tokenizer_config.json', tc), ('special_tokens_map.json', sm)):
        sha, size = write(folder, name, json.dumps(doc).encode('utf-8'))
        files[name] = {'sha256': sha, 'size': size}
    wsha, wsize = write(folder, 'model.safetensors', b'not weights')
    files['model.safetensors'] = {'sha256': wsha, 'size': wsize}
    names = ['special_tokens_map.json', 'tokenizer.json', 'tokenizer_config.json']
    listing = ''.join('%s  %s\n' % (files[n]['sha256'], n) for n in sorted(names))
    manifest = {'schema': 'u87-model-manifest/1', 'family': family, 'repo': 'owner/name', 'revision': 'a' * 40,
                'files': files, 'weights': {'file': 'model.safetensors', 'sha256': wsha, 'size': wsize},
                'tokeniser': {'files': names, 'sha256': hashlib.sha256(listing.encode('utf-8')).hexdigest(),
                              'end_of_sequence': {'id': eos[0], 'token': eos[1]},
                              'beginning': {'id': bos[0], 'token': bos[1]}}}
    return manifest


def proto_varint(n):
    out = b''
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out += bytes([b | 0x80])
        else:
            return out + bytes([b])


def proto_piece(piece, kind=None):
    body = b'\x0a' + proto_varint(len(piece)) + piece.encode('utf-8') + b'\x15\x00\x00\x00\x00'
    if kind is not None:
        body += b'\x18' + proto_varint(kind)
    return b'\x0a' + proto_varint(len(body)) + body


class TestSettings(unittest.TestCase):

    def test_greedy_from_nothing(self):
        s = ur.DecodingSettings('gemma', 1, 512)
        d = s.as_dict()
        self.assertEqual(d['strategy'], 'greedy')
        self.assertIs(d['do_sample'], False)
        self.assertEqual(d['num_beams'], 1)
        self.assertEqual(d['stop_token_ids'], [1])          # never Gemma's published [1, 106]
        self.assertEqual(d['max_new_tokens'], 512)
        self.assertIs(d['from_generation_config_json'], False)
        for k in ('temperature', 'top_k', 'top_p', 'repetition_penalty'):
            self.assertIsNone(d[k])

    def test_refusals_and_fingerprint(self):
        for args in (('mistral', 1, 512), ('llama', -1, 512), ('llama', True, 512), ('llama', 1, 1024),
                     ('llama', 1, True)):
            with self.assertRaises(ur.Refused):
                ur.DecodingSettings(*args)
        a = ur.DecodingSettings('llama', 128001, 2048).fingerprint()
        self.assertEqual(a, ur.DecodingSettings('llama', 128001, 2048).fingerprint())
        self.assertNotEqual(a, ur.DecodingSettings('llama', 128001, 4096).fingerprint())
        self.assertNotEqual(a, ur.DecodingSettings('llama', 128000, 2048).fingerprint())
        self.assertEqual(ur.CAPS, (512, 2048, 4096))


class TestAnswerForm(unittest.TestCase):

    def test_prompt_layout(self):
        self.assertEqual(ur.prompt_text('Do X.'), 'Do X.\nAnswer:\n')
        with self.assertRaises(ur.Refused):
            ur.prompt_text(None)

    def test_finish_fields(self):
        self.assertEqual(ur.finish_fields([7, 8, 5], 5, 512), ('ended by itself', 3, True))
        self.assertEqual(ur.finish_fields([7] * 511 + [5], 5, 512), ('ended by itself', 512, True))  # at the cap
        self.assertEqual(ur.finish_fields([7] * 512, 5, 512), ('length limit', 512, False))
        self.assertEqual(ur.finish_fields([5], 5, 512), ('ended by itself', 1, True))
        with self.assertRaises(RuntimeError):
            ur.finish_fields([7, 8], 5, 512)                  # stopped for no reason
        with self.assertRaises(RuntimeError):
            ur.finish_fields([5, 7, 5], 5, 512)               # generated past its end
        self.assertNotIn('none', [ur.finish_fields(x, 5, 4)[0] for x in ([5], [1, 2, 3, 4])])

    def test_make_answer(self):
        decode = lambda ids: ''.join(chr(96 + i) for i in ids)
        a = ur.make_answer([1, 2, 30, 3, 5], decode, [5, 30], 5, 512)
        self.assertEqual(a, {'text': 'abc', 'finish reason': 'ended by itself', 'count': 5,
                             'end-of-sequence flag': True, 'token identifiers': [1, 2, 30, 3, 5]})
        empty = ur.make_answer([30, 5], decode, [5, 30], 5, 512)
        self.assertEqual(empty['text'], '')                   # special tokens alone: an empty answer
        self.assertEqual(empty['count'], 2)
        cut = ur.make_answer([1] * 4, decode, [5], 5, 4)
        self.assertEqual((cut['finish reason'], cut['end-of-sequence flag']), ('length limit', False))
        self.assertEqual(set(a), {'text', 'finish reason', 'count', 'end-of-sequence flag', 'token identifiers'})

    def test_strip_special(self):
        self.assertEqual(ur.strip_special([1, 2, 3, 2], {2}), [1, 3])

    def test_cut_by_rung(self):
        answers = [{'finish reason': 'ended by itself'}] * 648
        answers = list(answers)
        answers[0] = {'finish reason': 'length limit'}
        answers[647] = {'finish reason': 'length limit'}
        answers[36 * 5 + 3] = {'finish reason': 'length limit'}
        got = ur.cut_by_rung(answers)
        self.assertEqual(len(got), 18)
        self.assertEqual((got[0], got[5], got[17], sum(got)), (1, 1, 1, 3))
        with self.assertRaises(ur.Refused):
            ur.cut_by_rung(answers[:-1])

    def test_reading_order(self):
        lengths = [5, 9, 5, 12, 1, 9]
        batches = ur.reading_order(lengths, 2)
        self.assertEqual(batches, [[3, 1], [5, 0], [2, 4]])
        self.assertEqual(sorted(i for b in batches for i in b), list(range(6)))

    def test_counts(self):
        self.assertEqual(ur.counts_doc('reading', 17), {'schema': 'u87-counts/1', 'kind': 'reading', 'tokens': 17})
        for bad in (('probe', 1), ('reading', -1), ('training', True), ('training', 1.0)):
            with self.assertRaises(ValueError):
                ur.counts_doc(*bad)


class TestSpecialTokens(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='u87h-')

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_union_on_made_up_files(self):
        made_up_tokeniser(self.tmp, extra_special=((7, '<turn>'),))
        files = {n: read_bytes(os.path.join(self.tmp, n))
                 for n in ('tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json')}
        # 0, 4, 5, 7 marked special; <img> (12) only named by the configuration; 9 added but not special
        self.assertEqual(ur.special_token_ids(files), [0, 4, 5, 7, 12])
        tc = json.loads(files['tokenizer_config.json'])
        tc['additional_special_tokens'] = ['<nowhere>']
        files['tokenizer_config.json'] = json.dumps(tc).encode('utf-8')
        with self.assertRaises(ur.Refused):
            ur.special_token_ids(files)

    def test_sentencepiece_reader(self):
        model = (proto_piece('<pad>', 3) + proto_piece('<eos>', 3) + proto_piece('<bos>', 3) + proto_piece('<unk>', 2)
                 + proto_piece('a') + proto_piece('<user>', 4) + b'\x12\x02\x08\x01')
        self.assertEqual(ur.sentencepiece_special(model), [0, 1, 2, 3])
        with self.assertRaises(ur.Refused):
            ur.sentencepiece_special(b'\x0a\x05ab')

    def test_union_on_the_pinned_files(self):
        """E1331 (4) on the pinned bytes pass B verified (its scratch copies, equal to the official files)."""
        if not os.path.isdir(PINNED):
            self.skipTest('pass B\'s verified copies are not in this checkout')
        for family, want in (('llama', list(range(128000, 128256))),
                             ('gemma', [0, 1, 2, 3, 105, 106, 255999, 256000, 262144])):
            manifest = read_json(os.path.join(CODE, 'u87_manifest_%s.json' % family))
            files = {}
            for n in manifest['tokeniser']['files']:
                data = read_bytes(os.path.join(PINNED, family, n))
                self.assertEqual(hashlib.sha256(data).hexdigest(), manifest['files'][n]['sha256'])
                files[n] = data
            got = ur.special_token_ids(files)
            self.assertEqual(got, want, family)
            self.assertIn(manifest['tokeniser']['end_of_sequence']['id'], got)
            self.assertTrue(set(manifest['tokeniser']['marked_special_in_tokenizer_json']) <= set(got))
            if 'tokenizer.model' in files:
                self.assertEqual(ur.sentencepiece_special(files['tokenizer.model']), [0, 1, 2, 3])

    def test_tokeniser_verification(self):
        manifest = made_up_tokeniser(self.tmp)
        tok = ur.Tokeniser(self.tmp, manifest, 'llama')
        self.assertEqual((tok.eos_id, tok.bos_id), (5, 4))
        self.assertEqual(tok.special, [0, 4, 5, 12])
        with self.assertRaises(ur.Refused):
            ur.Tokeniser(self.tmp, manifest, 'gemma')
        bad = json.loads(json.dumps(manifest))
        bad['tokeniser']['sha256'] = '0' * 64
        with self.assertRaises(ur.Refused):
            ur.Tokeniser(self.tmp, bad, 'llama')
        with open(os.path.join(self.tmp, 'tokenizer.json'), 'ab') as f:
            f.write(b' ')
        with self.assertRaises(ur.SealedRefusal):
            ur.Tokeniser(self.tmp, manifest, 'llama')

    def test_eos_must_be_special(self):
        manifest = made_up_tokeniser(self.tmp)
        manifest['tokeniser']['end_of_sequence'] = {'id': 9, 'token': '<plain>'}
        with self.assertRaises(ur.Refused):
            ur.Tokeniser(self.tmp, manifest, 'llama')

    def test_manifest_loader(self):
        manifest = made_up_tokeniser(self.tmp)
        data = json.dumps(manifest).encode('utf-8')
        path = os.path.join(self.tmp, 'm.json')
        with open(path, 'wb') as f:
            f.write(data)
        self.assertEqual(ur.load_model_manifest(path, hashlib.sha256(data).hexdigest())['family'], 'llama')
        with self.assertRaises(ur.Refused):
            ur.load_model_manifest(path, '0' * 64)


class TestItems(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='u87h-')

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def _file(self, rows):
        data = ''.join(json.dumps(r) + '\n' for r in rows).encode('utf-8')
        sha, _ = write(self.tmp, 'items.jsonl', data)
        return os.path.join(self.tmp, 'items.jsonl'), sha

    def test_fields(self):
        path, sha = self._file([{'identifier': 'i1', 'text': 'A'}, {'task': 0, 'specification': 'S', 'text': 'T'}])
        self.assertEqual(ur.load_items(path, sha, 'text'), [('i1', 'A'), (0, 'T')])
        with self.assertRaises(ur.Refused):
            ur.load_items(path, sha, 'specification')      # the first has none: never guessed
        with self.assertRaises(ur.Refused):
            ur.load_items(path, sha, 'body')
        with self.assertRaises(ur.SealedRefusal):
            ur.load_items(path, '0' * 64, 'text')

    def test_parser(self):
        p = ur.build_parser()
        base = ['read', '--family', 'llama', '--items', 'x', '--items-sha256', 'h', '--field', 'text', '--label',
                'run1|llama|block01|external|ip|battery', '--model-manifest', 'm', '--model-manifest-sha256', 'h',
                '--tokeniser-dir', 'd', '--record-dir', 'r']
        self.assertEqual(p.parse_args(base + ['--cap', '512']).cap, 512)
        with self.assertRaises(SystemExit):
            p.parse_args(base + ['--cap', '1000'])
        self.assertTrue(ur.LABEL.match('run1|llama|block01|external|ip|battery'))


class TestText(unittest.TestCase):

    def test_no_en_or_em_dash(self):
        for path in (os.path.join(CODE, 'u87_read.py'), os.path.abspath(__file__)):
            text = read_bytes(path).decode('utf-8')
            self.assertNotIn(chr(0x2013), text)
            self.assertNotIn(chr(0x2014), text)


# ------------------------------------------------------------------------------------------- the engine (torch)

def tiny_models():
    """Tiny randomly initialised models of both architectures, from configurations (no weights downloaded)."""
    import torch
    from transformers import AutoModelForCausalLM, Gemma3TextConfig, LlamaConfig
    torch.manual_seed(1234)
    llama = AutoModelForCausalLM.from_config(
        LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                    num_key_value_heads=2, max_position_embeddings=4096, tie_word_embeddings=True),
        attn_implementation='sdpa')
    gemma = AutoModelForCausalLM.from_config(
        Gemma3TextConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=2, num_key_value_heads=1, head_dim=16, sliding_window=4,
                         layer_types=['sliding_attention', 'full_attention'], max_position_embeddings=4096),
        attn_implementation='eager')
    for m in (llama, gemma):
        m.float().eval()
    return {'llama': llama, 'gemma': gemma}


@unittest.skipUnless(HAVE_TORCH, TORCH_SKIP)
class TestEngine(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.models = tiny_models()
        cls.prompts = [[4, 10, 11, 12], [4, 13], [4, 20, 21, 22, 23, 24, 25], [4, 30, 31]]

    def test_batched_equals_one_by_one(self):
        for fam, model in self.models.items():
            s = ur.DecodingSettings(fam, 63, 512)
            batched = ur.greedy_batch(model, self.prompts, s, device='cpu', autocast=False)
            for p, b in zip(self.prompts, batched):
                self.assertEqual(ur.greedy_batch(model, [p], s, device='cpu', autocast=False)[0], b, fam)

    def test_stops_only_at_the_one_end_of_sequence_identifier(self):
        for fam, model in self.models.items():
            long = ur.greedy_batch(model, [self.prompts[0]], ur.DecodingSettings(fam, 63, 512), device='cpu',
                                   autocast=False)[0]
            if len(set(long[:20])) < 2:
                self.skipTest('the tiny model repeats one token; no distinct identifier to stop on')
            eos = next(t for t in long[1:20] if t != long[0])
            first = long.index(eos)
            got = ur.greedy_batch(model, [self.prompts[0]], ur.DecodingSettings(fam, eos, 512), device='cpu',
                                  autocast=False)[0]
            self.assertEqual(got, long[:first + 1], fam)
            self.assertEqual(ur.finish_fields(got, eos, 512)[0], 'ended by itself')
            self.assertEqual(len(ur.greedy_batch(model, [self.prompts[1]], ur.DecodingSettings(fam, 63, 512),
                                                 device='cpu', autocast=False)[0]), 512)

    def test_answers_and_greedy_against_a_full_recompute(self):
        import torch
        for fam, model in self.models.items():
            s = ur.DecodingSettings(fam, 63, 512)
            got = ur.greedy_batch(model, [self.prompts[2]], s, device='cpu', autocast=False)[0][:12]
            seq = list(self.prompts[2])
            want = []
            with torch.no_grad():
                for _ in range(12):
                    nxt = int(model(input_ids=torch.tensor([seq])).logits[0, -1].float().argmax())
                    want.append(nxt)
                    seq.append(nxt)
            self.assertEqual(got, want, fam)

    def test_autocast_runs(self):
        for fam, model in self.models.items():
            out = ur.greedy_batch(model, self.prompts[:2], ur.DecodingSettings(fam, 63, 512), device='cpu',
                                  autocast=True)
            self.assertEqual(len(out), 2)


if __name__ == '__main__':
    unittest.main()
