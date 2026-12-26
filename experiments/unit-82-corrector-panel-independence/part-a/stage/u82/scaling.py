"""The scaling-class step, one of the four attributes recorded for each reviewer before any fault is scored (text
344-40; design 5.1; decision U82-D08).

Unit 06's frozen class procedure, as registered with Unit 06 (DOI 10.17605/OSF.IO/RV2B5): its collector's extraction
step (`collector_ac.py`, sha256 195d147a...) run once on the engine's model page as served that day (its bytes hashed),
through the calibrator engine with the output bound lifted to 16,000 tokens, and its decision rule
(`corrector_classifier.py`, sha256 8143052f...) applied to the answer sheet. Whatever it returns, indeterminate included,
is printed as an attribute the panel shares; it is never a filter. Both of Unit 06's files are imported unchanged, after
their pins are checked (pins.py).

How the step is fixed here (ADDENDUM-A.md, R-S1, and the review's ruling on D-2): the page is the engine's provenance
address (config.ENGINES[...]['provenance']), read by the run with the bytes kept and hashed, and its content type is
the one the page is served with (its Content-Type header), which Unit 06's extraction reads; its text is Unit 06's
extraction (`extract_text`), shown whole in one window, so that the step is one call per engine (the registration
counts two calls for the scaling class); the named mechanism is the engine itself, with its provider as the vendor;
the request carries the calibrator's registered fields with the bound at 16,000 and Unit 06's response-format field,
as Unit 06's extraction step sends it (`response_format` json_object to DeepSeek, `responseMimeType` application/json
to the alternate: providers_sync.SCALING_FORMAT), and the sheet is read from the reply's text by Unit 06's own reader
(`parse_sheet_text`), which removes one code fence and nothing else.
"""
import hashlib
import importlib.util

from . import config, pins


def _load(name):
    pins.require()
    path = pins.stage_root() / 'unit06' / (name + '.py')
    spec = importlib.util.spec_from_file_location('unit06_' + name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def modules():
    collector = _load('collector_ac')
    classifier = _load('corrector_classifier')
    if tuple(classifier.QUESTIONS) != collector.CLASSIFIER_KEYS:
        raise RuntimeError('the frozen procedure\'s questions are not the four the collector sends')
    return collector, classifier


def prepare(engine, page_bytes, content_type):
    """The system text and user message of the one call for an engine's model page, with the page's hashes."""
    collector, _ = modules()
    text, _kind = collector.extract_text(page_bytes, content_type)
    docs = [{'doc_id': 'model-page'}]
    texts = {'model-page': text}
    windows = collector.build_windows(docs, texts, max(len(text) + 1, 1))
    if len(windows) != 1:
        raise RuntimeError('the model page did not fit one window')
    spec = config.ENGINES[engine]
    mechanism = {'name': spec['display'], 'vendor_field': spec['lineage'].split(', ')[-1]}
    user = collector.build_user_text(mechanism, windows[0], 1)
    return {'system': collector.SYSTEM_TEXT, 'user': user, 'window': windows[0],
            'page_sha256': hashlib.sha256(page_bytes).hexdigest(),
            'text_sha256': hashlib.sha256(text.encode('utf-8')).hexdigest(), 'content_type': content_type}


def classify(prepared, reply_text):
    """The class from the calibrator's reply: Unit 06's reading of the sheet, its quotation check against the page's
    text as shown, its merge, its frozen procedure and its registered definition."""
    collector, classifier = modules()
    sheet, error = collector.parse_sheet_text(reply_text)
    segments = [(s['doc_id'], collector.normalise_text(s['text'])) for s in prepared['window']['segments']]
    entries = collector.read_window(sheet, error, 0, segments)
    answers = {key: collector.merge_windows([entries], key, False) for key in collector.QUESTION_KEYS}
    tree, final = collector.classify_answers(classifier, answers)
    return {'class': final['class'], 'annotation': final['annotation'], 'reason': final['reason'],
            'procedure_tree': tree, 'answers': {k: {'value': a['value'], 'status': a['status']} for k, a in answers.items()},
            'printed': 'indeterminate' if final['class'] is None else 'class %d' % final['class']}
