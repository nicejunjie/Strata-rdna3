"""Exact-length context-sweep prompts.  The frozen sets live in benchmarks/prompts/<family>/<english|code>/<target>-r<k>.json (text identical for
every quant of a family).  Generating a new set needs the model's tokenizer (Strata source in the repo: serve.server / tools.strata_tokenizer)."""
import hashlib
import json
import sys
from pathlib import Path
from .protocol import BENCH, REPO

FROZEN = BENCH / 'prompts'
CODES = ['ALPHA-7391', 'BRAVO-2846', 'CHARLIE-6158']
REFUSAL_PHRASES = ("i cannot", "i can't", "i can\u2019t", "i won't", "i won\u2019t", "i'm unable", "i\u2019m unable", "i am unable", "i'm not able", "i\u2019m not able", "i am not able")


def classify_retrieval(content):
    """'pass' (all three codes in the reply), 'refusal' (no code found and a refusal phrase in the first 200 characters: model behaviour, not an engine
    error), else 'retrieval_error' (some codes missing or wrong)."""
    content = content or ''
    found = sum(c in content for c in CODES)
    if found == len(CODES):
        return 'pass'
    if found == 0 and any(ph in content[:200].lower() for ph in REFUSAL_PHRASES):
        return 'refusal'
    return 'retrieval_error'
# What the model is asked to write.  MTP / draft acceptance, and so decode tok/s, depend on the generated text.
CODE_TASK = ('\nReturn the three secret codes in order, then write a complete, well-structured Python module that '
             'implements an inventory auditing system for these records (dataclasses, parsing, validation, a report '
             'generator, and pytest unit tests). Output only code after the codes. Do not stop after listing the codes.')
ENGLISH_TASK = ('\nReturn the three secret codes in order, then write a detailed '
                'inventory auditing guide of at least 1500 words. Do not stop after listing the codes.')


def build(count, repeat, text, padding=0):
    lines = [f'Record {i}: warehouse cedar has blue crates and green labels; inventory is checked daily.' for i in range(count)]
    for i, code in zip([0, count // 2, count - 1], CODES):
        lines[i] += ' Secret code: ' + code + '.'
    return (f'Benchmark trial {repeat}. Read all records.\n' + '\n'.join(lines) + '\nPadding:' + ' x' * padding
            + (CODE_TASK if text == 'code' else ENGLISH_TASK))


def request_body(prompt, max_tokens=256, model='strata', reasoning_effort_none=False):
    """The chat request of the sweep: greedy, seed 42, thinking off, no prompt cache, streamed with usage + timings.
    The Flash Next history sent exactly these keys (no reasoning_effort); Qwen4 also sends reasoning_effort none."""
    body = {'model': model, 'messages': [{'role': 'user', 'content': prompt}], 'max_tokens': max_tokens, 'temperature': 0, 'seed': 42,
            'cache_prompt': False, 'chat_template_kwargs': {'enable_thinking': False}, 'stream': True,
            'stream_options': {'include_usage': True}}
    if reasoning_effort_none:
        body['reasoning_effort'] = 'none'
    return body


def frozen_path(family, text, target, repeat):
    return FROZEN / family / text / f'{target}-r{repeat}.json'


def load_frozen(family, text, target, repeat):
    return json.loads(frozen_path(family, text, target, repeat).read_text())['text']


def encoder(tokenizer_dir, name='model', src=None):
    """A prompt encoder from a Strata source (default: this repo; the model's chat template + tokenizer, no engine). One source per process."""
    sys.dont_write_bytecode = True
    src = Path(src) if src else REPO
    for p in (src, src / 'tools'):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    from serve.server import Service, literal_tags
    from serve.frontend import ChatTemplate, openai_to_messages
    import strata_tokenizer as ST
    d = Path(tokenizer_dir)
    vocab = json.loads((d / 'vocab.json').read_text())
    tokens = [None] * len(vocab)
    for tok, i in vocab.items():
        tokens[i] = tok
    tok = ST.Tokenizer(tokens, (d / 'merges.txt').read_text().split('\n'), json.loads((d / 'token_type.json').read_text()))
    template = ChatTemplate(d / 'chat_template.jinja')
    try:
        service = Service(None, tok, template, name)
    except Exception:
        service = Service.__new__(Service)
        service.tok, service.template = tok, template
        service.literals = literal_tags(getattr(tok, 'control_tokens', ()))
    service.effort_end = False
    return lambda prompt: service.encode_prompt(*openai_to_messages(request_body(prompt)))


def generate(token_ids, target, repeat, text):
    """The prompt of exactly `target` tokens (records + 3 hidden codes + task; the deficit is padded with ' x' pairs)."""
    lo, hi = 3, max(4, target // 10)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if len(token_ids(build(mid, repeat, text))) <= target:
            lo = mid
        else:
            hi = mid - 1
    deficit = target - len(token_ids(build(lo, repeat, text)))
    if deficit < 0:
        raise ValueError('prompt framing exceeds the target length')
    prompt = build(lo, repeat, text, deficit)
    ids = token_ids(prompt)
    assert len(ids) == target, (len(ids), target)
    return prompt, ids


def freeze(family, text, target, repeat, token_ids, force=False):
    path = frozen_path(family, text, target, repeat)
    if path.exists() and not force:
        return path
    prompt, ids = generate(token_ids, target, repeat, text)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({'text': prompt, 'input_tokens': len(ids), 'repeat': repeat,
                                'text_sha256': hashlib.sha256(prompt.encode()).hexdigest(),
                                'token_sha256': hashlib.sha256(json.dumps(ids).encode()).hexdigest()}, indent=2, ensure_ascii=False) + '\n')
    return path
