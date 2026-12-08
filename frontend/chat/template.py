"""Render the checkpoint's chat messages for the chat CLI and replay."""

import json
import re
from uuid import uuid4


def template(folder, effort=None):
    return template_files(folder / 'tokenizer_config.json', folder / 'chat_template.jinja', effort)


def template_files(config_path, template_path, effort=None, *, tools=None):
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    config = json.loads(config_path.read_text())
    if not isinstance(config.get('chat_template'), str) and template_path.is_file():
        config['chat_template'] = template_path.read_text()
    if not isinstance(config.get('chat_template'), str):
        raise ValueError('unsupported chat template; pass --raw for plain prompts')
    values = {key: config.get(key, '') for key in ('bos_token', 'eos_token')}
    values = {key: token.get('content', '') if isinstance(token, dict) else token for key, token in values.items()}
    # Lenient undefined values, as in Transformers: templates probe optional keys such as tool_calls.
    env = ImmutableSandboxedEnvironment(keep_trailing_newline=True,
                                        trim_blocks=True, lstrip_blocks=True)
    if tools is not None:
        # The Inkling template uses Transformers' tojson filter, which accepts sort_keys and separators.
        def compact_json(value, **options):
            return json.dumps(value, **{'ensure_ascii': False, **options}).replace('<', '\\u003c')

        def invalid(message):
            raise ValueError(message)

        env.filters['tojson'] = compact_json
        env.globals['raise_exception'] = invalid
    # Transformers' {% generation %} only marks assistant text for training masks; the text inside stays.
    source = re.sub(r'{%-?\s*(end)?generation\s*-?%}', '', config['chat_template'])
    compiled = env.from_string(source)
    return lambda messages: compiled.render(messages=messages, add_generation_prompt=True, tools=tools, reasoning_effort=effort, **values)


def encode_tool_messages(render, messages, tokenizer, special_ids):
    """Render the trusted Inkling framing and tokenize message values as ordinary text."""
    prefix = f'__C2SI_TEXT_{uuid4().hex}_'
    values, converted = {}, []
    for turn in messages:
        safe = dict(turn)
        for field in ('content', 'reasoning_content'):
            value = safe.get(field)
            if isinstance(value, str) and value:
                marker = f'{prefix}{len(values)}__'
                values[marker] = value
                safe[field] = marker
        converted.append(safe)
    pieces = re.split(f'({prefix}[0-9]+__)', render(converted))
    if sorted(piece for piece in pieces if piece in values) != sorted(values):
        raise ValueError('the Inkling template changed the shape of the message text')
    ids = []
    prior = tokenizer.encode_special_tokens
    try:
        for piece in pieces:
            if not piece:
                continue
            data = piece in values
            tokenizer.encode_special_tokens = data
            encoded = tokenizer.encode(values[piece] if data else piece, add_special_tokens=False).ids
            if data and special_ids.intersection(encoded):
                raise ValueError('message text encoded a reserved control token')
            ids.extend(encoded)
    finally:
        tokenizer.encode_special_tokens = prior
    return ids
