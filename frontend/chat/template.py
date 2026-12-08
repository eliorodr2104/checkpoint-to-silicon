"""Render the checkpoint's chat messages for the chat CLI and replay."""

import json
import re


def template(folder, effort=None):
    return template_files(folder / 'tokenizer_config.json', folder / 'chat_template.jinja', effort)


def template_files(config_path, template_path, effort=None):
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
    # Transformers' {% generation %} only marks assistant text for training masks; the text inside stays.
    source = re.sub(r'{%-?\s*(end)?generation\s*-?%}', '', config['chat_template'])
    compiled = env.from_string(source)
    return lambda messages: compiled.render(messages=messages, add_generation_prompt=True, tools=None, reasoning_effort=effort, **values)
