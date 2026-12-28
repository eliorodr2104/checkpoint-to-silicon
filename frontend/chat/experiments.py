"""Discover decoder experiments and build a compatible environment for serve."""

import json
from pathlib import Path
import re
import tempfile


GIB = 1 << 30
MEMORY_VALUE = re.compile(r'\s*(\+?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?)([kKmMgG](?:i?B)?)?')
SWITCHES = {'borrow': 'MODEL_EXPERT_BORROW', 'scheduler': 'MODEL_EXPERT_SCHEDULER',
            'ple': 'MODEL_PLE_PREFETCH'}
DFLASH_DEPTHS = '2', '7'  # fixed depth, and the ceiling for the adaptive and confidence controllers


def memory_bytes(value):
    match = MEMORY_VALUE.fullmatch(value)
    if not match:
        raise ValueError('MODEL_MEMORY must be a number in KiB, MiB or GiB. Bare numbers are GiB.')
    amount, suffix = match.groups()
    unit = {'K': 1 << 10, 'M': 1 << 20, 'G': GIB}[suffix[0].upper() if suffix else 'G']
    raw = float(amount) * unit
    if not 1 <= raw < 1 << 64:
        raise ValueError('MODEL_MEMORY is outside the native size range.')
    return int(raw)


def _config_json(folder, binary):
    candidates = [binary.with_name(binary.name + '.config.json'), folder / 'config.json']
    if folder.name == 'chat-metadata':
        candidates.append(folder.parent / 'config.json')
    for path in candidates:
        try:
            if path.is_file() and path.stat().st_size <= 16 * 1024 * 1024:
                data = json.loads(path.read_text())
                if isinstance(data, dict):
                    return data
        except (OSError, UnicodeError, ValueError):
            continue
    return None


def _legacy_compact_kv_bytes(folder, binary, info, context):
    """Fallback compact KV5 estimate from config.json for binaries compiled before runtime info exposed KV layout."""
    config = _config_json(folder, binary)
    if not config:
        return None
    text = config if 'hidden_size' in config else config.get('text_config', config)
    if not isinstance(text, dict):
        return None
    heads = text.get('num_attention_heads')
    kv_heads = text.get('num_key_value_heads') or heads
    head_dim = text.get('head_dim')
    if head_dim is None and type(text.get('hidden_size')) is int and type(heads) is int and heads > 0 and text['hidden_size'] % heads == 0:
        head_dim = text['hidden_size'] // heads
    layer_types = text.get('layer_types')
    kv_layers = (sum(1 for kind in layer_types if kind in ('full_attention', 'hybrid'))
                 if isinstance(layer_types, list) and layer_types else (info.get('layers') or text.get('num_hidden_layers')))
    if not all(type(v) is int and v > 0 for v in (kv_heads, head_dim, kv_layers)):
        return None
    groups = (context + 127) // 128
    return kv_layers * kv_heads * (2 * 128 * head_dim * 2 + groups * (128 * 2 * head_dim + (head_dim + 128) * 4))


def compact_kv_bytes(folder, binary, info, context):
    """Return compact KV5 RAM bytes for `context` from runtime info, falling back to config metadata for old binaries."""
    if type(context) is not int or context <= 0 or not isinstance(info, dict):
        return None
    fixed = info.get('compact_kv_fixed_bytes')
    group = info.get('compact_kv_group_bytes')
    group_tokens = info.get('compact_kv_group_tokens', 128)
    if (type(fixed) is int and fixed >= 0
            and type(group) is int and group > 0
            and type(group_tokens) is int and group_tokens > 0):
        return fixed + ((context + group_tokens - 1) // group_tokens) * group
    return _legacy_compact_kv_bytes(folder, binary, info, context)


def model_bytes(info):
    """The weights a decoder always holds in RAM, and its experts in a file of their own (0 for a dense model)."""
    return tuple(size if type(size := info.get(key)) is int and size > 0 else 0
                 for key in ('weights_bytes', 'expert_file_bytes'))


def draft_assets(binary, folder, requested):
    candidates = [Path(requested)] if requested else [binary.parent / 'dspark']
    if not requested and folder.resolve().name == 'chat-metadata':
        candidates.append(folder.resolve().parent / 'dspark')
    return next((str(path.resolve()) for path in candidates
                 if all((path / name).is_file() for name in ('config.json', 'mtp.safetensors', 'model.safetensors'))), None)


def thread_count(binary, env):
    """Per-launch thread count: C2SI_CHAT_THREADS, else the one-line BINARY.chat-threads file, else None (runtime default)."""
    value = env.get('C2SI_CHAT_THREADS')
    if value is None:
        try:
            value = binary.with_name(binary.name + '.chat-threads').read_text('ascii')[:16].strip()
        except (OSError, UnicodeError):
            return None
    return int(value) if value.isascii() and value.isdecimal() and int(value) > 0 else None


class DecoderSettings:
    def __init__(self, binary, folder, info, env, *, context=None):
        self.base_env = dict(env)
        self.modes = modes = {}
        weights, experts = model_bytes(info)
        # Leave room for fixed/workspace allocations and, for MoE models, up to 1 GiB of expert residency.
        self.reserved = weights + (256 << 20) + min(experts, GIB)
        self.kv_bytes = compact_kv_bytes(  # of a full context, None when the decoder does not say
            folder, binary, info, context if type(context) is int and context > 0 else info.get('context_limit'))
        self.spill_dir = env.get('C2SI_CHAT_KV_SPILL') or env.get('MODEL_KV_SPILL')
        if env.get('C2SI_CHAT_NO_KV_SPILL') == '1':
            self.spill_dir = None
        self.forward_lookup = info.get('forward_lookup_available') is True
        self.turn_reuse = info.get('disk5_turn_reuse') is True
        self.aligned_replay = info.get('disk5_aligned_replay') is True
        self.auto_prefix = info.get('disk5_auto_prefix') is True
        self.compact_head = info.get('compact_greedy_q4') is True
        self.shortlist = info.get('draft_shortlist') is True
        self.routed = 'expert_projection_version' in info
        self.legacy_lookup_on_disk = info.get('legacy_lookup_disk5_available') is True
        self.lookup_formats = info.get('forward_lookup_kv_formats', 1)
        self.lookup_on_disk = info.get('forward_lookup_disk5_available') is True
        self.sme = info.get('sme') is True
        self.sme_tokens = info.get('sme_tokens', 32) if self.sme else 0
        if type(self.sme_tokens) is not int:
            self.sme_tokens = 0
        self.gpu_hybrid = info.get('gpu_hybrid') is True
        self.yarn_limit = info.get('yarn_original', 0)
        if type(self.yarn_limit) is not int or env.get('MODEL_YARN', env.get('QWEN_YARN')) == '0':
            self.yarn_limit = 0
        self.dspark = draft_assets(binary, folder, env.get('MODEL_MTP_DIR')) if info.get('dspark') is True else None
        self.notices = []
        self.no_prefetch_budget = None
        if info.get('expert_schedule_available') is True:
            try:
                profile = binary.with_name(binary.name + '.chat-no-prefetch')
                with profile.open('rb') as stream:
                    self.no_prefetch_budget = stream.read(32).decode('ascii').strip()
            except (OSError, UnicodeError):
                pass
        threads = thread_count(binary, env)
        if threads:
            self.base_env['MODEL_THREADS'] = str(threads)

        if info.get('qsa_available') is True:
            enabled = env.get('C2SI_CHAT_QSA') == '1' or env.get('MODEL_QSA', env.get('QWEN_QSA')) == '1'
            modes['qsa'] = ('on' if enabled else 'off'), ('off', 'on')
        elif info.get('qsa') is True:
            modes['qsa'] = 'fixed-on', ()
        elif env.get('C2SI_CHAT_QSA') == '1' or env.get('MODEL_QSA') == '1':
            self.notices.append('This decoder has no QSA index. Attention uses its native path.')

        spill = info.get('kv_spill_available') is True and info.get('kv_spill_format') == 5
        if self.spill_dir and not spill:
            self.notices.append('This decoder keeps context in RAM. Disk KV requires a decoder linked with compact spill.')
        mask = info.get('kv_formats', 0)
        no_spill = env.get('C2SI_CHAT_NO_KV_SPILL') == '1'
        dflash_env = (spill and self.forward_lookup and self.lookup_on_disk and self.aligned_replay
                      and self.turn_reuse and info.get('disk5_dflash_replay') is True
                      and 'MODEL_KV' not in env and not no_spill
                      and env.get('MODEL_DRAFT') in DFLASH_DEPTHS
                      and env.get('MODEL_DFLASH', env.get('QWEN_DFLASH')) == '1')
        room = self.kv_room(env)
        exceeds_ram = ('MODEL_KV' not in env and not no_spill
                       and None not in (room, self.kv_bytes) and self.kv_bytes > room)
        # An external draft head verifies against KV0 only (mtp.c); MODEL_DRAFT=0 turns it off.
        external = env.get('MODEL_DRAFT') != '0' and bool(env.get('MODEL_MTP_DIR') or env.get('QWEN_MTP_DIR'))
        # A forward-only decoder (disk5_turn_reuse) resumes a chat only from a disk5 checkpoint: in RAM every turn starts over.
        resume = self.turn_reuse and 'MODEL_KV' not in env and not no_spill and not external
        # Prefer RAM KV5 while context fits in memory; use disk5 only when exceeding budget or explicitly requested.
        use_disk = spill and (bool(self.spill_dir) or dflash_env or exceeds_ram or resume)
        if type(mask) is int and mask > 0:
            formats = tuple(f'kv{i}' for i in range(6) if mask & (1 << i))
            configured = env.get('MODEL_KV')
            preferred = (5 if (spill or info.get('kv') == 5) and 'kv5' in formats and not external
                         else 0 if (external or f"kv{info.get('kv', 0)}" not in formats) and 'kv0' in formats
                         else info.get('kv', 0))
            current = ('disk5' if use_disk and ('kv5' in formats or self.spill_dir)
                       else f'kv{configured if configured is not None else preferred}')
            options = formats + (('disk5',) if spill and 'kv5' in formats else ())
            if current not in options:
                raise ValueError(f'Unsupported KV format for this decoder: {current}')
            modes['kv'] = current, options
        elif use_disk:
            # Some shipped runtimes report spill support without publishing a full format mask.
            modes['kv'] = 'disk5', ()

        # Older deployed Inkling AOT reports the compiled scheduler and external expert sidecar.
        legacy_borrow = info.get('expert_schedule_available') is True and info.get('dspark') is True and (
            type(info.get('expert_file_bytes')) is int and info['expert_file_bytes'] > 0)
        for key, available in (('borrow', info.get('expert_borrow_available', legacy_borrow)),
                               ('scheduler', info.get('expert_schedule_available')),
                               ('ple', info.get('ple_prefetch_available'))):
            if available is True:
                modes[key] = ('on' if env.get(SWITCHES[key]) == '1' else 'off'), ('off', 'on')

        if self.forward_lookup or self.legacy_lookup_on_disk or info.get('dspark') is True:
            options = ('off', 'lookup2') + (('dspark2',) if self.dspark else ())
            if (spill and self.forward_lookup and self.lookup_on_disk and self.aligned_replay
                    and self.turn_reuse and info.get('disk5_dflash_replay') is True):
                options += ('dflash2',)
            if not self.forward_lookup:
                options = ('default',) + options
            configured = env.get('MODEL_DRAFT')
            # Preserve a deliberate shell override, including nonstandard depths.
            default = 'default' if configured or not self.forward_lookup else 'off'
            current = 'off' if configured == '0' else default
            dflash_flag = env.get('MODEL_DFLASH', env.get('QWEN_DFLASH'))
            effective_context = context if type(context) is int and context > 0 else info.get('context_limit')
            if ('dflash2' in options and info.get('dflash') is True and use_disk
                    and configured is None and dflash_flag != '0'
                    and not (self.yarn_limit > 0 and type(effective_context) is int
                             and effective_context > self.yarn_limit)):
                current = 'dflash2'
            elif ('dflash2' in options and configured in DFLASH_DEPTHS and use_disk
                    and dflash_flag == '1'):
                current = 'dflash2'
            if current not in options:
                options = ('default',) + options
            modes['draft'] = current, options

    def kv_room(self, env):
        """The bytes MODEL_MEMORY leaves for the KV cache, or None without a budget."""
        try:
            return memory_bytes(env.get('MODEL_MEMORY') or env.get('QWEN_MEMORY') or '') - self.reserved
        except ValueError:
            return None

    def hot_kv(self, env):
        """MODEL_KV_SPILL_RAM for a context that can outgrow the decoder's own limit of 1 GiB or the budget, else None.

        KV on the SSD is read again for every token, so the hot part gets what the budget leaves. A quarter stays free:
        the decoder ends when workspace and KV together pass MODEL_MEMORY."""
        room = self.kv_room(env)
        hot = max(room * 3 // 4, 256 << 20) if room is not None else GIB
        return f'{hot >> 20}M' if self.kv_bytes and self.kv_bytes > min(hot, GIB) else None

    def dflash_auto(self):
        """MODEL_DFLASH_AUTO is a depth controller of its own: the runtime refuses it next to DRAFT_ADAPT or DFLASH_CONF."""
        return self.base_env.get('MODEL_DFLASH_AUTO', '0') != '0'

    def dflash_depth(self):
        """The shell's DFlash depth, else 7 under the controllers. Without them every step would verify all 7: slower than none."""
        depth = self.base_env.get('MODEL_DRAFT', '')
        if self.base_env.get('MODEL_DFLASH', self.base_env.get('QWEN_DFLASH')) == '1' and re.fullmatch('[1-7]', depth):
            return depth
        return DFLASH_DEPTHS[0 if self.dflash_auto() else 1]

    def lookup_storage(self, kv):
        if kv == 'disk5':
            return self.lookup_on_disk if self.forward_lookup else self.legacy_lookup_on_disk
        if not self.forward_lookup:
            return True
        return type(self.lookup_formats) is int and bool(self.lookup_formats & (1 << int(kv.removeprefix('kv'))))

    def check_context(self, context, modes=None):
        selected = self.modes if modes is None else modes
        if (self.forward_lookup and selected.get('draft', (None,))[0] in ('lookup2', 'dflash2')
                and self.yarn_limit > 0 and context > self.yarn_limit):
            raise ValueError(f'Forward-only drafts cannot use dynamic YaRN. Set /context {self.yarn_limit} or turn drafts off.')

    def environment(self, changes=None, *, memory=None):
        modes = self.modes if changes is None else changes
        env = self.base_env.copy()
        if memory is not None:
            env['MODEL_MEMORY'] = memory
        active = {key: value for key, (value, _) in modes.items()}
        kv, draft = active.get('kv', 'kv0'), active.get('draft')
        disk = kv == 'disk5'
        if draft == 'dflash2' and not disk:
            raise ValueError('Select disk5 before enabling DFlash with prefix reuse.')
        if draft == 'dspark2' and kv != 'kv0':
            raise ValueError('DSpark needs KV0 in RAM. Select KV0 before enabling it, or turn drafts off to change KV storage.')
        if draft == 'lookup2' and not self.lookup_storage(kv):
            choices = ', '.join(mode for mode in modes.get('kv', ('', ()))[1] if self.lookup_storage(mode))
            hint = f'Choose {choices} in KV cache, or turn drafts off.' if choices else 'Turn drafts off.'
            raise ValueError(f'Prompt lookup cannot use {kv}. {hint}')
        if draft in ('lookup2', 'dflash2') and self.forward_lookup and active.get('ple') == 'on':
            raise ValueError('Turn off PLE read-ahead before using forward-only drafts.')

        if 'qsa' in active and active['qsa'] != 'fixed-on':
            env['MODEL_QSA'] = '1' if active['qsa'] == 'on' else '0'
        elif 'qsa' not in active:
            env.pop('MODEL_QSA', None)
            env.pop('QWEN_QSA', None)

        for key in ('MODEL_KV_SPILL', 'QWEN_KV_SPILL', 'MODEL_KV_SPILL_RAM', 'QWEN_KV_SPILL_RAM'):
            env.pop(key, None)
        if 'kv' in active:
            env['MODEL_KV'] = '5' if disk else kv.removeprefix('kv')
        if self.compact_head and draft in (None, 'off', 'dflash2'):
            env.setdefault('MODEL_HEAD_GREEDY', '1')
        if disk:
            if self.routed and self.lookup_on_disk:
                env.setdefault('MODEL_EXPERT_READY', '1')
            default = 'aligned' if self.aligned_replay else '0'
            reuse = self.base_env.get('MODEL_REUSE', self.base_env.get('QWEN_REUSE', default))
            if draft == 'dflash2':
                reuse = 'aligned' if reuse == 'aligned' else '0'
            elif not self.turn_reuse or draft not in (None, 'off') or reuse not in ('aligned', 'turn'):
                reuse = '0'
            if reuse == 'aligned' and (self.auto_prefix or draft == 'dflash2'):
                env.setdefault('MODEL_ALIGNED_PREFIX', 'auto')
            env.update(MODEL_KV_SPILL=self.spill_dir or tempfile.gettempdir(), MODEL_REUSE=reuse)
            chosen = {key: self.base_env[key] for key in ('MODEL_KV_SPILL_RAM', 'QWEN_KV_SPILL_RAM') if key in self.base_env}
            if not chosen and (hot := self.hot_kv(env)):
                chosen = {'MODEL_KV_SPILL_RAM': hot}
            env.update(chosen)

        for key, variable in SWITCHES.items():
            if key in active:
                env[variable] = '1' if active[key] == 'on' else '0'
            else:
                env.pop(variable, None)
        if active.get('borrow') == 'on':
            env['MODEL_LOCK'] = '0'
        if active.get('scheduler') == 'on':
            if env.get('MODEL_PREFETCH', env.get('QWEN_PREFETCH')) in (None, '', '0'):
                env['MODEL_PREFETCH'] = '1'

        if draft in ('off', 'lookup2', 'dspark2', 'dflash2'):
            env['MODEL_DRAFT'] = '0' if draft == 'off' else '2'
            if draft == 'dflash2':
                env['MODEL_DRAFT'] = self.dflash_depth()
                env['MODEL_DFLASH'] = '1'
                for key in ('DFLASH_FAST', 'DFLASH_KV16', 'DRAFT_REPAIR', 'VERIFY_SHARE'):
                    env.setdefault('MODEL_' + key, '1')
                if not self.dflash_auto():
                    env.setdefault('MODEL_DRAFT_ADAPT', '1')
                    env.setdefault('MODEL_DFLASH_CONF', '1')
                if self.compact_head:
                    env.setdefault('MODEL_DFLASH_FUSED', '1')
                    if self.shortlist and env['MODEL_DFLASH_FUSED'] == '1':
                        env.setdefault('MODEL_DFLASH_ROWS', '16384')
                if self.routed:
                    env.setdefault('MODEL_VERIFY_FIXED', 'auto')
            else:
                env.pop('MODEL_DFLASH', None)
            env.pop('QWEN_DFLASH', None)
            env.pop('MODEL_MTP_DIR', None)
            env.pop('QWEN_MTP_DIR', None)
        if draft == 'dspark2':
            env['MODEL_MTP_DIR'] = self.dspark
        elif 'draft' not in active:
            env.pop('MODEL_MTP_DIR', None)
            env.pop('QWEN_MTP_DIR', None)
        if disk or draft in ('lookup2', 'dflash2', 'dspark2'):
            env.update(MODEL_DECODE='cpu', MODEL_SKIP='0')
        if disk:
            if draft == 'lookup2' and not self.forward_lookup:
                env['MODEL_PREFILL'] = 'neon'
            elif env.get('MODEL_PREFILL') in ('gpu', 'split') or (
                    env.get('MODEL_PREFILL') == 'hybrid' and not self.gpu_hybrid):
                # Allow auto/cpu (SME) on disk5 without forcing NEON.
                env['MODEL_PREFILL'] = 'auto'
        if draft in ('lookup2', 'dflash2') and self.forward_lookup:
            if self.sme and self.sme_tokens > 3 and self.base_env.get('MODEL_PREFILL') != 'neon':
                env['MODEL_PREFILL'] = 'cpu'
                env['MODEL_SME_DECODE'] = '0'
            else:
                env['MODEL_PREFILL'] = 'neon'
        if disk:
            if draft == 'default' and (env.get('MODEL_MTP_DIR') or env.get('QWEN_MTP_DIR')):
                raise ValueError('External draft weights require RAM KV. Choose KV0 or use --no-kv-spill.')
            # A staged draft head cannot consume compact KV, even with native draft depth zero.
            env.pop('MODEL_MTP_DIR', None)
            env.pop('QWEN_MTP_DIR', None)
        if draft in ('lookup2', 'dflash2') and (self.forward_lookup or disk):
            env['MODEL_GENERATED_Q4'] = '0'
        if draft in ('lookup2', 'dflash2') and self.forward_lookup:
            if self.yarn_limit > 0:
                # The session enforces a context at or below YaRN's first scaled position.
                env['MODEL_YARN'] = '0'
            # Indexed binaries already default to the direct scan for all widths. Keep that
            # default when it exceeds three so changing drafts leaves long-prefill arithmetic alone.
            direct = self.base_env.get('MODEL_DELTANET_DIRECT_TOKENS', '')
            if direct.isascii() and direct.isdecimal():
                env['MODEL_DELTANET_DIRECT_TOKENS'] = str(max(3, int(direct)))
            elif 'qsa' not in active:
                # A verification block is the drafts plus the anchor. The runtime cuts deeper drafts to fit.
                env['MODEL_DELTANET_DIRECT_TOKENS'] = str(int(env['MODEL_DRAFT']) + 1)
        # A local disk5 measurement only applies to its original budget and plain decode.
        if (disk and self.no_prefetch_budget and env.get('MODEL_MEMORY') == self.no_prefetch_budget
                and all(active.get(key, 'off') == 'off' for key in ('draft', 'qsa', *SWITCHES))
                and 'QWEN_PREFETCH' not in env):
            env.setdefault('MODEL_PREFETCH', '0')
        if active.get('borrow') == 'on' or active.get('scheduler') == 'on':
            env['MODEL_SKIP'] = '0'
        return env

    def select(self, key, value):
        current, options = self.modes.get(key, (None, ()))
        if current == value:
            return self.modes
        if value not in options:
            raise ValueError(f'This decoder cannot select {key} {value}.')
        return self.modes | {key: (value, options)}
