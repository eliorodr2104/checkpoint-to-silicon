"""Discover decoder experiments and build a compatible environment for serve."""

from pathlib import Path
import tempfile


SWITCHES = {'borrow': 'MODEL_EXPERT_BORROW', 'scheduler': 'MODEL_EXPERT_SCHEDULER',
            'ple': 'MODEL_PLE_PREFETCH'}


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
    def __init__(self, binary, folder, info, env):
        self.base_env = dict(env)
        self.modes = modes = {}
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
        # Draft depth never opts out of disk KV. External MTP heads require explicit RAM KV.
        use_disk = spill and (self.spill_dir or ('MODEL_KV' not in env and env.get('C2SI_CHAT_NO_KV_SPILL') != '1'))
        if type(mask) is int and mask > 0:
            formats = tuple(f'kv{i}' for i in range(6) if mask & (1 << i))
            configured = env.get('MODEL_KV')
            preferred = 0 if info.get('kv') == 5 and 'kv0' in formats else info.get('kv', 0)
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
            if ('dflash2' in options and configured == '2' and use_disk
                    and env.get('MODEL_DFLASH', env.get('QWEN_DFLASH')) == '1'):
                current = 'dflash2'
            if current not in options:
                options = ('default',) + options
            modes['draft'] = current, options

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
        if disk:
            if self.compact_head and draft in (None, 'off', 'dflash2'):
                env.setdefault('MODEL_HEAD_GREEDY', '1')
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
            for key in ('MODEL_KV_SPILL_RAM', 'QWEN_KV_SPILL_RAM'):
                if key in self.base_env:
                    env[key] = self.base_env[key]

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
                env['MODEL_DFLASH'] = '1'
                for key in ('DFLASH_FAST', 'DFLASH_KV16', 'DRAFT_REPAIR', 'VERIFY_SHARE'):
                    env.setdefault('MODEL_' + key, '1')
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
        if disk or draft in ('lookup2', 'dspark2'):
            env.update(MODEL_PREFILL='neon', MODEL_DECODE='cpu', MODEL_SKIP='0')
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
                env['MODEL_DELTANET_DIRECT_TOKENS'] = '3'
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
