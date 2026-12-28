"""Bounded file tools for the local chat frontend, named after pi's: ls, read, edit and write. Edits and writes
wait for the user to approve the full diff."""

from collections.abc import Callable
from contextlib import contextmanager
from difflib import unified_diff
from itertools import accumulate
import os
from pathlib import Path, PurePosixPath
import re
from secrets import token_hex
import stat
from threading import Lock
from unicodedata import category


MAX_PATH_BYTES = 1024
MAX_READ_BYTES = 1024 * 1024
MAX_WRITE_BYTES = 64 * 1024
MAX_OUTPUT_BYTES = 16 * 1024
MIN_OUTPUT_BYTES = 256
MAX_LINES = 200
MAX_LIST_ENTRIES = 100
MAX_DIRECTORY_SCAN = 4096
DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
FILE_FLAGS = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK


def _schema(name, description, properties, required):
    return {'type': 'function', 'function': {
        'name': name, 'description': description,
        'parameters': {'type': 'object', 'properties': properties, 'required': required,
                       'additionalProperties': False}}}


def _arguments(args, required, optional=()):
    if not isinstance(args, dict) or not set(required) <= args.keys() <= set(required) | set(optional):
        raise ValueError('missing or unexpected tool arguments')


def _integer(value, low, high, field):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f'{field} must be an integer from {low} to {high}')
    return value


def _parts(path, allow_root=False):
    if (not isinstance(path, str) or not path or len(path) > MAX_PATH_BYTES or
            not path.isprintable() or '\\' in path or len(path.encode('utf-8')) > MAX_PATH_BYTES):
        raise ValueError('path must be a short printable relative path')
    parsed = PurePosixPath(path)
    if parsed.is_absolute() or any(p == '..' or p.casefold() == '.git' for p in parsed.parts):
        raise ValueError('path must stay inside the workspace and outside .git')
    if not parsed.parts and not allow_root:
        raise ValueError('a file path is required')
    return parsed.parts


def _inode(metadata):
    return metadata.st_dev, metadata.st_ino


def _version(metadata):
    if metadata is None:
        return None
    return (*_inode(metadata), metadata.st_size, metadata.st_mtime_ns, metadata.st_ctime_ns,
            metadata.st_mode, metadata.st_nlink, metadata.st_uid, metadata.st_gid)


def _file(parent, name, limit, missing=False):
    try:
        before = os.stat(name, dir_fd=parent, follow_symlinks=False)
    except FileNotFoundError:
        if missing:
            return None, b''
        raise
    if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
        raise ValueError('expected a regular file with no symlink or hard link')
    if before.st_size > limit:
        raise ValueError(f'file exceeds the {limit}-byte limit')
    fd = os.open(name, FILE_FLAGS, dir_fd=parent)
    with os.fdopen(fd, 'rb') as file:
        if _version(os.fstat(fd)) != _version(before):
            raise ValueError('file changed while opening it')
        raw = file.read(limit + 1)
        if len(raw) != before.st_size or _version(os.fstat(fd)) != _version(before):
            raise ValueError('file changed while reading it')
    return before, raw


def _text(raw):
    if b'\0' in raw:
        raise ValueError('expected UTF-8 text without NUL bytes')
    return raw.decode('utf-8')


def _visible(text, keep=lambda char: False):
    return ''.join(char if char in '\n\t' or char.isprintable() or keep(char) else f'\\u{{{ord(char):x}}}' for char in text)


def _part_of_text(char):
    """No-break and other spaces, and the joiners of emoji and scripts. An edit can only repeat what read has shown."""
    return char in '\u200c\u200d' or category(char) == 'Zs'


def _fitting(lines, limit):
    """How many of the lines fit together in limit UTF-8 bytes, at least one."""
    return max(1, sum(size <= limit for size in accumulate(len(line.encode('utf-8')) for line in lines)))


def _bounded(text, limit, notice):
    raw = text.encode('utf-8')
    if len(raw) <= limit:
        return text
    return raw[:limit - len(notice.encode('utf-8'))].decode('utf-8', errors='ignore') + notice


def _preview(name, previous, current, creating):
    if creating and not current:
        return f'Create empty file {name}.'
    source = '/dev/null' if creating else f'a/{name}'
    diff = unified_diff(previous.splitlines(keepends=True), current.splitlines(keepends=True),
                        fromfile=source, tofile=f'b/{name}')
    lines, size = [], 0
    for line in diff:
        if not line.endswith('\n'):
            line += '\n\\ No newline at end of file\n'
        line = _visible(line)
        size += len(line.encode('utf-8'))
        if size > MAX_OUTPUT_BYTES:
            raise ValueError('the full diff exceeds the preview limit')
        lines.append(line)
    return ''.join(lines)


class WorkspaceTools:
    """Filesystem tools for a single user-selected project directory."""

    def __init__(self, root: Path):
        self.root = Path(root).resolve(strict=True)
        if any(part.casefold() == '.git' for part in self.root.parts):
            raise ValueError('the workspace cannot be inside .git')
        initial = self.root.stat()
        if not stat.S_ISDIR(initial.st_mode):
            raise ValueError('the workspace must be a directory')
        self._root_inode = _inode(initial)
        self._write_lock = Lock()
        self.outcome = 'ok'  # of the last call: ok, error or declined
        path = {'type': 'string', 'maxLength': MAX_PATH_BYTES, 'description': 'Path relative to the project root.'}
        self.schemas = [
            _schema('ls', 'List the files and folders directly inside a project folder.', {
                'path': {**path, 'default': '.'},
                'limit': {'type': 'integer', 'minimum': 1, 'maximum': MAX_LIST_ENTRIES, 'default': MAX_LIST_ENTRIES},
            }, []),
            _schema('read', f'Read a UTF-8 project file, at most {MAX_LINES} lines at a time.', {
                'path': path,
                'offset': {'type': 'integer', 'minimum': 1, 'default': 1, 'description': 'First line, from 1.'},
                'limit': {'type': 'integer', 'minimum': 1, 'maximum': MAX_LINES, 'default': MAX_LINES,
                          'description': 'How many lines to read.'},
            }, ['path']),
            _schema('edit', 'Replace one exact, unique piece of a file. Read the file first. '
                            'The user approves the diff.', {
                'path': path,
                'oldText': {'type': 'string', 'maxLength': MAX_WRITE_BYTES,
                            'description': 'Text to find. It must occur exactly once.'},
                'newText': {'type': 'string', 'maxLength': MAX_WRITE_BYTES, 'description': 'Text to put in its place.'},
            }, ['path', 'oldText', 'newText']),
            _schema('write', 'Create a file or replace all of it. The user approves the full diff.', {
                'path': path, 'content': {'type': 'string', 'maxLength': MAX_WRITE_BYTES},
            }, ['path', 'content']),
        ]

    @contextmanager
    def _directory(self, parts):
        fd = os.open(self.root, DIR_FLAGS)
        try:
            if _inode(os.fstat(fd)) != self._root_inode:
                raise ValueError('the workspace directory changed')
            for name in parts:
                child = os.open(name, DIR_FLAGS, dir_fd=fd)
                os.close(fd)
                fd = child
            yield fd
        finally:
            os.close(fd)

    def _list(self, args, limit):
        _arguments(args, (), ('path', 'limit'))
        parts = _parts(args.get('path', '.'), allow_root=True)
        count = _integer(args.get('limit', MAX_LIST_ENTRIES), 1, MAX_LIST_ENTRIES, 'limit')
        names, truncated = [], False
        with self._directory(parts) as fd, os.scandir(fd) as entries:
            for i, entry in enumerate(entries):
                if i == MAX_DIRECTORY_SCAN:
                    truncated = True
                    break
                if entry.name.casefold() == '.git' or not entry.name.isprintable() or '\\' in entry.name:
                    continue
                if entry.is_dir(follow_symlinks=False):
                    names.append(entry.name + '/')
                elif entry.is_file(follow_symlinks=False) and entry.stat(follow_symlinks=False).st_nlink == 1:
                    names.append(entry.name)
        names.sort()
        notice = '\n[Listing truncated.]'
        shown = names[:min(count, _fitting([f'{name}\n' for name in names], limit - len(notice)))]
        listing = '\n'.join(shown) or '(empty directory)'
        return _bounded(listing + (notice if truncated or len(names) > len(shown) else ''), limit, notice)

    def _read(self, args, limit):
        _arguments(args, ('path',), ('offset', 'limit'))
        parts = _parts(args['path'])
        first = _integer(args.get('offset', 1), 1, MAX_READ_BYTES + 1, 'offset')
        count = _integer(args.get('limit', MAX_LINES), 1, MAX_LINES, 'limit')
        with self._directory(parts[:-1]) as parent:
            _, raw = _file(parent, parts[-1], MAX_READ_BYTES)
        lines = _text(raw).splitlines(keepends=True)
        name = '/'.join(parts)
        if not lines and first == 1:
            return f'{name} is empty.'
        if first > len(lines):
            raise ValueError(f'offset {first} is past the end of the file ({len(lines)} lines)')

        def hint(last):  # as pi says it: where the next part starts
            return f'\n[Showing lines {first}-{last} of {len(lines)}. Use offset={last + 1} to continue.]'
        shown = [_visible(line.replace('\r\n', '\n'), _part_of_text) for line in lines[first - 1:first - 1 + count]]
        shown = shown[:_fitting(shown, limit - len(hint(len(lines))))]
        last = first + len(shown) - 1
        content = ''.join(shown) + (hint(last) if last < len(lines) else '')
        return _bounded(content, limit, f'\n[Output truncated in line {first} of {len(lines)}.]')

    def _edit(self, args, approve):
        _arguments(args, ('path', 'oldText', 'newText'))
        parts = _parts(args['path'])
        old, new = args['oldText'], args['newText']
        if not isinstance(old, str) or not isinstance(new, str):
            raise ValueError('oldText and newText must be text')
        if not old:
            raise ValueError('oldText is empty: use write to create a file')
        if old == new:
            raise ValueError('oldText and newText are the same')
        with self._directory(parts[:-1]) as parent:
            _, raw = _file(parent, parts[-1], MAX_WRITE_BYTES)
        text, name = _text(raw), '/'.join(parts)
        # read shows CRLF as LF, so an LF in oldText matches both. New lines end as they do in the file.
        found = list(re.finditer(re.escape(old.replace('\r\n', '\n')).replace('\\\n', '\r?\n'), text))
        if len(found) != 1:
            raise ValueError(f'oldText was not found in {name}' if not found else
                             f'oldText occurs {len(found)} times in {name}: include more lines so it is unique')
        if '\r\n' in text:
            new = re.sub('\r?\n', '\r\n', new)
        result = self._replace(parts, text[:found[0].start()] + new + text[found[0].end():], approve)
        return f'Replaced 1 block in {name}.' if result.startswith('Wrote') else result.replace('Write', 'Edit')

    def _write(self, args, approve):
        _arguments(args, ('path', 'content'))
        return self._replace(_parts(args['path']), args['content'], approve)

    def _replace(self, parts, content, approve):
        if not isinstance(content, str) or len(content) > MAX_WRITE_BYTES:
            raise ValueError(f'content must be UTF-8 text within {MAX_WRITE_BYTES} bytes')
        raw = content.encode('utf-8')
        if len(raw) > MAX_WRITE_BYTES or '\0' in content:
            raise ValueError(f'content must be UTF-8 text within {MAX_WRITE_BYTES} bytes without NUL')
        with self._directory(parts[:-1]) as parent:
            parent_inode = _inode(os.fstat(parent))
            before, previous = _file(parent, parts[-1], MAX_WRITE_BYTES, missing=True)
        old = _text(previous)
        name = '/'.join(parts)
        if before is not None and previous == raw:
            return f'No changes to {name}.'
        preview = _preview(name, old, content, before is None)
        if approve(preview) is not True:
            self.outcome = 'declined'
            return 'Write declined.'
        with self._write_lock, self._directory(parts[:-1]) as parent:
            if _inode(os.fstat(parent)) != parent_inode:
                raise ValueError('parent directory changed after the preview')
            self._publish(parent, parts, parent_inode, before, previous, raw)
        return f'Wrote {name} ({len(raw)} bytes).'

    def _publish(self, parent, parts, parent_inode, before, previous, raw):
        name = parts[-1]
        temp = f'.c2si-write-{token_hex(8)}'
        fd = os.open(temp, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600, dir_fd=parent)
        try:
            with os.fdopen(fd, 'wb') as file:
                file.write(raw)
                file.flush()
                if before is not None:
                    own = os.fstat(fd)
                    if (own.st_uid, own.st_gid) != (before.st_uid, before.st_gid):
                        os.fchown(fd, before.st_uid, before.st_gid)
                    os.fchmod(fd, stat.S_IMODE(before.st_mode))
                os.fsync(fd)
            with self._directory(parts[:-1]) as current_parent:
                if _inode(os.fstat(current_parent)) != parent_inode:
                    raise ValueError('parent directory changed after the preview')
                current, actual = _file(current_parent, name, MAX_WRITE_BYTES, missing=True)
                if _version(current) != _version(before) or actual != previous:
                    raise ValueError('file changed after the preview')
                if before is None:
                    os.link(temp, name, src_dir_fd=parent, dst_dir_fd=current_parent, follow_symlinks=False)
                else:
                    os.replace(temp, name, src_dir_fd=parent, dst_dir_fd=current_parent)
        finally:
            try:
                os.unlink(temp, dir_fd=parent)
            except FileNotFoundError:
                pass

    def execute(self, name: str, args: dict, approve: Callable[[str], bool], limit: int = MAX_OUTPUT_BYTES) -> str:
        """Runs one call. Its result takes at most limit bytes, `outcome` says how the call ended."""
        limit, self.outcome = max(MIN_OUTPUT_BYTES, min(limit, MAX_OUTPUT_BYTES)), 'ok'
        try:
            if name == 'ls':
                return self._list(args, limit)
            if name == 'read':
                return self._read(args, limit)
            if name == 'edit':
                return self._edit(args, approve)
            if name == 'write':
                return self._write(args, approve)
            raise ValueError('unknown workspace tool')
        except UnicodeError:
            message = 'expected valid UTF-8 text and path'
        except OSError as error:
            message = error.strerror or 'filesystem operation failed'
        except ValueError as error:
            message = str(error)
        self.outcome = 'error'
        return f'Error: {message}.'
