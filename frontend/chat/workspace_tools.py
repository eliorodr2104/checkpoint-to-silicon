"""Bounded, confirmation-gated project tools for the local chat frontend."""

from collections.abc import Callable
from contextlib import contextmanager
from difflib import unified_diff
import os
from pathlib import Path, PurePosixPath
from secrets import token_hex
import stat
from threading import Lock


MAX_PATH_BYTES = 1024
MAX_READ_BYTES = 1024 * 1024
MAX_WRITE_BYTES = 64 * 1024
MAX_OUTPUT_BYTES = 16 * 1024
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


def _visible(text):
    return ''.join(char if char in '\n\t' or char.isprintable() else f'\\u{{{ord(char):x}}}' for char in text)


def _bounded(text, notice):
    raw = text.encode('utf-8')
    if len(raw) <= MAX_OUTPUT_BYTES:
        return text
    limit = MAX_OUTPUT_BYTES - len(notice.encode('utf-8'))
    return raw[:limit].decode('utf-8', errors='ignore') + notice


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
        path = {'type': 'string', 'maxLength': MAX_PATH_BYTES, 'description': 'Path relative to the project root.'}
        self.schemas = [
            _schema('list_files', 'List the immediate files and directories in a project directory.', {
                'path': {**path, 'default': '.'},
                'limit': {'type': 'integer', 'minimum': 1, 'maximum': MAX_LIST_ENTRIES, 'default': MAX_LIST_ENTRIES},
            }, []),
            _schema('read_file', 'Read an inclusive line range from a UTF-8 project file.', {
                'path': path,
                'start_line': {'type': 'integer', 'minimum': 1, 'default': 1},
                'end_line': {'type': 'integer', 'minimum': 1,
                             'description': f'Inclusive final line. At most {MAX_LINES} lines per call.'},
            }, ['path']),
            _schema('write_file', 'Create or replace a UTF-8 file after the user approves the full diff.', {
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

    def _list(self, args):
        _arguments(args, (), ('path', 'limit'))
        parts = _parts(args.get('path', '.'), allow_root=True)
        limit = _integer(args.get('limit', MAX_LIST_ENTRIES), 1, MAX_LIST_ENTRIES, 'limit')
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
        listing = '\n'.join(names[:limit]) or '(empty directory)'
        return _bounded(listing + (notice if truncated or len(names) > limit else ''), notice)

    def _read(self, args):
        _arguments(args, ('path',), ('start_line', 'end_line'))
        parts = _parts(args['path'])
        first = _integer(args.get('start_line', 1), 1, MAX_READ_BYTES + 1, 'start_line')
        last = _integer(args.get('end_line', first + MAX_LINES - 1), first, first + MAX_LINES - 1, 'end_line')
        with self._directory(parts[:-1]) as parent:
            _, raw = _file(parent, parts[-1], MAX_READ_BYTES)
        lines = _text(raw).splitlines(keepends=True)
        name = '/'.join(parts)
        if not lines and first == 1:
            return f'{name} is empty.'
        if first > len(lines):
            raise ValueError('start_line is past the end of the file')
        content = _visible(''.join(lines[first - 1:last]))
        heading = f'{name} (lines {first}-{min(last, len(lines))} of {len(lines)})\n'
        return _bounded(heading + content, '\n[Output truncated. Request fewer lines.]')

    def _write(self, args, approve):
        _arguments(args, ('path', 'content'))
        parts = _parts(args['path'])
        content = args['content']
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

    def execute(self, name: str, args: dict, approve: Callable[[str], bool]) -> str:
        try:
            if name == 'list_files':
                return self._list(args)
            if name == 'read_file':
                return self._read(args)
            if name == 'write_file':
                return self._write(args, approve)
            return 'Error: unknown workspace tool.'
        except UnicodeError:
            return 'Error: expected valid UTF-8 text and path.'
        except OSError as error:
            return f'Error: {error.strerror or "filesystem operation failed"}.'
        except ValueError as error:
            return f'Error: {error}.'
