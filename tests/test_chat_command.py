"""The installed command must keep the caller's workspace, even with shell metacharacters."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frontend.install_command import install


class InstalledCommand(unittest.TestCase):
    def test_chat_and_compiler_preserve_workspace_and_arguments(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo 'one' $x"
            work = Path(tmp) / 'my project'
            work.mkdir()
            chat = repo / 'frontend/chat/app.py'
            chat.parent.mkdir(parents=True)
            chat.write_text('import os, sys, json\nprint(json.dumps([os.getcwd(), sys.argv[1:]]))\n')
            native = repo / 'build/c2si'
            native.parent.mkdir()
            native.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
            native.chmod(0o755)
            launcher = install(Path(tmp) / 'bin', repo, sys.executable)
            def run(*args):
                return subprocess.check_output([launcher, *args], cwd=work, text=True)
            self.assertEqual(json.loads(run()), [str(work.resolve()), []])
            self.assertEqual(json.loads(run('chat', '--workspace', 'other folder')),
                             [str(work.resolve()), ['--workspace', 'other folder']])
            self.assertEqual(run('compile', 'name with space').splitlines(), ['compile', 'name with space'])
            self.assertIn('Open project chat', run('--help'))
            install(launcher.parent, repo, sys.executable)
            launcher.write_text('unrelated')
            with self.assertRaises(ValueError):
                install(launcher.parent, repo, sys.executable)
            self.assertEqual(launcher.read_text(), 'unrelated')


if __name__ == '__main__':
    unittest.main()
