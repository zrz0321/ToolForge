"""Archive compatibility tests using in-memory fixtures and the system tar."""

import gzip
import io
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

from toolforge import compress


class CompressionTests(unittest.TestCase):
    def test_parallel_chunks_preserve_order_and_last_short_chunk(self):
        data = bytes(range(251)) * 1000
        for workers in (1, 2, 4):
            with self.subTest(workers=workers):
                output = io.BytesIO()
                compress.compress_stream(io.BytesIO(data), output, workers, chunk_size=8192)
                self.assertEqual(gzip.decompress(output.getvalue()), data)

    def test_pigz_receives_thread_count_and_uses_stdout(self):
        with patch.object(sys, "argv", ["compress", "4"]), redirect_stderr(io.StringIO()), \
                patch.object(compress.shutil, "which", return_value="/usr/bin/pigz"), \
                patch.object(compress.os, "execv", side_effect=SystemExit) as execute:
            with self.assertRaises(SystemExit):
                compress.main()
        execute.assert_called_once_with("/usr/bin/pigz", ["/usr/bin/pigz", "-1", "-p", "4", "-c"])

    def test_fallback_archive_restores_with_existing_tar_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "toolforge-runtime"
            source.mkdir()
            # Cross more than one gzip member, including data after the boundary.
            payload = bytes(range(256)) * 32768 + b"last bytes"
            (source / "weights").write_bytes(payload)
            tar = subprocess.check_output(["tar", "-C", tmp, "-cf", "-", source.name])
            archive = root / "toolforge-runtime.tar.gz"
            with archive.open("wb") as output:
                subprocess.run(
                    [sys.executable, "-B", "-m", "toolforge.compress", "2"], input=tar,
                    stdout=output, stderr=subprocess.PIPE, check=True, env={**os.environ, "PATH": ""},
                )
            restored = root / "restored"
            restored.mkdir()
            subprocess.run(["tar", "-C", restored, "-xzf", archive], check=True)
            self.assertEqual((restored / source.name / "weights").read_bytes(), payload)
