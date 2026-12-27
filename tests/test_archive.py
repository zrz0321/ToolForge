"""Exercise the streaming archive paths without mounting Drive or loading ML packages."""

import gzip
import hashlib
import io
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

from toolforge import archive
from toolforge.compress import compress_stream


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        stage = root / "cpu/toolforge-runtime"
        (stage / "data").mkdir(parents=True)
        (stage / "data/manifest.json").write_text("{}")
        self.weights = os.urandom(128 * 1024)
        (stage / "weights").write_bytes(self.weights)
        (stage / "weight-link").symlink_to("weights")
        self.tar = subprocess.check_output(["tar", "-C", stage.parent, "-cf", "-", stage.name])
        self.local = root / "cpu/toolforge-runtime.tar.gz"
        self.remote = root / "My Drive/toolforge-runtime.tar.gz"
        self.sidecar = self.remote.with_name(self.remote.name + ".sha256")
        self.remote.parent.mkdir()
        self.runtime = root / "gpu/toolforge-runtime"
        self.runtime.parent.mkdir()

    def test_parallel_pack_and_restore_with_progress(self):
        meter = subprocess.run(
            [sys.executable, "-B", "-m", "toolforge.archive", "meter", str(len(self.tar))],
            input=self.tar, capture_output=True, check=True,
        )
        self.assertIn(b"Pack", meter.stderr)
        self.assertIn(b"100%", meter.stderr)
        self.assertEqual(meter.stdout, self.tar)
        with self.local.open("wb") as output:
            compress_stream(io.BytesIO(meter.stdout), output, workers=2, chunk_size=8192)
        report = io.StringIO()
        with redirect_stderr(report), patch.object(archive, "BLOCK", 16384):
            archive.upload(self.local, self.remote)
            archive.restore(self.remote, self.runtime)
        digest = hashlib.sha256(self.local.read_bytes()).hexdigest()
        self.assertEqual(self.sidecar.read_text(), f"{digest}  {self.remote.name}\n")
        self.assertEqual((self.runtime / "weight-link").read_bytes(), self.weights)
        self.assertTrue((self.runtime / "weight-link").is_symlink())
        self.assertEqual(list(self.runtime.parent.iterdir()), [self.runtime])
        self.assertIn("Upload", report.getvalue())
        self.assertIn("Restore", report.getvalue())
        self.assertEqual(report.getvalue().count("100%"), 2)
        self.assertNotIn("\r", report.getvalue())

    def test_existing_gzip_and_sha256sum_sidecar(self):
        data = gzip.compress(self.tar, compresslevel=1)
        self.remote.write_bytes(data)
        self.sidecar.write_text(f"{hashlib.sha256(data).hexdigest()}  {self.remote.name}\n")
        with redirect_stderr(io.StringIO()):
            archive.restore(self.remote, self.runtime)
        self.assertEqual((self.runtime / "weights").read_bytes(), self.weights)
        with self.assertRaises(FileExistsError):
            archive.restore(self.remote, self.runtime)
        with self.assertRaises(FileExistsError):
            archive.upload(self.local, self.remote)

    def test_checksum_mismatch_never_activates_runtime(self):
        self.remote.write_bytes(gzip.compress(self.tar))
        self.sidecar.write_text("0" * 64 + "  " + self.remote.name + "\n")
        output = io.StringIO()
        with redirect_stderr(output), self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            archive.restore(self.remote, self.runtime)
        self.assertNotIn("100%", output.getvalue())
        self.assertEqual(list(self.runtime.parent.iterdir()), [])

    def test_extract_error_cleans_staging_directory(self):
        # Even with a matching digest the extractor must exit successfully.
        self.remote.write_bytes(b"not a gzip stream")
        digest = hashlib.sha256(self.remote.read_bytes()).hexdigest()
        self.sidecar.write_text(f"{digest}  {self.remote.name}\n")
        result = subprocess.run(
            [sys.executable, "-B", "-m", "toolforge.archive", "restore", self.remote, self.runtime],
            capture_output=True,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(b"restore failed", result.stderr)
        self.assertEqual(list(self.runtime.parent.iterdir()), [])

    def test_tty_progress_uses_one_line_with_rate_and_eta(self):
        output = io.StringIO()
        output.isatty = lambda: True
        with redirect_stderr(output), patch.dict(os.environ, {"COLUMNS": "80"}), \
                patch("time.monotonic", side_effect=[0, 0, 1, 2, 2]):
            progress = archive.Progress("Restore", 2 * archive.MIB)
            progress.update(archive.MIB)
            progress.update(archive.MIB)
            progress.finish()
        self.assertIn("[##########----------]  50%", output.getvalue())
        self.assertIn("1.0 MiB/s ETA 00:01", output.getvalue())
        self.assertEqual(output.getvalue().count("\n"), 1)
        self.assertNotIn("\x1b", output.getvalue())
