"""Stream Colab runtime archives. Restore must work before the uv environment exists."""

import argparse
import hashlib
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .progress import MIB, Progress

BLOCK = 4 * MIB


def meter(total):
    progress = Progress("Pack", total)
    while block := sys.stdin.buffer.read(BLOCK):
        sys.stdout.buffer.write(block)
        progress.update(len(block))
    sys.stdout.buffer.flush()
    progress.finish()


def transfer(source, target, progress):
    """Read and hash the next block while the previous block is being written."""
    digest = hashlib.sha256()

    def read_block():
        block = source.read(BLOCK)
        digest.update(block)
        return block

    with ThreadPoolExecutor(max_workers=1) as reader:
        pending = reader.submit(read_block)
        while block := pending.result():
            pending = reader.submit(read_block)
            target.write(block)
            progress.update(len(block))
    if progress.done != progress.total:
        raise OSError(f"Expected {progress.total} bytes, transferred {progress.done}")
    return digest.hexdigest()


def upload(local, archive):
    if archive.exists():
        raise FileExistsError(f"Archive already exists: {archive}")
    progress = Progress("Upload", local.stat().st_size)
    with tempfile.TemporaryDirectory(dir=archive.parent, prefix=".pack-") as tmp:
        staged = Path(tmp) / archive.name
        with local.open("rb") as source, staged.open("wb") as target:
            checksum = transfer(source, target, progress)
        # Keep the sha256sum-compatible sidecar and publish the archive last.
        sidecar = Path(tmp) / (archive.name + ".sha256")
        sidecar.write_text(f"{checksum}  {archive.name}\n", encoding="ascii")
        sidecar.replace(archive.parent / sidecar.name)
        staged.rename(archive)
    progress.finish()


def restore(archive, runtime):
    if runtime.exists() or runtime.is_symlink():
        raise FileExistsError(f"Runtime already exists: {runtime}")
    sidecar = archive.with_name(archive.name + ".sha256")
    expected = sidecar.read_text(encoding="ascii").strip().split()
    if (len(expected) != 2 or not re.fullmatch(r"[0-9a-fA-F]{64}", expected[0])
            or expected[1].lstrip("*") != archive.name):
        raise ValueError(f"Invalid SHA-256 file: {sidecar}")

    progress = Progress("Restore", archive.stat().st_size)
    # Keep absolute venv links untouched. The final rename stays on the same disk.
    with tempfile.TemporaryDirectory(dir=runtime.parent, prefix=".restore-") as tmp:
        command = ["tar", "-C", tmp, "-xzf", "-", "--no-same-owner", "--", runtime.name]
        with archive.open("rb") as source, subprocess.Popen(command, stdin=subprocess.PIPE) as tar:
            checksum = transfer(source, tar.stdin, progress)
        if tar.returncode:
            raise OSError(f"tar extraction failed (exit {tar.returncode})")
        if checksum != expected[0].lower():
            raise ValueError("SHA-256 mismatch. Check the archive and its sidecar in Drive.")
        staged = Path(tmp) / runtime.name
        if staged.is_symlink() or not (staged / "data/manifest.json").is_file():
            raise ValueError("Missing or invalid ToolForge runtime in archive")
        staged.rename(runtime)
    progress.finish()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="action", required=True)
    commands.add_parser("meter").add_argument("total", type=int)
    for op in ("upload", "restore"):
        command = commands.add_parser(op)
        command.add_argument("source", type=Path)
        command.add_argument("target", type=Path)
    args = cli.parse_args()
    try:
        if args.action == "meter":
            meter(args.total)
        elif args.action == "upload":
            upload(args.source, args.target)
        else:
            restore(args.source, args.target)
    except (OSError, ValueError) as error:
        sys.exit(f"\n{args.action} failed: {error}")


if __name__ == "__main__":
    main()
