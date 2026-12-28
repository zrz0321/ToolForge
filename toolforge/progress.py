"""Single-line progress for Colab terminals and plain, throttled log output."""

import shutil
import sys
import time

MIB = 1024 * 1024
GIB = 1024 * MIB


class Progress:
    def __init__(self, label, total, unit="bytes", *, initial=0):
        self.label = label
        self.total = total
        self.unit = unit
        self.done = self.initial = initial
        self.tty = sys.stderr.isatty()
        self.start = time.monotonic()
        self.last = None
        self.width = 0
        self.update(0)

    def update(self, size, detail="", *, finished=False, newline=False, force=False):
        self.done += size
        now = time.monotonic()
        if not (finished or newline or force) and self.last is not None:
            if now - self.last < (0.5 if self.tty else 10):
                return
        self.last = now
        # Tar headers and alignment make the initial directory size an estimate.
        percent = 100 if finished else min(99, self.done * 100 // max(1, self.total))
        speed = (self.done - self.initial) / max(now - self.start, 0.001)
        eta = "--:--"
        if speed:
            left = 0 if finished else int(max(0, self.total - self.done) / speed)
            eta = f"{left // 60:02d}:{left % 60:02d}"

        if self.unit == "bytes":
            total = self.done if finished else max(self.total, self.done)
            count = f"{self.done / GIB:5.2f}/{total / GIB:.2f} GiB"
            rate = f"{speed / MIB:6.1f} MiB/s"
        else:
            count = f"{self.done}/{self.total}"
            rate = f"{speed:.1f} {self.unit}/s" if speed >= 1 else (
                f"{1 / speed:.1f} s/{self.unit}" if speed else f"-- {self.unit}/s"
            )
        columns = shutil.get_terminal_size().columns if self.tty else 100
        suffix = f" {percent:3d}% {count} {rate} ETA {eta} {detail}".rstrip()
        if len(self.label) + len(suffix) + 8 > columns:
            suffix = f" {percent}% {count} ETA {eta} {detail}".rstrip()
        if len(self.label) + len(suffix) + 8 > columns:
            suffix = f" {percent}% {count} {detail}".rstrip()
        length = max(4, min(20, columns - len(self.label) - len(suffix) - 4))
        filled = length * percent // 100
        line = f"{self.label} [{'#' * filled}{'-' * (length - filled)}]{suffix}"
        if self.tty:
            line = line.ljust(self.width)[:columns - 1]
        end_line = finished or newline or not self.tty
        print(("\r" if self.tty else "") + line, file=sys.stderr,
              end="\n" if end_line else "", flush=True)
        self.width = 0 if end_line else len(line)

    def finish(self, detail=""):
        self.update(0, detail, finished=True)
