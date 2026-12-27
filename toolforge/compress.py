"""Stream tar through pigz or use parallel gzip members on a bare Colab runtime."""

import gzip
import os
import shutil
import sys
from collections import deque
from concurrent.futures import ThreadPoolExecutor


def compress_stream(source, target, workers, chunk_size=4 * 1024 * 1024):
    # CPython releases the GIL in zlib. Write the members in input order and
    # bound pending work so the entire model never needs to fit in memory.
    pending = deque()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while chunk := source.read(chunk_size):
            pending.append(pool.submit(gzip.compress, chunk, compresslevel=1, mtime=0))
            if len(pending) >= workers + 1:
                target.write(pending.popleft().result())
        for job in pending:
            target.write(job.result())


def main():
    workers = int(sys.argv[1])
    pigz = shutil.which("pigz")
    if pigz:
        print("Using pigz", file=sys.stderr, flush=True)
        os.execv(pigz, [pigz, "-1", "-p", str(workers), "-c"])
    print("Using Python gzip workers (pigz unavailable)", file=sys.stderr)
    compress_stream(sys.stdin.buffer, sys.stdout.buffer, workers)


if __name__ == "__main__":
    main()
