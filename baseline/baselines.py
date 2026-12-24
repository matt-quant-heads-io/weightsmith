"""Classic compressors on the last 5 MB of enwik8, in bits per byte.

Checks the gzip / bzip2 / xz rows of Vals AI's table on the same slice.
"""

import bz2
import gzip
import lzma
import sys

path = sys.argv[1] if len(sys.argv) > 1 else "data/enwik8"
data = open(path, "rb").read()[95_000_000:]
rows = {
    "gzip -9": len(gzip.compress(data, 9)),
    "bzip2 -9": len(bz2.compress(data, 9)),
    "xz -9e": len(lzma.compress(data, preset=9 | lzma.PRESET_EXTREME)),
}
for name, size in rows.items():
    print(f"{name:10s} {8 * size / len(data):.2f} bpb")
