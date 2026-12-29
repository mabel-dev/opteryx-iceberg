"""Writes the Puffin files that hold Iceberg v3 deletion vectors.

A deletion vector is the set of row positions deleted from one data file, as a
`deletion-vector-v1` blob: a 64-bit Roaring bitmap in its portable form, with a length
and a checksum. One Puffin file holds those of one commit. Reading is rugo's
(`rugo.puffin`), which also refuses positions past 32 bits, so these are never written.
"""

from __future__ import annotations

import json
import struct
import sys
import zlib
from array import array
from bisect import bisect_left

_MAGIC = b"PFA1"
_VECTOR_MAGIC = b"\xd1\xd3\x39\x64"
_NO_RUNS_COOKIE = 12346
_ARRAY_MAX = 4096  # a container of more positions than this is a bitset
# The reserved field id of a row's position, which a vector is computed from.
_ROW_POSITION_FIELD_ID = 2147483645


def _container(low: array) -> bytes:
    """The Roaring container of `low`, ascending 16-bit values."""
    if len(low) <= _ARRAY_MAX:
        if sys.byteorder == "big":
            low.byteswap()
        return low.tobytes()
    if len(low) == 1 << 16:
        return b"\xff" * 8192
    bits = bytearray(8192)
    for value in low:
        bits[value >> 3] |= 1 << (value & 7)
    return bytes(bits)


def _bitmap(positions: array) -> bytes:
    """`positions`, ascending and distinct, as a portable 32-bit Roaring bitmap."""
    keys, containers = [], []
    start = 0
    while start < len(positions):
        key = positions[start] >> 16
        end = bisect_left(positions, (key + 1) << 16, start)
        low = array("H", [position & 0xFFFF for position in positions[start:end]])
        keys.append(struct.pack("<HH", key, len(low) - 1))
        containers.append(_container(low))
        start = end
    offset = 8 + 8 * len(keys)  # the cookie and count, then 4 + 4 bytes per container
    offsets = []
    for container in containers:
        offsets.append(struct.pack("<I", offset))
        offset += len(container)
    header = struct.pack("<II", _NO_RUNS_COOKIE, len(keys))
    return b"".join([header, *keys, *offsets, *containers])


def deletion_vector(positions: array) -> bytes:
    """The `deletion-vector-v1` blob of `positions`: array("I"), ascending and distinct."""
    body = _VECTOR_MAGIC + struct.pack("<QI", 1, 0) + _bitmap(positions)
    return struct.pack(">I", len(body)) + body + struct.pack(">I", zlib.crc32(body))


def deletion_vector_file(vectors: dict[str, array]) -> tuple[bytes, dict[str, tuple[int, int]]]:
    """A Puffin file of one vector per data file, {data file location: positions}, and
    where each is in it: {data file location: (offset, size)}."""
    parts, blobs, places = [_MAGIC], [], {}
    offset = len(_MAGIC)
    for location, positions in vectors.items():
        blob = deletion_vector(positions)
        places[location] = (offset, len(blob))
        blobs.append(
            {
                "type": "deletion-vector-v1",
                "fields": [_ROW_POSITION_FIELD_ID],
                # not known until the commit, which the spec writes as -1
                "snapshot-id": -1,
                "sequence-number": -1,
                "offset": offset,
                "length": len(blob),
                "properties": {
                    "referenced-data-file": location,
                    "cardinality": str(len(positions)),
                },
            }
        )
        parts.append(blob)
        offset += len(blob)
    footer = json.dumps({"blobs": blobs, "properties": {"created-by": "opteryx-iceberg"}}).encode()
    # flags 0: the footer is not compressed
    parts += [_MAGIC, footer, struct.pack("<iI", len(footer), 0), _MAGIC]
    return b"".join(parts), places
