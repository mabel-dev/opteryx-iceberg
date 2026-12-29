"""opteryx_iceberg.puffin against CRoaring (pyroaring), and through rugo's reader."""

import random
import struct
import zlib
from array import array

import pyroaring
import pytest
from rugo import puffin as reader

from opteryx_iceberg.puffin import deletion_vector
from opteryx_iceberg.puffin import deletion_vector_file

CASES = {
    "one": [0],
    "last": [2**32 - 1],
    "array limit": range(4096),
    "bitset": range(4097),
    "full container": range(65536),
    "across containers": range(65000, 70000),
    "gaps": [3, 65535, 65536, 5 * 65536 + 1, 2**31],
    "sparse": sorted(random.Random(1).sample(range(3_000_000), 20_000)),
    "dense": sorted(random.Random(2).sample(range(300_000), 200_000)),
}


@pytest.mark.parametrize("positions", CASES.values(), ids=CASES)
def test_a_vector_is_the_bytes_croaring_writes(positions):
    blob = deletion_vector(array("I", positions))
    body = b"\xd1\xd3\x39\x64" + struct.pack("<QI", 1, 0) + pyroaring.BitMap(list(positions), optimize=False).serialize()
    assert blob == struct.pack(">I", len(body)) + body + struct.pack(">I", zlib.crc32(body))
    assert reader.read_deletion_vector(blob, len(positions)).tolist() == list(positions)


def test_a_file_reads_back():
    vectors = {"s3://b/é.parquet": array("I", [1, 5]), "s3://b/2.parquet": array("I", range(9000))}
    data, places = deletion_vector_file(vectors)
    footer = reader.read_footer(data, len(data))
    assert [b.properties["referenced-data-file"] for b in footer.blobs] == list(vectors)
    for blob, (location, positions) in zip(footer.blobs, vectors.items(), strict=True):
        assert (blob.type, blob.offset, blob.length) == ("deletion-vector-v1", *places[location])
        assert (blob.snapshot_id, blob.sequence_number, blob.compression_codec) == (-1, -1, None)
        assert blob.properties["cardinality"] == str(len(positions))
        stored = data[blob.offset : blob.offset + blob.length]
        assert reader.read_deletion_vector(stored, len(positions)).tolist() == positions.tolist()
