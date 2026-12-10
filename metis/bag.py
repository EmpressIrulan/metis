"""Reader for DeepMind's ChessBench .bag files.

A .bag file is the records back to back, then an index of little-endian uint64
end offsets, one per record. The last 8 bytes are the last record's end offset,
which is also where the index starts.

Records are uncompressed Apache Beam tuple encodings. A string is a varint
byte length and UTF-8 bytes, except in the last position, where it has no
length. A float is an 8-byte big-endian double.
"""

import mmap
import struct
from pathlib import Path

from metis.settings import data_dir

_OFFSET = struct.Struct("<Q")
_DOUBLE = struct.Struct(">d")

TEST_SETS = ("action_value", "behavioral_cloning", "state_value")
TRAIN_SHARDS = 2148


def file_for_shard(shard: int) -> Path:
    return data_dir() / "deepmind" / "train" / f"action_value-{shard:05d}-of-{TRAIN_SHARDS:05d}_data.bag"


def file_for_test_set(name: str) -> Path:
    if name not in TEST_SETS:
        raise ValueError(f"unknown test set {name!r}, expected one of {TEST_SETS}")
    return data_dir() / "deepmind" / "test" / f"{name}_data.bag"


class BagReader:
    """Random access to the raw records of one .bag file through mmap."""

    def __init__(self, path: str | Path):
        with open(path, "rb") as f:
            # An empty file cannot be mapped, and has no index to read anyway.
            if f.seek(0, 2) < _OFFSET.size:
                raise ValueError(f"{path}: too short to be a .bag file")
            self._mmap = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        size = len(self._mmap)
        (self._index_start,) = _OFFSET.unpack_from(self._mmap, size - _OFFSET.size)
        index_bytes = size - self._index_start
        if self._index_start > size - _OFFSET.size or index_bytes % _OFFSET.size:
            self.close()
            raise ValueError(f"{path}: index start {self._index_start} does not fit a file of {size} bytes")
        self._count = index_bytes // _OFFSET.size

    def __len__(self) -> int:
        return self._count

    def _end(self, i: int) -> int:
        return _OFFSET.unpack_from(self._mmap, self._index_start + i * _OFFSET.size)[0]

    def __getitem__(self, i: int) -> bytes:
        if i < 0:
            i += self._count
        if not 0 <= i < self._count:
            raise IndexError(f"record {i} out of range for {self._count} records")
        start = self._end(i - 1) if i else 0
        return self._mmap[start : self._end(i)]

    def close(self) -> None:
        self._mmap.close()

    def __enter__(self) -> "BagReader":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def _read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    value = shift = 0
    while True:
        byte = buf[pos]
        pos += 1
        value |= (byte & 0x7F) << shift
        if byte < 0x80:
            return value, pos
        shift += 7


def _read_str(buf: bytes, pos: int) -> tuple[str, int]:
    length, pos = _read_varint(buf, pos)
    end = pos + length
    if end > len(buf):
        raise ValueError(f"string of {length} bytes runs past the end of a {len(buf)}-byte record")
    return buf[pos:end].decode("utf-8"), end


def _read_last_float(buf: bytes, pos: int) -> float:
    if len(buf) - pos != _DOUBLE.size:
        raise ValueError(f"expected 8 bytes for the final float, found {len(buf) - pos}")
    return _DOUBLE.unpack_from(buf, pos)[0]


def decode_action_value(record: bytes) -> tuple[str, str, float]:
    """Return (FEN, UCI move, win probability)."""
    fen, pos = _read_str(record, 0)
    move, pos = _read_str(record, pos)
    return fen, move, _read_last_float(record, pos)


def decode_behavioral_cloning(record: bytes) -> tuple[str, str]:
    """Return (FEN, UCI move)."""
    fen, pos = _read_str(record, 0)
    return fen, record[pos:].decode("utf-8")


def decode_state_value(record: bytes) -> tuple[str, float]:
    """Return (FEN, win probability)."""
    fen, pos = _read_str(record, 0)
    return fen, _read_last_float(record, pos)
