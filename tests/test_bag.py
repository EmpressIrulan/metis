import struct

import pytest

from metis import settings
from metis.bag import (
    BagReader,
    decode_action_value,
    decode_behavioral_cloning,
    decode_state_value,
    file_for_shard,
    file_for_test_set,
)

# The first record of test/action_value_data.bag.
REAL_RECORD = bytes.fromhex(
    "2d35726b312f327234702f335132706e2f382f3350342f382f505071352f4b325233522062202d202d203020323904"
    "633263313fb28324fc6cb8dc"
)


def varint(n):
    out = bytearray()
    while n >= 0x80:
        out.append(n & 0x7F | 0x80)
        n >>= 7
    out.append(n)
    return bytes(out)


def string(s):
    b = s.encode()
    return varint(len(b)) + b


def write_bag(path, records):
    ends, end = [], 0
    for r in records:
        end += len(r)
        ends.append(end)
    path.write_bytes(b"".join(records) + struct.pack(f"<{len(ends)}Q", *ends))
    return path


def test_real_record():
    assert len(REAL_RECORD) == 59
    assert decode_action_value(REAL_RECORD) == (
        "5rk1/2r4p/3Q2pn/8/3P4/8/PPq5/K2R3R b - - 0 29",
        "c2c1",
        0.0723136059066038,
    )


def test_random_access(tmp_path):
    records = [string(f"fen {i}") + string("e2e4") + struct.pack(">d", i / 10) for i in range(10)]
    with BagReader(write_bag(tmp_path / "a.bag", records)) as bag:
        assert len(bag) == 10
        for i in (7, 0, 9, 3):
            assert bag[i] == records[i]
        assert bag[-1] == records[9]
        assert decode_action_value(bag[4]) == ("fen 4", "e2e4", 0.4)
        with pytest.raises(IndexError):
            bag[10]
        with pytest.raises(IndexError):
            bag[-11]


def test_empty_record(tmp_path):
    with BagReader(write_bag(tmp_path / "a.bag", [b"x", b"", b"yz"])) as bag:
        assert [bag[i] for i in range(len(bag))] == [b"x", b"", b"yz"]


def test_long_string_uses_multibyte_varint():
    fen = "f" * 300
    assert decode_state_value(string(fen) + struct.pack(">d", 1.0)) == (fen, 1.0)


def test_behavioral_cloning():
    fen = "8/P7/8/8/8/8/8/k6K w - - 0 1"
    assert decode_behavioral_cloning(string(fen) + b"a7a8q") == (fen, "a7a8q")


def test_state_value():
    fen = "8/8/8/8/8/8/8/k6K w - - 0 1"
    assert decode_state_value(string(fen) + struct.pack(">d", 0.0)) == (fen, 0.0)


def test_trailing_bytes_rejected():
    with pytest.raises(ValueError):
        decode_action_value(REAL_RECORD + b"\x00")


def test_string_past_end_rejected():
    with pytest.raises(ValueError):
        decode_state_value(varint(50) + b"short")


@pytest.mark.parametrize("data", [b"", b"\x00" * 7, struct.pack("<Q", 100), b"ab" + struct.pack("<Q", 1)])
def test_bad_file_rejected(tmp_path, data):
    path = tmp_path / "bad.bag"
    path.write_bytes(data)
    with pytest.raises(ValueError):
        BagReader(path)


def test_paths(monkeypatch, tmp_path):
    monkeypatch.setenv("METIS_DATA_DIR", str(tmp_path))
    assert file_for_shard(55) == tmp_path / "deepmind/train/action_value-00055-of-02148_data.bag"
    assert file_for_test_set("behavioral_cloning") == tmp_path / "deepmind/test/behavioral_cloning_data.bag"
    with pytest.raises(ValueError):
        file_for_test_set("best_move")


def test_default_data_dir(monkeypatch):
    monkeypatch.delenv("METIS_DATA_DIR", raising=False)
    assert settings.data_dir() == settings.REPO_ROOT.parent / "chess-data"
