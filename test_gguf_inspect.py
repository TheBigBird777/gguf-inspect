#!/usr/bin/env python3
"""Tests for gguf_inspect. Run: python3 test_gguf_inspect.py"""
import os
import struct
import subprocess
import sys
import tempfile

from gguf_inspect import GGUFError, parse

HERE = os.path.dirname(os.path.abspath(__file__))


def s(text):
    b = text.encode("utf-8") if isinstance(text, str) else text
    return struct.pack("<Q", len(b)) + b


def kv(key, vtype, payload):
    return s(key) + struct.pack("<I", vtype) + payload


def build(entries, tensors, version=3):
    out = bytearray(b"GGUF" + struct.pack("<IQQ", version, len(tensors), len(entries)))
    for e in entries:
        out += e
    for name, dims, type_id, offset in tensors:
        out += s(name) + struct.pack("<I", len(dims))
        for d in dims:
            out += struct.pack("<Q", d)
        out += struct.pack("<IQ", type_id, offset)
    return bytes(out)


def all_types_entries():
    return [
        kv("t.uint8", 0, struct.pack("<B", 255)),
        kv("t.int8", 1, struct.pack("<b", -128)),
        kv("t.uint16", 2, struct.pack("<H", 65535)),
        kv("t.int16", 3, struct.pack("<h", -32768)),
        kv("t.uint32", 4, struct.pack("<I", 4294967295)),
        kv("t.int32", 5, struct.pack("<i", -2147483648)),
        kv("t.float32", 6, struct.pack("<f", 0.5)),
        kv("t.bool_true", 7, struct.pack("<B", 1)),
        kv("t.bool_false", 7, struct.pack("<B", 0)),
        kv("t.string", 8, s("héllo ✓")),
        kv("t.array_float", 9, struct.pack("<IQ", 6, 3) + struct.pack("<fff", 1.0, 2.5, -3.25)),
        kv("t.array_string", 9, struct.pack("<IQ", 8, 2) + s("alpha") + s("beta")),
        kv("t.array_int32", 9, struct.pack("<IQ", 5, 3) + struct.pack("<iii", -1, 0, 42)),
        kv("t.array_bool", 9, struct.pack("<IQ", 7, 2) + struct.pack("<BB", 1, 0)),
        kv("t.array_empty", 9, struct.pack("<IQ", 4, 0)),
        kv("t.uint64", 10, struct.pack("<Q", 18446744073709551615)),
        kv("t.int64", 11, struct.pack("<q", -9223372036854775808)),
        kv("t.float64", 12, struct.pack("<d", 3.141592653589793)),
    ]


def write(tmp, data, name="model.gguf"):
    path = os.path.join(tmp, name)
    with open(path, "wb") as f:
        f.write(data)
    return path


def expect_error(tmp, data, label):
    try:
        parse(write(tmp, data))
    except GGUFError:
        return
    except Exception as e:  # a crash with any other exception is a failure
        raise AssertionError(f"{label}: expected GGUFError, got {type(e).__name__}: {e}")
    raise AssertionError(f"{label}: expected GGUFError, parse succeeded")


def main():
    tensors = [
        ("token_embd.weight", [8, 4], 0, 0),
        ("blk.0.attn.weight", [2, 3, 4, 5], 8, 4096),  # 4 dims, Q8_0
        ("scalar.weight", [], 1, 8192),                # 0 dims, F16
    ]
    data = build(all_types_entries(), tensors)

    with tempfile.TemporaryDirectory() as tmp:
        info = parse(write(tmp, data))
        assert info["version"] == 3 and info["tensor_count"] == 3, info
        md = info["metadata"]
        expected = {
            "t.uint8": 255, "t.int8": -128, "t.uint16": 65535, "t.int16": -32768,
            "t.uint32": 4294967295, "t.int32": -2147483648, "t.float32": 0.5,
            "t.bool_true": True, "t.bool_false": False, "t.string": "héllo ✓",
            "t.array_float": [1.0, 2.5, -3.25], "t.array_string": ["alpha", "beta"],
            "t.array_int32": [-1, 0, 42], "t.array_bool": [True, False],
            "t.array_empty": [], "t.uint64": 18446744073709551615,
            "t.int64": -9223372036854775808, "t.float64": 3.141592653589793,
        }
        assert md == expected, md
        assert info["tensors"] == [
            {"name": "token_embd.weight", "dims": [8, 4], "type": "F32", "offset": 0},
            {"name": "blk.0.attn.weight", "dims": [2, 3, 4, 5], "type": "Q8_0", "offset": 4096},
            {"name": "scalar.weight", "dims": [], "type": "F16", "offset": 8192},
        ], info["tensors"]

        # Version 2 file parses the same way.
        v2 = parse(write(tmp, build(all_types_entries()[:1], tensors[:1], version=2), "v2.gguf"))
        assert v2["version"] == 2 and v2["metadata"]["t.uint8"] == 255, v2
        assert v2["tensors"][0]["dims"] == [8, 4], v2

        # Unknown ggml type id falls back to type_<id>, does not raise.
        unk = parse(write(tmp, build([], [("x", [1], 999, 0)]), "u.gguf"))
        assert unk["tensors"][0]["type"] == "type_999", unk

        # --- Negative cases: all GGUFError, never a crash ---
        expect_error(tmp, b"", "empty file")
        expect_error(tmp, data[:10], "header cut short")
        expect_error(tmp, data[:40], "cut mid-metadata")
        expect_error(tmp, data[:-5], "cut in tensor info")
        expect_error(tmp, b"NOPE" + data[4:], "bad magic")
        expect_error(tmp, b"GGUF" + struct.pack("<IQQ", 99, 0, 0), "unsupported version 99")
        expect_error(tmp, b"GGUF" + struct.pack("<IQQ", 1, 0, 0), "unsupported version 1")
        expect_error(tmp, b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + kv("k", 99, b""), "value type 99")
        expect_error(tmp, b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + kv("k", 9, struct.pack("<IQ", 99, 1) + b"\x00"), "array elem type 99")
        expect_error(tmp, b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + kv("k", 9, struct.pack("<IQ", 9, 1)), "nested array")
        expect_error(tmp, b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + s(b"\xff\xfe") + struct.pack("<I", 4) + struct.pack("<I", 1), "invalid UTF-8 key")
        # Huge declared counts / lengths that would overrun the buffer
        huge = 2**63 - 1
        expect_error(tmp, b"GGUF" + struct.pack("<IQQ", 3, huge, 0), "huge tensor_count")
        expect_error(tmp, b"GGUF" + struct.pack("<IQQ", 3, 0, huge), "huge kv_count")
        expect_error(tmp, b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + struct.pack("<Q", huge), "huge key length")
        expect_error(tmp, b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + kv("k", 8, struct.pack("<Q", huge)), "huge string length")
        expect_error(tmp, b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + kv("k", 9, struct.pack("<IQ", 6, huge)), "huge array count")
        expect_error(tmp, b"GGUF" + struct.pack("<IQQ", 3, 1, 0) + s("x") + struct.pack("<I", 2**32 - 1), "huge n_dims")
        expect_error(tmp, b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + kv("k", 9, struct.pack("<IQ", 8, huge)), "huge string-array count")
        # Missing file
        try:
            parse(os.path.join(tmp, "nope.gguf"))
            raise AssertionError("missing file: expected GGUFError")
        except GGUFError:
            pass

        # --- CLI: success output and clean error exit ---
        good = write(tmp, data, "good.gguf")
        r = subprocess.run([sys.executable, os.path.join(HERE, "gguf_inspect.py"), good],
                           capture_output=True, text=True)
        assert r.returncode == 0, r
        assert "GGUF version: 3" in r.stdout and "token_embd.weight" in r.stdout, r.stdout
        bad = write(tmp, b"NOPE", "bad.gguf")
        r = subprocess.run([sys.executable, os.path.join(HERE, "gguf_inspect.py"), bad],
                           capture_output=True, text=True)
        assert r.returncode == 1 and r.stderr.startswith("error: ") and "Traceback" not in r.stderr, r

    print("all tests passed")


if __name__ == "__main__":
    main()
