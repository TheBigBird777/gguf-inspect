#!/usr/bin/env python3
"""Parse GGUF model files (llama.cpp format) and print a summary.

Header/metadata/tensor-info only; tensor data is never read.
Stdlib only, Python 3.10+.
"""
import os
import struct
import sys
from math import prod


class GGUFError(Exception):
    pass


# GGUF metadata value types
_UINT8, _INT8, _UINT16, _INT16, _UINT32, _INT32, _FLOAT32, _BOOL, _STRING, _ARRAY, _UINT64, _INT64, _FLOAT64 = range(13)

_SCALARS = {
    _UINT8: ("<B", 1), _INT8: ("<b", 1), _UINT16: ("<H", 2), _INT16: ("<h", 2),
    _UINT32: ("<I", 4), _INT32: ("<i", 4), _FLOAT32: ("<f", 4),
    _UINT64: ("<Q", 8), _INT64: ("<q", 8), _FLOAT64: ("<d", 8),
}

GGML_TYPES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 4: "Q4_2", 5: "Q4_3",
    6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K",
    12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 16: "I8", 17: "I16",
    18: "I32", 19: "I64", 20: "F64", 21: "IQ1_S", 22: "IQ4_NL",
    23: "IQ3_S", 24: "IQ2_S", 25: "IQ4_XS", 26: "IQ2_XS", 27: "IQ3_XXS",
    28: "IQ1_M", 29: "BF16",
}


class _Reader:
    def __init__(self, f):
        self.f = f
        self.size = os.fstat(f.fileno()).st_size
        self.pos = 0

    @property
    def remaining(self):
        return self.size - self.pos

    def require(self, n, what):
        # Reject absurd declared counts/lengths up front, before any
        # allocation or long loop can turn them into a crash/hang.
        if n < 0 or n > self.remaining:
            raise GGUFError(
                f"{what}: declared size {n} exceeds remaining file size {self.remaining}"
            )

    def read(self, n):
        if n > self.remaining:
            raise GGUFError(
                f"truncated file: expected {n} bytes, only {self.remaining} remain"
            )
        data = self.f.read(n)
        if len(data) != n:
            raise GGUFError(f"truncated file: expected {n} bytes, got {len(data)}")
        self.pos += n
        return data

    def unpack(self, fmt):
        return struct.unpack(fmt, self.read(struct.calcsize(fmt)))[0]

    def string(self):
        n = self.unpack("<Q")
        raw = self.read(n)
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError as e:
            raise GGUFError(f"invalid UTF-8 string: {e}") from e


def _value(r, vtype):
    if vtype in _SCALARS:
        fmt, size = _SCALARS[vtype]
        return struct.unpack(fmt, r.read(size))[0]
    if vtype == _BOOL:
        return r.read(1)[0] != 0
    if vtype == _STRING:
        return r.string()
    if vtype == _ARRAY:
        elem = r.unpack("<I")
        if elem > _FLOAT64 or elem == _ARRAY:
            raise GGUFError(f"unsupported array element type: {elem}")
        count = r.unpack("<Q")
        # Minimum bytes per element: scalar size, 1 for bool, 8 for a
        # string's length prefix. A count that cannot fit is corrupt.
        min_elem = _SCALARS[elem][1] if elem in _SCALARS else (1 if elem == _BOOL else 8)
        if count * min_elem > r.remaining:
            raise GGUFError(
                f"array count {count} exceeds remaining file size {r.remaining}"
            )
        return [_value(r, elem) for _ in range(count)]
    raise GGUFError(f"out-of-range metadata value type: {vtype}")


def parse(path):
    """Parse a GGUF file, returning {version, tensor_count, metadata, tensors}."""
    try:
        f = open(path, "rb")
    except OSError as e:
        raise GGUFError(str(e)) from e
    with f:
        r = _Reader(f)
        magic = r.read(4)
        if magic != b"GGUF":
            raise GGUFError(f"bad magic: expected b'GGUF', got {magic!r}")
        version = r.unpack("<I")
        if version not in (2, 3):
            raise GGUFError(f"unsupported GGUF version: {version}")
        tensor_count = r.unpack("<Q")
        kv_count = r.unpack("<Q")

        # Each KV needs at least 12 bytes (key length + type) and each
        # tensor info at least 24 bytes, before any payload.
        if kv_count * 12 > r.remaining:
            raise GGUFError(f"metadata count {kv_count} exceeds remaining file size {r.remaining}")
        if tensor_count * 24 > r.remaining and kv_count == 0:
            raise GGUFError(f"tensor count {tensor_count} exceeds remaining file size {r.remaining}")

        metadata = {}
        for _ in range(kv_count):
            key = r.string()
            metadata[key] = _value(r, r.unpack("<I"))

        if tensor_count * 24 > r.remaining:
            raise GGUFError(f"tensor count {tensor_count} exceeds remaining file size {r.remaining}")
        tensors = []
        for _ in range(tensor_count):
            name = r.string()
            n_dims = r.unpack("<I")
            if n_dims * 8 > r.remaining:
                raise GGUFError(f"tensor {name!r}: dimension count {n_dims} exceeds remaining file size {r.remaining}")
            dims = [r.unpack("<Q") for _ in range(n_dims)]
            type_id = r.unpack("<I")
            offset = r.unpack("<Q")
            tensors.append({
                "name": name,
                "dims": dims,
                "type": GGML_TYPES.get(type_id, f"type_{type_id}"),
                "offset": offset,
            })
    return {
        "version": version,
        "tensor_count": tensor_count,
        "metadata": metadata,
        "tensors": tensors,
    }


def _short(value, limit=120):
    if isinstance(value, list):
        text = "[" + ", ".join(_short(v, 40) for v in value[:8])
        text += ", ..." if len(value) > 8 else ""
        text += f"] ({len(value)} items)" if isinstance(value, list) else ""
        return text[:limit]
    text = str(value)
    return text if len(text) <= limit else text[: limit - 3] + "..."


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print("usage: gguf_inspect.py <file.gguf>", file=sys.stderr)
        return 2
    try:
        info = parse(argv[0])
    except GGUFError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    print(f"GGUF version: {info['version']}")
    print(f"Metadata entries: {len(info['metadata'])}")
    for key, value in info["metadata"].items():
        print(f"  {key} = {_short(value)}")
    print(f"Tensors: {info['tensor_count']}")
    print(f"  {'name':<40} {'type':<8} {'elements':>12}  dims (offset)")
    for t in info["tensors"]:
        print(f"  {t['name']:<40} {t['type']:<8} {prod(t['dims']):>12}  {t['dims']} ({t['offset']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
