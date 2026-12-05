# gguf-inspect

Parse GGUF model files (the llama.cpp model format) and print a readable
summary of the header, metadata, and tensor index — without loading, or
even reading, the tensor data. No dependencies: Python standard library
only, Python 3.10+.

Useful when a multi-gigabyte `.gguf` download lands on disk and you want
to know what it actually is — architecture metadata, context length,
quantization, tensor shapes — before pointing llama.cpp at it.

## Usage

```sh
python3 gguf_inspect.py model.gguf
```

Or as a library:

```python
from gguf_inspect import parse, GGUFError

try:
    info = parse("model.gguf")
except GGUFError as e:
    print(f"not a valid GGUF file: {e}")
else:
    print(info["version"], info["tensor_count"])
    print(info["metadata"]["general.name"])
    for t in info["tensors"]:
        print(t["name"], t["dims"], t["type"], t["offset"])
```

`parse()` returns `{"version": int, "tensor_count": int,
"metadata": {key: value, ...}, "tensors": [{"name", "dims", "type",
"offset"}, ...]}`. Metadata values are native Python values: ints,
floats, bools, strings, and lists for GGUF arrays (all 13 GGUF value
types are supported, including string arrays and 64-bit/float64 values).

## Example output

For a small GGUF v3 file with four metadata entries and two tensors:

```text
GGUF version: 3
Metadata entries: 4
  general.name = tiny-model
  general.context_length = 2048
  general.quantized = True
  general.scores = [1.0, 2.5, -3.25] (3 items)
Tensors: 2
  name                                     type         elements  dims (offset)
  token_embd.weight                        F32                32  [8, 4] (0)
  blk.0.attn.weight                        Q8_0              120  [2, 3, 4, 5] (4096)
```

Very long metadata values and arrays are truncated in the CLI output
(the library returns them in full).

## Error handling

Malformed input never produces a traceback. Bad magic, an unsupported
version (only 2 and 3 are accepted), truncated data, invalid UTF-8,
out-of-range metadata/array/ggml type handling, and absurd declared
counts — a string length, array count, tensor count, or dimension count
that would overrun the file — all raise `GGUFError` with a specific
message. Declared sizes are checked against the actual remaining file
size before any allocation or loop, so a corrupt header cannot trigger
a huge allocation or a long hang. The CLI catches `GGUFError`, prints
`error: ...` to stderr, and exits with status 1.

## Tests

```sh
python3 test_gguf_inspect.py   # prints "all tests passed"
```

The suite builds synthetic GGUF files byte-by-byte with `struct.pack`
and verifies: every scalar metadata type round-trips (uint8 through
float64, bool, string, plus float/int/bool/string/empty arrays), a
version 2 file, multi-dimension and zero-dimension tensors, unknown
ggml type fallback (`type_<id>`), and 18 negative cases — truncated
header/metadata/tensor-info, bad magic, unsupported versions,
out-of-range type ids, nested arrays, invalid UTF-8, huge declared
counts, a missing file, and the CLI's exit codes and stderr format.

## Limits

- Header, metadata, and tensor-info only — it does **not** read or
  validate tensor data, alignment padding, or whether tensor offsets
  point at valid data, and it does not compute a checksum.
- The ggml type-name table covers the common types (F32, F16, BF16,
  Q4_0/Q4_1/Q5_0/Q5_1/Q8_0, the K-quants, IQ quants, and integer
  types); anything unlisted prints as `type_<id>` rather than failing.
- Metadata arrays support scalar and string elements; nested arrays
  (not valid in GGUF) are rejected.

## Support

If this project saved you time, you can support its development on Ko-fi: https://ko-fi.com/shirebound
