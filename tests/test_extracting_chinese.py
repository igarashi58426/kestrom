"""The tool in tools/extracting-chinese/, run on a tiny GGUF model built here.

The model is two split GGUF files: shard 1 holds output.weight in a quantization type the gguf package does not know (200),
shard 2 holds one F32 tensor. The tool must measure that type, rewrite only the listed rows of shard 1, link the other files,
and write a report whose changed rows are exactly the listed ids. Skipped when gguf is not installed (it is not in CI).
"""
import importlib.util
import json
import struct
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("gguf")

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools" / "extracting-chinese" / "extracting-chinese.py"
ROWS, COLS, TYPE = 64, 32, 200  # output.weight: 64 tokens of 32 columns, in the unknown type (32 elements per 9 bytes)
ROW = COLS // 32 * 9  # one token's bytes in that type
BAN, LISTED = 60, [3, 7, 11, 23, 41]  # the ban row is the first token whose token_type is 5 (unused)

spec = importlib.util.spec_from_file_location("extracting_chinese", TOOL)
tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tool)  # the tool is also importable, for its GGUF reader


def s(x):
    b = x.encode()
    return struct.pack("<Q", len(b)) + b


def raw(kind, value):
    """A metadata value on its own (an array's elements carry no type of their own)."""
    if kind == 8:
        return s(value)
    return struct.pack({0: "<B", 4: "<I", 6: "<f", 10: "<Q"}[kind], value)


def enc(kind, value):
    """One metadata value with its type in front: 8 a string, 9 an array (element kind, the values), the rest a scalar."""
    if kind == 9:
        item, values = value
        return struct.pack("<IIQ", 9, item, len(values)) + b"".join(raw(item, v) for v in values)
    return struct.pack("<I", kind) + raw(kind, value)


def write_gguf(path, metadata, tensors):
    """metadata: [(key, kind, value)]. tensors: [(name, dims, type, bytes)]; a GGUF stores a weight column first."""
    body = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(metadata))
    for key, kind, value in metadata:
        body += s(key) + enc(kind, value)
    data, offs = b"", 0
    for name, dims, ty, raw in tensors:
        body += s(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims)
        body += struct.pack("<IQ", ty, offs)
        data, offs = data + raw, offs + len(raw)
    path.write_bytes(body + b"\0" * (-len(body) % 32) + data)  # the data starts on a 32-byte boundary


def make_model(folder):
    """The two shards in `folder`; the list of ids to ban beside it. Every row of output.weight is different."""
    folder.mkdir()
    rows = bytes(i % 251 for i in range(ROWS * ROW))
    write_gguf(folder / "model-00001-of-00002.gguf",
               [("tokenizer.ggml.tokens", 9, (8, [f"tok{i}" for i in range(ROWS)])),
                ("tokenizer.ggml.token_type", 9, (4, [5 if i >= BAN else 1 for i in range(ROWS)]))],
               [("output.weight", [COLS, ROWS], TYPE, rows),
                ("blk.0.attn_norm.weight", [COLS], 0, struct.pack("<f", 1.0) * COLS)])
    write_gguf(folder / "model-00002-of-00002.gguf", [], [("per_layer.weight", [8, 8], 0, struct.pack("<f", 0.5) * 64)])
    (folder / "readme.txt").write_text("a file that is not a weight\n")
    (folder.parent / "list.txt").write_text("".join(f"id:{i}\n" for i in LISTED))
    return folder / "model-00001-of-00002.gguf", folder.parent / "list.txt"


def run(*args):
    r = subprocess.run([sys.executable, str(TOOL), *map(str, args)], capture_output=True, text=True)
    print(r.stdout, r.stderr)
    return r


def test_ban_and_check(tmp_path):
    src, lst = make_model(tmp_path / "model")
    r = run(tmp_path / "model", tmp_path / "edited", "--list", lst)
    assert r.returncode == 0, r.stderr

    # the unknown quantization type was measured from the file, not read from a table
    assert "type 200: 1 tensor(s), 9 bytes per block of 32" in r.stdout
    assert "ban row 60: 'tok60' token_type=5" in r.stdout

    # the report: W, and the changed rows are exactly the listed ids
    assert "PASS" in r.stdout
    rep = json.loads((tmp_path / "edited_range.json").read_text())
    assert rep["weights"]["output layer"] == "output.weight"
    assert rep["weights"]["changed rows"] == LISTED

    # the rows themselves, read from the bytes where the tool's reader says they are
    t = tool.layer(tool.read_gguf(src))
    assert (t["rows"], t["row"]) == (ROWS, ROW)
    a, b = src.read_bytes(), (tmp_path / "edited" / src.name).read_bytes()
    assert len(a) == len(b)
    for i in range(ROWS):
        x, y = a[t["start"] + i * ROW:t["start"] + (i + 1) * ROW], b[t["start"] + i * ROW:t["start"] + (i + 1) * ROW]
        assert (x != y) == (i in LISTED), i
        if i in LISTED:
            assert y == a[t["start"] + BAN * ROW:t["start"] + (BAN + 1) * ROW]  # set to the ban row

    # the other files: the same bytes, and the same file where hard links work
    for name in ("model-00002-of-00002.gguf", "readme.txt"):
        assert (tmp_path / "edited" / name).read_bytes() == (tmp_path / "model" / name).read_bytes()
    assert "the same file (hard link)" in r.stdout or "copied" in r.stdout


def test_dry_run_writes_nothing(tmp_path):
    src, lst = make_model(tmp_path / "model")
    r = run(tmp_path / "model", tmp_path / "edited", "--list", lst, "--dry-run")
    assert r.returncode == 0
    assert not (tmp_path / "edited").exists()
    assert not (tmp_path / "edited_range.json").exists()


def test_a_second_output_layer_stops(tmp_path):
    src, lst = make_model(tmp_path / "model")
    (tmp_path / "model" / "model-00002-of-00002.gguf").unlink()
    write_gguf(tmp_path / "model" / "model-00002-of-00002.gguf", [], [("output.weight", [COLS, ROWS], TYPE, bytes(ROWS * ROW))])
    r = run(tmp_path / "model", tmp_path / "edited", "--list", lst)
    assert r.returncode != 0 and "a second output layer" in r.stderr
