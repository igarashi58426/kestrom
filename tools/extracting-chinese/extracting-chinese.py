"""Ban the listed tokens in a GGUF model's output layer, and check the edit, in one command.

  SRC   a GGUF file, or a folder of split GGUF files
  DST   the edited model: a folder when SRC is a folder, a GGUF file when SRC is a file

  python tools/extracting-chinese/extracting-chinese.py SRC DST
         [--list LIST.txt] [--ban-row N] [--report REPORT.json]
         [--quant-size TYPE:BLOCK:BYTES] [--copy] [--force] [--dry-run]

The edit is `kestrom rows ban`: the output-layer rows of the listed tokens become the bytes of one row no token reaches
(`--ban-row`), and every other byte of the weights stays the same. The check is `kestrom-verify range` (W): the two files are
compared byte by byte and the report lists the rows that changed. Nothing in this repository is changed, and the original
model is only read.

Seven steps:

  1. read the GGUF headers with this file's own reader, which does not interpret quantization types, so a GGUF holding a
     quantization type the gguf package does not know is still readable; a tensor's length is the gap to the next tensor
  2. find the output layer: output.weight, or token_embd.weight when it is tied to the embedding (then say so, since a
     changed row there is also a changed input)
  3. check the vocabulary, the ban row (the first token whose token_type is 5, UNUSED, unless --ban-row says otherwise) and
     the list of ids
  4. teach the gguf package the quantization types it does not know, measured from the lengths read in step 1, and check that
     it then computes the same length for every tensor
  5. write DST: the edited shard (a copy of SRC's shard with the listed rows replaced) and the other files, hard-linked
     (--copy makes them copies)
  6. check the bytes: kestrom-verify's W over the two shards, and that the changed rows are exactly the listed ids
  7. check the other files: the same file (hard link), or the same SHA-256 as the original

What W does not say: whether the banned tokens really stop appearing, and how low their logits went. That needs a runtime
(kestrom-verify generate / compare / logits, or your own measure). See README.md.
"""
import argparse
import hashlib
import json
import os
import shutil
import struct
import sys
from pathlib import Path

UNUSED = 5  # gguf's token_type of a token that is not used: the [PAD] rows, the usual ban row
LAYERS = ("output.weight", "token_embd.weight")  # the output layer, else the embedding it is tied to
SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
STRING, ARRAY = 8, 9


# ------------------------------------------------------------------ reading a GGUF header


class Reader:
    """Reads a file forward, one field at a time (GGUF is little-endian)."""

    def __init__(self, f):
        self.f = f

    def read(self, n):
        b = self.f.read(n)
        if len(b) != n:
            raise SystemExit(f"{self.f.name}: the file ends where a {n}-byte field was expected")
        return b

    def uint32(self):
        return struct.unpack("<I", self.read(4))[0]

    def uint64(self):
        return struct.unpack("<Q", self.read(8))[0]

    def string(self):
        return self.read(self.uint64()).decode("utf-8", "replace")

    def value(self, kind):
        """One metadata value, by its type number (SCALARS, STRING or ARRAY)."""
        if kind in SCALARS:
            return struct.unpack(SCALARS[kind], self.read(struct.calcsize(SCALARS[kind])))[0]
        if kind == STRING:
            return self.string()
        if kind == ARRAY:
            item, n = self.uint32(), self.uint64()
            return [self.value(item) for _ in range(n)]
        raise SystemExit(f"{self.f.name}: unknown metadata type {kind}")


def read_gguf(path):
    """The header of a GGUF file: {"size", "data_start", "metadata", "tensors"}, each tensor with {"name", "dims", "type",
    "offset", "length"}.

    Quantization types are never interpreted, so a type the gguf package does not know is no problem. A tensor's length is
    the gap to the next tensor (the data of a GGUF is one tensor after another), so it is measured rather than computed.
    """
    path = Path(path)
    h = {"path": str(path), "size": path.stat().st_size}
    with open(path, "rb") as f:
        r = Reader(f)
        if r.read(4) != b"GGUF":
            raise SystemExit(f"{path}: not a GGUF file")
        h["version"] = r.uint32()
        n_tensors, n_kv = r.uint64(), r.uint64()
        h["metadata"] = {}
        for _ in range(n_kv):
            key = r.string()
            h["metadata"][key] = r.value(r.uint32())
        ts = []
        for _ in range(n_tensors):
            name = r.string()
            dims = [r.uint64() for _ in range(r.uint32())]
            ts.append({"name": name, "dims": dims, "type": r.uint32(), "offset": r.uint64()})
        align = int(h["metadata"].get("general.alignment", 32))
        h["data_start"] = (f.tell() + align - 1) // align * align  # the data starts on an alignment boundary
    ts.sort(key=lambda t: t["offset"])
    for i, t in enumerate(ts):
        nxt = ts[i + 1]["offset"] if i + 1 < len(ts) else h["size"] - h["data_start"]
        t["length"] = nxt - t["offset"]
    h["tensors"] = ts
    return h


def layer(h):
    """The output-layer tensor of that header, with its rows, row length and byte range; None when it has none."""
    for name in LAYERS:
        for t in h["tensors"]:
            if t["name"] == name:
                t["rows"] = t["dims"][-1]  # a GGUF weight is stored column first: [columns, rows]
                t["row"] = t["length"] // t["rows"]
                t["start"] = h["data_start"] + t["offset"]
                t["end"] = t["start"] + t["length"]
                if t["rows"] * t["row"] != t["length"]:
                    raise SystemExit(f"{h['path']}: {name} is {t['length']} bytes, not a whole number of rows")
                return t
    return None


# ------------------------------------------------- teaching gguf the types it does not know


def prod(dims):
    n = 1
    for d in dims:
        n *= d
    return n


def guess_quant(ts):
    """The (block, type_size) of an unknown quantization type, from the measured lengths: gguf computes
    length = elements * type_size // block, so look for the pair that gives the measured length of every tensor of that type."""
    for block in (32, 256, 64, 128, 16, 8, 4, 2, 1):
        sizes, ok = set(), True
        for t in ts:
            n = prod(t["dims"])
            if n % block or (t["length"] * block) % n:
                ok = False
                break
            sizes.add(t["length"] * block // n)
        if ok and len(sizes) == 1:
            return block, sizes.pop()
    return None


def patch_gguf(unknown):
    """Add the quantization types the gguf package does not know, for this run only. The repository is not changed."""
    if not unknown:
        return
    from enum import IntEnum
    import gguf.constants as C
    import gguf.gguf_reader as R
    names = {m.name: m.value for m in C.GGMLQuantizationType}
    for t in sorted(unknown):
        names[f"UNKNOWN_{t}"] = t
    new = IntEnum("GGMLQuantizationType", names, module="gguf.constants")
    C.GGMLQuantizationType = new
    R.GGMLQuantizationType = new
    for t, (block, size) in sorted(unknown.items()):
        C.GGML_QUANT_SIZES[new(t)] = (block, size)


def check_gguf(path, h):
    """Every tensor's length as gguf computes it must be the length measured from the header."""
    import gguf
    n = {t.name: int(t.n_bytes) for t in gguf.GGUFReader(str(path)).tensors}
    for t in h["tensors"]:
        if n[t["name"]] != t["length"]:
            raise SystemExit(f"{path}: {t['name']}: gguf computes {n[t['name']]} bytes, the header gives {t['length']};"
                             f" pass --quant-size {t['type']}:BLOCK:BYTES")


def import_kestrom():
    """(kestrom.rows.copy_row, kestrom_verify.weights, kestrom_verify.report), whether or not the packages are installed."""
    try:
        import kestrom_verify  # noqa: F401
    except ImportError:
        root = Path(__file__).resolve().parents[2]  # the repository itself, when nothing is installed
        sys.path[:0] = [str(root / "verify"), str(root / "edit")]
    from kestrom.rows import copy_row
    from kestrom_verify import report, weights
    return copy_row, weights, report


# --------------------------------------------------------------------------- the steps


def sha256(path, chunk=1 << 26):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def read_list(path):
    """The tokens to ban, one per line: "id:N" for token id N. Strings need a Hugging Face tokenizer and are refused here
    (examples/zh-ban/list.py writes the list of ids from a tokenizer)."""
    lines = [x for x in open(path, encoding="utf-8").read().split("\n") if x]
    wanted = [x for x in lines if not x.startswith("id:")]
    if wanted:
        raise SystemExit(f"{path}: {len(wanted)} line(s) are not id:N; use a list of ids (examples/zh-ban/list.py writes one)")
    ids = sorted({int(x[3:]) for x in lines})
    if len(ids) != len(lines):
        raise SystemExit(f"{path}: repeated ids")
    return ids


def step(n, of, msg):
    print(f"[{n}/{of}] {msg}", flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description="ban the listed tokens of a GGUF model's output layer and check the edit")
    p.add_argument("src", help="a GGUF file, or a folder of split GGUF files")
    p.add_argument("dst", help="where the edited model goes: a folder for a folder, a .gguf file for one file")
    p.add_argument("--list", dest="list_file", help="the tokens to ban (default: examples/zh-ban/list.txt of this repository)")
    p.add_argument("--ban-row", default="auto", metavar="N",
                   help="the row the banned rows are set to: a token id, or auto (default) for the first token whose"
                        f" token_type is {UNUSED} (unused)")
    p.add_argument("--report", help="where the check's report goes (default: DST.range.json)")
    p.add_argument("--quant-size", action="append", default=[], metavar="TYPE:BLOCK:BYTES",
                   help="the size of a quantization type gguf does not know, for example 42:32:9 (default: measured)")
    p.add_argument("--copy", action="store_true", help="copy the files that are not edited instead of hard-linking them")
    p.add_argument("--force", action="store_true", help="write over DST when it already exists")
    p.add_argument("--dry-run", action="store_true", help="only read and check; write nothing")
    a = p.parse_args(argv)

    src, dst = Path(a.src), Path(a.dst)
    if not src.exists():
        raise SystemExit(f"no such model: {src}")
    files = sorted(src.glob("*.gguf")) if src.is_dir() else [src]
    if not files:
        raise SystemExit(f"{src}: no .gguf file")
    if src.is_dir() and dst.is_file():
        raise SystemExit(f"{src} is a folder: DST must be a folder")
    if not src.is_dir() and not dst.is_dir() and dst.suffix != ".gguf":
        raise SystemExit(f"{src} is one file: DST must be a .gguf file or a folder")
    list_file = Path(a.list_file or Path(__file__).resolve().parents[2] / "examples" / "zh-ban" / "list.txt")
    if not list_file.exists():
        raise SystemExit(f"no such list: {list_file}")
    report_file = Path(a.report or f"{str(dst).rstrip(os.sep)}{'.range.json' if dst.suffix else '_range.json'}")
    n_steps = 3 if a.dry_run else 7

    step(1, n_steps, f"reading {len(files)} GGUF file(s)")
    headers = {f.name: read_gguf(f) for f in files}
    for name, h in sorted(headers.items()):
        print(f"  {name}: {h['size']:,} bytes, {len(h['tensors'])} tensors, data from {h['data_start']:,}")

    step(2, n_steps, "finding the output layer")
    edited, out = None, None
    for name, h in sorted(headers.items()):
        t = layer(h)
        if t is None:
            print(f"  {name}: no output layer ({len(h['tensors'])} tensors)")
        elif out is not None:
            raise SystemExit(f"{name}: a second output layer; run this tool on one shard at a time")
        else:
            edited, out = name, t
            print(f"  {name}: {t['name']}{', tied to the embedding' if t['name'] != LAYERS[0] else ''}:"
                  f" {t['rows']:,} rows of {t['row']:,} bytes at {t['start']:,}-{t['end']:,}")

    step(3, n_steps, "the vocabulary, the ban row and the list")
    meta = headers[edited]["metadata"]
    tokens, types = meta.get("tokenizer.ggml.tokens", []), meta.get("tokenizer.ggml.token_type", [])
    ids = read_list(list_file)
    print(f"  {list_file.name}: {len(ids):,} ids, {ids[0]} to {ids[-1]}")
    if a.ban_row == "auto":
        if len(types) != len(tokens):
            raise SystemExit(f"{edited} has no token_type: pass --ban-row N (a row no token reaches)")
        ban = next((i for i, t in enumerate(types) if t == UNUSED and i not in set(ids)), None)
        if ban is None:
            raise SystemExit(f"no unused token (token_type {UNUSED}) outside the list: pass --ban-row N")
    else:
        ban = int(a.ban_row)
    if ban >= out["rows"] or ban in ids:
        raise SystemExit(f"the ban row {ban} is outside 0-{out['rows'] - 1} or in the list")
    print(f"  ban row {ban}: {ascii(tokens[ban]) if tokens else '?'}"
          f" token_type={types[ban] if len(types) == len(tokens) else '?'}")
    if a.dry_run:
        print("dry run: nothing written")
        return 0

    step(4, n_steps, "teaching gguf the quantization types it does not know")
    try:
        import gguf.constants as C
    except ImportError:
        raise SystemExit("the gguf package is needed to run kestrom on a GGUF file: pip install gguf")
    known, unknown = {m.value for m in C.GGMLQuantizationType}, {}
    for name, h in sorted(headers.items()):
        by = {}
        for t in h["tensors"]:
            by.setdefault(t["type"], []).append(t)
        for ty, ts in sorted(by.items()):
            if ty in known or ty in unknown:
                continue
            for spec in a.quant_size:
                g, block, size = (int(x) for x in spec.split(":"))
                if g == ty:
                    unknown[ty] = (block, size)
            if ty not in unknown:
                g = guess_quant(ts)
                if g is None:
                    raise SystemExit(f"{name}: cannot guess quantization type {ty}; pass --quant-size {ty}:32:9")
                unknown[ty] = g
            block, size = unknown[ty]
            print(f"  type {ty}: {len(ts)} tensor(s), {size} bytes per block of {block} ({size * 8 / block:.2f} bits)")
    patch_gguf(unknown)
    for f in files:
        check_gguf(f, headers[f.name])
    print("  gguf reads every file")

    step(5, n_steps, f"writing {dst}")
    if dst.exists() and not a.force:
        raise SystemExit(f"{dst} already exists; pass --force to write over it")
    if src.is_dir() and not dst.is_dir():
        dst.mkdir(parents=True)
    copy_row, weights, report = import_kestrom()
    original = src / edited if src.is_dir() else src
    shard = dst / edited if src.is_dir() else dst
    print(f"  the output layer is {weights.dtype(str(original))}")
    changed = copy_row(str(original), str(shard), ids, ban)
    print(f"  {changed:,} rows set to row {ban} of {len(ids):,} listed tokens")
    for f in sorted(p for p in src.iterdir() if p.is_file()) if src.is_dir() else []:
        if f.name == edited:
            continue
        d = dst / f.name
        if d.exists():
            d.unlink()
        if a.copy:
            shutil.copyfile(f, d)
            print(f"  copied {f.name}")
        else:
            try:
                os.link(f, d)
                print(f"  linked {f.name}")
            except OSError:
                shutil.copyfile(f, d)
                print(f"  copied {f.name} (hard links are not available here)")

    step(6, n_steps, "checking the bytes (kestrom-verify range)")
    report_file.parent.mkdir(parents=True, exist_ok=True)
    try:
        report.finish(str(report_file), weights.diff(str(original), str(shard)))
    except SystemExit:
        raise SystemExit(f"the check did not pass; the report is in {report_file}")
    rows = json.load(open(report_file, encoding="utf-8"))["weights"]["changed rows"]
    print(f"  {len(rows):,} changed rows, {rows[0]} to {rows[-1]}: the listed ids exactly: {rows == ids}")
    if rows != ids:
        raise SystemExit(f"the changed rows are not the listed ids; the report is in {report_file}")

    step(7, n_steps, "the other files")
    for f in sorted(p for p in src.iterdir() if p.is_file()) if src.is_dir() else []:
        if f.name == edited:
            continue
        d = dst / f.name
        if os.path.samefile(f, d):
            print(f"  {f.name}: the same file (hard link)")
        else:
            a_, b_ = sha256(f), sha256(d)
            print(f"  {f.name}: copied, SHA-256 {'the same as the original' if a_ == b_ else 'DIFFERENT: ' + b_}")
    print(f"\nreport: {report_file}\nmodel: {dst}")
    print("not measured by this check: that the banned tokens stop appearing, and how low their logits went"
          " (kestrom-verify generate / compare / logits, or your own measure).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
