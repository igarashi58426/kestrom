# extracting-chinese

English first; the Japanese version follows (日本語は後半)。

One command that bans a list of tokens in a GGUF model's output layer and checks the edit: it writes the model with
`kestrom rows ban` and runs the `kestrom-verify range` (W) check over it, so the answer to "only the rows I meant, and
nothing else moved" is in the report. It changes nothing in this repository and only reads the model you point at.

```shell
python tools/extracting-chinese/extracting-chinese.py SRC DST
       [--list LIST.txt] [--ban-row N] [--report REPORT.json]
       [--quant-size TYPE:BLOCK:BYTES] [--copy] [--force] [--dry-run]
```

| | |
| --- | --- |
| `SRC` | a GGUF file, or a folder of split GGUF files |
| `DST` | where the edited model goes: a folder for a folder, a `.gguf` file for one file |
| `--list` | the tokens to ban, one `id:N` per line (default: `examples/zh-ban/list.txt`) |
| `--ban-row` | the row the banned rows are set to: a token id, or `auto` (default) for the first token whose `token_type` is 5 (unused) |
| `--report` | where the check's report goes (default: `DST.range.json`, or `DST_range.json` for a folder) |
| `--quant-size` | the size of a quantization type the [gguf](https://pypi.org/project/gguf/) package does not know, `42:32:9` (default: measured from the file) |
| `--copy` | copy the files that are not edited instead of hard-linking them |
| `--force` | write over `DST` when it already exists |
| `--dry-run` | read and check, write nothing |

Needs Python 3, numpy and gguf; `kestrom` and `kestrom-verify` are read from the repository when they are not installed.
A split model needs about the size of one shard of free space: the edited shard is a copy, the rest are hard links
(`--copy` when links are refused, which costs the whole model).

```
python tools/extracting-chinese/extracting-chinese.py models/qwen3-8b --dry-run   # read and check only
python tools/extracting-chinese/extracting-chinese.py models/qwen3-8b models/qwen3-8b-ban
```

## What the seven steps do

1. **Read the headers** with the tool's own GGUF reader, which never interprets a quantization type, so a file holding a
   type gguf does not know is still readable. A tensor's length is the gap to the next tensor, since the data of a GGUF is
   one tensor after another.
2. **Find the output layer**: `output.weight`, or `token_embd.weight` when it is tied to the embedding (said out loud,
   because a changed row there is also a changed input). A second output layer in another shard stops the run.
3. **Check the vocabulary, the ban row and the list**: the ban row is the first token whose `token_type` is 5 (unused) and
   that is not itself banned, usually a `[PAD]` row, which no token reaches and which carries no language. The list is
   `id:` lines; strings would need a Hugging Face tokenizer, which `examples/zh-ban/list.py` uses to write the ids.
4. **Teach gguf the types it does not know, for this run only.** gguf computes a quantized tensor's length as
   `elements * type_size // block`, so the pair `(block, type_size)` is searched for among the tensors of that type until
   it gives their measured length; `--quant-size` states it instead. gguf then has to compute the measured length of every
   tensor in the model, which is the check that the pair is right. A type that is not in gguf's table otherwise stops every
   kestrom command on that file with `KeyError`.
5. **Write `DST`**: the edited shard, then the other files as hard links (`--copy` makes copies).
6. **Check the bytes**: `kestrom-verify`'s W over the two shards, and that the report's changed rows are exactly the listed
   ids, in the same order.
7. **Check the other files**: the same file (hard link), or the same SHA-256 as the original.

## What the check does not say

W says which rows of the output layer changed and that no other byte moved. It does not say that the banned tokens stop
appearing, or how low their logits went: that needs a runtime, `kestrom-verify generate` / `compare` / `logits`, or your own
measure. A ban row of `[PAD]` (token_type 5) is the usual choice, and the reason the banned rows go low is that `[PAD]` is
already pushed down by the loss.

## One run, to show the output

A 2-shard model, vocabulary 248,320, output layer `output.weight` Q5_K (1,760 bytes per row), 25,451 ids from
`examples/zh-ban/list.txt`, ban row 248077 `[PAD248077]` (token_type 5), 202 tensors in a quantization type gguf 0.19 does
not know, measured as 9 bytes per block of 32 (2.25 bits per element):

```
[4/7] teaching gguf the quantization types it does not know
  type 42: 202 tensor(s), 9 bytes per block of 32 (2.25 bits)
  gguf reads every file
[5/7] writing models/qwen3-8b-ban
  the output layer is Q5_K
  25,451 rows set to row 248077 of 25,451 listed tokens
[6/7] checking the bytes (kestrom-verify range)
W the files equal but for the changed rows of the output layer: 1 of 1 PASS
  25,451 changed rows, 95761 to 247802: the listed ids exactly: True
```

Wall clock 2 m 56 s: the edit copies the 37.6 GB shard and writes the rows, the check reads both shards again.

## When it stops

| message | what to do |
| --- | --- |
| `cannot guess quantization type N` | the tensors of that type do not share one block size; pass `--quant-size N:BLOCK:BYTES` |
| `gguf computes X bytes, the header gives Y` | same: `--quant-size`, then the run continues |
| `no unused token (token_type 5) outside the list` | pass `--ban-row N`, an id whose row carries no language |
| `a second output layer` | the shards each hold an output layer; run the tool on one shard at a time |
| `N line(s) are not id:N` | write the list of ids with `examples/zh-ban/list.py` |
| `DST already exists` | `--force`, or choose another `DST` |
| the changed rows are not the listed ids | the list and the model do not match: check `--list` against the model's vocabulary |

## Test

```
python -m pytest -q tests/test_extracting_chinese.py
```

It builds a two-shard model in a temporary folder, with `output.weight` in a quantization type gguf does not know, and
checks that the tool measures that type, changes only the listed rows (byte by byte, at the offsets its own reader
reports), links the other files, and writes a report whose changed rows are the listed ids. `--dry-run` writes nothing, and
a second output layer stops the run. Skipped when gguf is not installed, which is the case in CI.

---

# extracting-chinese（日本語）

GGUF モデルの出力層において、指定したトークン群を禁止（除外）するスクリプト。
このコマンドは、`kestrom rows ban` を用いてモデルを書き換えた上で、`kestrom-verify range` (W) チェックを実行する。
そのレポートを確認することで、「意図した行のみが変更され、それ以外の箇所には一切変更が加えられていないか」を検証できる。
本リポジトリ内のファイルには一切変更を加えず、指定されたモデルを読み取るのみの動作となる。

```shell
python tools/extracting-chinese/extracting-chinese.py SRC DST
       [--list LIST.txt] [--ban-row N] [--report REPORT.json]
       [--quant-size TYPE:BLOCK:BYTES] [--copy] [--force] [--dry-run]
```

| | |
| --- | --- |
| `SRC` | GGUF ファイル1つ、または分割 GGUF のフォルダ |
| `DST` | 編集後モデルの書き先: フォルダならフォルダ、1ファイルなら `.gguf` ファイル |
| `--list` | 禁止するトークン、1行に `id:N`（既定: `examples/zh-ban/list.txt`） |
| `--ban-row` | 禁止行を置き換える行: トークンID、または `auto`（既定）で `token_type` が 5（未使用）の最初のトークン |
| `--report` | 検査レポートの書き先（既定: `DST.range.json`、フォルダなら `DST_range.json`） |
| `--quant-size` | [gguf](https://pypi.org/project/gguf/) パッケージが知らない量子化型のサイズ、`42:32:9`（既定: ファイルから計測） |
| `--copy` | 編集しないファイルをハードリンクではなくコピーする |
| `--force` | `DST` が既に存在しても上書きする |
| `--dry-run` | 読み取りと確認だけ、何も書かない |

Python 3、numpy、gguf が必要。`kestrom` と `kestrom-verify` は未導入ならリポジトリのフォルダから読み込む。
分割モデルでは編集する shard 1つ分の空き容量が必要である: 編集される shard はコピーになり、他はハードリンクになるため
（リンクが作れない環境では `--copy` を使うが、その場合はモデル全体の容量が必要になる）。

```
python tools/extracting-chinese/extracting-chinese.py models/qwen3-8b --dry-run   # 読み取りと確認だけ
python tools/extracting-chinese/extracting-chinese.py models/qwen3-8b models/qwen3-8b-ban
```

## 7つのステップがやっていること

1. **ヘッダを読む**: ツール自身の GGUF リーダーで読む。量子化型を一切解釈しないので、gguf が知らない型を含むファイルで
   も読める。各 tensor の長さは「次の tensor までの間隔」である（GGUF のデータ部は tensor が順番に並ぶだけ）。
2. **出力層を探す**: `output.weight`、埋め込みと共有されている場合は `token_embd.weight`（そちらでは行を変えると入力も
   変わるため、出力層が埋め込みであることは表示する）。別の shard にも出力層があれば実行を止める。
3. **語彙・ban行・リストの確認**: ban行は `token_type` が 5（未使用）でかつ禁止リストに入っていない最初のトークン。
   通常 `[PAD]` の行で、どのトークンも到達せず、言語の意味も持たない。リストは `id:` 行のみ。文字列は Hugging Face
   のトークナイザが必要なので、ID のリストは `examples/zh-ban/list.py` で作る。
4. **gguf が知らない型を、その実行限りで教える。** gguf は量子化 tensor の長さを `要素数 * type_size // block` で計算
   するので、その型の tensor 群から `(block, type_size)` の組を実測長に合うまで探す。`--quant-size` で直接指定も
   できる。その後、gguf がモデルの全 tensor で実測長と同じ値を計算するはずで、それが組の正しさの検証となる。
   gguf の表に無い型のファイルは、kestrom のどのコマンドも `KeyError` で止まる。
5. **`DST` に書く**: 編集した shard、続いて他のファイルをハードリンク（`--copy` でコピー）。
6. **バイトを検査**: 2つの shard で `kestrom-verify` の W、そしてレポートの「変わった行」がリストのIDと完全に
   （同じ順序で）一致すること。
7. **他のファイルを確認**: 同じファイル（ハードリンク）、または元と同じ SHA-256。

## 検査

Wは、出力層のどの行が変化したか、そしてそれ以外のバイトは一切変化していないことを示している。
ただし、禁止されたトークンが出現しなくなるのか、あるいはそれらのロジットがどの程度まで低下したのかについては示されていない。
これを確認するには、`kestrom-verify generate` / `compare` / `logits` といった実行時のツールを使用するか、あるいは独自の手法で測定する必要がある。
通常は `[PAD]`（トークンタイプ5）に対応する行を禁止対象として指定する。
禁止対象の行のロジット値が低下するのは、`[PAD]` が損失（loss）の計算過程ですでに低い値に押し下げられているためである。


## 実行例

2分割のモデル、語彙 248,320、出力層 `output.weight` Q5_K（1行 1,760 バイト）、`examples/zh-ban/list.txt` の 25,451 ID、
ban行 248077 `[PAD248077]`（token_type 5）、gguf 0.19 が知らない量子化型の tensor 202個（実測: 32要素につき9バイト＝
1要素2.25ビット）:

```
[4/7] teaching gguf the quantization types it does not know
  type 42: 202 tensor(s), 9 bytes per block of 32 (2.25 bits)
  gguf reads every file
[5/7] writing models/qwen3-8b-ban
  the output layer is Q5_K
  25,451 rows set to row 248077 of 25,451 listed tokens
[6/7] checking the bytes (kestrom-verify range)
W the files equal but for the changed rows of the output layer: 1 of 1 PASS
  25,451 changed rows, 95761 to 247802: the listed ids exactly: True
```

実時間 2分56秒: 編集は 37.6 GB の shard をコピーして行を書き換え、検査は2つの shard を再び読む。

## 止まるときの見方

| 表示 | 対処 |
| --- | --- |
| `cannot guess quantization type N` | その型の tensor 群で block サイズが揃っていない: `--quant-size N:BLOCK:BYTES` を渡す |
| `gguf computes X bytes, the header gives Y` | 同じく `--quant-size` を渡して続行 |
| `no unused token (token_type 5) outside the list` | `--ban-row N` で、言語の意味を持たない行のIDを指定 |
| `a second output layer` | 各 shard に出力層がある: shard を1つずつ実行する |
| `N line(s) are not id:N` | `examples/zh-ban/list.py` でIDのリストを作る |
| `DST already exists` | `--force`、または `DST` を変える |
| 変わった行がリストのIDと一致しない | リストとモデルが合っていない: `--list` をモデルの語彙と突き合わせる |

## テスト

```
python -m pytest -q tests/test_extracting_chinese.py
```

2シャードモデル、語彙数248,320、出力層 `output.weight` はQ5_K（1行あたり1,760バイト）。
`examples/zh-ban/list.txt` に基づき25,451個のIDを除外（うち248077行目の `[PAD248077]`（トークンタイプ5）を含む）。
GGUF 0.19形式では未定義の量子化タイプを持つテンソルが202個含まれており、これらは32要素のブロックあたり9バイト（1要素あたり2.25ビット）として計測される。
