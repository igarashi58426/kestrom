# Licenses

This repository holds two packages under two licenses.

| Path | Package | License | File |
|---|---|---|---|
| `verify/` | `kestrom-verify` | Apache License 2.0 | [verify/LICENSE](verify/LICENSE) |
| `edit/` | `kestrom` | PolyForm Small Business License 1.0.0 (with an additional permission), PolyForm Noncommercial License 1.0.0 or PolyForm Free Trial License 1.0.0, your choice | [edit/LICENSE](edit/LICENSE); commercial terms in [edit/COMMERCIAL.md](edit/COMMERCIAL.md) |
| `docs/`, `examples/`, `tests/`, `tools/`, `paper/`, this file, `README.md` and `CONTRIBUTING.md` | — | Apache License 2.0 | [verify/LICENSE](verify/LICENSE) |

Copyright 2026 CAPH TECH Inc.

The tool in `tools/` is Apache-2.0 like the other non-package files, but running it calls the `kestrom` package, which is
under the PolyForm licenses above: the tool's own code is free to copy, the edit it runs is not.

Models and datasets used in the examples keep their own licenses (Qwen3.5 and Qwen3: Apache-2.0; MATH-500: see its dataset card).
