# Roadmap records

[English index](../en/roadmap/README.md) · [Indice italiano](../it/roadmap/README.md) · [Español VE](../es-VE/roadmap/README.md) · [Browse by status](status.md)

Each item has one stable ID and one metadata line. Update that line and its evidence in the owning file. The language indexes link to the same records, and each record carries acceptance criteria in English, Italian and Venezuelan Spanish.

| File | Scope |
| --- | --- |
| [inkling.md](inkling.md) | Inkling build, quality, decode, prefill and drafting |
| [compiler.md](compiler.md) | Compile memory, cost, cache, quantization and gate strategy |
| [runtime.md](runtime.md) | Reliability, tools, Metal, SME and future hardware paths |
| [models.md](models.md) | Long context, Qwen3/Qwen4, future options and comparison |

`P1` covers Inkling and its blockers, `P2` reliability, `P2b` compiler efficiency and `P3` follow-ups. Stages describe the work (`active`, `implemented`, `complete`, `planned`, `deferred`, `experimental`, `conditional`). The `Tiny` and `Real` fields tell you which evidence exists. A `complete` artifact or component still has its own scope, such as a verified download.

For new work, add one record to the domain file and link it from each language index. Keep IDs if titles change. Link source, tests and [measurement evidence](../measurements/evidence.md) in the evidence. Run `python3 tools/roadmap.py` from the repository root after changing records and `python3 tools/roadmap.py --check` to verify the view. Record build time with its workload, coverage and memory. Estimates and earlier timings are comparison points.
