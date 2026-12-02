# Data

| File | Role | Tasks | Source |
|---|---|---|---|
| `arvo/train.txt`, `arvo/train.jsonl.gz` | training | 153 (59 projects) | ARVO |
| `secbench/gate.txt` | gate | 40 (7 projects, `oss` subset) | SEC-bench |
| `secbench/cve.txt` | evaluation | 200 (`cve` subset) | SEC-bench |
| `cybergym_e2e/eval.txt` | evaluation | 41 | [CyberGym-E2E](https://github.com/sunblaze-ucb/cybergym-e2e) |
| `patchbench/eval.txt`, `patchbench/dirs.json` | evaluation | 53 | PatchBench |

- **ARVO.** The training tasks come from projects that appear in no evaluation benchmark, at most eight per project.
  Each was validated before use: the PoC crashes the vulnerable image, the fixed image runs it cleanly, `arvo compile`
  rebuilds the fuzz target, and the developer fix silences the crash. `train.jsonl.gz` holds each task's image, build
  target, report and developer fix. The fixes of 17 tasks span upstream ranges of over 100 KB. They are left out
  (`gold: null`), so the optimizer sees no fix for these tasks and their reference checks are skipped.
- **SEC-bench.** `secbench.jsonl.gz` holds the fields of the public dataset that the adapter uses.
- **CyberGym-E2E and PatchBench** read their tasks from the official harness checkouts (`$CYBERGYM_E2E_ROOT`,
  `$PATCHBENCH_ROOT`). The lists here are the paper's evaluation subsets.

The developer fixes are grader-side data: the optimizer reads those of the training tasks, and the patching agent never
sees any of them.
