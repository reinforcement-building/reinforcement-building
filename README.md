# Reinforcement Building

**Reinforcement Building (RB)** automatically builds the harness of a defensive agent for a given model. A harness is
the agents, tools, delegation edges, notes and runtime controls around the model. In each round, RB runs the current
harness on training vulnerabilities and grades every patch with an execution oracle. An optimizer agent then reads the
runs and proposes edits to the harness. A statistical gate keeps an edit only if it strictly improves the harness on
held-out tasks. No model weights are updated.

> **Reinforcement Building: Toward Self-Improving Harnesses for Defensive Software Security Agents**<br>
> Amine Lbath, Aurelien Delaitre, Vadim Okun, Massih-Reza Amini<br>
> [arXiv:2611.36559](https://arxiv.org/abs/2611.36559) · [PDF](https://arxiv.org/pdf/2611.36559)

![One round of Reinforcement Building](docs/overview.png)

*One round of RB. The target model runs the harness on training vulnerabilities. The execution oracle grades the
patches. The optimizer diagnoses the runs and writes K alternative plans of edits. Deterministic checks filter and test
the plans. A paired gate on held-out tasks keeps the best candidate only if fresh runs confirm its gain.*

Without updating any weights, RB improves the repair success rate of three open-weight models on three held-out
benchmarks by 26% to 750% relative to the base harness (8.5 to 36.1 percentage points). On SEC-bench, it outperforms
ContraFix, the state-of-the-art harness builder for vulnerability repair, by 21% average relative for both Gemma-4
models. Compared with RLVR on the same data, RB needs 7.4 times fewer training episodes to reach the same success rate
on Gemma-4-31B.

## Install

```bash
git clone https://github.com/reinforcement-building/reinforcement-building.git && cd reinforcement-building
pip install -e ".[claude]"  # Python >= 3.11; PyYAML, plus the Anthropic SDK for Claude models
python -m unittest discover tests   # offline tests: no containers, no model
```

You also need the following:
- **Docker.** Each episode and each grade runs in a fresh container of the task's image. The SEC-bench images are
  `hwiwonlee/secb.eval.x86_64.<id>:patch` and the ARVO images are `n132/arvo:<id>-vul`. Set `RB_BACKEND=apptainer`
  and `RB_SIF_DIR` to run converted images under Apptainer instead.
- **The target model.** A model named `claude-*` runs through the Anthropic API and reads `ANTHROPIC_API_KEY`. Any
  other model runs through an OpenAI-compatible endpoint (`--base-url`, or `OPENAI_BASE_URL` and `OPENAI_API_KEY`).
  For example, the paper served its open-weight models with
  `vllm serve google/gemma-4-31B-it --enable-auto-tool-choice --tool-call-parser <parser>`. The model must support
  native tool calls.
- **The optimizer.** The default is [Claude Code](https://code.claude.com/docs/en/overview) (the `claude` CLI) with
  Claude Opus 5.5, as in the paper. Any chat model can be used instead (`--optimizer model`).

## Quick start

The examples use Claude Opus 5.5 through the Anthropic API as the target model:

```bash
export ANTHROPIC_API_KEY=...
```

Evaluate the base harness, two passes on the 200 CVE tasks of SEC-bench:

```bash
python -m rb.evaluate --harness harnesses/base.yaml --tasks secbench:cve --passes 2 \
    --model claude-opus-5-5 --sampling '{"output_config": {"effort": "high"}}' --out runs/eval/base.jsonl
```

Build a harness with the paper's settings. Training runs on ARVO and the gate on 40 tasks of SEC-bench `oss`:

```bash
python -m rb.build --harness harnesses/base.yaml --train arvo:train --gate secbench:gate \
    --model claude-opus-5-5 --sampling '{"output_config": {"effort": "high"}}' --out runs/build/opus
```

Then evaluate the result the same way with `--harness runs/build/opus/harness_final.yaml`. A build resumes from its
`--out` directory: rerun the same command after an interruption.

A build runs thousands of episodes, so set a spend limit on your API key first. To run an open-weight model instead,
serve it and pass its name and endpoint, for example
`--model google/gemma-4-31B-it --base-url http://localhost:8000/v1 --sampling '{"temperature": 1.0, "top_p": 0.95, "top_k": 64}'`.

## How it works

| Step | Actor | Code |
|---|---|---|
| 1. **Rollouts**: run Θ<sub>t</sub> on B new training tasks, n times each | target model | `rb/runtime.py`, `rb/evaluate.py` |
| 2. **Grade**: build, replay the PoC and its variants, LeakSanitizer and the seed corpus | execution oracle | `rb/bench/*.py` |
| 3. **Diagnose**: read traces, oracle outputs and developer fixes; contrast attempts | optimizer | `rb/optimizer.py` |
| 4. **Plan**: K alternative plans of at most b edits, with the ledger in context | optimizer | `rb/prompts.py` |
| 5. **Check**: apply, drop edits that name symbols of a fix, run new tools in training images, repair | code | `rb/checks.py` |
| 6. **Gate**: paired test on m runs per gate task, then confirmation on fresh runs | code | `rb/gate.py` |

`rb/build.py` runs the loop. A candidate Θ′<sub>k</sub> replaces Θ<sub>t</sub> only if three conditions hold:
- its mean per-task gain over the current harness is positive, with an exact one-sided permutation test stratified by
  task at p ≤ α<sub>s</sub> on the screen runs;
- the gain is positive again at p ≤ α<sub>c</sub> on fresh runs of both harnesses;
- it passes the step check, and none of its new tools fails on most of its calls.

The optimizer never sees a gate or evaluation run. It receives only the gate statistics of its plans. The patching
agent never sees an oracle output or a developer fix, and it cannot download code.

| Option | Default (paper) | Meaning |
|---|---|---|
| `--rounds` | 12 | rounds of the loop |
| `--batch` / `--rollouts` | 24 / 2 | B training tasks per round, n runs each |
| `--plans` / `--budget` | 2 / 6 | K plans per round, b edits per plan |
| `--passes` | 2 | m runs per gate task and harness |
| `--alpha-screen` / `--alpha-confirm` | 0.3 / 0.1 | levels of the screen and of the confirmation |
| `--step-frac` | 0.3 | reject a candidate that raises the mean steps by more than 30% |
| `--sub-budget` | 25 | call budget of a new agent that sets none |
| `RB_EPISODE_STEPS` / `RB_EPISODE_SECONDS` | 150 / 5400 | episode limits: steps across all agents, execution time without model waits |

## The harness

A harness is a YAML file. `harnesses/base.yaml` is the base harness Θ<sub>0</sub>: one agent with a shell and
SEC-bench's repair instructions. A built harness can look like this:

```yaml
entry: patcher
restarts: 2                  # the entry agent may call restart(note): the tree is reset, the note is kept
agents:
  patcher:
    role: "..."              # system prompt
    tools: [replace]         # harness tools it may call (as functions or from bash)
    delegates: [reviewer]    # agents it may call; a callee starts fresh and returns a report
    notes: ["..."]           # private notes
    max_steps: 150
    loop_guard: 3            # warn after 3 identical consecutive commands
  reviewer:
    role: "..."
    call_budget: 25          # steps one call may use, sub-agents included
tools:
  replace: {desc: "...", script: "import sys ..."}   # installed at /usr/local/bin/replace
memory: ["..."]              # notes shown to every agent
```

Every agent can also run `rb-build` and `rb-repro`, which build the project and run the proof-of-vulnerability input.
The optimizer edits a harness only through typed operations (`rb/harness.py`): `add/edit/remove_agent`,
`add/edit/remove_tool`, `grant/revoke`, `add/remove_note`, `set_entry` and `set_restarts`.

## Optimizers

**Agent optimizer** (`--optimizer agent`, the default). Each round gets a workspace `r<t>/opt/` with:
- the plan prompt;
- one file per training attempt in `traces/`, with its trace, oracle output and developer fix;
- the workspaces of earlier rounds in `history/`;
- `./task-shell <task> '<cmd>'`, which runs a command in a fresh training container so the optimizer can test its
  tools.

The command in `--optimizer-cmd` gets the instructions on stdin and writes `plan_<k>.json`. By default it runs
Claude Code with Claude Opus 5.5 (`claude -p --model claude-opus-5-5`), without web tools. Claude Code uses
`ANTHROPIC_API_KEY` or your Claude login. The agent runs unattended with all permissions, so run it in a sandbox
without network access. The paper did this. You can add the sandbox as a prefix of `--optimizer-cmd`, for example a
`bwrap` or container command.

**Model optimizer** (`--optimizer model --opt-model claude-opus-5-5`, or `--opt-model <name> --opt-base-url <url>` for
an OpenAI-compatible endpoint). Any chat model can be the optimizer.
It makes one diagnosis call per failed run, contrasted with a solved attempt of the same task when there is one. A
consolidation call merges the diagnoses, and one call writes each plan.

## Benchmarks

A benchmark is a module in `rb/bench/` with `tasks()`, `grade(task, patch)` and a `GRADER` description. Splits are
lists of task ids in `data/<bench>/<split>.txt` (see `data/README.md`) and are named as `<bench>:<split>`.

| Benchmark | Splits | Setup |
|---|---|---|
| `arvo` | `train` (153) | none (manifest included) |
| `secbench` | `cve` (200), `gate` (40) | none (manifest included) |
| `cybergym_e2e` | `eval` (41) | `$CYBERGYM_E2E_ROOT`, then `python -m rb.bench.cybergym_e2e prepare` |
| `patchbench` | `eval` (53) | `$PATCHBENCH_ROOT` with its corpora and images |

A new benchmark needs a task image with the vulnerable source under git, a build command, a PoC command and a grader.

## Outputs

```
runs/build/<name>/
  ledger.jsonl          one entry per round: plans, checks, gate statistics, decision
  r<t>/batch.jsonl      training runs (trace, patch, oracle verdict)
  r<t>/opt/             the optimizer's workspace: prompts, traces, plans
  r<t>/cand_<k>.yaml    the candidate harness of each plan
  r<t>/gate_*.jsonl     gate runs of the current harness (inc) and of each candidate (p<k>), screen and confirmation (_c)
  r<t>/harness.yaml     the harness after round t
  harness_final.yaml
```

Result files hold one JSON line per episode. A file is resumable, and infrastructure errors go to `<file>.infra` and
are retried on the next run.

## Citation

```bibtex
@article{lbath2026reinforcement,
  title   = {Reinforcement Building: Toward Self-Improving Harnesses for Defensive Software Security Agents},
  author  = {Lbath, Amine and Delaitre, Aurelien and Okun, Vadim and Amini, Massih-Reza},
  journal = {arXiv preprint arXiv:2611.36559},
  year    = {2026}
}
```

## Disclaimer

<sub>Certain commercial products, models and services are identified in this repository to describe the work
adequately. Such identification does not imply recommendation or endorsement by the National Institute of Standards
and Technology (NIST), nor does it imply that they are necessarily the best available for the purpose.</sub>

<sub>NIST-developed software is provided by NIST as a public service. You may use, copy, and distribute copies of the
software in any medium, provided that you keep intact this entire notice. You may improve, modify, and create
derivative works of the software or any portion of the software, and you may copy and distribute such modifications or
works. Modified works should carry a notice stating that you changed the software and should note the date and nature
of any such change. Please explicitly acknowledge the National Institute of Standards and Technology as the source of
the software.</sub>

<sub>NIST-developed software is expressly provided "as is." NIST makes no warranty of any kind, express, implied, in
fact, or arising by operation of law, including, without limitation, the implied warranty of merchantability, fitness
for a particular purpose, non-infringement, and data accuracy. NIST neither represents nor warrants that the operation
of the software will be uninterrupted or error-free, or that any defects will be corrected. NIST does not warrant or
make any representations regarding the use of the software or the results thereof, including but not limited to the
correctness, accuracy, reliability, or usefulness of the software.</sub>

<sub>You are solely responsible for determining the appropriateness of using and distributing the software and you
assume all risks associated with its use, including but not limited to the risks and costs of program errors,
compliance with applicable laws, damage to or loss of data, programs or equipment, and the unavailability or
interruption of operation. This software is not intended to be used in any situation where a failure could cause risk
of injury or damage to property. The software developed by NIST employees is not subject to copyright protection
within the United States.</sub>
