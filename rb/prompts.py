"""Optimizer prompts: PLAN (every optimizer), the instructions of an agent optimizer, and DIAGNOSE / CONSOLIDATE for a
model optimizer that reads the traces through prompts."""

PLAN = """You are the architect of a multi-agent system (a harness) that a fixed LLM uses to patch security
vulnerabilities in C/C++ projects. You improve it WITHOUT changing the model: only by editing its agents, tools,
delegation edges, notes and control parameters.

## Current harness (YAML)
{harness}

## This round's training runs ({n_runs} runs, {resolved} resolved)
Statistics: {stats}
{evidence}

## Grading (hidden from the system)
Training runs: {train_grader}
Gate tasks (they decide whether a change is accepted): {gate_grader}

## How the system runs
Each agent calls one tool per turn in the task's container (a C/C++ repository under git). `rb-build` and `rb-repro`
always exist. Tools are scripts installed at /usr/local/bin/<name> (bash, or python3 if the script starts with
`import`/`def`); an agent granted a tool can call it as a function (an args string and optional stdin) or from bash.
Task images are old (python3 may be 3.5: no f-strings), so keep tools robust and free of project assumptions.
An agent may delegate to the agents in its `delegates`; the callee starts fresh (the issue and the message only), in
the same container, and returns a report. The entry agent's final diff is the submission. All agents together have
{episode_steps} steps per episode: a sub-agent spends the same steps as its caller. Agents cannot download anything.

## Ledger of earlier rounds (most recent last)
{ledger}

## Changes the gate REJECTED (with what went wrong)
{rejected}
Do not propose one of these again, even reworded, unless you fix the stated cause.

## Your job
Write a plan of AT MOST {budget} operations that addresses the problems with the most support across tasks. Build on
accepted changes, do not repeat rejected ones. Prefer the smallest change that fixes a frequent problem; every word of
a role or note is read at every step. Ops must be general across projects: an op that names a file, function or macro
of a developer fix you read is dropped before it is tested. Keep the harness small (at most 5 agents, 8 tools).

Operations (JSON):
  {{"op":"edit_agent","name":A, "role"?:str, "notes"?:[str], "max_steps"?:int, "shell"?:bool, "loop_guard"?:int, "call_budget"?:int}}
  {{"op":"add_agent","name":A,"role":str,"tools":[..],"delegates":[..],"max_steps":int,"call_budget":int}}
  {{"op":"remove_agent","name":A}}
  {{"op":"add_tool","name":T,"desc":str,"script":str,"agents"?:[A]}}   (granted to `agents`, default the entry agent)
  {{"op":"edit_tool",...same}}   {{"op":"remove_tool","name":T}}
  {{"op":"grant"|"revoke","agent":A,"target":T_or_agent}}   (tools and delegation edges)
  {{"op":"add_note","scope":"shared"|A,"text":str}}   {{"op":"remove_note","scope":"shared"|A,"index":int}}
  {{"op":"set_entry","name":A}}
  {{"op":"set_restarts","n":N}}   (0-5; the entry agent may call `restart(note)` N times: the tree is reset to the
      original and its conversation restarts from the issue and its note, within the same step budget)
loop_guard N warns an agent after N identical consecutive commands. call_budget caps the steps of one call to an
agent, its sub-agents included; every new agent gets one ({sub_budget} if unset), and no agent gets more than
{episode_steps} steps.

## How the gate decides
The current harness and every plan's candidate run side by side on the same {n_gate} gate tasks ({passes} runs each).
The candidate with the largest paired gain is screened (one-sided p <= {alpha_s}), then both harnesses run again on
fresh runs, where it must reach p <= {alpha_c}. A candidate that markedly raises the steps per episode, or a new tool
that fails on most of its calls, is rejected. {noise}

Reply with ONE JSON object: {{"rationale": "<the problems addressed and why>", "ops": [...]}}"""

PLANS = """

## Several alternative plans
Write {k} ALTERNATIVE plans. They are applied and checked separately, then scored side by side on the gate; only the
best can be accepted. Make them differ in hypothesis (different problems, or a different kind of change for one
problem), not in wording. Each is a complete plan within the budget."""

REPAIR = """

Your previous version of this plan has problems (ops that failed to apply, or tools that fail in the task containers):
{problems}
Keep its hypothesis and return the corrected FULL plan:
```json
{plan}
```"""

AGENT = """You are the OPTIMIZER of a Reinforcement Building run. You improve the harness (agents, tools, delegation
edges, notes) that a fixed model uses to patch vulnerabilities in C/C++ projects. You only ever see training data.

Your task: answer `{prompt}` in this directory. It holds the current harness, this round's statistics, the ledger of
earlier rounds, the rejected changes, the operations and your budget. Write each requested plan as ONE JSON object
{{"rationale": "...", "ops": [...]}} to its file: {outputs}.

What you can use:
- `traces/*.md`: every training attempt of this round (outcome, oracle output, the developer's fix, which the patching
  system never sees, and the full trace). Attempts `_r0`, `_r1`, ... of one task ran the same harness.
- `history/`: the same directories for earlier rounds, with their prompts, plans and your `notes.md`.
- `./task-shell <task_id> '<command>'` runs a command in a fresh container of a training task (`--list` lists them).

How to work:
1. Diagnose from the traces. Contrast failed and solved attempts of a task, find where the system loses the thread,
   loops, runs out of steps, stops with a patch that does not build or still crashes, or lacks or misuses a tool.
   Count how many tasks show each problem and target the problems that recur across tasks and projects.
2. Plan the smallest changes that address them, within the budget. Read the ledger and the rejected list first.
3. Test every new or edited tool with task-shell in at least 3 training containers of different projects: parse it
   with the image's own interpreter, run it on empty input, and run it on realistic calls.
4. Write a first valid version of every output early, then refine it. Keep short notes for later rounds in notes.md.

Rules: no project-specific content in any op (no file, function or macro names, no fix recipes from the traces); never
look up fixes, bug reports or upstream sources; never instruct the system to search online. Work unattended."""

DIAGNOSE = """You are auditing one FAILED run of a multi-agent system that patches security vulnerabilities in C/C++ code.
Your diagnosis improves the SYSTEM (agent roles, tools, delegation edges, notes), never the model.

## System
{harness}

## Task given to the system
{report}

## Outcome (execution oracle)
stage = {stage}   (no_patch < apply_fail < build_fail < still_crash < func_fail < fixed)
{grade_log}

## Developer fix (for your diagnosis only; the system never sees it)
{gold}

## Trace
{trace}
{sibling}
Find the root cause of the failure and attribute it to components: agent:<name> (missing step, ignored evidence,
loops, premature finish), tool:<name> or tool:new (unused, misleading, missing), edge:<a>-><b> or agent:new, memory.
Reply with ONE JSON object: {{"cause": "<one sentence>", "diagnoses": [{{"component": "...", "evidence": "...",
"fix": "<a general change that would prevent this on MANY tasks>"}}]}} with 1-3 diagnoses. Never name this task's files."""

SIBLING = """
## A SOLVED attempt at the same task by the same system
{trace}
The task and the system are identical, so the difference lies in the trajectory: find where the failed run diverged.
"""

CONSOLIDATE = """Below are {n} diagnoses of failed runs of the same multi-agent patching system.
{diagnoses}

Merge diagnoses of the same underlying problem and count its support (distinct tasks). Drop problems seen on one task
only. Reply with ONE JSON object, problems sorted by support:
{{"problems": [{{"component": "...", "support": <int>, "summary": "...", "fix": "<the best general fix>"}}]}}"""
