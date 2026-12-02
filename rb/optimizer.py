"""Optimizers turn a round's training runs into plans of edits. Two kinds share one interface:

- AgentOptimizer runs a coding agent (Claude Code by default) in a workspace that holds the round's traces, the plan
  prompt and the earlier rounds; the agent diagnoses the traces itself, can test tools in fresh training containers
  through `./task-shell`, and writes one JSON file per plan.
- ModelOptimizer uses any chat model: one DIAGNOSE call per failed run, a CONSOLIDATE call, then one call per plan.

Neither ever sees a gate or evaluation run: the workspace holds training data only.
"""
from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from rb import prompts
from rb.llm import LLM

CLAUDE = ("claude -p --model claude-opus-5-5 --permission-mode bypassPermissions --disallowedTools WebFetch WebSearch "
          "--output-format stream-json --verbose")


def render(row: dict, budget: int = 80_000) -> str:
    """A trace, every event in order; long thoughts and outputs are trimmed with one cap, shrunk until it fits."""
    def trim(s: str, n: int) -> str:
        return s if len(s) <= n else f"{s[:n // 3]}\n...[{len(s) - n} chars trimmed]...\n{s[-(2 * n) // 3:]}"

    def build(cap: int) -> str:
        out = []
        for i, e in enumerate(row["events"], 1):
            head = f"{i}. [{e['agent']}"
            if e["kind"] == "bash":
                out.append(f"{head}] {trim(e['thought'], cap // 2)}\n$ {trim(e['cmd'], max(cap, 300))}\n{trim(e['obs'], cap)}")
            elif e["kind"] == "delegate":
                out.append(f"{head} -> {e['to']}] {trim(e['message'], cap)}")
            elif e["kind"] == "finish":
                out.append(f"{head} finish] {trim(e['report'], cap)}")
            else:
                out.append(f"{head}] <{e['kind']}> {trim(e.get('obs') or e.get('note') or '', cap)}")
        return "\n\n".join(out)
    cap = 4000
    while len(text := build(cap)) > budget and cap > 60:
        cap = int(cap * 0.7)
    return text if len(text) <= budget else text[: budget // 3] + "\n...[middle elided]...\n" + text[-2 * budget // 3:]


def valid(plan) -> bool:
    return isinstance(plan, dict) and isinstance(plan.get("ops"), list)


def parse_json(text: str) -> dict | None:
    m = re.search(r"```json\s*(.*?)```", text, re.S) or re.search(r"(\{.*\})", text, re.S)
    try:
        return json.loads(m.group(1)) if m else None
    except json.JSONDecodeError:
        return None


class AgentOptimizer:
    def __init__(self, train: str, cmd: str = CLAUDE, timeout: int = 3600, tries: int = 3):
        self.train, self.cmd, self.timeout, self.tries = train, cmd, timeout, tries

    def evidence(self, rows: list[dict], tasks: dict, ws: Path, harness) -> str:
        (ws / "traces").mkdir(parents=True, exist_ok=True)
        for r in rows:
            gold = tasks[r["task_id"]].meta.get("gold") or "(not available)"
            (ws / "traces" / f"{r['task_id'].replace('#', '_')}.md").write_text(
                f"# {r['task_id']} ({r['project']})  stage={r['stage']}  steps={r['steps']}\n\n## Oracle output (tail)\n"
                f"{r['grade_log'][-3000:]}\n\n## Developer fix (the patching system never sees it)\n{gold[:6000]}\n\n"
                f"## Trace\n{render(r)}\n")
        return "Diagnose the attempts in traces/ yourself (one file per attempt)."

    def ask(self, ws: Path, name: str, prompt: str, outputs: list[str]) -> dict:
        """Write <name>_prompt.md, run the agent until every output is a valid plan (an empty plan after `tries`)."""
        self._workspace(ws)
        (ws / f"{name}_prompt.md").write_text(prompt)
        files = {o: ws / f"{o}.json" for o in outputs}
        for i in range(self.tries):
            todo = [o for o, f in files.items() if not self._load(f)]
            if not todo:
                break
            text = prompts.AGENT.format(prompt=f"{name}_prompt.md", outputs=", ".join(f"{o}.json" for o in todo))
            print(f"optimizer: {ws}/{name} call {i + 1}/{self.tries}", flush=True)
            with open(ws / f"{name}.log", "a") as log:
                try:
                    subprocess.run(self.cmd, shell=True, cwd=ws, input=text.encode(), stdout=log, stderr=subprocess.STDOUT,
                                   timeout=self.timeout)
                except subprocess.TimeoutExpired:
                    log.write(f"\n[killed after {self.timeout} s]\n")
        return {o: self._load(f) or {"rationale": f"no valid plan after {self.tries} calls", "ops": []} for o, f in files.items()}

    @staticmethod
    def _load(f: Path) -> dict | None:
        try:
            plan = json.loads(f.read_text())
        except (OSError, json.JSONDecodeError):
            return None
        return plan if valid(plan) else None

    def _workspace(self, ws: Path) -> None:
        shell = ws / "task-shell"
        if not shell.exists():
            root = Path(__file__).resolve().parents[1]
            shell.write_text(f"#!/bin/sh\nPYTHONPATH={shlex.quote(str(root))} exec {shlex.quote(sys.executable)} -m "
                             f"rb.taskshell --tasks {shlex.quote(self.train)} \"$@\"\n")
            shell.chmod(0o755)
        hist = ws / "history"
        hist.mkdir(exist_ok=True)
        for d in sorted(ws.parents[1].glob("r[0-9][0-9][0-9]/opt")):   # earlier rounds' workspaces only
            if d != ws and not (hist / d.parent.name).exists():
                os.symlink(os.path.relpath(d, hist), hist / d.parent.name)


class ModelOptimizer:
    def __init__(self, llm: LLM, workers: int = 8):
        self.llm, self.workers = llm, workers

    def evidence(self, rows: list[dict], tasks: dict, ws: Path, harness) -> str:
        cache = ws / "problems.json"
        if cache.exists():
            return cache.read_text()
        solved = {}
        for r in rows:
            if r["resolved"]:
                solved.setdefault(r["task_id"].split("#")[0], r)

        def diagnose(r):
            t, sib = tasks[r["task_id"]], solved.get(r["task_id"].split("#")[0])
            reply = parse_json(self.llm.chat(prompts.DIAGNOSE.format(
                harness=harness.dump(), report=t.report[:6000], stage=r["stage"], grade_log=r["grade_log"][-2000:],
                gold=(t.meta.get("gold") or "(not available)")[:6000], trace=render(r, 40_000),
                sibling=prompts.SIBLING.format(trace=render(sib, 20_000)) if sib else "")))
            return (reply or {}) | {"run": r["task_id"]}
        with ThreadPoolExecutor(self.workers) as ex:
            diags = list(ex.map(diagnose, [r for r in rows if not r["resolved"]]))
        problems = parse_json(self.llm.chat(prompts.CONSOLIDATE.format(
            n=len(diags), diagnoses="\n".join(json.dumps(d) for d in diags)))) or {}
        ws.mkdir(parents=True, exist_ok=True)
        (ws / "diagnoses.jsonl").write_text("".join(json.dumps(d) + "\n" for d in diags))
        text = "Problems found in the failed runs (support = tasks):\n" + json.dumps(problems.get("problems", []), indent=1)
        cache.write_text(text)
        return text

    def ask(self, ws: Path, name: str, prompt: str, outputs: list[str]) -> dict:
        plans = {}
        for k, o in enumerate(outputs, 1):
            f = ws / f"{o}.json"
            if f.exists():
                plans[o] = json.loads(f.read_text())
                continue
            earlier = "".join(f"\n- alternative {j}: {str(p.get('rationale', ''))[:400]}" for j, p in enumerate(plans.values(), 1))
            note = f"\n\nThis call writes alternative {k} of {len(outputs)}. Already written:{earlier}" if len(outputs) > 1 and earlier else ""
            plan = next((p for p in (parse_json(self.llm.chat(prompt + note)) for _ in range(3)) if valid(p)),
                        {"rationale": "no valid plan", "ops": []})
            f.write_text(json.dumps(plan, indent=1))
            plans[o] = plan
        return plans
