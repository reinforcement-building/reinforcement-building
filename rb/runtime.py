"""Runs a harness on one task inside the task's container and returns the episode: the patch and the trace.

Agents act through native tool calls: `bash`, the harness's own tools, `delegate` to a teammate, `restart` (entry agent,
when the harness allows it) and `finish`. A fenced bash block in the reply is accepted as a fallback. An episode ends
when the entry agent finishes, after EPISODE_STEPS steps across all agents, or after EPISODE_SECONDS of execution time
(time spent waiting for the model excluded). An episode that the clock ended is an infrastructure error, not a failure.
"""
from __future__ import annotations

import json
import os
import re
import shlex
import time
from dataclasses import dataclass, field

from rb.bench import Task
from rb.container import Container
from rb.harness import Harness
from rb.llm import LLM, ContextOverflow

EPISODE_STEPS = int(os.environ.get("RB_EPISODE_STEPS", "150"))
EPISODE_SECONDS = int(os.environ.get("RB_EPISODE_SECONDS", "5400"))
OBS_CAP, LOG_CAP, NOTE_CAP, MAX_DEPTH = 5000, 1500, 1500, 3
# Containers keep the network that builds need, but an agent may not download code: upstream holds the fix.
FETCH = re.compile(r"\b(curl|wget|aria2c|git\s+(clone|fetch|pull|ls-remote|remote\s+add|submodule\s+add)|"
                   r"pip3?\s+(download|install)|apt(-get)?\s+(install|download|source)|urllib|requests\.get|"
                   r"http\.client|socket\.create_connection|nc\s+-|ssh\s|scp\s)\b")
BUILTIN = {"rb-build": "rebuild the project from the current source tree",
           "rb-repro": "run the proof-of-vulnerability input; sanitizer output means the vulnerability is still present"}
BLOCK = re.compile(r"```(?:bash|sh|shell)?[ \t]*\n(.*?)```", re.S)
# Build products never enter the patch: generated names, and files whose head says a generator wrote them.
GENERATED = (r"(^|/)(CMakeCache\.txt|cmake_install\.cmake|CTestTestfile\.cmake|Makefile\.in|config\.(status|log|h\.in)|"
             r"configure|aclocal\.m4|libtool|stamp-h[0-9]*|build\.ninja|compile_commands\.json|\.ninja_(log|deps))$|"
             r"(^|/)(CMakeFiles|\.deps|\.libs|autom4te\.cache)/|\.(o|lo|la|a|so|obj|gcno|gcda|pyc)$")
GEN_MARK = r"generated (automatically )?by (gnu )?(automake|autoconf|aclocal|autoheader|configure|config\.status|cmake)"
SYSTEM = """{role}

## Protocol
Call exactly one tool per turn. `bash` runs a command in a fresh shell in {workdir} (`cd` does not persist); never start
interactive programs. Commands available in bash: {commands}{team}{restart}
When you are done, call `finish` with {finish}.{shell}"""


@dataclass
class Episode:
    task_id: str
    patch: str = ""
    events: list[dict] = field(default_factory=list)   # the trace the optimizer reads
    steps: int = 0
    seconds: float = 0.0
    error: str = ""                                    # set: an infrastructure error, never a result


def _fn(name: str, desc: str, props: dict, required=None) -> dict:
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {
        "type": "object", "properties": props, "required": list(props) if required is None else required}}}


def _cap(text: str, n: int = OBS_CAP) -> str:
    return text if len(text) <= n else f"{text[:n // 2]}\n...[{len(text) - n} chars elided]...\n{text[-n // 2:]}"


class Runtime:
    def __init__(self, harness: Harness, llm: LLM):
        self.h, self.llm = harness, llm

    def run(self, task: Task) -> Episode:
        ep, t0 = Episode(task.id), time.time()
        self.llm_secs, self.restarts_used = 0.0, 0
        try:
            with Container(task.image, task.workdir, network=task.meta.get("network", "none")) as c:
                self._install(c, task)
                self.untracked0 = set(self._untracked(c))
                self._agent(self.h.entry, task.report, c, task, ep, 0, None, t0, None)
                ep.patch = self._diff(c)
            if any(e.get("clock") for e in ep.events):
                ep.error = f"timeout: {EPISODE_SECONDS} s of execution time at step {ep.steps}"
        except Exception as e:  # noqa: BLE001  (infrastructure failures are recorded, not raised)
            ep.error = f"{type(e).__name__}: {e}"
        ep.seconds = time.time() - t0
        return ep

    # ---- container setup and the patch ---------------------------------------------------------------------------
    def _install(self, c: Container, task: Task) -> None:
        c.write("/usr/local/bin/rb-build", f"#!/bin/bash\n{task.build_cmd}\n")
        c.write("/usr/local/bin/rb-repro", f"#!/bin/bash\n{task.repro_cmd}\n")
        for name, tool in self.h.tools.items():
            c.write(f"/usr/local/bin/{name}", tool.executable() + "\n")
        c.sh("chmod +x /usr/local/bin/rb-* " + " ".join(f"/usr/local/bin/{n}" for n in self.h.tools)
             + " && git config --global --add safe.directory '*'")   # image repositories belong to another user
        if task.meta.get("setup_cmd"):
            code, out = c.sh(task.meta["setup_cmd"], timeout=1800)
            if code:
                raise RuntimeError(f"setup failed (exit {code}): {out[-300:]}")
        # The patch is a diff against this ref, so an agent's own `git commit` still counts.
        code, out = c.sh("git rev-parse --verify -q HEAD && git update-ref refs/rb/base HEAD")
        if code:
            raise RuntimeError(f"no git baseline in {task.workdir}: {out[-300:]}")

    @staticmethod
    def _untracked(c: Container) -> list[str]:
        code, out = c.sh('cd "$(git rev-parse --show-toplevel)" && git ls-files -o --exclude-standard -z')
        return [f for f in out.split("\0") if f] if code == 0 else []

    @staticmethod
    def _diff(c: Container) -> str:
        """Text changes to tracked files since refs/rb/base, without deletions and generated files."""
        code, out = c.sh("git diff --numstat --diff-filter=d refs/rb/base")
        if code:
            raise RuntimeError(f"git diff failed: {out[-300:]}")
        files = [l.split("\t", 2)[2] for l in out.splitlines() if l.count("\t") >= 2 and not l.startswith("-\t")]
        files = [f for f in files if not re.search(GENERATED, f)]
        if files:   # drop files whose head says a generator wrote them
            _, out = c.sh('cd "$(git rev-parse --show-toplevel)" && for f in ' + " ".join(map(shlex.quote, files))
                          + f'; do head -c 4096 "$f" | grep -qiE {shlex.quote(GEN_MARK)} && echo "RBGEN $f"; done; true')
            gen = {l[6:] for l in out.splitlines() if l.startswith("RBGEN ")}
            files = [f for f in files if f not in gen]
        if not files:
            return ""
        code, diff = c.sh("git diff --diff-filter=d refs/rb/base -- " + " ".join(map(shlex.quote, files)) + " 2>/dev/null")
        if code or not diff.startswith("diff --git"):
            raise RuntimeError(f"git diff of {len(files)} changed files is malformed: {diff[:300]}")
        return diff

    def _restart(self, c: Container, ep: Episode, name: str, note: str) -> str | None:
        """Reset the tree to the original for a new attempt: None on success, else the error the agent sees.
        Files the agent created go too, except build products, which are kept for a faster rebuild."""
        if self.restarts_used >= self.h.restarts:
            return f"ERROR: no restarts left (all {self.h.restarts} used)."
        code, out = c.sh('cd "$(git rev-parse --show-toplevel)" && git reset -q --hard refs/rb/base')
        if code:
            return f"ERROR: restart failed: {out[-300:]}"
        new = [f for f in self._untracked(c) if f not in self.untracked0 and not re.search(GENERATED, f)]
        for i in range(0, len(new), 200):
            c.sh('cd "$(git rev-parse --show-toplevel)" && rm -f -- ' + " ".join(map(shlex.quote, new[i:i + 200])))
        self.restarts_used += 1
        ep.events.append({"agent": name, "kind": "restart", "note": note})
        return None

    # ---- agents ----------------------------------------------------------------------------------------------------
    def _system(self, name: str, task: Task, restart: bool) -> str:
        a = self.h.agents[name]
        commands = BUILTIN | {t: self.h.tools[t].desc for t in a.tools}
        team = "".join(f"\n  - {d}: {self.h.agents[d].role.strip().splitlines()[0]}" for d in a.delegates)
        text = SYSTEM.format(
            role=a.role.strip(), workdir=task.workdir, commands="; ".join(f"`{k}` ({v})" for k, v in commands.items()),
            team=f"\nTo ask a teammate, call `delegate`; their final report is returned to you. Teammates:{team}" if team else "",
            restart=(f"\nTo start over, call `restart` with a note of what you learned (at most {self.h.restarts} times): "
                     "the source tree is reset to the original and your conversation starts again from the issue and your "
                     "note; steps keep counting against the same budget.") if restart else "",
            finish="a summary of what you changed and verified" if name == self.h.entry else "your report for the caller",
            shell="" if a.shell else "\nYou may ONLY run the commands listed above.")
        if self.h.memory:
            text += "\n\n## Shared knowledge\n" + "\n".join(f"- {n}" for n in self.h.memory)
        if a.notes:
            text += "\n\n## Your notes\n" + "\n".join(f"- {n}" for n in a.notes)
        return text

    def _tools(self, name: str, restart: bool) -> list[dict]:
        a = self.h.agents[name]
        specs = [_fn("bash", "Run one shell command in the task container.", {"command": {"type": "string"}}),
                 _fn("finish", "Finish and return your final report.", {"summary": {"type": "string"}})]
        if a.delegates:
            specs.append(_fn("delegate", "Send a request to a teammate and get their report.",
                             {"agent": {"type": "string", "enum": a.delegates}, "message": {"type": "string"}}))
        if restart:
            specs.append(_fn("restart", "Reset the source tree to the original and start over with a note.",
                             {"note": {"type": "string"}}))
        for t in a.tools:   # harness tools are callable directly: runs `name args <<< stdin`
            specs.append(_fn(t, self.h.tools[t].desc, {"args": {"type": "string", "description": "arguments"},
                                                      "stdin": {"type": "string", "description": "standard input"}}, []))
        return specs

    def _agent(self, name, message, c, task, ep, depth, caller, t0, limit) -> str:
        """One call to agent `name`. `limit` = (step, owner): the episode step at which the tightest call budget of this
        call or of a calling agent runs out (budgets count the steps of sub-agents too)."""
        a = self.h.agents[name]
        if a.call_budget > 0 and (limit is None or ep.steps + a.call_budget < limit[0]):
            limit = (ep.steps + a.call_budget, name)
        restart = caller is None and self.h.restarts > 0
        user = message if caller is None else (f"<issue_description>\n{task.report}\n</issue_description>\n\n"
                                               f"Request from {caller}:\n{message}")
        msgs = [{"role": "system", "content": self._system(name, task, restart)}, {"role": "user", "content": user}]
        tools, last, repeats, budget = self._tools(name, restart), None, 0, self.llm.context_chars
        for _ in range(a.max_steps):
            if ep.steps >= EPISODE_STEPS or time.time() - t0 - self.llm_secs > EPISODE_SECONDS:
                ep.events.append({"agent": name, "kind": "budget_exhausted"} | ({"clock": True} if ep.steps < EPISODE_STEPS else {}))
                return "[episode budget exhausted before finishing]"
            if limit and ep.steps >= limit[0]:
                ep.events.append({"agent": name, "kind": "budget_exhausted", "owner": limit[1]})
                return f"[{limit[1]} ran out of its call budget before finishing]"
            ep.steps += 1
            while True:   # the history budget is an estimate: on overflow keep less history and retry
                t = time.time()
                try:
                    reply = self.llm.complete(_fit(msgs, budget), tools)
                    break
                except ContextOverflow:
                    if budget < self.llm.context_chars // 4:
                        ep.events.append({"agent": name, "kind": "context_overflow"})
                        return "[context overflow]"
                    budget = int(budget * 0.8)
                finally:
                    self.llm_secs += time.time() - t
            kind, arg, thought, call_id = _parse(reply, set(a.tools), restart)
            if reply.get("finish_reason") == "length":   # never execute a reply cut off at max_tokens
                kind, arg = "error", {"error": "your reply hit the output token limit, so nothing was executed"}
            turn = {"role": "assistant", "content": reply.get("content") or ""}
            if call_id:
                turn["tool_calls"] = [reply["tool_calls"][0]]
            if reply.get("reasoning_content") or reply.get("reasoning"):   # reasoning models loop when it is dropped
                turn["reasoning"] = reply.get("reasoning_content") or reply.get("reasoning")
            msgs.append(turn)
            event = {"agent": name, "kind": kind, "thought": _cap(thought, LOG_CAP)}
            if kind == "finish":
                ep.events.append(event | {"report": _cap(arg["summary"], LOG_CAP)})
                return arg["summary"].strip()
            if kind == "error":
                obs = f"FORMAT ERROR: {arg.get('error') or 'call exactly one tool'}."
            elif kind == "restart":
                note = arg["note"].strip()[:NOTE_CAP]
                obs = self._restart(c, ep, name, note)
                if obs is None:   # a fresh conversation with the issue, the note and the attempt number
                    msgs = [msgs[0], {"role": "user", "content": (
                        f"{task.report}\n\n## Attempt {self.restarts_used + 1} of {self.h.restarts + 1}\nThe source tree was "
                        f"reset to the original. {ep.steps} of the {EPISODE_STEPS} episode steps are used.\n"
                        f"Your note from the previous attempt:\n{note or '(none)'}")}]
                    last, repeats, budget = None, 0, self.llm.context_chars
                    continue
            elif kind == "delegate":
                target = arg["agent"]
                if target not in a.delegates or depth >= MAX_DEPTH:
                    obs = f"ERROR: you cannot delegate to {target!r}. Allowed: {a.delegates or 'none'}."
                else:
                    ep.events.append(event | {"to": target, "message": _cap(arg["message"], LOG_CAP)})
                    obs = f"Report from {target}:\n" + self._agent(target, arg["message"], c, task, ep, depth + 1, name, t0, limit)
                    event = None
            else:
                cmd = arg["command"]
                if not a.shell and (cmd.split() or [""])[0] not in set(BUILTIN) | set(a.tools):
                    obs = f"ERROR: you may only run: {sorted(set(BUILTIN) | set(a.tools))}"
                elif FETCH.search(cmd):
                    obs = "ERROR: downloading code or data from the network is not allowed; work with the local repository."
                else:
                    code, out = c.sh(cmd, timeout=1800 if "rb-build" in cmd else 600)
                    obs = f"[exit {code}]\n{out}"
                    repeats, last = (repeats + 1 if cmd == last else 1), cmd
                    if a.loop_guard and repeats >= a.loop_guard:
                        obs = (f"WARNING: you have run this exact command {repeats} times in a row; its output will not "
                               f"change. Change strategy.\n{obs}")
                event["cmd"] = _cap(cmd, LOG_CAP)
            if event is not None:
                ep.events.append(event | {"obs": _cap(obs, LOG_CAP)})
            obs = _cap(obs)
            msgs.append({"role": "tool", "tool_call_id": call_id, "content": obs} if call_id else {"role": "user", "content": obs})
        ep.events.append({"agent": name, "kind": "step_limit"})
        return "[step limit reached before finishing]"


def _parse(reply: dict, custom: set[str], restart: bool) -> tuple[str, dict, str, str | None]:
    """A model turn as (kind, args, thought, tool_call_id); kind is bash, delegate, restart, finish or error."""
    content = reply.get("content") or ""
    thought = ((reply.get("reasoning_content") or reply.get("reasoning") or "") + "\n" + content).strip()
    if reply.get("tool_calls"):
        call = reply["tool_calls"][0]
        fn, cid = call.get("function", {}), call.get("id")
        try:
            args = json.loads(fn.get("arguments") or "{}", strict=False)
        except json.JSONDecodeError as e:   # say why, or the model repeats the same unescaped quote
            return "error", {"error": f"the arguments of `{fn.get('name')}` are not valid JSON ({e})"}, thought, cid
        name = fn.get("name")
        if name == "bash" and isinstance(args.get("command"), str):
            return "bash", args, thought, cid
        if name == "finish":
            return "finish", {"summary": str(args.get("summary", ""))}, thought, cid
        if name == "restart" and restart:
            return "restart", {"note": str(args.get("note", ""))}, thought, cid
        if name == "delegate" and "agent" in args:
            return "delegate", {"agent": str(args["agent"]), "message": str(args.get("message", ""))}, thought, cid
        if name in custom:   # other string fields count as stdin: models use their own schemas for familiar tools
            cmd = f"{name} {args.get('args', '')}".strip()
            stdin = args.get("stdin") or "\n".join(v for k, v in args.items() if k not in ("args", "stdin") and isinstance(v, str))
            return "bash", {"command": cmd + (f" <<'RB_STDIN'\n{stdin}\nRB_STDIN" if stdin else "")}, thought, cid
        return "error", {}, thought, cid
    blocks = BLOCK.findall(content)   # fallback: one fenced bash block (first line `finish` ends the call)
    if len(blocks) != 1:
        return "error", {}, thought, None
    head, _, body = blocks[0].strip().partition("\n")
    if head.strip() == "finish":
        return "finish", {"summary": body}, thought, None
    return "bash", {"command": blocks[0].strip()}, thought, None


def _fit(msgs: list[dict], budget: int) -> list[dict]:
    """System prompt, task and the most recent turns within a character budget (older turns are elided)."""
    size = lambda ms: sum(len(m["content"] or "") + len(m.get("reasoning", "")) + sum(  # noqa: E731
        len(t["function"].get("arguments") or "") for t in m.get("tool_calls", [])) for m in ms)
    if size(msgs) <= budget:
        return msgs
    head, tail = msgs[:2], msgs[2:]
    while tail and size(head + tail) > budget:
        tail = tail[2:]   # drop (assistant, observation) pairs so roles keep alternating
    note = {"role": "user", "content": head[1]["content"] + "\n\n[earlier turns were elided to fit the context window]"}
    return [head[0], note] + tail
