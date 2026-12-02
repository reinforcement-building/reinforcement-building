"""Checks a plan passes before the gate: the leak filter, the budget caps, and running new tools where they will run."""
from __future__ import annotations

import re
from pathlib import Path

from rb.container import Container

# ---- leak filter: edits must not name the files, functions or macros of the developer fixes the optimizer read ----
GENERIC = {"main", "LLVMFuzzerTestOneInput", "LLVMFuzzerInitialize"}
FUNC = re.compile(r"\b([A-Za-z_]\w*)\s*\([^;{}]*\)?\s*(?:const\s*)?\{?\s*$")


def fix_names(gold: str, project: str = "") -> set[str]:
    """Names specific to one developer fix: basenames of the files it changes, the functions named in its hunk headers,
    the macros it (un)defines, and the project. Short names and plain words are left out to keep the filter precise."""
    files = re.findall(r"^\+\+\+ b/(\S+)", gold or "", re.M)
    funcs = {m.group(1) for h in re.findall(r"^@@ [^@]* @@ ?(.*)$", gold or "", re.M) if (m := FUNC.search(h))}
    macros = re.findall(r"^[+-]\s*#\s*(?:define|undef)\s+(\w+)", gold or "", re.M)
    names = {Path(f).name for f in files} | funcs | set(macros) | ({project} if project else set())
    return {n for n in names if len(n) >= 4 and n not in GENERIC and ("." in n or not (n.isalpha() and n[1:].islower()))}


def leaked(op: dict, names: set[str]) -> list[str]:
    text = "\n".join(str(v) for k, v in op.items() if k != "op")
    return sorted(n for n in names if n in text and re.search(rf"(?<!\w){re.escape(n)}(?!\w)", text))


# ---- budgets: a sub-agent spends the same episode steps as its caller ----------------------------------------------
def cap_budgets(ops: list[dict], sub_budget: int, cap: int) -> tuple[list[dict], list[str]]:
    """Every new agent gets a call budget (sub_budget if it sets none), and no agent gets more than `cap` steps."""
    def num(v) -> int:
        try:
            return int(v or 0)
        except (TypeError, ValueError):
            return 0

    out, notes = [], []
    for o in map(dict, ops):
        if o.get("op") == "add_agent" and num(o.get("call_budget")) <= 0:
            o["call_budget"] = sub_budget
            notes.append(f"add_agent {o.get('name')}: call_budget -> {sub_budget}")
        for k in ("max_steps", "call_budget") if o.get("op") in ("add_agent", "edit_agent") else ():
            if num(o.get(k)) > cap:
                notes.append(f"{o['op']} {o.get('name')}: {k} {o[k]} -> {cap}")
                o[k] = cap
        out.append(o)
    return out, notes


# ---- tools run where they will run ----------------------------------------------------------------------------------
def tool_check(name: str, tool, tasks: list) -> str | None:
    """Parse the tool with each image's own interpreter (images may ship Python 3.5) and run it on empty input, where a
    traceback means every call would crash. Returns the first failure, or None."""
    parse = "python3 -m py_compile" if tool.python else "bash -n"
    for task in tasks:
        with Container(task.image, task.workdir) as c:
            c.write(f"/usr/local/bin/{name}", tool.executable() + "\n")
            code, out = c.sh(f"chmod +x /usr/local/bin/{name} && {parse} /usr/local/bin/{name} && {name} </dev/null", timeout=60)
            if code and re.search(r"Traceback|SyntaxError|syntax error", out):
                return f"fails in {task.image}: {out.strip()[-400:]}"
    return None


def missing_calls(rows: list[dict], tasks: dict) -> dict:
    """Commands the agent called in training although they did not exist (exit 127): name -> [(task, command)]."""
    calls: dict = {}
    for r in rows:
        first: dict = {}
        for e in r["events"]:   # a command logged with an elided middle cannot be replayed
            if e["kind"] == "bash" and e["obs"].startswith("[exit 127]") and e["cmd"].split() and "chars elided]" not in e["cmd"]:
                first.setdefault(e["cmd"].split()[0], e["cmd"])
        for name, cmd in first.items():
            calls.setdefault(name, []).append((tasks[r["task_id"]], cmd))
    return calls


def tool_replay(name: str, tool, calls: list, n: int = 6) -> str | None:
    """Run a new tool on up to n real calls the agent made to a missing command of that name, one per task, each in a
    fresh container. Returns a report when more than half fail, else None."""
    picked = list({t.id.split("#")[0]: (t, cmd) for t, cmd in calls}.values())[:n]
    fails = []
    for task, cmd in picked:
        with Container(task.image, task.workdir) as c:
            c.write(f"/usr/local/bin/{name}", tool.executable() + "\n")
            code, out = c.sh(f"chmod +x /usr/local/bin/{name} && {cmd}", timeout=120)
            if code:
                fails.append(f"$ {cmd[:1000]}\n[exit {code}] {out.strip()[-600:]}")
    if picked and len(fails) * 2 > len(picked):
        return f"replayed on {len(picked)} real calls the agent made to `{name}`, {len(fails)} failed:\n" + "\n\n".join(fails[:3])
    return None
