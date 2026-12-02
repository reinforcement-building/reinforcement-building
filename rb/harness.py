"""The harness Θ: the only object that Reinforcement Building changes.

A harness lists agents (role, tools, delegation edges, notes, step limits), tools (scripts installed in the task's
container), shared memory notes, the entry agent and the runtime's control parameters. The optimizer edits it only
through the typed operations of `Harness.apply`, so it can change the structure of the harness as well as its text.
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field

import yaml
from pathlib import Path

MAX_RESTARTS = 5
# Operations are applied in this order: deletions, edits, creations, then the edges and entry that refer to them.
OP_ORDER = {"remove_agent": 0, "remove_tool": 0, "remove_note": 0, "revoke": 0, "edit_agent": 1, "edit_tool": 1,
            "add_tool": 2, "add_agent": 2, "add_note": 2, "grant": 3, "set_entry": 4, "set_restarts": 4}


@dataclass
class Agent:
    role: str
    tools: list[str] = field(default_factory=list)       # tools of the harness this agent may call
    delegates: list[str] = field(default_factory=list)   # agents this agent may call (delegation edges)
    notes: list[str] = field(default_factory=list)       # private notes, appended to its system prompt
    shell: bool = True                                   # may run any bash command (False: its listed tools only)
    max_steps: int = 50                                  # steps of one call to this agent
    loop_guard: int = 0                                  # warn after N identical consecutive commands (0 = off)
    call_budget: int = 0                                 # episode steps one call may use, sub-agents included (0 = off)


@dataclass
class Tool:
    desc: str
    script: str

    @property
    def python(self) -> bool:
        first = next((l for l in self.script.splitlines() if l.strip() and not l.startswith("#")), "")
        return self.script.startswith("#!/usr/bin/env python") or first.startswith(("import ", "from ", "def "))

    def executable(self) -> str:
        """The file installed at /usr/local/bin/<name>: its own shebang, else python3 or bash by content."""
        if self.script.startswith("#!"):
            return self.script
        return ("#!/usr/bin/env python3\n" if self.python else "#!/bin/bash\n") + self.script


@dataclass
class Harness:
    entry: str
    agents: dict[str, Agent]
    tools: dict[str, Tool] = field(default_factory=dict)
    memory: list[str] = field(default_factory=list)   # shared notes, shown to every agent
    restarts: int = 0                                 # times the entry agent may start over from the original code

    @classmethod
    def load(cls, path) -> "Harness":
        d = yaml.safe_load(Path(path).read_text())
        return cls(entry=d["entry"], agents={k: Agent(**v) for k, v in d["agents"].items()},
                   tools={k: Tool(**v) for k, v in (d.get("tools") or {}).items()},
                   memory=d.get("memory") or [], restarts=int(d.get("restarts") or 0))

    def dump(self) -> str:
        return yaml.safe_dump(asdict(self), sort_keys=False, width=110, allow_unicode=True)

    def save(self, path) -> None:
        Path(path).write_text(self.dump())

    def size(self) -> dict:
        return {"agents": len(self.agents), "tools": len(self.tools),
                "edges": sum(len(a.delegates) for a in self.agents.values()),
                "notes": len(self.memory) + sum(len(a.notes) for a in self.agents.values())}

    def apply(self, ops: list[dict]) -> tuple["Harness", list[str]]:
        """Apply ops (in OP_ORDER) to a copy. Returns the new harness and one error per op that could not be applied."""
        h, errors = copy.deepcopy(self), []
        for op in sorted(ops, key=lambda o: OP_ORDER.get(o.get("op"), 9)):
            try:
                h._apply(op)
            except (KeyError, ValueError, TypeError, IndexError) as e:
                errors.append(f"{op.get('op')} {op.get('name') or op.get('agent') or ''}: {e!r}")
        for a in h.agents.values():   # drop references that a deletion left dangling
            a.tools = [t for t in a.tools if t in h.tools]
            a.delegates = [d for d in a.delegates if d in h.agents]
        return h, errors

    def _apply(self, op: dict) -> None:
        kind = op["op"]
        fields = {k: v for k, v in op.items() if k in Agent.__dataclass_fields__}
        if kind == "add_agent":
            if op["name"] in self.agents:
                raise ValueError("agent exists")
            self.agents[op["name"]] = Agent(**fields)
        elif kind == "edit_agent":
            for k, v in fields.items():
                setattr(self.agents[op["name"]], k, v)
        elif kind == "remove_agent":
            if op["name"] == self.entry:
                raise ValueError("cannot remove the entry agent")
            del self.agents[op["name"]]
        elif kind in ("add_tool", "edit_tool"):
            if kind == "edit_tool" and op["name"] not in self.tools:
                raise KeyError(op["name"])
            self.tools[op["name"]] = Tool(desc=op["desc"], script=op["script"])
            for a in op.get("agents") or ([self.entry] if kind == "add_tool" else []):   # a new tool needs a caller
                if op["name"] not in self.agents[a].tools:
                    self.agents[a].tools.append(op["name"])
        elif kind == "remove_tool":
            del self.tools[op["name"]]
        elif kind in ("grant", "revoke"):   # an agent -> tool or agent -> agent edge
            a, target = self.agents[op["agent"]], op["target"]
            if target not in self.agents and target not in self.tools:
                raise KeyError(target)
            edges = a.delegates if target in self.agents else a.tools
            if kind == "grant" and target not in edges:
                edges.append(target)
            elif kind == "revoke":
                edges.remove(target)
        elif kind in ("add_note", "remove_note"):
            scope = op.get("scope", "shared")
            notes = self.memory if scope == "shared" else self.agents[scope].notes
            notes.append(op["text"]) if kind == "add_note" else notes.pop(int(op["index"]))
        elif kind == "set_entry":
            self.agents[op["name"]]
            self.entry = op["name"]
        elif kind == "set_restarts":
            n = op["n"]
            if isinstance(n, bool) or not isinstance(n, int) or not 0 <= n <= MAX_RESTARTS:
                raise ValueError(f"n must be an int in 0..{MAX_RESTARTS}")
            self.restarts = n
        else:
            raise ValueError(f"unknown op {kind}")
