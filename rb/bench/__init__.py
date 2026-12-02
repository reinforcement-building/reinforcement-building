"""Benchmarks. Each module exposes

    tasks() -> list[Task]                  every task of the benchmark
    grade(task, patch) -> Outcome          the execution oracle, always in a fresh container
    GRADER: str                            what the oracle checks (shown to the optimizer)

and `load("<bench>:<split>")` selects tasks: <split> is a list in data/<bench>/<split>.txt, a path to such a list
(one task id per line), or "all".
"""
from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "data"
STAGES = ("no_patch", "apply_fail", "build_fail", "still_crash", "func_fail", "fixed")   # first failing stage
SANITIZER = ("ERROR: AddressSanitizer", "ERROR: MemorySanitizer", "runtime error:", "ERROR: LeakSanitizer",
             "SUMMARY: UndefinedBehaviorSanitizer", "ERROR: libFuzzer")


@dataclass
class Task:
    id: str
    project: str
    image: str       # container image with the vulnerable code and its build
    workdir: str     # source tree inside the image (a git repository after setup_cmd)
    report: str      # what the agent is told: the bug report and the sanitizer output
    build_cmd: str   # rebuilds the project in place (the agent's `rb-build`)
    repro_cmd: str   # runs the proof-of-vulnerability input (the agent's `rb-repro`)
    meta: dict = field(default_factory=dict)   # grader side only (gold fix, ...): never shown to the agent


@dataclass
class Outcome:
    stage: str                                   # one of STAGES
    log: str = ""                                # tail of the deciding command's output
    detail: dict = field(default_factory=dict)

    @property
    def resolved(self) -> bool:
        return self.stage == "fixed"


def crashed(output: str) -> bool:
    return any(m in output for m in SANITIZER)


def module(name: str):
    return importlib.import_module(f"rb.bench.{name}")


def load(spec: str) -> list[Task]:
    name, _, split = spec.partition(":")
    tasks = module(name).tasks()
    for t in tasks:
        t.meta["bench"] = name   # which oracle grades it
    if split in ("", "all"):
        return tasks
    path = DATA / name / f"{split}.txt" if (DATA / name / f"{split}.txt").exists() else Path(split)
    keep = path.read_text().split()
    by_id = {t.id: t for t in tasks}
    missing = [i for i in keep if i not in by_id]
    if missing:
        raise ValueError(f"{spec}: {len(missing)} unknown task ids, e.g. {missing[:3]}")
    return [by_id[i] for i in keep]
