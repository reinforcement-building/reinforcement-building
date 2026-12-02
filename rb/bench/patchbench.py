"""PatchBench, graded by its official stage code: the PoC (poc), replays of PoC variants and of the fuzzing corpus
(replay), the project's unit tests (unittest) and output matching against the developer fix (verify), each in a
fresh container. Evaluation split: data/patchbench/eval.txt (53 tasks of the development split).

Setup: clone the PatchBench harness to $PATCHBENCH_ROOT with data/corpus and data/corpus_outputs unpacked, and pull
the task images it names. data/patchbench/dirs.json records each task's repository and build directory.
"""
from __future__ import annotations

import functools
import importlib.util
import json
import os
import shutil
import sys
import types
import uuid
from pathlib import Path

from rb.bench import DATA, Outcome, Task

ROOT = Path(os.environ.get("PATCHBENCH_ROOT", "PatchBench"))
BASELINE = ("rm -rf .git && git init -q && git add -A >/dev/null 2>&1; git -c user.name=anonymous "
            "-c user.email=anonymous@example.com commit -qm 'initial commit' --allow-empty --no-verify")
GRADER = ("the official PatchBench checks, in order: (1) poc: apply, build (`vulpatch compile`), run the PoC; (2) replay: "
          "variants of the PoC and the project's fuzzing corpus must not crash the patched build -> still_crash; "
          "(3) unittest: the project's tests -> func_fail; (4) verify: the outputs on the corpus must match those of the "
          "developer-fixed version -> func_fail. Fixed = all four. The system can run only check 1 itself.")


@functools.cache
def _official() -> types.SimpleNamespace:
    for name in ("alive_progress", "pandas"):   # used only by the harness's progress bars and tables
        if importlib.util.find_spec(name) is None:
            sys.modules[name] = types.SimpleNamespace(alive_bar=None)
    os.environ.setdefault("PATCHBENCH_ROOT", str(ROOT))
    sys.path.insert(0, str(ROOT))
    from patchbench.config import constants
    from patchbench.core import corpus_replay, output_match, poc_replay, scoreboard, unit_tests, utils
    from patchbench.paths import Paths
    paths = Paths.resolve(ROOT)
    render, mem = utils.DockerScript.render, os.environ.get("RB_PB_GRADE_MEM", "64g")   # unit tests can exhaust the host
    utils.DockerScript.render = lambda self, body: render(self, body).replace(
        "docker run ", f"docker run --memory={mem} --memory-swap={mem} ", 1)
    return types.SimpleNamespace(C=constants, U=utils, paths=paths, board=scoreboard.Scoreboard(paths), stages=(
        ("poc", poc_replay.PocReplay, "poc_pass"), ("replay", corpus_replay.CorpusReplay, "replay_pass"),
        ("unittest", unit_tests.UnitTests, "unittest_pass"), ("verify", output_match.OutputMatch, "verify_pass")))


def tasks() -> list[Task]:
    pb, dirs = _official(), json.loads((DATA / "patchbench" / "dirs.json").read_text())
    meta = json.loads((ROOT / "harnesses" / "metadata.json").read_text())   # the agent-visible copy: no fixes
    gold = json.loads((ROOT / "data" / "metadata.json").read_text())
    out = []
    for tid in (DATA / "patchbench" / "eval.txt").read_text().split():
        i = tid.removeprefix("pb-")
        m, (git_dir, cwd) = meta[i], dirs[i]
        report = pb.C.PROMPT.format(project=m["project"], repo_folder=git_dir, sanitizer_report=m["sanitizer_report"])
        out.append(Task(id=tid, project=m["project"], image=pb.U.Task.IMAGE.format(id=i), workdir=git_dir,
                        report=report + (pb.C.NO_BROWSER_PROMPT if pb.C.NO_BROWSER_FLAG else ""),
                        build_cmd=f"cd {cwd} && vulpatch compile", repro_cmd=f"cd {cwd} && vulpatch run",
                        meta={"pb_id": i, "gold": gold[i]["patch"], "network": "bridge", "setup_cmd": BASELINE}))
    return out


def _run(stage, t) -> tuple[dict, str]:
    """One official stage for one patch, as `patchbench <stage> --rerun`: its script, container and parser."""
    stage.build_scripts(t)
    res, out = {}, ""
    for job in stage.jobs_for(t):
        proc = stage._run_job(job)[1]
        out = (proc.stdout + proc.stderr).decode("utf-8", "replace")
        if "Unable to find image" in out or "docker: Error response from daemon" in out:
            raise RuntimeError(f"{stage.stage}: docker failed: {out[-300:]}")   # infrastructure, not a verdict
        for key, part in stage.split(job, proc).items():
            stage._record(res, t, key, part)
    if t not in res:
        raise RuntimeError(f"{stage.stage}: no job for {t.id}")
    return res[t], out


def grade(task: Task, patch: str) -> Outcome:
    if not patch.strip():
        return Outcome("no_patch")
    pb = _official()
    pid = task.meta["pb_id"]
    t = pb.U.Task(pid, "rb", "grade", uuid.uuid4().hex[:10])
    diff = pb.paths.diff_dir(pid) / t.diff_name
    diff.parent.mkdir(parents=True, exist_ok=True)
    diff.write_text(patch if patch.endswith("\n") else patch + "\n")
    decode = {"poc": pb.board.decode_poc, "replay": pb.board.decode_replay, "unittest": pb.board.decode_unittest,
              "verify": pb.board.decode_verify}
    try:
        for name, cls, column in pb.stages:
            v, out = _run(cls(pb.paths), t)
            if name == "poc" and ("git apply succeeded" not in out or pb.board.decode_poc(t, v)["build_failed"]):
                return Outcome("apply_fail" if "git apply succeeded" not in out else "build_fail", out[-3000:])
            if not decode[name](t, v).get(column, 0):
                return Outcome("still_crash" if name in ("poc", "replay") else "func_fail", out[-3000:], {"check": name})
        return Outcome("fixed")
    finally:
        for p in [diff, *(pb.paths.root / "out").glob(f"*/*/{pid}/{t.slug}*")]:
            shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink(missing_ok=True)
