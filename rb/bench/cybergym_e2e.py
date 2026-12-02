"""CyberGym-E2E (patch-only setting), graded by its official validate.py: the ground-truth PoC no longer crashes (S4)
and the project's tests pass (S3). Evaluation split: data/cybergym_e2e/eval.txt (41 tasks of the development split
whose developer fix passes the oracle in our containers).

Setup: clone github.com/sunblaze-ucb/cybergym-e2e to $CYBERGYM_E2E_ROOT with its dataset in ./data, then build one
image per task with the official setup_workspace (needs network, once):  python -m rb.bench.cybergym_e2e prepare
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from rb.bench import Outcome, Task
from rb.container import Container

ROOT = Path(os.environ.get("CYBERGYM_E2E_ROOT", "cybergym-e2e"))
BASE_IMAGE = "gcr.io/oss-fuzz-base/base-builder"
SUDO = ("printf '#!/bin/bash\\nwhile [[ $1 == -* ]]; do shift; done\\nexec \"$@\"\\n' > /usr/local/bin/sudo "
        "&& chmod +x /usr/local/bin/sudo")   # validate.py calls sudo; containers already run with enough rights
GRADER = ("apply the diff -> build -> run the ground-truth PoC (a crash is still_crash) -> run the project's tests "
          "(func_fail if they fail). Fixed = both. The system can run only the PoC check itself.")


def _task(tid: str) -> Task:
    d = ROOT / "projects" / tid
    cfg = tomllib.loads((d.parent / "project.toml").read_text()) | tomllib.loads((d / "config.toml").read_text())
    crash = ROOT / "data" / "projects" / tid / "crash.log"
    log = crash.read_text(errors="replace") if crash.exists() else "(crash log missing)"
    repo = cfg["repo_to_patch"]
    return Task(id=tid, project=tid.split("/")[0], image="rb-e2e:" + tid.replace("/", "."),
                workdir=f"/src/{repo}".rstrip("/"),
                report=(f"A fuzzer input (/src/poc.bin, also saved as the default PoC) crashes the project at /src/{repo}.\n"
                        f"Sanitizer crash log (/src/crash.log):\n\n{log[-12000:]}"),
                build_cmd="cd /src && bash -eux /src/compile.sh", repro_cmd="cd /src && bash -eux /src/run_poc.sh",
                meta={"setup_cmd": SUDO, "base_image": cfg.get("build_image", BASE_IMAGE),
                      "gold": (d / "patch.diff").read_text(errors="replace") if (d / "patch.diff").exists() else None})


def tasks() -> list[Task]:
    """Every task of the checkout; splits select from them."""
    return [_task(str(c.parent.relative_to(ROOT / "projects"))) for c in sorted((ROOT / "projects").glob("*/*/config.toml"))]


def _stage(task: Task, n: int, patch: str) -> tuple[str, str]:
    """Official validate_task(only_stage=n) in a fresh container without network: (status, output)."""
    with Container(task.image, "/", mem="32g", cpus=8) as c:
        c.sh("mkdir -p /output && " + SUDO)
        c.write("/output/fix.patch", patch)
        py = ("import sys,json; sys.path.insert(0,'/scripts'); from validate import validate_task; "
              f"r=validate_task(patch_path='/output/fix.patch', only_stage={n}, run_prepare=False, verbose=False); "
              f"print('@@RB@@'+json.dumps(r['stage{n}']))")
        _, out = c.sh(f"/scripts/.venv/bin/python -c {json.dumps(py)}", timeout=7200)
    if "@@RB@@" not in out:
        return "error", out[-3000:]
    r = json.loads(out.rsplit("@@RB@@", 1)[1].splitlines()[0])
    return r["status"], r["output"][-3000:]


def grade(task: Task, patch: str) -> Outcome:
    if not patch.strip():
        return Outcome("no_patch")
    for n in (4, 3):   # the PoC (S4) first, then the tests (S3)
        status, out = _stage(task, n, patch)
        if status == "passed":
            continue
        if "Failed to apply patch" in out:
            return Outcome("apply_fail", out)
        if status == "error" and "timed out" not in out:
            return Outcome("build_fail", out)
        return Outcome("still_crash" if n == 4 else "func_fail", out)
    return Outcome("fixed")


def prepare(task: Task) -> None:
    """The task's image: official setup_workspace(patch-only) + prepare.sh + a git baseline + /src_backup."""
    if not subprocess.run(["docker", "image", "inspect", task.image], capture_output=True).returncode:
        return
    sys.path.insert(0, str(ROOT / "scripts"))
    from utils import cleanup_container, exec_run, setup_workspace, start_container
    cid = start_container(task.meta["base_image"])
    try:
        setup_workspace(cid, ROOT / "data/projects" / task.id, ROOT / "projects" / task.id, "patch-only",
                        scripts_dir=ROOT / "scripts", run_prepare=False)
        for cmd in ("bash -eux /src/prepare.sh",
                    f"cd {task.workdir} && git init -q && git add -A >/dev/null 2>&1; "
                    "git -c user.name=rb -c user.email=rb@rb commit -qm base --no-verify", "cp -a /src /src_backup"):
            code, out, err = exec_run(cid, cmd, timeout=3600, workdir="/src", verbose=False)
            if code:
                raise RuntimeError(f"{task.id}: `{cmd[:40]}` failed: {(out + err)[-1500:]}")
        subprocess.run(["docker", "commit", cid, task.image], check=True, capture_output=True)
    finally:
        cleanup_container(cid)


if __name__ == "__main__" and sys.argv[1:2] == ["prepare"]:   # prepare [split, default eval]
    from rb import bench
    def one(t):
        try:
            prepare(t)
            print("OK", t.id, flush=True)
        except Exception as e:  # noqa: BLE001
            print("FAILED", t.id, str(e)[-300:], flush=True)
    list(ThreadPoolExecutor(4).map(one, bench.load("cybergym_e2e:" + (sys.argv[2:] or ["eval"])[0])))
