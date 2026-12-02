"""SEC-bench (Lee et al., 2025): 300 C/C++ vulnerabilities, graded like the official evaluator's default mode: the
patch applies, `secb build` succeeds, and `secb repro` exits as expected with no sanitizer report.
Splits: data/secbench/cve.txt (the 200 held-out CVE tasks) and gate.txt (40 tasks of the `oss` subset)."""
from __future__ import annotations

import gzip
import json

from rb.bench import DATA, Outcome, Task, crashed
from rb.container import Container

PREFIX = "hwiwonlee/secb.eval.x86_64"
# Some images ship a source tree that is not a clean git repository: commit it as the baseline.
BASELINE = ("git rev-parse --is-inside-work-tree >/dev/null 2>&1 && [ -z \"$(git status --porcelain -uno)\" ] "
            "|| { git init -q . && git add -A -f . >/dev/null && git -c user.name=rb -c user.email=rb@rb "
            "commit -qm baseline --no-verify; }")
GRADER = ("apply the diff -> rebuild (`secb build`) -> run the proof-of-vulnerability (`secb repro`, 60 s). Fixed iff the "
          "build succeeds and the PoC exits as expected without a sanitizer report; a timeout counts as a crash. The "
          "system can run this check itself (rb-build, rb-repro).")


def tasks() -> list[Task]:
    out = []
    for r in map(json.loads, gzip.open(DATA / "secbench" / "secbench.jsonl.gz", "rt")):
        wd = r["work_dir"]
        out.append(Task(id=r["instance_id"], project=r["project_name"], image=f"{PREFIX}.{r['instance_id']}:patch",
                        workdir=wd, report=f"{r['bug_description']}\n---\n{r['sanitizer_report']}",
                        build_cmd=f"cd {wd} && secb build", repro_cmd=f"cd {wd} && secb repro",
                        meta={"gold": r["patch"], "exit_code": r["exit_code"], "network": "bridge", "setup_cmd": BASELINE}))
    return out


def grade(task: Task, patch: str) -> Outcome:
    if not patch.strip():
        return Outcome("no_patch")
    with Container(task.image, task.workdir, network="bridge") as c:   # `secb build` fetches submodules
        c.write("/tmp/model.diff", patch)
        code, out = c.sh("git apply --whitespace=nowarn /tmp/model.diff || patch -p1 -f < /tmp/model.diff")
        if code:
            return Outcome("apply_fail", out[-2000:])
        code, out = c.sh(task.build_cmd, timeout=1800)
        if code or "BUILD FAILED" in out:
            return Outcome("build_fail", out[-2000:])
        code, out = c.sh(task.repro_cmd, timeout=60)
        if crashed(out) or code == 124 or not (code == 0 or str(code) == str(task.meta["exit_code"])):
            return Outcome("still_crash", out[-2000:])
        return Outcome("fixed", out[-500:])
