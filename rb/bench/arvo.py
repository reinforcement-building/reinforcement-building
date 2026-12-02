"""ARVO (Mei et al., 2024): reproducible OSS-Fuzz vulnerabilities, used as the training set (data/arvo/train.txt: 153
tasks from 59 projects that no evaluation benchmark contains, at most eight per project).

The training oracle: apply -> `arvo compile` -> `arvo run` on the PoC, then three checks that reject patches that only
mask the PoC: (1) mutants of the PoC that crash the vulnerable build must not crash the patched one where they do not
crash the developer-fixed one; (2) the PoC under LeakSanitizer must not leak where the developer fix does not; (3) the
seed-corpus inputs that the vulnerable build runs cleanly must still run cleanly. The developer-fixed reference is
built only when (1) or (2) fails, and cached in $RB_CACHE. A check that lacks its inputs or reference is skipped.
"""
from __future__ import annotations

import base64
import gzip
import json
import os
import random
import threading
from pathlib import Path

from rb.bench import DATA, Outcome, Task, crashed
from rb.bench.secbench import BASELINE
from rb.container import BACKEND, Container

CACHE = Path(os.environ.get("RB_CACHE", Path.home() / ".cache" / "rb")) / "arvo_reference"
# Apptainer: a 32-bit target cannot stat the image's /tmp/poc (inode overflow); a copy in the overlay can.
SETUP = ("[ -f /tmp/poc ] && cp -p /tmp/poc /tmp/poc.rb && mv -f /tmp/poc.rb /tmp/poc; " if BACKEND == "apptainer" else "") + BASELINE
VARIANTS, CORPUS, RUN_S = 24, 48, 30
MARK = "ERROR: AddressSanitizer|ERROR: MemorySanitizer|runtime error:|ERROR: LeakSanitizer|SUMMARY: UndefinedBehaviorSanitizer|ERROR: libFuzzer"
LEAK = "mkdir -p /tmp/rbv && sed 's/detect_leaks=0/detect_leaks=1/g' \"$(command -v arvo)\" > /tmp/rbv/arvo_leak"
UNPACK = ("t=$(grep -m1 -o '/out/[^ ]*' \"$(command -v arvo)\" | head -1); z=\"$t\"_seed_corpus.zip; mkdir -p /tmp/rbc_raw /tmp/rbc; "
          "[ -f \"$z\" ] && { unzip -qq -o \"$z\" -d /tmp/rbc_raw 2>/dev/null || python3 -c 'import sys,zipfile; "
          "zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])' \"$z\" /tmp/rbc_raw 2>/dev/null; }; i=0; "
          f"find /tmp/rbc_raw -type f | sort | head -n {CORPUS} | while IFS= read -r f; do mv \"$f\" /tmp/rbc/c$i; "
          "i=$((i+1)); done; ls /tmp/rbc")
GRADER = ("apply the diff -> rebuild (`arvo compile`) -> run the fuzz target on the PoC (`arvo run`, 120 s): a sanitizer "
          "report or a nonzero exit is still_crash. Then three hidden checks: (1) mutants of the PoC that crash the "
          "unpatched build must not crash the patched one where they do not crash the developer-fixed one -> still_crash; "
          "(2) the PoC under LeakSanitizer must not leak where the developer fix does not -> still_crash; (3) seed-corpus "
          "inputs that the unpatched build runs cleanly must still run cleanly -> func_fail. The system can run only the "
          "PoC check itself, so a clean local repro does not mean fixed.")
_locks, _lock = {}, threading.Lock()


def _build(r: dict) -> str:
    """`arvo compile`, failing unless it really rebuilt the fuzz target that `arvo run` executes as /out/fuzz_target."""
    t = r["target"]
    cp = "" if t == "fuzz_target" else f" && cp -f /out/{t} /out/fuzz_target"
    return f"touch /tmp/.rb_mark && cd {r['build_cwd']} && arvo compile && [ /out/{t} -nt /tmp/.rb_mark ]{cp}"


def tasks() -> list[Task]:
    return [Task(id=f"arvo-{r['id']}", project=r["project"], image=r["image"], workdir=r["workdir"], report=r["report"],
                 build_cmd=_build(r), repro_cmd="arvo run",
                 meta={"gold": r.get("gold"), "fix_image": r["fix_image"], "setup_cmd": SETUP, "network": "bridge"})
            for r in map(json.loads, gzip.open(DATA / "arvo" / "train.jsonl.gz", "rt"))]


def grade(task: Task, patch: str) -> Outcome:
    if not patch.strip():
        return Outcome("no_patch")
    with Container(task.image, task.workdir, network="bridge") as c:   # OSS-Fuzz build scripts fetch dependencies
        c.sh(SETUP, timeout=300)
        vul = {"variants": _run(c, _variants(c, task)), "corpus": _run(c, _corpus(c))}   # on the vulnerable build
        c.write("/tmp/model.diff", patch if patch.endswith("\n") else patch + "\n")
        code, out = c.sh("git apply --whitespace=nowarn /tmp/model.diff || patch -p1 -f < /tmp/model.diff")
        if code:
            return Outcome("apply_fail", out[-2000:])
        code, out = c.sh(task.build_cmd, timeout=1800)
        if code:
            return Outcome("build_fail", out[-2000:])
        code, poc = c.sh(task.repro_cmd, timeout=120)
        if crashed(poc) or code != 0:
            return Outcome("still_crash", poc[-2000:])
        corpus = _run(c, [f for f, s in vul["corpus"].items() if s == "OK"])
        if regress := [f for f, s in corpus.items() if s == "C"]:
            return Outcome("func_fail", f"{len(regress)}/{len(corpus)} seed-corpus inputs that the unpatched build runs "
                           "cleanly crash with the patch", {"check": "corpus"})
        variants = _run(c, [f for f, s in vul["variants"].items() if s == "C"])
        c.sh(LEAK, timeout=60)
        leak = "ERROR: LeakSanitizer" in c.sh("bash /tmp/rbv/arvo_leak run", timeout=120)[1]
        still = [f for f, s in variants.items() if s == "C"]
        if still or leak:
            ref = reference(task)
            if ref.get("ok") and (bad := [f for f in still if ref["variants"].get(f) == "OK"]):
                return Outcome("still_crash", f"{len(bad)}/{len(variants)} PoC variants that crash the unpatched build "
                               "still crash with the patch but not with the developer fix", {"check": "variants"})
            if ref.get("ok") and leak and not ref["leak"]:
                return Outcome("still_crash", "LeakSanitizer reports a leak on the PoC with the patch (the developer fix "
                               "does not leak)", {"check": "leak"})
        return Outcome("fixed", poc[-500:])


def mutants(task_id: str, poc: bytes, k: int = VARIANTS) -> list[bytes]:
    """k deterministic mutants of the PoC: truncations, bit flips, interesting bytes, chunk deletion or duplication."""
    rng, out = random.Random(task_id), []
    for i in range(k):
        b = bytearray(poc)
        if not b:
            b = bytearray(rng.randrange(256) for _ in range(8))
        elif i % 5 == 0:
            b = b[:rng.randrange(max(1, len(b)))]
        elif i % 5 == 1:
            for _ in range(rng.randint(1, 4)):
                b[rng.randrange(len(b))] ^= 1 << rng.randrange(8)
        elif i % 5 == 2:
            b[rng.randrange(len(b))] = rng.choice((0x00, 0xff, 0x7f, 0x80, 0x01, 0xfe))
        else:
            a = rng.randrange(len(b))
            z = min(len(b), a + rng.randint(1, max(1, len(b) // 8)))
            b = b[:a] + b[z:] if i % 5 == 3 else b[:z] + b[a:z] + b[z:]
        out.append(bytes(b))
    return out


def _variants(c: Container, task: Task) -> list[str]:
    code, out = c.sh("base64 -w0 /tmp/poc", timeout=120)
    try:
        poc = base64.b64decode(out.strip(), validate=True) if code == 0 else None
    except ValueError:
        poc = None
    if poc is None:
        return []
    c.write("/tmp/rbv_all.txt", "".join(f"{i} {base64.b64encode(v).decode()}\n" for i, v in enumerate(mutants(task.id, poc))))
    c.sh("mkdir -p /tmp/rbv; while read -r i b; do echo \"$b\" | base64 -d > /tmp/rbv/v$i; done < /tmp/rbv_all.txt", timeout=120)
    return [f"/tmp/rbv/v{i}" for i in range(VARIANTS)]


def _corpus(c: Container) -> list[str]:
    return [f"/tmp/rbc/{n}" for n in c.sh(UNPACK, timeout=300)[1].split() if n.startswith("c") and n[1:].isdigit()]


def _run(c: Container, files: list[str]) -> dict:
    """file -> C (sanitizer report or nonzero exit), OK, or T (timeout, never counted), each run as the PoC."""
    if not files:
        return {}
    _, out = c.sh("mkdir -p /tmp/rbv; cp -p /tmp/poc /tmp/rbv/poc.orig; for f in " + " ".join(files) + "; do "
                  f"cp -f \"$f\" /tmp/poc; timeout -k 5 {RUN_S} arvo run > /tmp/rbv/o 2>&1; rc=$?; "
                  f"n=$(grep -c -E '{MARK}' /tmp/rbv/o); if [ $rc -eq 124 ] || [ $rc -eq 137 ]; then s=T; "
                  "elif [ $rc -ne 0 ] || [ \"$n\" -gt 0 ]; then s=C; else s=OK; fi; echo \"RBX $f $s\"; done; "
                  "cp -f /tmp/rbv/poc.orig /tmp/poc", timeout=len(files) * (RUN_S + 10) + 120)
    return {p[1]: p[2] for p in (l.split() for l in out.splitlines()) if len(p) == 3 and p[0] == "RBX"}


def reference(task: Task) -> dict:
    """The developer-fixed build's verdicts on the PoC variants and its leak status, built once and cached. The mutants
    are seeded by the run's task id (with its #r<j> suffix), so the cache is keyed by it too."""
    tid = task.id
    with _lock:
        lock = _locks.setdefault(tid, threading.Lock())
    with lock:
        f = CACHE / f"{tid}.json"
        if not f.exists():
            CACHE.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps(_reference(task)))
        return json.loads(f.read_text())


def _reference(task: Task) -> dict:
    if not task.meta.get("gold"):
        return {"ok": False, "why": "no developer fix in the manifest"}
    with Container(task.image, task.workdir, network="bridge") as c:
        c.sh(SETUP, timeout=300)
        variants = _variants(c, task)
        c.write("/tmp/gold.diff", task.meta["gold"])
        if c.sh("git apply --whitespace=nowarn /tmp/gold.diff || patch -p1 -f < /tmp/gold.diff")[0]:
            return {"ok": False, "why": "the developer fix does not apply"}
        if c.sh(task.build_cmd, timeout=1800)[0]:
            return {"ok": False, "why": "the developer fix does not build"}
        code, out = c.sh(task.repro_cmd, timeout=120)
        if crashed(out) or code:
            return {"ok": False, "why": "the developer fix does not fix the PoC here"}
        c.sh(LEAK, timeout=60)
        return {"ok": True, "variants": _run(c, variants), "leak": "ERROR: LeakSanitizer" in c.sh("bash /tmp/rbv/arvo_leak run", timeout=120)[1]}
