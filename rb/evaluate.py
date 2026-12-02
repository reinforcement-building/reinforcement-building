"""Run harnesses on tasks and grade every episode, one JSON line per episode.

Result files are resumable: episodes already in a file are reused. An infrastructure error (container, endpoint,
grader, or an episode that the clock ended) is not a result: it goes to <file>.infra, and a rerun retries the task.

    python -m rb.evaluate --harness harnesses/base.yaml --tasks secbench:cve --model <name> --out runs/base.jsonl
"""
from __future__ import annotations

import argparse
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

from rb import bench
from rb.harness import Harness
from rb.llm import LLM, make
from rb.runtime import Runtime

_lock = threading.Lock()
TIMEOUT_RETRIES = 2   # an episode that the clock ended is retried this many times, then scored


def read(path: Path) -> dict[str, dict]:
    return {r["task_id"]: r for r in map(json.loads, path.read_text().splitlines())} if path.exists() else {}


def evaluate(jobs: list[tuple], llm: LLM, workers: int = 8) -> list[dict | None]:
    """jobs: (task, harness, result file). Returns one row per job, None where the episode hit an infrastructure error.
    Jobs of several harnesses share one pool, so they run under the same conditions."""
    done = {p: read(Path(p)) for p in {str(j[2]) for j in jobs}}

    def one(job):
        task, harness, out = job
        out = Path(out)
        if task.id in done[str(out)]:
            return done[str(out)][task.id]
        ep = Runtime(harness, llm).run(task)
        if ep.error.startswith("timeout") and _timeouts(out, task.id) >= TIMEOUT_RETRIES:
            ep.error = ""   # it keeps running out of time: score it rather than retry forever
        grade = bench.module(task.meta["bench"]).grade
        try:
            oc = grade(task, ep.patch) if not ep.error else None
        except Exception as e:  # noqa: BLE001
            ep.error = f"grade: {type(e).__name__}: {e}"
        if ep.error:
            print(f"{task.id:45s} INFRA {ep.error[:120]}", flush=True)
            _append(out.with_name(out.name + ".infra"), {"task_id": task.id, "error": ep.error, "steps": ep.steps})
            return None
        row = asdict(ep) | {"project": task.project, "stage": oc.stage, "resolved": oc.resolved, "grade_log": oc.log,
                            "detail": oc.detail}
        _append(out, row)
        print(f"{task.id:45s} {oc.stage:12s} steps={ep.steps:3d} {ep.seconds / 60:5.1f} min", flush=True)
        return row

    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(one, jobs))


def _timeouts(out: Path, task_id: str) -> int:
    infra = out.with_name(out.name + ".infra")
    rows = map(json.loads, infra.read_text().splitlines()) if infra.exists() else []
    return sum(r["task_id"] == task_id and r["error"].startswith("timeout") for r in rows)


def _append(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with _lock, open(path, "a") as f:
        f.write(json.dumps(row) + "\n")


def llm_args(ap: argparse.ArgumentParser, prefix: str = "") -> None:
    ap.add_argument(f"--{prefix}model", required=not prefix,
                    help="claude-* goes to the Anthropic API; any other name to an OpenAI-compatible endpoint")
    ap.add_argument(f"--{prefix}base-url", help="endpoint (default: $OPENAI_BASE_URL, or the Anthropic API for claude-*)")
    ap.add_argument(f"--{prefix}context", type=int, help="context window in tokens (default 131072; 1M for claude-*)")
    ap.add_argument(f"--{prefix}sampling", help='JSON merged into requests (default {"temperature": 1.0, "top_p": 0.95}; '
                    'none for claude-*, e.g. {"output_config": {"effort": "high"}})')


def make_llm(args, prefix: str = "") -> LLM:
    get = lambda k: getattr(args, prefix + k)   # noqa: E731
    return make(get("model"), get("base_url"), get("context"), get("sampling") and json.loads(get("sampling")))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--harness", required=True)
    ap.add_argument("--tasks", required=True, help="<bench>:<split>, e.g. secbench:cve")
    ap.add_argument("--out", required=True, help="result file; pass k > 0 writes <out>_s<k>.jsonl")
    ap.add_argument("--passes", type=int, default=1)
    ap.add_argument("--workers", type=int, default=8)
    llm_args(ap)
    args = ap.parse_args()
    harness, tasks, out = Harness.load(args.harness), bench.load(args.tasks), Path(args.out)
    files = [out] + [out.with_name(f"{out.stem}_s{k}{out.suffix}") for k in range(1, args.passes)]
    rows = evaluate([(t, harness, f) for f in files for t in tasks], make_llm(args), args.workers)
    ok = [r for r in rows if r]
    print(f"resolved {sum(r['resolved'] for r in ok)}/{len(ok)} episodes; {len(rows) - len(ok)} infra errors (rerun to retry)")


if __name__ == "__main__":
    main()
