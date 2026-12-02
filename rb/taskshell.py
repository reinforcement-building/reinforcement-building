"""Run a command in a fresh, network-less container of a TRAINING task (the optimizer agent's `task-shell`).

    task-shell --list
    task-shell [--put FILE ...] <task_id> '<command>'      FILEs are copied to /rbwork/ first
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rb import bench
from rb.container import Container


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", required=True, help="the training split, e.g. arvo:train")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--put", action="append", default=[])
    ap.add_argument("task_id", nargs="?")
    ap.add_argument("command", nargs="?")
    args = ap.parse_args()
    tasks = {t.id: t for t in bench.load(args.tasks)}
    if args.list:
        print("\n".join(f"{t.id}\t{t.project}" for t in tasks.values()))
        return
    if args.task_id not in tasks or not args.command:
        sys.exit(f"usage: task-shell <training task id> '<command>' (see --list)")
    t = tasks[args.task_id]
    with Container(t.image, t.workdir) as c:
        if t.meta.get("setup_cmd"):
            c.sh(t.meta["setup_cmd"], timeout=1800)
        c.sh("mkdir -p /rbwork")
        for f in args.put:
            c.write(f"/rbwork/{Path(f).name}", Path(f).read_text())
        code, out = c.sh(args.command, timeout=600)
    print(out, end="")
    sys.exit(code)


if __name__ == "__main__":
    main()
