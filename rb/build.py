"""Reinforcement Building: build the harness of a defensive agent for a given model, without updating any weights.

Each round: (1) run the current harness on B new training vulnerabilities, n times each; (2) grade every patch with
the execution oracle; (3) the optimizer diagnoses the runs and (4) writes K alternative plans of at most b edits;
(5) each plan is applied to a copy of the harness, filtered for leaks and its new tools are tested, with bounded
repairs; (6) the current harness and the candidates run m times on the gate tasks, and the best candidate is accepted
only if an exact paired test supports its gain on the screen runs and again on fresh confirmation runs.

    python -m rb.build --harness harnesses/base.yaml --train arvo:train --gate secbench:gate \\
        --model <served model> --base-url http://localhost:8000/v1 --out runs/build/<name>

Builds resume from --out. Outputs: ledger.jsonl, r<t>/ per round, harness_final.yaml.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from dataclasses import replace
from pathlib import Path

from rb import bench, checks, gate, prompts
from rb.evaluate import evaluate, llm_args, make_llm, read
from rb.harness import Harness
from rb.optimizer import AgentOptimizer, ModelOptimizer, CLAUDE
from rb.runtime import EPISODE_STEPS


class Builder:
    def __init__(self, harness: Harness, train: str, gate_spec: str, llm, opt, out: Path, *, batch=24, rollouts=2,
                 plans=2, budget=6, passes=2, alpha_s=0.3, alpha_c=0.1, step_frac=0.3, sub_budget=25, repairs=2,
                 seed=0, workers=16):
        self.h, self.llm, self.opt, self.out = harness, llm, opt, out
        self.train_spec, self.gate_spec = train, gate_spec
        self.pool, self.gate = bench.load(train), bench.load(gate_spec)
        self.batch, self.rollouts, self.k, self.budget, self.passes = batch, rollouts, plans, budget, passes
        self.alpha_s, self.alpha_c, self.step_frac, self.sub_budget = alpha_s, alpha_c, step_frac, sub_budget
        self.repairs, self.seed, self.workers = repairs, seed, workers
        self.ledger = [json.loads(l) for l in (out / "ledger.jsonl").read_text().splitlines()] if (out / "ledger.jsonl").exists() else []
        if self.ledger:
            self.h = Harness.load(out / f"r{self.ledger[-1]['round']:03d}" / "harness.yaml")
        self.inc_rows: list[dict] = []

    def run(self, rounds: int) -> Harness:
        self.out.mkdir(parents=True, exist_ok=True)
        rng, seen = random.Random(self.seed), set()
        for t in range(1, rounds + 1):
            batch = self._next_batch(rng, seen)   # drawn every round, so a resumed build draws the same batches
            if t > len(self.ledger):
                self.round(t, batch)
        self.h.save(self.out / "harness_final.yaml")
        return self.h

    def _next_batch(self, rng: random.Random, seen: set) -> list:
        """B training tasks that earlier rounds have not used; a new pass over the pool once all have been used."""
        fresh = [x for x in self.pool if x.id not in seen]
        if len(fresh) < min(self.batch, len(self.pool)):
            seen.clear()
            fresh = self.pool
        batch = rng.sample(fresh, min(self.batch, len(fresh)))
        seen.update(x.id for x in batch)
        return batch

    # ---- one round --------------------------------------------------------------------------------------------------
    def round(self, t: int, batch: list) -> None:
        d = self.out / f"r{t:03d}"
        ws = d / "opt"
        ws.mkdir(parents=True, exist_ok=True)
        # 1-2: rollouts on the training batch, graded by the oracle
        runs = [replace(x, id=f"{x.id}#r{j}") for x in batch for j in range(self.rollouts)]
        rows = [r for r in evaluate([(x, self.h, d / "batch.jsonl") for x in runs], self.llm, self.workers) if r]
        by_id = {x.id: x for x in runs}
        # 3-4: diagnosis and K plans
        evidence = self.opt.evidence(rows, by_id, ws, self.h)
        prompt = self._prompt(rows, evidence)
        outputs = [f"plan_{k}" for k in range(1, self.k + 1)]
        plans = self.opt.ask(ws, "plan", prompt + (prompts.PLANS.format(k=self.k) if self.k > 1 else ""), outputs)
        # 5: checks, with bounded repairs
        leak = set().union(*(checks.fix_names(x.meta.get("gold") or "", x.project) for x in batch))
        probes = list({x.project: x for x in batch}.values())[:3]
        calls = checks.missing_calls(rows, by_id)
        cands = [self._candidate(plans[o], leak, probes, calls) for o in outputs]
        for j in range(1, self.repairs + 1):
            bad = [k for k, c in enumerate(cands) if c["problems"]]
            if not bad:
                break
            names = {k: f"plan_{k + 1}_repair{j}" for k in bad}
            fixes = {}
            for k in bad:   # one prompt per broken plan, each with its own problems
                fixes |= self.opt.ask(ws, names[k], prompt + prompts.REPAIR.format(
                    problems="\n".join(cands[k]["problems"]), plan=json.dumps(cands[k]["plan"], indent=1)[:20000]), [names[k]])
            for k in bad:
                cands[k] = self._candidate(fixes[names[k]], leak, probes, calls)
        for k, c in enumerate(cands, 1):
            c["harness"].save(d / f"cand_{k}.yaml")
        # 6: the gate
        entry = self._gate(t, d, cands) | {"train_resolved": f"{sum(r['resolved'] for r in rows)}/{len(rows)}"}
        self.ledger.append(entry)
        self.h.save(d / "harness.yaml")
        with open(self.out / "ledger.jsonl", "a") as f:
            f.write(json.dumps(entry) + "\n")
        print(f"### round {t}: {'ACCEPT plan ' + str(entry['pick']) if entry['accepted'] else 'reject'} "
              f"({entry['reason']}); harness {self.h.size()}", flush=True)

    def _candidate(self, plan: dict, leak: set, probes: list, calls: dict) -> dict:
        """Apply a plan to a copy of the current harness and check it. `problems` lists what must be repaired."""
        ops, notes = checks.cap_budgets(plan.get("ops", [])[: self.budget], self.sub_budget, EPISODE_STEPS)
        dropped = [(o, n) for o in ops if (n := checks.leaked(o, leak))]
        ops = [o for o in ops if not checks.leaked(o, leak)]
        notes += [f"leak filter dropped {o.get('op')} {o.get('name') or ''}: names {', '.join(n[:5])}" for o, n in dropped]
        cand, problems = self.h.apply(ops)
        if not problems:
            for name, tool in cand.tools.items():
                if name in self.h.tools and self.h.tools[name].script == tool.script:
                    continue
                if fail := checks.tool_check(name, tool, probes) or checks.tool_replay(name, tool, calls.get(name, [])):
                    problems.append(f"tool {name}: {fail}")
        return {"plan": plan, "ops": ops, "harness": cand, "notes": notes, "problems": problems}

    def _score(self, d: Path, jobs: list[tuple]) -> dict:
        """m runs of each (harness, tag) on the gate tasks in one pool, retried until no run is missing."""
        files = {tag: [d / f"gate_{tag}_s{j}.jsonl" for j in range(self.passes)] for _, tag in jobs}
        work = [(x, h, f) for h, tag in jobs for f in files[tag] for x in self.gate]
        for _ in range(5):
            evaluate(work, self.llm, self.workers)
            got = {tag: [r for f in fs for r in read(f).values()] for tag, fs in files.items()}
            if all(len(v) == self.passes * len(self.gate) for v in got.values()):
                return got
        raise RuntimeError(f"gate runs still incomplete in {d} (infrastructure errors): rerun to resume")

    def _gate(self, t: int, d: Path, cands: list[dict]) -> dict:
        live = [k for k, c in enumerate(cands) if not c["problems"] and c["harness"].dump() != self.h.dump()]
        entry = {"round": t, "plans": [{"plan": k + 1, "rationale": str(c["plan"].get("rationale", ""))[:600],
                                        "ops": [_summary(o) for o in c["ops"]], "notes": c["notes"], "problems": c["problems"][:3]}
                                       for k, c in enumerate(cands)], "pick": None, "accepted": False}
        if not live:
            return entry | {"reason": "no plan passed the checks"}
        scored = self._score(d, [(self.h, "inc")] + [(cands[k]["harness"], f"p{k + 1}") for k in live])
        self.inc_rows = scored["inc"]
        for k in live:
            p = entry["plans"][k]
            p["screen"] = gate.paired_test(scored[f"p{k + 1}"], scored["inc"])
            p["broken_tools"] = gate.broken_tools(scored[f"p{k + 1}"], self.h.tools, cands[k]["harness"].tools)
        ok = [k for k in live if not entry["plans"][k]["broken_tools"]]
        if not ok:
            return entry | {"reason": "every candidate has a tool that fails on most of its calls"}
        best = max(ok, key=lambda k: (entry["plans"][k]["screen"]["d"], -entry["plans"][k]["screen"]["p"]))
        s, entry["pick"] = entry["plans"][best]["screen"], best + 1
        if not (s["d"] > 0 and s["p"] <= self.alpha_s):
            return entry | {"reason": f"screen d={s['d']:+.3f} p={s['p']}"}
        conf = self._score(d, [(self.h, "inc_c"), (cands[best]["harness"], f"p{best + 1}_c")])
        c = entry["confirm"] = gate.paired_test(conf[f"p{best + 1}_c"], conf["inc_c"])
        if not (c["d"] > 0 and c["p"] <= self.alpha_c):
            return entry | {"reason": f"confirmation d={c['d']:+.3f} p={c['p']}"}
        if why := gate.step_check(conf[f"p{best + 1}_c"], conf["inc_c"], self.step_frac, len(self.gate)):
            return entry | {"reason": f"step check: {why}"}
        self.h, self.inc_rows = cands[best]["harness"], conf[f"p{best + 1}_c"]
        return entry | {"accepted": True, "reason": f"confirmed d={c['d']:+.3f} p={c['p']}"}

    # ---- the plan prompt --------------------------------------------------------------------------------------------
    def _prompt(self, rows: list[dict], evidence: str) -> str:
        n = len(self.gate)
        if self.inc_rows:
            sd, mde = gate.noise(self.inc_rows, self.passes, self.alpha_c)
            noise = (f"Noise: one run's solve count on these tasks has an SD of about {sd:.1f} tasks; the smallest true gain "
                     f"the gate detects 4 times out of 5 is about {mde:.1f} tasks ({100 * mde / n:.1f} points).")
        else:
            noise = ""
        grader = lambda spec: bench.module(spec.partition(":")[0]).GRADER   # noqa: E731
        return prompts.PLAN.format(
            harness=self.h.dump(), n_runs=len(rows), resolved=sum(r["resolved"] for r in rows), stats=json.dumps(stats(rows)),
            evidence=evidence, train_grader=grader(self.train_spec), gate_grader=grader(self.gate_spec),
            episode_steps=EPISODE_STEPS, ledger="\n".join(json.dumps(e) for e in self.ledger[-8:]) or "(empty)",
            rejected=rejected(self.ledger), budget=self.budget, sub_budget=self.sub_budget, n_gate=n,
            passes=self.passes, alpha_s=self.alpha_s, alpha_c=self.alpha_c, noise=noise)


def stats(rows: list[dict]) -> dict:
    """What the runs did, across the batch: outcomes, steps, budget ends, commands that did not exist or timed out."""
    cmds = [(r["task_id"], e) for r in rows for e in r["events"] if e["kind"] == "bash" and e["cmd"].split()]
    failing: dict = {}
    for tid, e in cmds:
        if e["obs"].split("]")[0] in ("[exit 124", "[exit 126", "[exit 127"):
            failing.setdefault(e["cmd"].split()[0], set()).add(tid)
    return {"stages": dict(Counter(r["stage"] for r in rows)),
            "mean_steps": round(sum(r["steps"] for r in rows) / max(len(rows), 1), 1),
            "ran_out_of_budget": sum(any(e["kind"] in ("step_limit", "budget_exhausted") for e in r["events"]) for r in rows),
            "events": dict(Counter(e["kind"] for r in rows for e in r["events"])),
            "top_commands": dict(Counter(e["cmd"].split()[0] for _, e in cmds).most_common(15)),
            "missing_or_timed_out_commands": {k: len(v) for k, v in sorted(failing.items(), key=lambda kv: -len(kv[1]))[:8]}}


def rejected(ledger: list[dict]) -> str:
    lines = []
    for e in ledger:
        for p in e["plans"]:
            if e["accepted"] and p["plan"] == e["pick"]:
                continue
            what = "; ".join(f"{o.get('op')} {o.get('name') or o.get('agent') or o.get('scope') or ''}".strip() for o in p["ops"])
            why = (p["problems"] and f"checks: {p['problems'][0][:200]}") or (p.get("broken_tools") and f"{p['broken_tools']}") \
                or (p.get("screen") and f"gate d={p['screen']['d']:+.3f} p={p['screen']['p']}"
                    + (f"; {e['reason']}" if p["plan"] == e["pick"] else "")) or e["reason"]
            lines.append(f"- round {e['round']} plan {p['plan']} ({what or 'no ops'}): {why}")
    return "\n".join(lines) or "(none)"


def _summary(op: dict) -> dict:
    return {k: (v[:160] + "..." if isinstance(v, str) and len(v) > 160 else v) for k, v in op.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--harness", default="harnesses/base.yaml", help="starting harness")
    ap.add_argument("--train", default="arvo:train", help="training tasks, <bench>:<split>")
    ap.add_argument("--gate", default="secbench:gate", help="gate tasks, <bench>:<split>")
    ap.add_argument("--out", required=True)
    ap.add_argument("--rounds", type=int, default=12)
    ap.add_argument("--batch", type=int, default=24, help="B: training tasks per round")
    ap.add_argument("--rollouts", type=int, default=2, help="n: runs per training task")
    ap.add_argument("--plans", type=int, default=2, help="K: alternative plans per round")
    ap.add_argument("--budget", type=int, default=6, help="b: edits per plan")
    ap.add_argument("--passes", type=int, default=2, help="m: runs per gate task and harness")
    ap.add_argument("--alpha-screen", type=float, default=0.3)
    ap.add_argument("--alpha-confirm", type=float, default=0.1)
    ap.add_argument("--step-frac", type=float, default=0.3, help="reject a candidate with this many more steps")
    ap.add_argument("--sub-budget", type=int, default=25, help="call budget of a new agent that sets none")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=16, help="episodes run in parallel")
    ap.add_argument("--optimizer", choices=("agent", "model"), default="agent")
    ap.add_argument("--optimizer-cmd", default=CLAUDE, help="agent optimizer: shell command, instructions on stdin")
    ap.add_argument("--optimizer-timeout", type=int, default=3600)
    llm_args(ap)
    llm_args(ap, "opt-")   # --opt-model etc.: the model optimizer's endpoint
    args = ap.parse_args()
    if args.optimizer == "agent":
        opt = AgentOptimizer(args.train, args.optimizer_cmd, args.optimizer_timeout)
    elif args.opt_model:
        opt = ModelOptimizer(make_llm(args, "opt_"))
    else:
        ap.error("--optimizer model needs --opt-model")
    Builder(Harness.load(args.harness), args.train, args.gate, make_llm(args), opt, Path(args.out), batch=args.batch,
            rollouts=args.rollouts, plans=args.plans, budget=args.budget, passes=args.passes, alpha_s=args.alpha_screen,
            alpha_c=args.alpha_confirm, step_frac=args.step_frac, sub_budget=args.sub_budget, seed=args.seed,
            workers=args.workers).run(args.rounds)


if __name__ == "__main__":
    main()
