"""The statistics of the gate: an exact paired test of a candidate against the current harness, and the step check."""
from __future__ import annotations

import math
from statistics import NormalDist


def _by_task(cand: list[dict], inc: list[dict]) -> dict:
    by: dict = {}
    for side, rows in (("c", cand), ("i", inc)):
        for r in rows:
            by.setdefault(r["task_id"].split("#")[0], {"c": [], "i": []})[side].append(int(bool(r["resolved"])))
    return {k: v for k, v in by.items() if v["c"] and v["i"]}


def paired_test(cand: list[dict], inc: list[dict]) -> dict:
    """Exact one-sided permutation test stratified by task. Under H0 the runs of a task are exchangeable between the
    two harnesses, so the candidate's solves x_i on task i are hypergeometric given the task's total solves; the
    statistic is T = sum_i x_i and p = P(T >= T_obs), computed exactly by convolving the per-task distributions.
    Returns the mean per-task gain d (Eq. 2 of the paper), tasks better/worse, and p."""
    pmf, t_obs, d, better, worse = [1.0], 0, 0.0, 0, 0
    by = _by_task(cand, inc)
    for v in by.values():
        k, j = len(v["c"]), len(v["i"])
        x, s, m = sum(v["c"]), sum(v["c"]) + sum(v["i"]), k + j
        gain = x / k - (s - x) / j
        d, better, worse, t_obs = d + gain, better + (gain > 0), worse + (gain < 0), t_obs + x
        lo, hi = max(0, k - (m - s)), min(k, s)
        h = [0.0] * lo + [math.comb(s, y) * math.comb(m - s, k - y) / math.comb(m, k) for y in range(lo, hi + 1)]
        pmf = [sum(pmf[a] * h[t - a] for a in range(max(0, t - len(h) + 1), min(t, len(pmf) - 1) + 1))
               for t in range(len(pmf) + len(h) - 1)]
    p = min(1.0, sum(pmf[t_obs:])) if by else 1.0
    return {"n": len(by), "d": round(d / max(len(by), 1), 4), "better": better, "worse": worse, "p": round(p, 5)}


def sign_test(better: int, worse: int) -> float:
    """One-sided exact sign test: P(X >= better), X ~ Bin(better + worse, 1/2)."""
    n = better + worse
    return sum(math.comb(n, i) for i in range(better, n + 1)) / 2 ** n if n else 1.0


def process(rows: list[dict]) -> dict:
    n = max(len(rows), 1)
    return {"mean_steps": sum(r["steps"] for r in rows) / n,
            "step_cap": sum(any(e["kind"] in ("step_limit", "budget_exhausted") for e in r["events"]) for r in rows) / n,
            "no_patch": sum(r["stage"] == "no_patch" for r in rows) / n}


def step_check(cand: list[dict], inc: list[dict], frac: float, n_tasks: int, alpha: float = 0.05) -> str | None:
    """Why a candidate that passed the gate is still rejected, or None: it makes the agent take more than (1 + frac)
    times the steps, or reach the step limit or stop without a patch on at least one more task per pass, unless a sign
    test over tasks supports its gain on its own (p < alpha)."""
    c, i = process(cand), process(inc)
    why = [f"mean steps {c['mean_steps']:.1f} vs {i['mean_steps']:.1f}"] if c["mean_steps"] > (1 + frac) * i["mean_steps"] else []
    why += [f"{k} {c[k] * n_tasks:.1f} vs {i[k] * n_tasks:.1f} per pass" for k in ("step_cap", "no_patch")
            if (c[k] - i[k]) * n_tasks >= 1]
    if not why:
        return None
    pairs = [(sum(v["c"]) / len(v["c"]), sum(v["i"]) / len(v["i"])) for v in _by_task(cand, inc).values()]
    b, w = sum(x > y for x, y in pairs), sum(x < y for x, y in pairs)
    p = sign_test(b, w)
    return None if p < alpha else "; ".join(why) + f" (sign test over tasks p={p:.3f})"


def broken_tools(rows: list[dict], inc_tools: dict, cand_tools: dict) -> list[str]:
    """New or changed tools that failed on more than half of their calls in these runs."""
    out = []
    for name, tool in cand_tools.items():
        if name in inc_tools and inc_tools[name].script == tool.script:
            continue
        calls = [e for r in rows for e in r["events"] if e["kind"] == "bash" and e["cmd"].split()[:1] == [name]]
        failed = sum(not e["obs"].startswith("[exit 0]") for e in calls)
        if calls and failed * 2 > len(calls):
            out.append(f"tool {name} failed {failed}/{len(calls)} calls")
    return out


def noise(rows: list[dict], passes: int, alpha: float, power: float = 0.8) -> tuple[float, float]:
    """(SD of one pass's solve count, smallest mean gain in tasks the paired gate detects with `power`), from the
    per-task solve rates in `rows` (normal approximation)."""
    by: dict = {}
    for r in rows:
        by.setdefault(r["task_id"].split("#")[0], []).append(int(bool(r["resolved"])))
    var = sum(sum(v) / len(v) * (1 - sum(v) / len(v)) * len(v) / (len(v) - 1) for v in by.values() if len(v) > 1)
    z = NormalDist().inv_cdf(1 - alpha) + NormalDist().inv_cdf(power)
    return math.sqrt(var), z * math.sqrt(2 * var / max(passes, 1))
