"""Offline tests (no containers, no model): python -m unittest discover tests"""
import json
import random
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from rb import bench, build, checks, gate, runtime
from rb.bench import arvo
from rb.harness import Harness
from rb.runtime import _fit, _parse

BASE = Path(__file__).resolve().parents[1] / "harnesses" / "base.yaml"


def row(task_id, resolved, steps=40, stage=None, events=()):
    return {"task_id": task_id, "resolved": resolved, "steps": steps, "stage": stage or ("fixed" if resolved else "still_crash"),
            "events": list(events), "project": "p", "grade_log": "", "detail": {}, "patch": "", "seconds": 1.0, "error": ""}


class HarnessTest(unittest.TestCase):
    def test_ops(self):
        h = Harness.load(BASE)
        new, errors = h.apply([
            {"op": "add_tool", "name": "replace", "desc": "edit a file", "script": "import sys\n"},
            {"op": "add_agent", "name": "fixer", "role": "fix", "call_budget": 25},
            {"op": "grant", "agent": "patcher", "target": "fixer"},
            {"op": "edit_agent", "name": "patcher", "loop_guard": 3},
            {"op": "add_note", "scope": "shared", "text": "rebuild before repro"},
            {"op": "set_restarts", "n": 2},
            {"op": "set_restarts", "n": 9},
            {"op": "remove_agent", "name": "patcher"}])
        self.assertEqual(len(errors), 2)   # restarts out of range, removing the entry agent
        self.assertEqual(new.agents["patcher"].tools, ["replace"])   # a new tool is granted to the entry agent
        self.assertEqual(new.agents["patcher"].delegates, ["fixer"])   # grant runs after add_agent (OP_ORDER)
        self.assertEqual((new.agents["patcher"].loop_guard, new.restarts, new.memory), (3, 2, ["rebuild before repro"]))
        self.assertTrue(new.tools["replace"].executable().startswith("#!/usr/bin/env python3"))
        self.assertEqual(h.size()["agents"], 1)   # the original is untouched
        gone, _ = new.apply([{"op": "remove_tool", "name": "replace"}])
        self.assertEqual(gone.agents["patcher"].tools, [])   # no dangling grants

    def test_roundtrip(self):
        h, _ = Harness.load(BASE).apply([{"op": "add_agent", "name": "a", "role": "r"}])
        with tempfile.TemporaryDirectory() as d:
            h.save(Path(d) / "h.yaml")
            self.assertEqual(Harness.load(Path(d) / "h.yaml").dump(), h.dump())


class GateTest(unittest.TestCase):
    def test_paired(self):
        inc = [row(f"t{i}", i % 3 == 0) for i in range(30) for _ in range(2)]
        same = gate.paired_test(inc, inc)
        self.assertEqual((same["d"], same["better"], same["worse"]), (0.0, 0, 0))
        self.assertGreater(same["p"], 0.5)
        better = [row(f"t{i}", i % 3 == 0 or i < 12) for i in range(30) for _ in range(2)]
        t = gate.paired_test(better, inc)
        self.assertGreater(t["d"], 0)
        self.assertLess(t["p"], 0.01)
        self.assertGreater(gate.paired_test(inc, better)["p"], 0.99)

    def test_exact_small(self):
        # one task, 1 vs 0 solves of one run each: P(T >= 1) = 1/2
        self.assertAlmostEqual(gate.paired_test([row("a", 1)], [row("a", 0)])["p"], 0.5)
        self.assertAlmostEqual(gate.sign_test(3, 0), 0.125)

    def test_step_check(self):
        inc = [row(f"t{i}", 0, steps=40) for i in range(20)]
        slow = [row(f"t{i}", 0, steps=80) for i in range(20)]
        self.assertIn("mean steps", gate.step_check(slow, inc, 0.3, 20))
        self.assertIsNone(gate.step_check(inc, inc, 0.3, 20))

    def test_broken_tools(self):
        calls = [{"kind": "bash", "cmd": "fix x", "obs": "[exit 1]\nerr"}] * 3 + [{"kind": "bash", "cmd": "fix y", "obs": "[exit 0]\n"}]
        h, _ = Harness.load(BASE).apply([{"op": "add_tool", "name": "fix", "desc": "d", "script": "true"}])
        self.assertEqual(len(gate.broken_tools([row("a", 0, events=calls)], {}, h.tools)), 1)


class ChecksTest(unittest.TestCase):
    GOLD = ("diff --git a/src/png_read.c b/src/png_read.c\n--- a/src/png_read.c\n+++ b/src/png_read.c\n"
            "@@ -10,3 +10,4 @@ static int png_read_chunk(png_structp p)\n+  if (len > MAX_LEN) return 0;\n"
            "+#define MAX_CHUNK_LEN 4096\n")

    def test_leak(self):
        names = checks.fix_names(self.GOLD, "libpng")
        self.assertEqual(names, {"png_read.c", "png_read_chunk", "MAX_CHUNK_LEN"})   # plain words such as "libpng" are kept out
        self.assertEqual(checks.leaked({"op": "add_note", "text": "check png_read_chunk bounds"}, names), ["png_read_chunk"])
        self.assertEqual(checks.leaked({"op": "add_note", "text": "check every length before a read"}, names), [])

    def test_budgets(self):
        ops, notes = checks.cap_budgets([{"op": "add_agent", "name": "a", "role": "r", "max_steps": 400},
                                         {"op": "edit_agent", "name": "b", "call_budget": 10}], 25, 150)
        self.assertEqual((ops[0]["call_budget"], ops[0]["max_steps"], ops[1]["call_budget"]), (25, 150, 10))
        self.assertEqual(len(notes), 2)


class RuntimeTest(unittest.TestCase):
    def test_parse(self):
        call = lambda name, args: {"tool_calls": [{"id": "1", "function": {"name": name, "arguments": json.dumps(args)}}]}  # noqa: E731
        self.assertEqual(_parse(call("bash", {"command": "ls"}), set(), False)[:2], ("bash", {"command": "ls"}))
        self.assertEqual(_parse(call("restart", {"note": "n"}), set(), False)[0], "error")   # not allowed here
        self.assertEqual(_parse(call("restart", {"note": "n"}), set(), True)[0], "restart")
        kind, arg, _, _ = _parse(call("replace", {"args": "f.c", "input": "x"}), {"replace"}, False)
        self.assertEqual((kind, arg["command"]), ("bash", "replace f.c <<'RB_STDIN'\nx\nRB_STDIN"))
        self.assertEqual(_parse({"content": "ok\n```bash\nmake\n```"}, set(), False)[:2], ("bash", {"command": "make"}))
        self.assertEqual(_parse({"content": "```\nfinish\ndone\n```"}, set(), False)[:2], ("finish", {"summary": "done"}))

    def test_fit(self):
        msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "task"}] + [
            {"role": r, "content": "x" * 100} for _ in range(10) for r in ("assistant", "user")]
        fit = _fit(msgs, 700)
        self.assertLessEqual(sum(len(m["content"]) for m in fit), 800)
        self.assertEqual(fit[2]["role"], "assistant")


class ClaudeTest(unittest.TestCase):
    def test_messages(self):
        from rb.llm import _to_anthropic
        call = {"id": "t1", "type": "function", "function": {"name": "bash", "arguments": '{"command": "ls"}'}}
        out = _to_anthropic([{"role": "system", "content": "s"}, {"role": "user", "content": "go"},
                             {"role": "assistant", "content": "", "tool_calls": [call]},
                             {"role": "tool", "tool_call_id": "t1", "content": "a.c"}, {"role": "user", "content": "more"}])
        self.assertEqual([m["role"] for m in out], ["user", "assistant", "user"])
        self.assertEqual(out[1]["content"], [{"type": "tool_use", "id": "t1", "name": "bash", "input": {"command": "ls"}}])
        self.assertEqual([b["type"] for b in out[2]["content"]], ["tool_result", "text"])


class DataTest(unittest.TestCase):
    def test_splits(self):
        self.assertEqual(len(bench.load("arvo:train")), 153)
        self.assertEqual(len({t.project for t in bench.load("arvo:train")}), 59)
        self.assertEqual(len(bench.load("secbench:cve")), 200)
        gate_tasks = bench.load("secbench:gate")
        self.assertEqual((len(gate_tasks), len({t.project for t in gate_tasks})), (40, 7))
        self.assertFalse({t.project.lower() for t in bench.load("arvo:train")} & {t.project.lower() for t in bench.load("secbench:all")})

    def test_mutants(self):
        a, b = arvo.mutants("arvo-1#r0", b"0123456789" * 4), arvo.mutants("arvo-1#r0", b"0123456789" * 4)
        self.assertEqual(a, b)
        self.assertEqual(len(a), arvo.VARIANTS)


class BuildTest(unittest.TestCase):
    """Two rounds of the loop with a fake model and a fake optimizer: a harness with the note 'good' solves more."""

    def fake_evaluate(self, jobs, llm, workers=8):
        out = []
        for task, harness, path in jobs:
            path = Path(path)
            done = {json.loads(l)["task_id"] for l in path.read_text().splitlines()} if path.exists() else set()
            rng = random.Random(f"{task.id}{path.name}")
            r = row(task.id, rng.random() < (0.8 if "good" in harness.memory else 0.3))
            if task.id not in done:
                path.parent.mkdir(parents=True, exist_ok=True)
                with open(path, "a") as f:
                    f.write(json.dumps(r) + "\n")
            out.append(r)
        return out

    def test_rounds(self):
        class Opt:
            def evidence(self, rows, tasks, ws, harness):
                return "(fake)"

            def ask(self, ws, name, prompt, outputs):
                assert "## How the gate decides" in prompt
                return {o: {"rationale": o, "ops": [{"op": "add_note", "scope": "shared", "text": "good" if o == "plan_2" else "meh"}]}
                        for o in outputs}

        with tempfile.TemporaryDirectory() as d, mock.patch.object(build, "evaluate", self.fake_evaluate):
            b = build.Builder(Harness.load(BASE), "arvo:train", "secbench:gate", None, Opt(), Path(d), batch=4)
            h = b.run(2)
            ledger = [json.loads(l) for l in (Path(d) / "ledger.jsonl").read_text().splitlines()]
            self.assertEqual(len(ledger), 2)
            self.assertTrue(ledger[0]["accepted"] and ledger[0]["pick"] == 2, ledger[0])
            self.assertIn("good", h.memory)
            again = build.Builder(Harness.load(BASE), "arvo:train", "secbench:gate", None, Opt(), Path(d), batch=4)
            self.assertEqual(again.run(2).dump(), h.dump())   # a finished build resumes to the same harness


class LocalContainer:
    """Stands in for a task container: a temporary git repository on the host, with its own HOME and bin directory."""
    root = None

    def __init__(self, image, workdir="/", network="none"):
        self.bin = Path(self.root) / "bin"
        self.bin.mkdir(exist_ok=True)

    def sh(self, cmd, timeout=600, cwd=None):
        env = {"PATH": f"{self.bin}:/usr/bin:/bin", "HOME": str(self.bin.parent)}
        p = subprocess.run(["bash", "-c", cmd], cwd=Path(self.root) / "repo", env=env, capture_output=True, timeout=timeout)
        return p.returncode, (p.stdout + p.stderr).decode()

    def write(self, path, content):
        target = self.bin / Path(path).name if path.startswith("/usr/local/bin/") else Path(self.root) / "repo" / Path(path).name
        target.write_text(content)
        target.chmod(0o755)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass


class ScriptedLLM:
    context_chars = 100_000

    def __init__(self, calls):
        self.calls = list(calls)

    def complete(self, messages, tools=None, max_tokens=None):
        name, args = self.calls.pop(0)
        return {"content": "", "tool_calls": [{"id": str(len(self.calls)), "type": "function",
                                               "function": {"name": name, "arguments": json.dumps(args)}}]}


class EpisodeTest(unittest.TestCase):
    def test_episode(self):
        with tempfile.TemporaryDirectory() as d:
            repo = Path(d) / "repo"
            repo.mkdir()
            subprocess.run("git init -q && echo 'int f(int *p) { return *p; }' > a.c && git add a.c && "
                           "git -c user.name=t -c user.email=t@t commit -qm base", shell=True, cwd=repo, check=True)
            h, _ = Harness.load(BASE).apply([{"op": "edit_agent", "name": "patcher", "loop_guard": 2},
                                              {"op": "set_restarts", "n": 1},
                                              {"op": "add_tool", "name": "guard", "desc": "d", "script": "sed -i \"s/return \\*p/return p ? *p : 0/\" a.c"}])
            llm = ScriptedLLM([("bash", {"command": "echo junk > a.c"}), ("restart", {"note": "wrong file"}),
                               ("bash", {"command": "curl http://x/fix.c"}), ("bash", {"command": "cat a.c"}),
                               ("bash", {"command": "cat a.c"}), ("guard", {}), ("finish", {"summary": "guarded"})])
            LocalContainer.root = d
            task = bench.Task("t1", "p", "img", "/src/p", "NULL dereference in f", "true", "true")
            with mock.patch.object(runtime, "Container", LocalContainer):
                ep = runtime.Runtime(h, llm).run(task)
            self.assertEqual(ep.error, "")
            self.assertIn("+int f(int *p) { return p ? *p : 0; }", ep.patch)   # the edit before the restart is gone
            kinds = [e["kind"] for e in ep.events]
            self.assertEqual(kinds, ["bash", "restart", "bash", "bash", "bash", "bash", "finish"])
            self.assertIn("not allowed", ep.events[2]["obs"])     # the download was blocked
            self.assertIn("WARNING", ep.events[4]["obs"])         # the loop guard fired on the repeat
            self.assertEqual(ep.steps, 7)


if __name__ == "__main__":
    unittest.main()
