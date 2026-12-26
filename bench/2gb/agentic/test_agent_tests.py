# Project Maya - 2gbVramMaya
"""bench/2gb/agentic/test_agent_tests.py - agent_tests.py against Maya's server with a stand-in for the engine.

No card and no model: serve/qwen4moe_fake_engine.py answers, with the tokenizer of the tiny GGUF that
tools/qwen4/make_tiny_gguf.py writes.  What is checked is what the tests rely on: every request gives a line, each turn
goes on from the one before, and the kept conversations are there after a side request and after a restart.

    python -m unittest bench/2gb/agentic/test_agent_tests.py
"""
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = Path(__file__).with_name("agent_tests.py")


@unittest.skipUnless(sys.platform == "linux", "agent_tests.py reads /proc")
@unittest.skipUnless(all(importlib.util.find_spec(m) for m in ("numpy", "jinja2", "regex")), "numpy, jinja2, regex")
class AgentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory(prefix="agent-tests-")
        cls.addClassCleanup(tmp.cleanup)
        cls.dir = Path(tmp.name)
        cls.python(ROOT / "tools/qwen4/make_tiny_gguf.py", "--out", cls.dir, "--variant", "q4tiny-full")
        cls.engine = cls.python(ROOT / "serve/qwen4moe_fake_engine.py", "--wrapper", cls.dir).strip()

    @staticmethod
    def python(*args) -> str:
        p = subprocess.run([sys.executable, *map(str, args)], capture_output=True, text=True, timeout=300, cwd=ROOT)
        if p.returncode:
            raise AssertionError(f"{args[0]} ended with {p.returncode}: {p.stdout[-1500:]}{p.stderr[-1500:]}")
        return p.stdout

    def rows(self, name: str, *tests) -> list:
        out = self.dir / f"{name}.jsonl"
        self.python(SCRIPT, *tests, "--engine", self.engine, "--model", self.dir / "q4tiny-full.gguf", "--out", out,
                    "--runs", 1, "--scale", 0.02, "--backend", "none", "--port", 18098)
        rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
        self.assertFalse([r for r in rows if "error" in r])
        self.assertIn("| Step |", self.python(SCRIPT, "tables", out))
        return rows

    def test_a_tool_loop_reads_only_what_is_new(self):
        rows = self.rows("b1", "b1", "--keep", 4)
        self.assertEqual([r["step"] for r in rows], [*range(1, 21), "five turns back"])
        self.assertEqual(rows[0]["reused"], 0)
        back = rows.pop()
        self.assertTrue(rows[14]["prompt"] < back["prompt"] < rows[15]["prompt"], back)
        for before, r in zip(rows, rows[1:]):
            self.assertGreater(r["prompt"], before["prompt"])
            self.assertLess(r["read"], before["prompt"] // 2, r)
            self.assertEqual(r["read"], r["prompt"] - r["reused"])

    def test_a_side_request_between_two_turns(self):
        rows = {r["step"]: r for r in self.rows("b2", "b2", "--keep", 4)}
        for step, held in (("first request", False), ("edited message", True), ("next turn", True),
                           ("side request", False), ("next turn after it", True), ("one more turn", True)):
            share = rows[step]["reused"] / rows[step]["prompt"]       # (the first words of all prompts are the same)
            self.assertTrue(share > 0.9 if held else share < 0.5, f"{step}: {share:.2f} of the prompt still held")

    def test_a_new_chat_after_a_restart(self):
        rows = {r["step"]: r for r in self.rows("a3", "a3")}
        for step in ("new chat", "new chat after it", "new chat after a restart"):
            self.assertGreater(rows[step]["reused"], rows[step]["prompt"] * 0.9, step)
        self.assertEqual(rows["first request"]["reused"], 0)


if __name__ == "__main__":
    unittest.main()
