#!/usr/bin/env python3
# Project Maya - 2gbVramMaya
"""bench/2gb/agentic/agent_tests.py - a coding agent's load on Maya's server, with Qwen4 on a card of 2 GB.

Stage A of docs/PLAN-2GB.md.  It runs on the machine with the card.  Each test starts Maya's server (serve/server.py)
with maya-qwen4moe behind it, talks to its Anthropic endpoint (POST /v1/messages, streamed) as an agent does, and writes
one JSON line a request to --out: what the client waited for, and what the server says of the request (GET /metrics: the
tokens of the prompt, how many of them it still held, the time it read and wrote).

    python bench/2gb/agentic/agent_tests.py a3 b1 b2 --engine BIN --model GGUF --out runs.jsonl
    python bench/2gb/agentic/agent_tests.py serve --engine BIN --model GGUF --host 0.0.0.0     # for a client elsewhere
    python bench/2gb/agentic/agent_tests.py tables runs.jsonl                                  # Markdown

The tests carry the names and the sizes of 2gbVramStrata's (its docs/PLAN-2GB.md, "The agentic tests"), so that the two
engines can be compared on the same card.  This script is written for Maya; nothing of theirs is copied.
  a1  contexts of 16K to 128K: does the server start and answer, how long it takes, the memory of card and machine
  a2  a prompt of 4K to 120K tokens and 64 tokens behind it; a password is hidden a tenth of the way in, and asked for
  a3  an agent's first request (a system prompt of 24,576 tokens, its tools, a question), then new chats on the same
      system prompt: at once, after a side request, and after a restart of the server (MAYA_Q4_SLOT_KEEP=1)
  b1  a tool loop of 20 turns on that system prompt; each turn brings 1,000 to 3,000 tokens of a file; then the user
      goes five turns back and asks something else
  b2  what is read again after the last message was edited, and after a side request between two turns
  c1  the speed of writing, greedy and sampled
  c2  does drafting change what a sampled answer may be: --samples short answers without it and as many with it, each
      with a seed of its own, and how likely chance alone makes the two sets differ as much
  c3  long answers with a budget for thinking: the speed of writing as the answer grows
  f1  b1's turns for --hours hours, a new chat past 100,000 tokens: speed and memory over time
(d1 and e3 are Claude Code against `serve`; d2, e1 and e2 need no server of ours: docs/BENCH-2GB.md says how they ran.)

The prompts are made of this repository's own files, cut by the model's tokenizer to the sizes above; --scale 0.02 makes
all of them smaller, for a try.  Only Python's standard library and serve/ are needed.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import http.client
import json
import os
import random
import re
import signal
import statistics
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

LONG = 131072                   # the context of every test but a1
SYSTEM, SYSTEM_B2 = 24576, 16384   # tokens of an agent's system prompt: a3, b1 and f1; b2
CONTEXTS = (16384, 32768, 65536, 131072)
DEPTHS = (4096, 16384, 32768, 65536, 122880)
TURNS = (1282, 1506, 2865, 2578, 1408, 1140, 2796, 2848, 1961, 2324,   # b1: tokens of a file each turn brings
         1115, 1061, 1911, 1142, 1932, 3054, 1978, 1969, 2906, 1112)
CHAT_FULL = 100_000             # f1: a chat's prompt past this many tokens is its last
GREEDY = {"temperature": 0}
SAMPLED = {"temperature": 1.0, "top_p": 0.95, "top_k": 20}   # the model's own settings
SHORT = {"sky": "Why is the sky blue? Answer in a short paragraph.",
         "code": "Write a Python function that returns the n-th Fibonacci number, with a docstring.",
         "tcp": "Explain the difference between TCP and UDP for a beginner."}
OPEN = {"animals": "Name five animals, separated by commas, and nothing else.",   # c2
        "story": "Write the first sentence of a story, and nothing else."}
C2_WORDS = (1, 2, 3, 4, 6)      # c2 compares the answers' first words, so many of them
PLAN = ("Plan in detail how to move a C++ program that runs neural networks to a new kind of graphics card: the "
        "kernels it needs, their tests, what can go wrong, and a schedule by weeks. Think it through first.")


def tool(name: str, about: str, required: str, *optional: str) -> dict:
    fields = {f: {"type": "string"} for f in (required, *optional)}
    return {"name": name, "description": about, "input_schema": {"type": "object", "properties": fields,
                                                                 "required": [required]}}


TOOLS = [
    tool("view", "Show a file of the project with line numbers, all of it or from a line on.", "path", "from_line"),
    tool("replace", "Replace a passage of a file, given word for word, with another.", "path", "before", "after"),
    tool("write", "Write a new file, or all of an old one.", "path", "text"),
    tool("search", "Find the lines of the project's files that match a regular expression.", "pattern", "folder"),
    tool("files", "List the files whose path matches a pattern such as src/**/*.py.", "pattern"),
    tool("shell", "Run a command in the project's folder and return what it prints.", "command", "seconds"),
    tool("fetch", "Get a web page as text and answer a question about it.", "url", "question"),
    tool("notes", "Keep the list of steps still to do, and mark those that are done.", "list"),
]


# --------------------------------------------------------------------------------------------------------- the texts
class Texts:
    """This repository's files as prompts, cut to sizes in the model's tokens."""

    def __init__(self, root: Path, tokenizer: Path, scale: float):
        from serve.qwen4_tokenizer import load_tokenizer
        self.root, self.tok, self.scale = root, load_tokenizer(tokenizer), scale
        self.docs = "\n\n".join(self.read(p) for p in sorted((root / "docs").glob("*.md")))
        files = sorted((root / "src").rglob("*.cpp")) + sorted((root / "serve").rglob("*.py"))
        self.sources = [p for p in files if p.stat().st_size > 20_000]

    @staticmethod
    def read(path: Path) -> str:
        return path.read_text(encoding="utf-8", errors="replace")

    def cut(self, text: str, tokens: int) -> str:
        n = max(1, round(tokens * self.scale))
        return self.tok.decode(self.tok.encode(text[:n * 12])[:n], errors="ignore")

    def system(self, tokens: int, mark: str) -> str:
        """An agent's system prompt: who it is and how it works, then the project's documentation.  `mark` stands at its
        beginning, so that no cache has seen it."""
        return self.cut(f"Session {mark}.\nYou are a coding agent at work in this project. Read and search its files "
                        "with your tools before you answer, change them with your tools, and keep every answer short. "
                        "The project's documentation follows.\n\n" + self.docs, tokens)

    def mixed(self, seed: int) -> str:
        """Documentation and source code in one long text, in an order the seed decides."""
        files = sorted((self.root / "docs").rglob("*.md")) + self.sources
        random.Random(seed).shuffle(files)
        return "\n\n".join(f"--- {p.relative_to(self.root).as_posix()}\n{self.read(p)}" for p in files)


# ------------------------------------------------------------------------------------------------------- the machine
def stat_of(pid: str) -> list[str] | None:
    """/proc/<pid>/stat after the process's name: [state, ppid, pgrp, session, ...]; None: it has ended."""
    try:
        return Path("/proc", pid, "stat").read_text().rsplit(")", 1)[1].split()
    except (OSError, IndexError):
        return None


def session_pids(session: int) -> list[str]:
    return [p for p in os.listdir("/proc") if p.isdigit() and (s := stat_of(p)) and int(s[3]) == session]


def cpu_seconds(session: int) -> tuple[float, float]:
    """The CPU time used so far, by the whole machine and by one session's processes."""
    tick = os.sysconf("SC_CLK_TCK")
    own = sum(int(s[11]) + int(s[12]) for p in session_pids(session) if (s := stat_of(p)))
    fields = Path("/proc/stat").read_text().split("\n", 1)[0].split()[1:]
    busy = sum(int(x) for i, x in enumerate(fields[:8]) if i not in (3, 4))   # (all but idle and iowait)
    return busy / tick, own / tick


def card_mib() -> int | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30).stdout
        return int(out.split()[0])
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        return None


# -------------------------------------------------------------------------------------------------------- the server
class Maya:
    """`with Maya(o, "b1") as maya:` - Maya's server and its engine for one test, stopped at the end."""

    def __init__(self, o: argparse.Namespace, name: str, context: int = LONG, keep: int | None = None,
                 kept_file_mib: int = 1, host: str = "127.0.0.1", drafting: str | None = None):
        self.drafting = drafting or o.drafting
        self.o, self.name, self.port, self.host, self.proc = o, name, o.port, host, None
        self.dir = Path(o.logs)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.log = self.dir / f"{name}.log"
        self.slots = self.dir / "kept.q4slots"
        keep, env = o.keep if keep is None else keep, {}
        if keep is not None:
            # the kept conversations' file: in 1 MiB there is room for none, so a test's end does not write gigabytes,
            # and a larger file is not read
            env = {"MAYA_Q4_SLOT_KEEP": str(int(keep > 0)), "MAYA_Q4_SLOT_CAP": str(max(1, keep)),
                   "MAYA_Q4_SLOT_FILE": str(self.slots), "MAYA_Q4_SLOT_FILE_MIB": str(kept_file_mib)}
        env.update(x.split("=", 1) for x in o.set)
        args = ["--model", str(o.model), "--max-context", str(context), "--drafting", self.drafting]
        args += (["--backend", o.backend] if o.backend != "none" else []) + o.engine_arg
        self.config = self.dir / f"{name}.json"
        self.config.write_text(json.dumps({
            "exe": str(o.engine), "args": args, "cwd": str(ROOT), "tokenizer": str(o.tokenizer), "model_name": "qwen4",
            "backend": "cpu" if o.backend == "none" else o.backend, "gpu": 0, "env": env, "log": str(self.log),
            "port": o.port, "web_ui": False, "installer": {"family": "qwen4moe"}}, indent=1))
        self.keep, self.build = "auto" if keep is None else keep, None

    def __enter__(self) -> "Maya":
        self.log.unlink(missing_ok=True)
        t0 = time.time()
        with open(self.dir / f"{self.name}.out", "w") as out:
            self.proc = subprocess.Popen(
                [sys.executable, "-m", "serve.server", "--engine", "maya", "--config", str(self.config), "--port",
                 str(self.port), "--host", self.host], cwd=ROOT, stdout=out, stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL, start_new_session=True)
        while True:
            if self.proc.poll() is not None:
                raise RuntimeError(f"the server ended while it started: {self.last_lines()}")
            try:
                self.get("/v1/models")
                break
            except OSError:
                pass
            if time.time() - t0 > 900:
                self.stop()
                raise RuntimeError(f"the server was not ready after 900 s: {self.last_lines()}")
            time.sleep(0.25)
        self.start_s, self.build = round(time.time() - t0, 1), self.said(r"maya-qwen4moe: (\S+), ")
        return self

    def __exit__(self, *_):
        self.stop()

    def stop(self) -> None:
        """Ends the server as a user does; it tells the engine to end, which may write its conversations first."""
        self.proc.terminate()
        try:
            self.proc.wait(180)
        except subprocess.TimeoutExpired:
            os.killpg(self.proc.pid, signal.SIGKILL)
            self.proc.wait()
        t0 = time.time()
        while time.time() - t0 < 60 and (session_pids(self.proc.pid) or
                                         (self.o.backend != "none" and (card_mib() or 0) >= 100)):
            time.sleep(0.5)

    def last_lines(self) -> str:
        lines = []
        for f in (self.log, self.dir / f"{self.name}.out"):
            if f.exists():
                lines += f.read_text(errors="replace").strip().splitlines()[-3:]
        return " | ".join(lines)[-700:]

    def said(self, pattern: str) -> str | None:
        """The first group of a pattern in the server's and the engine's log."""
        m = re.search(pattern, self.log.read_text(errors="replace")) if self.log.exists() else None
        return m[1] if m else None

    def get(self, path: str) -> dict:
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
        try:
            c.request("GET", path)
            r = c.getresponse()
            body = r.read()
            if r.status != 200:
                raise RuntimeError(f"GET {path}: HTTP {r.status}: {body[:300]!r}")
            return json.loads(body)
        finally:
            c.close()

    def memory(self) -> dict:
        """MiB: the card's use; the engine's resident memory, and the part of it that is not the model's file."""
        out = {"card_mib": card_mib()}
        for pid in session_pids(self.proc.pid):
            try:
                if Path("/proc", pid, "comm").read_text().strip() != self.o.engine.name[:15]:
                    continue
                status = Path("/proc", pid, "status").read_text()
            except OSError:
                continue
            kb = {k: int(v) for k, v in re.findall(r"^(VmRSS|RssFile):\s+(\d+) kB", status, re.M)}
            ram, file = kb.get("VmRSS", 0), kb.get("RssFile", 0)
            out.update(ram_mib=ram // 1024, ram_own_mib=(ram - file) // 1024)
        return out

    def ask(self, messages: list, system: str | None = None, tools: list | None = None, limit: int = 64,
            think: int | None = None, sampling: dict | None = None, clock: bool = False) -> dict:
        """One request.  think: a budget in tokens (None: no thinking).  Returns the client's times, the answer's blocks
        and the server's figures; clock: also when each piece of the answer came."""
        body = {"model": "qwen4", "stream": True, "max_tokens": limit, "messages": messages, **(sampling or GREEDY),
                "thinking": {"type": "enabled", "budget_tokens": think} if think else {"type": "disabled"}}
        if system:
            body["system"] = system
        if tools:
            body["tools"] = tools
        cpu0, t0 = cpu_seconds(self.proc.pid), time.time()
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=7200)
        blocks, times, first, stop = [], [], None, None
        try:
            c.request("POST", "/v1/messages", json.dumps(body), {"Content-Type": "application/json"})
            r = c.getresponse()
            if r.status != 200:
                raise RuntimeError(f"HTTP {r.status}: {r.read()[:500].decode(errors='replace')}")
            for event, d in events_of(r):
                if event == "content_block_start":
                    first = first or time.time()
                    blocks.append(dict(d["content_block"], json=""))
                elif event == "content_block_delta":
                    delta = d["delta"]
                    for key, field in (("text", "text"), ("thinking", "thinking"), ("partial_json", "json")):
                        if key in delta:
                            blocks[-1][field] += delta[key]
                    times.append(round(time.time() - t0, 3))
                elif event == "message_delta":
                    stop = d["delta"].get("stop_reason")
                elif event == "error":
                    raise RuntimeError(f"the server said: {json.dumps(d)[:500]}")
        finally:
            c.close()
        t1, cpu1 = time.time(), cpu_seconds(self.proc.pid)
        s = (self.get("/metrics").get("requests") or [{}])[0]
        prompt, reused = s.get("prompt_tokens") or 0, s.get("reused") or 0
        answer = {"blocks": finished(blocks), "prompt": prompt, "reused": reused, "read": prompt - reused,
                  "first_s": round(first - t0, 2) if first else None, "wall_s": round(t1 - t0, 2),
                  "read_ms": s.get("prompt_ms"), "wrote": s.get("output_tokens"), "write_ms": s.get("decode_ms"),
                  "write_tok_s": s.get("decode_tok_s"), "stop": stop,
                  "offered": s.get("drafts_offered"), "kept": s.get("drafts_accepted"),
                  "others": round((cpu1[0] - cpu0[0] - cpu1[1] + cpu0[1]) / max(t1 - t0, 0.1), 2)}
        if clock:
            answer["times"] = times
        return answer


def events_of(response):
    """The (event, data) pairs of a stream of server-sent events, up to message_stop."""
    event = ""
    for raw in response:
        line = raw.decode("utf-8", "replace").rstrip("\r\n")
        if line.startswith("event:"):
            event = line[6:].strip()
        elif line.startswith("data:"):
            yield event, json.loads(line[5:])
            if event == "message_stop":
                return


def finished(blocks: list) -> list:
    """An answer's blocks as the next request sends them back.  A tool call that the limit cut is left out."""
    out = []
    for b in blocks:
        b = dict(b)
        text = b.pop("json")
        if b["type"] == "tool_use":
            try:
                b["input"] = json.loads(text or "{}")
            except ValueError:
                continue
        if b["type"] != "text" or b["text"].strip():
            out.append(b)
    return out


def words_of(blocks: list) -> str:
    return " ".join(b.get("text") or json.dumps(b.get("input", "")) for b in blocks if b["type"] != "thinking")


def text_sum(blocks: list) -> str:
    """A checksum of all the model wrote; the calls' ids, which the server makes up, are not in it."""
    wrote = [[b["type"], b.get("text"), b.get("thinking"), b.get("name"), b.get("input")] for b in blocks]
    return hashlib.sha256(json.dumps(wrote, sort_keys=True).encode()).hexdigest()[:12]


def then(messages: list, blocks: list, words: str) -> list:
    """The chat with the model's answer and the user's next words; a call the model made gets a result first."""
    results = [{"type": "tool_result", "tool_use_id": b["id"], "content": "(not run)"} for b in blocks
               if b["type"] == "tool_use"]
    return messages + [{"role": "assistant", "content": blocks or [{"type": "text", "text": "-"}]},
                       {"role": "user", "content": results + [{"type": "text", "text": words}]}]


def user(text: str) -> dict:
    return {"role": "user", "content": text}


# --------------------------------------------------------------------------------------------------------- the tests
class Runs:
    """The JSON lines, and a line on the screen for each."""

    def __init__(self, o: argparse.Namespace):
        self.o, self.file = o, open(o.out, "a", encoding="utf-8")

    def __call__(self, maya: Maya | None, test: str, run: int, step, answer: dict | None = None, **more) -> None:
        row = {"at": time.strftime("%Y-%m-%d %H:%M:%S"), "test": test, "run": run, "step": step,
               "model": Path(self.o.model).name, **({"note": self.o.note} if self.o.note else {})}
        if maya is not None:
            row.update(build=maya.build, keep=maya.keep, drafting=maya.drafting)
        answer = dict(answer or {})
        row.update(more)
        row.update((k, v) for k, v in answer.items() if k not in ("blocks", "times"))
        if "blocks" in answer:
            row["words"] = words_of(answer["blocks"])[:300]
            row["text_sum"] = text_sum(answer["blocks"])
        self.file.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.file.flush()
        hidden = ("at", "test", "run", "step", "model", "build", "words", "rates", "text_sum", "answers")
        shown = {k: v for k, v in row.items() if k not in hidden and v is not None}
        print(f"{row['at'][11:]} {test} {run} {step}: " + " ".join(f"{k}={v}" for k, v in shown.items())
              + (f" | {row['words'][:60]!r}" if row.get("words") else ""), flush=True)


def test_a1(o, texts, runs):
    for run in range(1, o.runs + 1):
        for context in CONTEXTS:
            try:
                with Maya(o, "a1", context=context) as maya:
                    a = maya.ask([user("Say hello in five words.")], limit=16)
                    runs(maya, "a1", run, context, a, start_s=maya.start_s, **maya.memory(),
                         head_rows=maya.said(r"output head: (\d+) rows on the card"),
                         steps=maya.said(r"prompt steps of (\d+) inputs"))
            except RuntimeError as e:
                runs(None, "a1", run, context, error=str(e))


def test_a2(o, texts, runs):
    long = texts.mixed(1)
    with Maya(o, "a2", keep=0) as maya:
        for run in range(1, o.runs + 1):
            for depth in DEPTHS:
                word = f"{random.Random(1000 * run + depth).randrange(10 ** 7):07d}"
                text = texts.cut(long, depth)
                at = text.find("\n", len(text) // 10) + 1
                text = f"{text[:at]}The password of the archive is {word}.\n{text[at:]}"
                a = maya.ask([user(f"[{run} {time.time():.0f}]\n{text}\n\nWhat is the password of the archive? Answer "
                                   "with it first, then say in two sentences what the text above is about.")], limit=64)
                runs(maya, "a2", run, depth, a, found=word in words_of(a["blocks"]), **maya.memory())


def test_a3(o, texts, runs):
    questions = ("Which file describes the settings?", "Which test covers the memory plan?", "How is a build started?",
                 "Where are the licences?")
    for run in range(1, o.runs + 1):
        system = texts.system(SYSTEM, f"a3 {run} {time.time():.0f}")
        (Path(o.logs) / "kept.q4slots").unlink(missing_ok=True)
        with Maya(o, "a3", keep=4, kept_file_mib=16384) as maya:
            runs(maya, "a3", run, "first request", maya.ask([user(questions[0])], system, TOOLS))
            runs(maya, "a3", run, "new chat", maya.ask([user(questions[1])], system, TOOLS))
            runs(maya, "a3", run, "side request", maya.ask([user("What is 17 times 23?")], limit=16))
            runs(maya, "a3", run, "new chat after it", maya.ask([user(questions[2])], system, TOOLS), **maya.memory())
        size = maya.slots.stat().st_size >> 20 if maya.slots.exists() else None
        with Maya(o, "a3-again", keep=4, kept_file_mib=16384) as maya:
            runs(maya, "a3", run, "new chat after a restart", maya.ask([user(questions[3])], system, TOOLS),
                 start_s=maya.start_s, file_mib=size)
        maya.slots.unlink(missing_ok=True)


def loop(maya: Maya, texts: Texts, mark: str, sizes, rnd: random.Random):
    """A tool loop: each turn brings `size` tokens of a file, as the result of the call that the model has just made, or
    of a scripted one when its answer has none.  Yields (turn, size, the chat as it was sent, answer)."""
    system = texts.system(SYSTEM, mark)
    chat, calls = [user("Find out how the engine chooses its settings on a small card, and explain it.")], []
    for turn, size in enumerate(sizes, 1):
        path = rnd.choice(texts.sources)
        if not calls:
            calls = [f"toolu_{turn:04d}"]
            chat = chat + [{"role": "assistant", "content": [
                {"type": "text", "text": "I will open the next file."},
                {"type": "tool_use", "id": calls[0], "name": "view",
                 "input": {"path": path.relative_to(texts.root).as_posix()}}]}]
        got = [texts.cut(texts.read(path), size)] + ["(nothing)"] * (len(calls) - 1)
        chat = chat + [{"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": call, "content": text} for call, text in zip(calls, got)]}]
        a = maya.ask(chat, system, TOOLS, limit=128)
        yield turn, size, chat, a
        calls = [b["id"] for b in a["blocks"] if b["type"] == "tool_use"]
        chat = chat + [{"role": "assistant", "content": a["blocks"] or [{"type": "text", "text": "-"}]}]
        if not calls:
            chat = chat + [user("Go on.")]


def test_b1(o, texts, runs):
    for run in range(1, o.runs + 1):
        with Maya(o, "b1") as maya:
            mark = f"b1 {run} {o.mark or round(time.time())}"
            for turn, size, chat, a in loop(maya, texts, mark, TURNS, random.Random(1)):
                runs(maya, "b1", run, turn, a, added=size, **(maya.memory() if turn in (1, len(TURNS)) else {}))
                if turn == len(TURNS) - 5:
                    back = chat
            back = back[:-1] + [{"role": "user", "content": back[-1]["content"] + [
                {"type": "text", "text": "That is enough. What have you found so far?"}]}]
            runs(maya, "b1", run, "five turns back", maya.ask(back, texts.system(SYSTEM, mark), TOOLS, limit=128))


def test_b2(o, texts, runs):
    for run in range(1, o.runs + 1):
        with Maya(o, "b2") as maya:
            system = texts.system(o.system or SYSTEM_B2, f"b2 {run} {o.mark or round(time.time())}")

            def ask(step, chat, **kw):
                a = maya.ask(chat, system, TOOLS, **kw)
                runs(maya, "b2", run, step, a)
                return a["blocks"]
            ask("first request", [user("Sum up what the documentation says about memory.")])
            chat = [user("Sum up what the documentation says about drafting.")]
            chat = then(chat, ask("edited message", chat), "And what does it say about the context?")
            chat = then(chat, ask("next turn", chat), "Which of the two matters more on a small card?")
            runs(maya, "b2", run, "side request", maya.ask([user("What is 17 times 23?")], limit=16))
            chat = then(chat, ask("next turn after it", chat), "Name the file that says so.")
            ask("one more turn", chat)
            runs(maya, "b2", run, "memory", **maya.memory())


def test_c1(o, texts, runs):
    with Maya(o, "c1") as maya:
        for run in range(1, o.runs + 1):
            for how, sampling in (("greedy", GREEDY), ("sampled", dict(SAMPLED, seed=run))):
                for name, question in SHORT.items():
                    runs(maya, "c1", run, f"{how} {name}", maya.ask([user(question)], limit=256, sampling=sampling))


def apart(a: collections.Counter, b: collections.Counter) -> float:
    """Chi-squared of two samples; what came fewer than ten times in both together counts as one kind."""
    n, m, rare = sum(a.values()), sum(b.values()), [0, 0]
    pairs = []
    for k in a.keys() | b.keys():
        if a[k] + b[k] >= 10:
            pairs.append((a[k], b[k]))
        else:
            rare = [rare[0] + a[k], rare[1] + b[k]]
    return sum((x * m - y * n) ** 2 / (n * m * (x + y)) for x, y in [*pairs, rare] if x + y)


def by_chance(a: list, b: list, rounds: int = 2000) -> float:
    """The share of random splits of all answers into two such sets that lie at least as far apart as a and b do.  Near
    0: the sets differ by more than chance."""
    rnd, both = random.Random(1), a + b
    seen, far = apart(collections.Counter(a), collections.Counter(b)), 0
    for _ in range(rounds):
        rnd.shuffle(both)
        far += apart(collections.Counter(both[:len(a)]), collections.Counter(both[len(a):])) >= seen - 1e-9
    return (far + 1) / (rounds + 1)


def test_c2(o, texts, runs):
    drafting, got = "mtp" if o.drafting == "off" else o.drafting, {}
    for side, mode in enumerate(("off", drafting)):     # (seeds of their own: the two sets are independent)
        with Maya(o, f"c2-{mode}", drafting=mode) as maya:
            for name, question in OPEN.items():
                for i in range(o.samples):
                    a = maya.ask([user(question)], limit=12, sampling=dict(SAMPLED, seed=1 + i + side * o.samples))
                    got.setdefault((name, side), []).append((words_of(a["blocks"]).split(), a))
    for name in OPEN:
        plain, drafts = got[name, 0], got[name, 1]
        chance = {}
        for n in C2_WORDS:
            chance[n] = round(by_chance([" ".join(w[:n]) for w, _ in plain], [" ".join(w[:n]) for w, _ in drafts]), 4)
        runs(None, "c2", 1, name, samples=o.samples, drafting=drafting, by_chance=chance,
             offered=sum(a["offered"] or 0 for _, a in drafts), kept=sum(a["kept"] or 0 for _, a in drafts),
             answers=[[" ".join(w) for w, _ in side] for side in (plain, drafts)])


def test_c3(o, texts, runs):
    with Maya(o, "c3") as maya:
        for run in range(1, o.runs + 1):
            limit, budget = max(64, round(8192 * o.scale)), max(32, round(6000 * o.scale))
            a = maya.ask([user(PLAN)], limit=limit, think=budget, sampling=dict(SAMPLED, seed=run), clock=True)
            t = a["times"]                              # (a piece of the answer is a token, or nearly)
            rates = [round(512 / (t[i] - t[i - 512]), 1) for i in range(512, len(t), 512) if t[i] > t[i - 512]]
            thought = sum(len(b.get("thinking", "")) for b in a["blocks"])
            runs(maya, "c3", run, "long answer", a, rates=rates, thought_chars=thought)


def test_f1(o, texts, runs):
    end, rnd, chat, t0 = time.time() + o.hours * 3600, random.Random(7), 0, time.time()
    with Maya(o, "f1") as maya:
        while time.time() < end:
            chat += 1
            sizes = (rnd.randint(1024, 3072) for _ in range(1000))
            for turn, size, _, a in loop(maya, texts, f"f1 {chat} {time.time():.0f}", sizes, rnd):
                runs(maya, "f1", chat, turn, a, added=size, minute=round((time.time() - t0) / 60, 1), **maya.memory())
                if time.time() >= end or a["prompt"] > CHAT_FULL * o.scale:
                    break


TESTS = {"a1": test_a1, "a2": test_a2, "a3": test_a3, "b1": test_b1, "b2": test_b2, "c1": test_c1, "c2": test_c2,
         "c3": test_c3, "f1": test_f1}


def serve(o) -> None:
    """A server for clients on other machines, until this script gets a signal or --hours have passed."""
    done = []
    for s in (signal.SIGTERM, signal.SIGINT):
        signal.signal(s, lambda *_: done.append(1))
    with Maya(o, "serve", host=o.host) as maya:
        print(f"ready after {maya.start_s} s on port {o.port}", flush=True)
        end = time.time() + o.hours * 3600
        while not done and time.time() < end and maya.proc.poll() is None:
            time.sleep(1)
        done = maya.get("/metrics?requests=all").get("requests")
        (maya.dir / "serve.requests.json").write_text(json.dumps(done, indent=1))


# -------------------------------------------------------------------------------------------------------- the tables
def mean(rows: list, key: str, digits: int = 1) -> str:
    v = [r[key] for r in rows if r.get(key) is not None]
    return f"{statistics.mean(v):,.{digits}f}" if v else "-"


def each(rows: list, key: str, digits: int = 1) -> str:
    return " / ".join(f"{r[key]:,.{digits}f}" if r.get(key) is not None else "-" for r in rows)


def speed(rows: list) -> str:
    """Tokens read a second, over all of the rows' reads."""
    ms = sum(r.get("read_ms") or 0 for r in rows)
    return f"{1000 * sum(r['read'] for r in rows) / ms:.1f}" if ms else "-"


def share_kept(rows: list) -> str:
    offered = sum(r.get("offered") or 0 for r in rows)
    return f"{100 * sum(r.get('kept') or 0 for r in rows) / offered:.0f}%" if offered else "-"


def tables(paths: list) -> None:
    lines = [line for p in paths for line in Path(p).read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = [json.loads(line) for line in lines]
    by = {}
    for r in rows:
        by.setdefault(r["test"], {}).setdefault(r["step"], []).append(r)
    head = {"a1": "| Context | Started and answered | Start, s | Card, MiB | RAM, MiB | of it not the model's file |",
            "f1": "| Chat | Started at minute | Turns | Prompt, first and last turn | First turn's wait, s "
                  "| Later turns: wait, mean and most, s | Later turns: read, tok/s | Writing, first and last turn, "
                  "tok/s | RAM, MiB |"}
    if "c2" in by:
        print("\n**c2**\n\n| Question | Answers each | Drafts kept | Chance alone, by the first words compared |\n"
              "|---|---:|---:|---|")
        for r in (r for rs in by.pop("c2").values() for r in rs if "error" not in r):
            chance = ", ".join(f"{n}: {p:.3f}" for n, p in r["by_chance"].items())
            print(f"| {r['step']} | {r['samples']} | {r['kept']} of {r['offered']} | {chance} |")
    usual = ("| Step | Prompt / still held / read, tokens | First token, each run, s | Mean, s | Reading, tok/s | "
             "Writing, tok/s | Drafts kept |")
    for test, steps in by.items():
        if test == "f1":
            print(f"\n**{test}**\n\n{head['f1']}\n|---:|---:|---:|---|---:|---|---:|---|---|")
            chats = {}
            for r in rows:
                if r["test"] == "f1" and "error" not in r:
                    chats.setdefault(r["run"], []).append(r)
            for n, c in chats.items():
                later = c[1:]
                wait = f"{mean(later, 'first_s')} / {max(r['first_s'] for r in later):.1f}" if later else "-"
                print(f"| {n} | {c[0]['minute'] - c[0]['wall_s'] / 60:.1f} | {len(c)} | {c[0]['prompt']:,} → "
                      f"{c[-1]['prompt']:,} | {c[0]['first_s']:.1f} | {wait} | {speed(later) if later else '-'} | "
                      f"{c[0]['write_tok_s']} → {c[-1]['write_tok_s']} | {c[0].get('ram_mib', 0):,} → "
                      f"{c[-1].get('ram_mib', 0):,} |")
            continue
        print(f"\n**{test}**\n\n{head.get(test, usual)}")
        print("|---:|---|---|---:|---:|---:|" if test == "a1" else "|---|---|---|---:|---:|---:|---:|")
        for step, rs in steps.items():
            ok = [r for r in rs if "error" not in r]
            if test == "a1":
                print(f"| {step:,} | {len(ok)} of {len(rs)} | {each(ok, 'start_s')} | {mean(ok, 'card_mib', 0)} | "
                      f"{mean(ok, 'ram_mib', 0)} | {mean(ok, 'ram_own_mib', 0)} |")
            elif ok and "prompt" in ok[0]:
                print(f"| {step} | {mean(ok, 'prompt', 0)} / {mean(ok, 'reused', 0)} / {mean(ok, 'read', 0)} | "
                      f"{each(ok, 'first_s')} | {mean(ok, 'first_s')} | {speed(ok)} | {mean(ok, 'write_tok_s')} | "
                      f"{share_kept(ok)} |")
        if test == "a2":
            print(f"\nThe password was found in {sum(bool(r.get('found')) for r in rows if r['test'] == 'a2')} of "
                  f"{sum(r['test'] == 'a2' for r in rows)}.")


def main() -> int:
    if sys.argv[1:2] == ["tables"]:
        tables(sys.argv[2:])
        return 0
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("tests", nargs="+", choices=[*TESTS, "serve"], metavar="TEST", help=" ".join([*TESTS, "serve"]))
    p.add_argument("--engine", required=True, type=Path, help="the maya-qwen4moe to test")
    p.add_argument("--model", required=True, type=Path, help="the GGUF file (its first part)")
    p.add_argument("--tokenizer", type=Path, help="the model's tokenizer folder (default: made from the GGUF)")
    p.add_argument("--out", type=Path, default=Path("agent-tests.jsonl"), help="JSON lines, added at its end")
    p.add_argument("--logs", type=Path, help="the servers' configs and logs (default: <out>.logs)")
    p.add_argument("--runs", type=int, default=3, help="how many times each test runs (default 3)")
    p.add_argument("--hours", type=float, default=3.0, help="how long f1 and serve go on (default 3)")
    p.add_argument("--keep", type=int, help="chats kept in RAM besides the live one, 0: none (default: the engine's "
                                            "own choice; a3: 4, as it needs their file)")
    p.add_argument("--samples", type=int, default=500, help="c2: the answers to each question, without drafting and "
                                                            "with it (default 500)")
    p.add_argument("--system", type=int, help="b2: the tokens of its system prompt (default 16384)")
    p.add_argument("--scale", type=float, default=1.0, help="multiplies the prompts' sizes, for a try (default 1)")
    p.add_argument("--backend", default="cuda", help="the engine's --backend (default cuda); none: not given")
    p.add_argument("--drafting", default="off", help="the engine's --drafting (default off)")
    p.add_argument("--engine-arg", action="append", default=[], help="one more argument for the engine")
    p.add_argument("--set", action="append", default=[], metavar="NAME=VALUE", help="one of the engine's settings")
    p.add_argument("--text", type=Path, default=ROOT, help="the project whose docs/, src/ and serve/ are the prompts")
    p.add_argument("--host", default="127.0.0.1", help="serve: the address to listen on")
    p.add_argument("--port", type=int, default=8098)
    p.add_argument("--note", help="a word that goes into every line, to tell runs apart")
    p.add_argument("--mark", help="b1, b2: what stands in the prompts for the time, so that runs send the same ones")
    o = p.parse_args()
    for name in ("engine", "model", "text"):
        setattr(o, name, getattr(o, name).expanduser().resolve())
    if not o.engine.name.startswith("maya-qwen4moe"):   # (the server knows the model's defaults by the engine's name)
        p.error(f"{o.engine}: the engine has to be called maya-qwen4moe (a copy: in a folder of its own)")
    o.out = o.out.expanduser().resolve()
    o.logs = (o.logs or o.out.with_suffix(".logs")).expanduser().resolve()
    o.logs.mkdir(parents=True, exist_ok=True)
    if o.tokenizer is None:
        from serve.qwen4_tokenizer import Qwen4Tokenizer, write_pack_dir
        o.tokenizer = o.logs / "tokenizer"
        if not (o.tokenizer / "vocab.json").exists():
            write_pack_dir(Qwen4Tokenizer.from_gguf(o.model), o.tokenizer)
    if o.tests == ["serve"]:
        serve(o)
        return 0
    texts, runs, failed = Texts(o.text, o.tokenizer, o.scale), Runs(o), 0
    for name in o.tests:
        try:
            TESTS[name](o, texts, runs)
        except (RuntimeError, OSError) as e:            # one test's failure does not end the others
            traceback.print_exc()
            runs(None, name, 0, "failed", error=f"{type(e).__name__}: {e}")
            failed += 1
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
