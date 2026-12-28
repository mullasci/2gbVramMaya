# A coding agent on the 2 GB card: the tests of stage A

Stage A of [docs/PLAN-2GB.md](../../../docs/PLAN-2GB.md): Qwen4 on a GeForce GTX 1050 (2 GB) as the model behind a coding
agent, through Maya's own server. The results are in [docs/BENCH-2GB.md](../../../docs/BENCH-2GB.md).

| File | What it is |
|---|---|
| `agent_tests.py` | the tests a1, a2, a3, b1, b2, c1, c2, c3 and f1, a server for clients on other machines (`serve`), and the tables (`tables`). It runs on the machine with the card, with Python's standard library and Maya's `serve/`; each test starts and stops its own server. Its first lines say what each test does |
| `test_agent_tests.py` | the script against a stand-in for the engine: no card and no model, 15 seconds |

```bash
# the engine has to be called maya-qwen4moe: the server knows the model's defaults by that name
python bench/2gb/agentic/agent_tests.py a3 b1 b2 --engine build/maya-qwen4moe --model Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf --out runs.jsonl
python bench/2gb/agentic/agent_tests.py tables runs.jsonl
python bench/2gb/agentic/agent_tests.py a3 b1 b2 ... --scale 0.05    # a try, with prompts a twentieth as long
```

The tests carry the names and the sizes of 2gbVramStrata's (its `docs/PLAN-2GB.md`, "The agentic tests"). They are written
anew for Maya; only their idea is 2gbVramStrata's. Three of the list have no script here, because 2gbVramStrata's run as they
are against any server:

| Test | How it ran |
|---|---|
| D1, E3: Claude Code on ten trivial edits, and on ten small coding tasks with unit tests | `agent_tests.py serve --host 0.0.0.0` on the machine with the card, and 2gbVramStrata's `bench/agentic/claude_tasks.py --base-url http://HOST:8098 --model qwen4 --set d1` (or `e3`) on a PC with Claude Code |
| E1: the quality gate, 22 prompts | `agent_tests.py serve`, and 2gbVramStrata's `bench/quality/run.py --model qwen4 --port 8098 --repeat 3` |

Claude Code asks for the thinking level "high", which Qwen4 has as a level of its own below its highest. 2gbVramStrata's server
turns it into the highest, "xhigh"; Maya's passes on what the client says. For the same prompts on both, D1 and E3 run with
`CLAUDE_CODE_EFFORT_LEVEL=xhigh` in Claude Code's environment. It is also the better level for this model as an agent:
[docs/BENCH-2GB.md](../../../docs/BENCH-2GB.md), "D1 and E3".

With and without drafting: `--drafting off` and `--drafting mtp`, and the same `--mark` for both, so that b1 and b2 send the same
prompts. Each line of the results has `text_sum`, a checksum of the text written: greedy answers have to agree. c2 compares sampled
answers, 500 for each question and side unless `--samples` says otherwise. On 27 December 2026 Claude Code 2.1.358 ran with
`--tools "Read,Edit,Write,Glob,Grep"`, because otherwise it looked for a shell through subagents.

`serve` has no key and answers everybody who reaches its port: only for a network of your own, and only while the tests run.

On the ML350 every run holds the lock `~/2gbvram/bench.lock`, as all drivers there do.
