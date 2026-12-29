# 2gbVramMaya

**Qwen4-35B-A3B on a graphics card with 2 GB of memory, fast enough for a coding agent.**

*Qwen4 engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya*

This is a fork of [Project Maya](https://github.com/mw00/project-maya) with one aim: to run one model,
[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), on one small and old card, a GeForce GTX 1050 with 2 GB. The engine
and the server are Project Maya's. This fork changes how the engine starts and computes on such a card, and measures the result.

The smallest card that Project Maya's own documents name for this model has 8 GB. Without this fork's changes the engine refuses to
start on 2 GB, because the parts of the model that every token reads do not fit.

> **Looking for other models, other cards, Windows, AMD or Intel?** Use
> [Project Maya](https://github.com/mw00/project-maya) itself. Its other engines are still in this repository, unchanged, but they
> are neither tested nor supported here.

## What works

Measured on the machine [below](#the-machine), with `UD-IQ2_XS` and a context of 131,072 tokens:

| | |
|---|---|
| Writing, short prompts | 23.0 to 24.3 tokens a second with drafting, 20.3 to 20.4 without |
| Writing in long chats | about 21 tokens a second at 30,000 to 65,000 tokens, 19 at 123,000 |
| Reading a prompt | 99 to 129 tokens a second |
| An agent's first request, 25,000 tokens | 202 to 221 s until the first word |
| A new chat on the same system prompt | under 1 s |
| Claude Code, ten small coding tasks, three times | 30 of 30 passed, half of them within 127 s |
| Three hours of a tool loop | no error, the card's memory did not grow |

- **The first request of a session is slow.** A long prompt has to be read once. After that, each turn reads only what it adds.
- **Greedy answers are the same with drafting and without,** in every comparison so far.

All results, how they were measured and what is still wrong: [docs/BENCH-2GB.md](docs/BENCH-2GB.md).

## How it fits

The card gets what every token reads. The rest goes to the CPU and the RAM.

- **The experts** of the model stay in RAM. The CPU computes most of them, beside the card and with the same arithmetic.
- **The output head** is shared: the card computes some of its rows, the CPU the others.
- **The memory of the conversation** (the KV pages) lies in RAM, and the card reads it from there. So 128K tokens fit.
- **Drafting:** the model's own drafter guesses the next token, and one step checks the guess and writes the next.
- **Faster kernels for Pascal,** the generation of the GTX 1050.
- **Several chats are kept in RAM,** so a side request does not make an agent's long chat start again.

The engine chooses all this by itself when the model does not fit on the card. Cards on which it already ran are meant to keep
Project Maya's settings and answers. The full story, step by step: [docs/PLAN-2GB.md](docs/PLAN-2GB.md).

## What you need

| | |
|---|---|
| Card | an NVIDIA card with 2 GB. Only the GTX 1050 (Pascal, `sm_61`) has been tested |
| RAM | the engine took 25 to 37 GB in the tests, the model's file included. Only a machine with 64 GB has been tested |
| CPU | x86-64 with AVX2 |
| Disk | 24.5 GB for the model |
| System | Linux, CUDA 12 (tested with 12.4), and a C++ compiler that this CUDA accepts, such as g++ 13; CMake and Ninja |
| Model | [`UD-IQ2_XS`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) by unsloth, both parts of the GGUF |

## Build and run

These are the steps the tests use. Project Maya's own setup (`maya.sh --setup`) has not been tried on this card.

```bash
git clone https://github.com/mullasci/2gbvrammaya && cd 2gbvrammaya

# the engine, for Pascal
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DMAYA_QWEN4MOE_ONLY=ON -DMAYA_ENABLE_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=61 -DCMAKE_CXX_COMPILER=g++-13 -DCMAKE_CUDA_HOST_COMPILER=g++-13
cmake --build build --target maya-qwen4moe

# the server, on http://127.0.0.1:8098, for eight hours
python3 bench/2gb/agentic/agent_tests.py serve --hours 8 --drafting mtp \
  --engine build/maya-qwen4moe --model /path/to/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf
```

The server speaks the OpenAI and the Anthropic protocol. For Claude Code, on the same machine:

```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:8098 ANTHROPIC_API_KEY=none ANTHROPIC_MODEL=qwen4 \
ANTHROPIC_DEFAULT_HAIKU_MODEL=qwen4 CLAUDE_CODE_EFFORT_LEVEL=xhigh claude
```

- **The level `xhigh` matters.** At Claude Code's usual level this model hands the work to subagents again and again
  ([why](docs/BENCH-2GB.md#d1-and-e3-claude-code)).
- **This server has no key** and answers everybody who reaches it. It listens on the machine itself only, unless you give `--host`.

### CPU threads and restore points

The engine sets both by itself. Nothing needs to be changed for another CPU.

- **CPU threads:** each start times two counts, one thread for each physical core and one for each logical CPU but one, together
  with the number of experts the CPU computes. It keeps the fastest pair and says it in the log: `6 of the 8 experts of a token
  are computed on the CPU, 19 threads`. To set the count yourself, start the engine with `--cpu-threads N`. With the command above
  that is `--engine-arg=--cpu-threads --engine-arg=N`.
- **Restore points** are the places in a chat that the engine can go back to without reading everything again. On such a card it
  keeps 12, of 63 MiB each, in RAM. `MAYA_Q4_SNAPSHOTS=N` in the engine's environment (`--set MAYA_Q4_SNAPSHOTS=N` above) sets
  another number, up to 64. More of them leave less RAM for the chats kept beside the one in use.

All settings of the engine: [docs/qwen4moe/SWITCHES.md](docs/qwen4moe/SWITCHES.md). The tests:
[bench/2gb/agentic](bench/2gb/agentic/README.md).

## The machine

HPE ProLiant ML350 Gen9: Xeon E5-2640 v4 (10 cores), 64 GB of DDR4-2133, GeForce GTX 1050 2 GB on PCIe 3.0 x16.

The same tests ran there with [2gbVramStrata](https://github.com/mullasci/2gbVramStrata/tree/planner-2gb), a fork of another engine
with the same goal. [docs/BENCH-2GB.md](docs/BENCH-2GB.md) sets the two side by side.

## Branches

- **`planner-2gb`**, the default: this fork's work.
- **`main`**: a copy of Project Maya's `main`, for comparison.

Releases of Project Maya are merged into `planner-2gb` from time to time. The other languages' READMEs in this folder,
`CHANGELOG.md` and most of `docs/` are Project Maya's, and describe that project.

## Credits and licence

- **[Project Maya](https://github.com/mw00/project-maya)** is created and led by Peasant Smith ([@mw00](https://github.com/mw00)),
  with the co-maintainer [@needmorevram](https://github.com/needmorevram) and
  [its contributors](https://github.com/mw00/project-maya/graphs/contributors). To support that work, see its page. This fork is
  not made or endorsed by them.
- **The model** is by [Qwen](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache 2.0), its GGUF files by
  [unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF).
- **The Qwen4 engine,** this fork's changes to it included, is under the Project Maya Attribution License 1.0. Whoever passes it on
  must show the notice at the top of this page. **The rest** is under the [MIT License](LICENSE), with the exceptions that
  [LICENSES.md](LICENSES.md) lists. The notices of third parties are in [LICENSE](LICENSE) and `third_party/`.

The repository also contains Project Maya's engine for Mistral 5 Nano, under the same licence:
*Mistral 5 Nano engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya*
