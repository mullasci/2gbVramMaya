# Measured on a card of two gigabytes

Qwen4-35B-A3B as the model behind a coding agent, on a GeForce GTX 1050 with 2 GB. This is stage A of
[PLAN-2GB.md](PLAN-2GB.md): whole conversations, through Maya's own server, as an agent has them. What single prompts and
tokens take, and why, is in the plan.

2gbVramStrata ran the same tests on the same card first, and its
[report](https://github.com/mullasci/2gbVramStrata/blob/planner-2gb/docs/BENCH-2GB.md) is where they come from. Its numbers stand
beside Maya's here, each with its date, because both engines still change. In A3, B1 and B2 they are from its build of 26 December
(`eea08327`), three runs each, on the same machine right after Maya's.

## In short

| | Maya, 25 and 26 December 2026 | 2gbVramStrata, 26 December unless it says otherwise |
|---|---|---|
| An agent's first request, 25,270 tokens: the first word after | **202 s** | 256 s |
| A new chat on the same system prompt | **0.9 s** | 1.2 s |
| A chat's next turn after a side request | 0.94 s | 1.09 s |
| A tool loop of 20 turns: the first turn; the waits of the other 19 together | **212 s; 367 s** | 273 s; 459 s |
| Writing in that loop, first and last turn | 17.8 and 17.1 tok/s | **20.9 and 21.8 tok/s** with drafts |
| Claude Code, ten trivial edits | 30 of 30, median 54 s | 10 of 10, median 54 s (25 December) |
| Claude Code, ten small coding tasks | 29 of 30, median 119 s | 20 of 20, median **97 s** (25 December) |
| The quality gate | 21 of 22 | 21 of 22, the same one missed (26 December) |
| Three hours of the tool loop | 360 turns, no error | 147 turns, no error (21 December, an older and slower build) |

- **Maya reads faster, 2gbVramStrata writes faster.** Reading is most of the wait in a tool loop. Where an answer is long, as in
  the coding tasks, 2gbVramStrata's drafts win. Maya did not draft on this card then.
- **With drafting, on 27 December, Maya writes 5 to 19% faster and reads 5 to 8% slower;** the text stays the same. It gains where
  answers are long and loses a little where there is much to read ([the same tests with drafting](#the-same-tests-with-drafting)).
- **Since 28 December reading costs next to nothing more with drafting**
  ([once more](#the-same-tests-once-more-with-the-cheaper-reading)).
- **A larger file, UD-Q2_K_XL, runs too, and its answers are better.** It writes and reads more slowly, and drafting does not fit
  beside it ([29 December](#a-larger-file-ud-q2_k_xl)). With some of its matrices made smaller at load drafting fits, and it is
  about as fast as UD-IQ2_XS ([30 December](#the-larger-file-with-smaller-matrices)).
- **Since 31 December writing with drafting is 19 to 23% faster,** and since 2 January another 1 to 2.5%, with the same text: 27.2
  to 30.6 tok/s on short prompts, 24 to 25 in a tool loop ([faster products](#the-same-tests-with-the-faster-products),
  [an earlier draft](#the-same-tests-with-an-earlier-draft),
  [tokens picked on the way](#the-same-tests-with-the-tokens-picked-on-the-way)).
- **The tests found seven weak spots** in Maya's engine and server. All are mended ([below](#what-the-tests-changed)).
- **Two of the 85 modules of the server's own tests fail on this machine.** They fail in the original code too
  ([D2](#d2-the-servers-own-tests)).
- **Claude Code needs the thinking level "xhigh"** with this model ([D1 and E3](#d1-and-e3-claude-code)).

## How it was measured

| | |
|---|---|
| Machine | HPE ProLiant ML350 Gen9: Xeon E5-2640 v4 (10 cores), 64 GB of DDR4-2133; GeForce GTX 1050 2 GB, driver 580.196.07 |
| Engine | `maya-qwen4moe` of the commits that come with this page, built with CUDA 12.4 for `sm_61` |
| Model | `Qwen4-35B-A3B-UD-IQ2_XS`, a context of 131,072 tokens |
| Settings | none, but for A3 (there `MAYA_Q4_SLOT_KEEP=1`, which also keeps chats over a restart): on this card the engine takes prompt steps of 128 tokens, puts the KV pages and the indexer's keys into RAM and every routed expert on the CPU, and shares the output head between both |
| Client | `bench/2gb/agentic/agent_tests.py` on the machine itself; Claude Code 2.1.261 on a PC in the same network |
| Runs | three of each test unless it says otherwise, nothing else on the machine, the model's file in the page cache. Times are means unless it says otherwise |

How to run them: [bench/2gb/agentic/](../bench/2gb/agentic/README.md).

## What the tests changed

"Before" are single runs of the engine as it was when the tests began, or of the build just before the change.

**In the engine**

| What happened | Now | Before → after |
|---|---|---|
| **Requests failed in long sessions: the card was out of memory.** The engine records each kind of short step once and replays it. A recording takes 8 to 10 MiB, and the end of a prompt made a new one for nearly every length: the seventh no longer fitted | Only steps that come again and again are recorded. When less than 24 MiB are free, the oldest makes room | failed after about an hour → three hours without an error, the card's use the same 1,942 MiB at every turn |
| After a side request (a title, a summary) the chat's next turn read all of it again: one conversation was held unless a setting said otherwise | On a card whose KV pages lie in RAM chats are kept there without a setting, within a quarter of the free RAM. The pages stay where they are; 63 MiB and the indexer's keys are copied | 133.9 s → 0.94 s |
| A new chat on the same system prompt took a kept chat, cut it back and lost the rest | The kept chat stays whole; the new one goes on from a copy | not timed |
| The chat kept longest was given up first: after four short subagents an agent's long main chat | The one that costs least to read again goes first, and up to 16 are kept instead of 4 | not timed |
| In every new folder Claude Code's whole prompt was read again, 18,100 tokens: its system prompt names the folder | Where a prompt parts from a kept one, the engine leaves a restore point | 140 s → 27.7 s |
| Going back a few turns in a long chat meant reading most of it again: of its eight restore points the oldest were given up, so all of them lay in the last three turns | The one that costs least to lose is given up. They lie close together near the end and ever further apart before it | five turns back: now 56 s ([B1](#b1-a-tool-loop-of-20-turns)); not timed before |

**In the server**

| What happened | Now | Before → after |
|---|---|---|
| Claude Code's system prompt begins with a line for Anthropic's billing, and a checksum in it differs from session to session. All that follows the tools was read again, in the same folder too | The checksums are always the same digits | a new session in the same folder: 27.5 s → 19.5 s |

## The tests

### A1: contexts of 16,384 to 131,072 tokens

The server started with each context, then one short question.

| Context | Started and answered | Start, s | Card, MiB | RAM, MiB | of it not the model's file |
|---:|---|---|---:|---:|---:|
| 16,384 | 3 of 3 | 6.8 / 6.8 / 6.8 | 1,906 | 22,192 | 10,584 |
| 32,768 | 3 of 3 | 6.8 / 6.8 / 6.8 | 1,906 | 22,563 | 10,954 |
| 65,536 | 3 of 3 | 7.0 / 7.0 / 7.0 | 1,906 | 23,304 | 11,694 |
| 131,072 | 3 of 3 | 7.8 / 7.8 / 7.5 | 1,910 | 24,787 | 13,174 |

2gbVramStrata starts in 4 s and takes 1,956 to 1,960 MiB of the card and 18,703 to 20,504 MiB of RAM (24 December).

### A2: 4,000 to 120,000 tokens in the context

One request with a password hidden a tenth of the way in, and 64 tokens written. **The password was found in 15 of 15.**

| Prompt, tokens | First word after, each run, s | Reading, tok/s | Writing, tok/s |
|---:|---|---:|---:|
| 4,176 | 32.5 / 32.5 / 32.5 | 128.5 | 18.4 |
| 16,464 | 128.4 / 128.6 / 128.6 | 128.0 | 18.1 |
| 32,848 | 265.0 / 264.9 / 264.7 | 124.0 | 17.6 |
| 65,616 | 562.9 / 563.3 / 562.3 | 116.6 | 17.1 |
| 122,960 | 1,170.8 / 1,171.2 / 1,170.6 | 105.0 | 16.0 |

2gbVramStrata's numbers for prompts of 32,000 to 120,000 tokens are in the plan, under
[M5's second results](PLAN-2GB.md#m5s-second-results-contexts-of-64k-and-128k).

### A3: an agent's first request

A system prompt of 24,576 tokens with five tools, and a question. Then other questions in new chats. "Held" are the tokens the
engine did not have to read again.

| Request | Prompt / held / read, tokens | First word after, each run, s | Mean, s | 2gbVramStrata, mean, s |
|---|---|---|---:|---:|
| the first | 25,270 / 0 / 25,270 | 198.9 / 206.6 / 199.2 | 201.6 | 255.6 |
| a new chat | 25,271 / 25,254 / 17 | 0.9 / 0.9 / 0.9 | 0.9 | 1.2 |
| a side request | 33 / 0 / 33 | 0.8 / 0.8 / 0.8 | 0.8 | |
| a new chat after it | 25,270 / 25,254 / 16 | 1.0 / 1.0 / 1.0 | 1.0 | |
| a new chat after a restart | 25,269 / 25,254 / 15 | 1.3 / 1.2 / 1.0 | 1.2 | 1.31 (24 December, with its `warm_start`) |

For the restart the chats are written to a file of 1,014 MiB, and the server starts in 9.8 to 12.8 s instead of 7.5 to 7.8.

2gbVramStrata's request has eight tools instead of five, and 25,208 tokens.

### B1: a tool loop of 20 turns

On the system prompt of A3. Each turn brings 1,000 to 3,000 tokens of a file, 38,888 in all. After the last one the user goes five
turns back and asks something else.

| Turn | Prompt / held / read, tokens | First word after, each run, s | Mean, s | Reading, tok/s | Writing, tok/s |
|---|---|---|---:|---:|---:|
| 1 | 26,614 / 0 / 26,614 | 211.9 / 210.9 / 211.9 | 211.6 | 125.9 | 17.8 |
| 2 | 28,185 / 26,666 / 1,519 | 13.6 / 13.3 / 13.5 | 13.5 | 114.4 | 17.8 |
| 3 | 31,113 / 28,235 / 2,878 | 26.2 / 25.8 / 26.2 | 26.1 | 111.4 | 17.8 |
| 4 | 33,754 / 31,163 / 2,591 | 23.6 / 23.6 / 23.6 | 23.6 | 110.6 | 17.7 |
| 5 | 35,225 / 33,805 / 1,420 | 13.7 / 13.3 / 13.7 | 13.6 | 106.1 | 17.7 |
| 6 | 36,429 / 35,276 / 1,153 | 11.6 / 11.2 / 11.5 | 11.4 | 102.6 | 17.4 |
| 7 | 39,290 / 36,481 / 2,809 | 26.9 / 26.3 / 26.9 | 26.7 | 106.0 | 17.5 |
| 8 | 42,203 / 39,342 / 2,861 | 26.8 / 26.8 / 26.9 | 26.8 | 107.5 | 17.6 |
| 9 | 44,229 / 42,255 / 1,974 | 18.8 / 18.5 / 18.8 | 18.7 | 106.6 | 17.5 |
| 10 | 46,618 / 44,281 / 2,337 | 22.2 / 21.9 / 22.3 | 22.2 | 106.5 | 17.4 |
| 11 | 47,797 / 46,670 / 1,127 | 11.5 / 11.2 / 11.6 | 11.4 | 100.6 | 17.4 |
| 12 | 48,922 / 47,848 / 1,074 | 10.9 / 10.6 / 10.9 | 10.8 | 101.5 | 17.4 |
| 13 | 50,898 / 48,974 / 1,924 | 18.9 / 18.6 / 18.9 | 18.8 | 103.4 | 17.5 |
| 14 | 52,105 / 50,950 / 1,155 | 12.1 / 11.8 / 12.2 | 12.0 | 97.8 | 17.3 |
| 15 | 54,101 / 52,156 / 1,945 | 20.1 / 19.6 / 20.0 | 19.9 | 98.7 | 17.3 |
| 16 | 57,220 / 54,153 / 3,067 | 29.7 / 29.3 / 29.6 | 29.5 | 104.6 | 17.2 |
| 17 | 59,263 / 57,272 / 1,991 | 20.9 / 20.7 / 20.6 | 20.7 | 97.1 | 17.1 |
| 18 | 61,296 / 59,314 / 1,982 | 19.9 / 19.6 / 19.8 | 19.8 | 101.4 | 17.2 |
| 19 | 64,267 / 61,348 / 2,919 | 29.7 / 29.4 / 29.6 | 29.6 | 99.5 | 17.0 |
| 20 | 65,444 / 64,319 / 1,125 | 12.2 / 12.0 / 12.2 | 12.1 | 94.6 | 17.1 |
| five turns back | 54,117 / 48,410 / 5,707 | 56.6 / 55.6 / 56.1 | 56.1 | 101.7 | 17.1 |

| The same loop | First turn's wait, each run, s | The other 19 waits together, each run, s | Writing, first and last turn, tok/s |
|---|---|---|---|
| Maya | 211.9 / 210.9 / 211.9 | 369 / 364 / 369 | 17.8 → 17.1 |
| 2gbVramStrata | 278.3 / 270.3 / 270.3 | 459 / 459 / 459 | 20.9 → 21.8 |

Every turn reads only what it adds. Reading slows from 114 to 95 tok/s as the chat grows, and writing from 17.8 to 17.1.

### B2: an edited message, and a side request

A system prompt of 16,384 tokens. The user edits the last message, goes on, and a side request ("What is 17 times 23?") comes in
between two turns.

| Request | Prompt / held / read, tokens | First word after, each run, s | Mean, s | 2gbVramStrata, mean, s |
|---|---|---|---:|---:|
| the first | 17,081 / 0 / 17,081 | 132.8 / 138.2 / 132.0 | 134.3 | 164.0 |
| the last message edited | 17,081 / 17,062 / 19 | 0.87 / 0.90 / 0.86 | 0.88 | 1.31 |
| the next turn | 17,135 / 17,105 / 30 | 1.15 / 1.19 / 1.16 | 1.17 | 1.34 |
| a side request | 33 / 0 / 33 | 0.79 / 0.81 / 0.79 | 0.80 | 0.92 |
| the next turn after it | 17,191 / 17,159 / 32 | 0.93 / 0.95 / 0.93 | 0.94 | 1.09 |

The same with a system prompt of 100,000 tokens, Maya alone:

| Request | Prompt, tokens | First word after, each run, s |
|---|---:|---|
| the first | 100,697 | 921.4 / 921.4 / 921.4 |
| the last message edited | 100,697 | 0.83 / 0.83 / 1.20 |
| the next turn | 100,782 | 0.99 / 0.99 / 1.75 |
| a side request | 33 | 0.91 / 0.92 / 0.91 |
| the next turn after it | 100,869 | 1.12 / 1.13 / 1.64 |
| one more turn | 100,952 | 0.97 / 0.97 / 1.35 |

Setting a chat of 100,000 tokens aside and taking it up again costs 0.1 to 0.2 s. In the third run the model answered with a tool
call instead of text, so its later prompts differ a little, and its waits are 0.4 to 0.8 s longer.

### C1 and C3: writing

C1 asks three short questions, greedy and sampled (temperature 1.0, top-k 20, top-p 0.95), with 256 tokens at most.

| Question | Greedy, tok/s | Sampled, tok/s |
|---|---:|---:|
| why the sky is blue | 19.3 | 19.5 |
| a function in Python | 19.3 | 19.3 |
| TCP and UDP | 19.0 | 19.0 |

2gbVramStrata writes 21.6 to 24.8 tok/s on its three prompts, with drafts (22 December).

C3 is a long answer with a thinking budget of 6,000 tokens: 6,891 tokens at 18.1 tok/s, the same in all three runs. 2gbVramStrata
wrote its long answers, 7,739 to 8,192 tokens, at 18.1 to 18.3 tok/s (22 December).

C2 asks whether drafting changes what a sampled answer may be. It ran on 27 December:
[the same tests with drafting](#the-same-tests-with-drafting).

### D1 and E3: Claude Code

Claude Code with file tools and no shell, a new folder for every task. D1 is ten one-line edits. E3 is ten small functions to write
against unit tests, which the script runs afterwards. Both servers ran on 25 December.

| | Passed | Median, s | Median of each run, s | Slowest, s |
|---|---:|---:|---|---:|
| D1, Maya | 30 of 30 | 54.2 | 49.4 / 64.0 / 53.1 | 172 (the server's first request) |
| D1, 2gbVramStrata | 10 of 10 | 54.2 | 54.2 | 195 (the same) |
| E3, Maya | 29 of 30 | 119.3 | 118.2 / 124.8 / 135.8 | 1,426 |
| E3, 2gbVramStrata | 20 of 20 | 97.0 | 94.5 / 103.8 | 368 |

- **The failure** is `rle` in the third run. The model's `decode` reads a character one place too far. It is its own mistake; the
  server's log has no error. 29 of 30 against 20 of 20 is no proven difference.
- **The slowest task,** `palindrome` in the third run, passed. It took 70 and 107 s in the other two. This time Claude Code gave
  the test run to a subagent, which had no shell either and wrote about 17,000 tokens.
- **A new session in a folder used before** reads 2,250 tokens of its first prompt of 18,140 and waits 19.5 s for the first word.

**The thinking level decides how long E3 takes.** Claude Code asks for "high". Qwen4 knows "high" and, above it, "xhigh". At "high"
the first four tasks took 2 to 19 minutes, and a fifth had not ended after 22: its code was right after 46 seconds, and the rest of
the time went into four levels of subagents that were to run the tests, none of which had a shell either. The same moment, just
after the finished edit, sampled 24 times at each level:

| The model's next step | "high" | "xhigh" |
|---|---:|---:|
| calls the shell (it is told that there is none, and ends) | 0 | 21 |
| gives the work to a subagent | 13 | 0 |
| edits, writes or reads the finished files again | 10 | 1 |
| looks for files | 1 | 2 |

2gbVramStrata's server turns "high" into "xhigh"; Maya's passes on what the client says. So the runs above have
`CLAUDE_CODE_EFFORT_LEVEL=xhigh` in Claude Code's environment, and the model gets the same prompts from both servers.

### D2: the server's own tests

On this machine 83 of the 85 modules of `serve/` pass. Two fail, and **not because of this fork's changes**:

| Module | What fails |
|---|---|
| `serve.test_ling_shared` | 7 checks of one test, all with the configurations `ik2/*` (another model family) |
| `serve.test_model_api` | 1 test, which asks for the catalog entry `deepseek-exl3` |

Both ask for the machine's real card, and the server offers less on one of 2 GB. The original code this fork started from
(`51748ca0`) fails with exactly the same 7 and 1 when `nvidia-smi` is made to report a GTX 1050. On a machine without a card both
modules pass, with this fork's changes and without them.

### E1: the quality gate

2gbVramStrata's 22 prompts, three attempts each, greedy: **21 of 22 passed every attempt,** in 710 s. `summary_moe`, a summary of at
most 45 words, failed all three. 2gbVramStrata misses the same one.

### E2: against llama.cpp on 16,384 tokens of code

How far the probabilities of the next token are from llama.cpp's, over the last 8,191 positions of the text. Lower is closer. One
run each.

| Against llama.cpp in micro-batches of 512 | KL, mean | Same likeliest token |
|---|---:|---:|
| llama.cpp itself in other micro-batches | 0.0078 | 96.9% |
| 2gbVramStrata | 0.0113 | 96.4% |
| Maya, prompt steps of 128 (what it uses on this card) | 0.0119 | 96.4% |
| Maya, one token at a time | 0.0121 | 96.4% |

Measured again on 29 December 2026 with the engine of `6ecf5531`, without drafting: both of Maya's rows are the same to the last
digit. The changes since 26 December have not moved it away from llama.cpp.

### F1: three hours

The turns of B1, and a new chat whenever one has passed 100,000 tokens. One run: **360 turns, no error.**

| Chat | Started at minute | Turns | Prompt, first and last turn | First turn's wait, s | Later turns: wait, mean and most, s | Writing, first and last turn, tok/s | RAM, MiB |
|---:|---:|---:|---|---:|---|---|---|
| 1 | 0.1 | 36 | 27,681 → 101,261 | 219.9 | 20.7 / 33.0 | 17.9 → 16.2 | 25,097 → 25,185 |
| 2 | 18.2 | 34 | 28,364 → 101,207 | 225.3 | 21.8 / 32.9 | 17.7 → 16.4 | 25,938 → 28,050 |
| 3 | 36.0 | 36 | 26,571 → 100,614 | 210.6 | 21.5 / 31.4 | 18.3 → 16.6 | 28,803 → 30,913 |
| 4 | 53.2 | 36 | 28,374 → 101,502 | 227.6 | 22.2 / 35.8 | 17.8 → 16.3 | 31,665 → 33,763 |
| 5 | 72.0 | 37 | 28,077 → 102,371 | 224.2 | 21.3 / 33.2 | 17.4 → 16.6 | 34,517 → 36,630 |
| 6 | 89.7 | 37 | 28,011 → 101,053 | 222.7 | 20.4 / 32.5 | 17.7 → 16.1 | 34,539 → 36,671 |
| 7 | 107.5 | 39 | 27,083 → 101,843 | 218.5 | 19.8 / 27.6 | 17.8 → 16.4 | 34,567 → 36,667 |
| 8 | 125.8 | 36 | 27,309 → 100,379 | 216.6 | 20.9 / 33.9 | 17.9 → 16.5 | 34,563 → 36,684 |
| 9 | 143.4 | 34 | 27,523 → 101,141 | 221.5 | 22.1 / 30.9 | 17.9 → 16.2 | 34,571 → 36,661 |
| 10 | 160.9 | 34 | 27,523 → 102,026 | 218.3 | 22.2 / 32.1 | 17.9 → 16.3 | 34,528 → 36,633 |
| 11 | 179.1 | 1 | 28,051 → 28,051 | 225.9 | - | 17.8 → 17.8 | 34,536 → 34,536 |

- **Every turn after a chat's first read only what it added,** and waited 21 s on average.
- **The card's memory did not grow:** 1,942 MiB at every turn.
- **RAM grows by about 2,900 MiB for each chat, up to the fifth.** These are the kept chats. From then on they fill their
  share, a quarter of the free RAM, and the total stays below 36,700 MiB.
- **A new chat reads its system prompt again,** because each one here begins with a line of its own.

## The same tests with drafting

27 December 2026, after [M6](PLAN-2GB.md#m6s-second-results-a-cheaper-step-of-two-tokens). `--drafting off` against
`--drafting mtp`: the same engine and the same prompts. **Wherever both sides got the same prompts, they wrote the same text.**
The card held at most 1,974 MiB with drafting, and no request failed.

| | Without drafting | With drafting |
|---|---|---|
| B1, the first turn's wait, s | 212.0 / 212.6 | 226.5 / 226.3 |
| B1, the other 19 waits together, s | 366 / 369 | 383 / 386 |
| B1, the first 20 turns' writing, first and last, tok/s | 18.5 → 17.6 | 20.5 → 20.9 |
| B1, all 21 requests, s | 702 / 910 | 721 / 946 |
| B2, the first request's wait, s | 133.2 / 135.4 / 133.3 | 144.0 / 144.9 / 141.9 |
| B2, the waits after it, s | 0.8 to 1.2 | 0.8 to 1.1 |
| C1, tok/s, without the first question of each start | 19.8 to 20.5 | 21.0 to 24.0 |
| C3, 6,389 tokens, tok/s | 18.7 / 18.7 | 19.6 / 19.5 |
| D1, ten trivial edits, three times | 29 of 30, median 27.7 s | 29 of 30, median 26.5 s |
| E3, ten small coding tasks, three times | 30 of 30, median 143.8 s | 30 of 30, median 126.8 s |
| E1, the quality gate | 21 of 22 (stage A) | 21 of 22, the same one missed |

- **Writing gains, reading loses.** The drafter reads each prompt too. By B1's times drafting pays when fewer than about 16
  tokens are read for each one written. B1 is beyond that and takes 3 to 4% longer. Claude Code's tasks read 1.7 tokens for each
  one written, and there drafting saves about 5%, reckoned for the same requests.
- **Long answers gain least.** In C3 fewer than half of the steps had a draft. 1,585 of 2,093 drafts were kept.
- **D1 and E3 cannot be compared with stage A's times.** Claude Code was 2.1.358 instead of 2.1.261 and had only its five file
  tools, on both sides. Between the two sides the tasks take different ways, so single times differ widely. D1's one failure on
  each side is the same task, `comment`: two blank lines too many.
- **How it ran.** B1's columns are the first and the third round. In the second the engine chose 10 threads with drafting and 19
  without, which is no fair pair. By their logs both used 19 in all runs from the third round on. (They were started with
  `--cpu-threads 19`, which the engine did not pass on before 31 December: it chose 19 by itself.) The runs before D1 and E3 used an
  engine with two print lines left in it; one without them, timed in the same slot, was as fast and wrote the same.

**Long prompts** (A2, one run with drafting; stage A's means beside it). The password was found in all five.

| Prompt, tokens | First word after, s: stage A | With drafting | Writing, tok/s: stage A | With drafting |
|---:|---:|---:|---:|---:|
| 4,176 | 32.5 | 34.8 | 18.4 | 21.1 |
| 16,464 | 128.5 | 137.6 | 18.1 | 21.4 |
| 32,848 | 264.9 | 283.8 | 17.6 | 20.7 |
| 65,616 | 562.8 | 601.5 | 17.1 | 20.0 |
| 122,960 | 1,170.9 | 1,239.2 | 16.0 | 19.1 |

B2 with a system prompt of 100,000 tokens: 976.8 s for the first word, then 1.2 to 1.7 s for the next turns, and 17.2 to 20.6 tok/s.
A3, one run: 220.9 s for the first request, 0.6 s for a new chat, 1.3 s after a restart.

**C2: drafting does not change what a sampled answer may be.** Two open questions, 500 sampled answers each with and without
drafting, with seeds of their own on each side. The number is how likely chance alone makes the two sides differ as much as they
did, by the answers' first words.

| First words compared | 1 | 2 | 3 | 4 | 6 |
|---|---:|---:|---:|---:|---:|
| Name an animal | 0.97 | 0.09 | 0.46 | 0.60 | 0.59 |
| Begin a story | 0.01 | 0.07 | 0.45 | 0.50 | 0.29 |

One of ten is low, 0.013. The 500 seeds of its drafted side were run again without drafting: the first word was the same in 500 of
500. So drafting did not make that difference.

**F1: three hours with drafting.** One run: **350 turns in ten chats, no error.** Stage A's run did 360.

| | Stage A | With drafting |
|---|---:|---:|
| A new chat's first wait, about 28,000 tokens, s | 210.6 to 227.6 | 225.0 to 242.5 |
| Later turns: wait, mean and most, s | 21 / 35.8 | 22 / 35.7 |
| Writing, tok/s | 18.3 falling to 16.1 | 18.9 to 21.5, median 20.9 |
| Card, MiB | 1,942 | 1,974 |
| RAM at most, MiB | 36,684 | 35,308 |

9,537 of 10,227 drafts were kept. RAM grew up to the fourth chat and then stayed level.

**Found on the way, mended on 28 December 2026**
([PLAN-2GB.md](PLAN-2GB.md#after-m6-going-back-in-a-chat-and-the-threads-of-a-start))
- **Going back could read far too much.** In B1's third round "five turns back" read 28,907 tokens and took 261 s, with drafting
  and without. In the other rounds it read 3,764 and 5,705, and took 40 and 56 s. The restore points near that place were gone.
  With the third round's prompts it now reads 2,511 tokens and takes 27 s.
- **The start did not always choose the same number of threads:** in a few of 24 starts 10 instead of 19, which is about 10%
  slower. It now measures for longer when something disturbs it.

## The same tests once more, with the cheaper reading

28 and 29 December 2026, engine and server of `5b84859e` with `--drafting mtp`, 19 threads in all runs: the drafter's cheaper
reading, the steadier drafting rule, the tool-call fix and Project Maya 1.2.45 are in it, the two repairs above are not. No request
failed. The prompts of A2, B1, B2 and F1 are made of the project's files, which have changed since, so their texts cannot be
compared. **Where the prompts were the same, in C1, C2 and C3, so were the texts.**

| | 27 December, with drafting | Now |
|---|---|---|
| B1, the first turn's wait, s | 226.5 / 226.3 | 211.9 / 212.0 / 212.1 |
| B1, the other 19 waits together, s | 383 / 386 | 361 / 367 / 368 |
| B2, the first request's wait, s | 144.0 / 144.9 / 141.9 | 133.3 / 133.0 / 133.1 |
| B2 with 100,000 tokens, the first wait, s | 976.8 | 923.7 |
| A2, 122,960 tokens, the first word after, s | 1,239.2 | 1,171.5 |
| A2, writing after it, tok/s | 19.1 | 20.2 |
| A3, the first request; a new chat; after a restart, s | 220.9; 0.6; 1.3 | 199.8; 0.6; 2.2 |
| C3, 6,389 tokens, tok/s | 19.6 / 19.5 | 19.4 / 19.4 |
| F1, three hours | 350 turns, no error | 359 turns, no error |
| F1, a new chat's first wait, s | 225.0 to 242.5 | 212.2 to 229.4 |
| F1, writing, median, tok/s | 20.9 | 20.9 |
| F1, card and RAM at most, MiB | 1,974 and 35,308 | 1,974 and 35,331 |
| D1, ten trivial edits, three times | 29 of 30, median 26.5 s | 30 of 30, median 26.9 s |
| E3, ten small coding tasks, three times | 30 of 30, median 126.8 s | 28 of 30, median 137.3 s |
| E1, the quality gate | 21 of 22 | 21 of 22, the same one missed |

- **Reading with drafting is now as fast as stage A's without it.** Writing has not changed.
- **E3's two failures are the model's own mistakes,** `intervals` and `rle` in the first round. It has no shell in these tests and
  could not run its code. In one it went on editing a right solution until the turns were used up. Both passed in the other two
  rounds.
- **Drafting is not the reason.** On 27 December 7 of 30 E3 tasks with drafting used up their turns, and none of 30 without. So 30
  recorded requests of Claude Code were asked again with fixed seeds, without drafting and with it: the same text in 30 of 30,
  4,436 tokens, 2,258 drafts offered.

## A larger file: UD-Q2_K_XL

29 and 30 December 2026, engine of `5fa561f7`, no engine code changed. All tables above are of UD-IQ2_XS.

**What starts.** Each file was tried with contexts of 4,096, 32,768 and 131,072 tokens:

| Model file | Starts | With drafting | Short by, with the whole output head on the CPU |
|---|---|---|---:|
| UD-IQ2_XS | at all three | yes | |
| UD-Q2_K_XL | at all three | no | with drafting, 131,072 tokens: 96 MiB |
| UD-Q3_K_XL | at none | not tried | 4,096 tokens: 356 MiB |
| UD-Q4_K_M | at none | not tried | 4,096 tokens: 473 MiB |

**Its answers are better.** UD-IQ2_XS had drafting in the gate, D1 and E3, which does not change its texts.

| | UD-IQ2_XS | UD-Q2_K_XL |
|---|---:|---:|
| KL to UD-Q4_K_M, mean; 99th percentile | 0.087; 0.84 | **0.051; 0.50** |
| Same likeliest token as UD-Q4_K_M | 91.0% | **92.5%** |
| E1, the quality gate | 21 of 22 | **22 of 22** |
| D1, ten trivial edits, three times | 30 of 30, median 26.9 s | 30 of 30, median 29.4 s |
| E3, ten small coding tasks, three times | 28 of 30, median 137.3 s | **30 of 30, median 113.8 s** |

- **The KL is the firm part.** It is over the last 8,191 positions of E2's 16,384 tokens of code. UD-Q4_K_M ran on Maya's CPU
  backend, both others on the card in prompt steps of 64. One run each.
- **The counts alone could be chance:** two tasks and one prompt.
- **E3 took no longer,** as the answers were about 20% shorter.

**It is slower.** Without drafting, but for the column that says so:

| | UD-IQ2_XS | UD-IQ2_XS, drafting | UD-Q2_K_XL |
|---|---:|---:|---:|
| Writing p1 to p3, a warm server, tok/s | 20.5 to 20.7 | 22.8 to 24.4 | 18.4 to 19.0 |
| Reading 16,000 tokens, tok/s | 130 | | 121 |
| A2, 32,847 tokens: the first word after, s | | 265.9 | 297.7 / 296.8 |
| A2, 65,616 tokens: the same | | 565.6 | 647.9 / 646.5 |
| A2, 122,960 tokens: the same | | 1,171.5 | 1,389.3 / 1,388.0 |
| A2, writing after 122,960 tokens, tok/s | | 20.2 | 15.5 / 15.4 |
| B1, the first turn's wait, s | | 211.9 to 212.1 | 236.7 |
| B1, the other 19 waits together, s | | 361 to 368 | 430 |

- **The password of A2 was found in 10 of 10 prompts,** 4,176 to 122,960 tokens. No request failed.
- **Reading falls behind as the prompt grows:** 7% slower at 16,000 tokens, 16% at 122,960. This file leaves room for prompt steps
  of 64 tokens only, not 128.
- A1 at 131,072 tokens: the server starts in 9.5 s. The most seen in A2: 1,932 MiB of the card, 28.2 GB of RAM.
- B1 ran once. Three of its turns wrote at 15 tok/s, the others at 17, so its sum may be a little high.
- An engine that has just started writes its first 128 tokens at 15.7 tok/s.

### The larger file with smaller matrices

30 December 2026, `MAYA_Q4_GPU_DENSE_Q6=1`: some of the file's Q8_0 matrices become Q6_K at load, 210 bytes for 272
([SWITCHES.md](qwen4moe/SWITCHES.md)). It is off by default. A context of 131,072 tokens. **Drafting now fits, and prompts are read
in steps of 128 tokens instead of 64.** "As it is" and UD-IQ2_XS are the numbers of the section above.

| | UD-Q2_K_XL as it is | with the setting | UD-IQ2_XS |
|---|---:|---:|---:|
| Drafting | does not fit | yes | yes |
| KL to UD-Q4_K_M, mean; 99th percentile | 0.051; 0.50 | 0.053; 0.54 | 0.087; 0.84 |
| Same likeliest token as UD-Q4_K_M | 92.5% | 92.5% | 91.0% |
| Writing p1 to p3, a warm server, tok/s | 18.4 to 19.0 | **22.5 to 24.2** | 22.8 to 24.4 |
| A2, 32,847 tokens: the first word after, s | 297.7 / 296.8 | 268.2 / 268.3 | 265.9 |
| A2, 65,616 tokens: the same | 647.9 / 646.5 | 569.9 / 569.9 | 565.6 |
| A2, 122,960 tokens: the same | 1,389.3 / 1,388.0 | **1,179.2 / 1,179.6** | 1,171.5 |
| A2, writing after 122,960 tokens, tok/s | 15.5 / 15.4 | 18.2 / 19.0 | 20.2 |
| B1, the first turn's wait, s | 236.7 | 215.7 / 220.6 | 211.9 to 212.1 |
| B1, the other 19 waits together, s | 430 | 377 / 369 | 361 to 368 |
| E1, the quality gate | 22 of 22 | 22 of 22 | 21 of 22 |
| D1, ten trivial edits, three times | 30 of 30, median 29.4 s | 30 of 30, median 27.0 s | 30 of 30, median 26.9 s |
| E3, ten small coding tasks, three times | 30 of 30, median 113.8 s | 28 of 30, median 159.1 s | 28 of 30, median 137.3 s |

- **Most of the better answers stay:** the KL rises by 0.002, and UD-IQ2_XS is 0.034 further away. One run in steps of 64 and one
  in steps of 128 gave the same KL.
- **E3 is the one worse result.** In one failure the code was wrong, though the model said it had checked it by hand. In the other
  the code was right, but the model had written the test file again without its last line break, which is not allowed. Two of 30
  could be chance; a small loss cannot be ruled out.
- **E3 took longer because the answers were longer,** by 31%. It wrote faster, 16.7 tokens a second over the whole test against
  14.1. How much is written differs much between runs: UD-IQ2_XS wrote 2,537 to 3,027 tokens a task in three sets, this file 2,034
  as it is and 2,660 with the setting.
- **Without drafting** the setting gives 19.9 tok/s.
- The password of A2 was found in 10 of 10 prompts, and no request failed. The most seen: 1,972 MiB of the card, 28.5 GB of RAM.
- The server starts in 13.3 s with the setting, instead of 9.5 s.

## The same tests with the faster products

31 December 2026, after M4 ([PLAN-2GB.md](PLAN-2GB.md#m4s-results-faster-products-on-the-card)): faster products on the card for
one and two tokens, and the routers at half their size. A context of 131,072 tokens, with drafting unless it says otherwise,
UD-Q2_K_XL with `MAYA_Q4_GPU_DENSE_Q6=1`. The first two rows are both engines by turns, medians of four runs. In the others "before"
are the runs of 28 to 30 December above, and "now" is one run of each test.

| | UD-IQ2_XS, before | Now | UD-Q2_K_XL, before | Now |
|---|---:|---:|---:|---:|
| Writing p1 to p3, a warm server, tok/s | 23.0 to 24.4 | **26.4 to 28.0** | 22.6 to 24.2 | **25.2 to 27.3** |
| The same without drafting | 19.9 | **22.6** | 19.2 to 19.3 | **22.1 to 22.2** |
| B1, writing in all 20 turns, tok/s | 20.8 / 21.3 / 21.1 | **23.4** | 20.3 / 20.4 | **22.6** |
| A2, writing after 32,847 tokens, tok/s | 21.5 | **22.7** | 20.2 / 20.1 | **21.8** |
| A2, writing after 65,616 tokens, tok/s | 20.6 | **21.6** | 20.8 / 19.6 | **21.1** |
| A2, writing after 122,960 tokens, tok/s | 20.2 | **22.4** | 18.2 / 19.0 | **20.5** |
| A2, one step of writing at these three lengths, ms | 88, 91, 96 | **78, 78, 87** | 88, 92, 97 | **82, 84, 87** |
| A2, 32,847 tokens: the first word after, s | 265.9 | 265.0 | 268.2 / 268.3 | 267.4 |
| A2, 122,960 tokens: the same | 1,171.5 | 1,167.9 | 1,179.2 / 1,179.6 | 1,177.6 |
| B1, the first turn's wait, s | 211.9 / 212.0 / 212.1 | 210.7 | 215.7 / 220.6 | 218.1 |
| B1, the other 19 waits together, s | 361 / 367 / 368 | 359 | 377 / 369 | 362 |

- **Writing is 12 to 15% faster on short prompts.** The texts of p1 to p3 are the same, token for token.
- **In the tool loop it is 11 to 12% faster.** B1 wrote the same texts in all 20 turns as both older runs with UD-Q2_K_XL and as the
  first of the three with UD-IQ2_XS.
- **After a long prompt a step takes 7 to 15% less time.** A2's tokens a second also depend on the text. It differs in every run,
  because each prompt begins with the time of day, and it is only 64 tokens long. Of the drafts 26 to 31 were kept.
- **Reading takes as long as before.** The first version of the new kernels made it about 1% slower
  ([why](PLAN-2GB.md#m4s-results-faster-products-on-the-card)).
- **The raw numbers of both engines are equal bit for bit,** with both files, in the default mode and with `--repeatable`. So the
  gate, D1 and E3 were not run again.
- The password of A2 was found in all six prompts, and no request failed. The most seen: 1,972 MiB of the card, 28.4 GB of RAM.

## The same tests with an earlier draft

31 December 2026, a few hours later: the next draft now begins while the CPU is still at its rows of the output head
([PLAN-2GB.md](PLAN-2GB.md#after-m4-a-draft-begins-before-its-token-is-known)). A context of 131,072 tokens, UD-Q2_K_XL with
`MAYA_Q4_GPU_DENSE_Q6=1`. "Before" is the engine of the section above. The first two rows are both engines by turns, medians of four
runs, and the third is one answer each. In the others "before" are the numbers above, and "now" is one run.

| | UD-IQ2_XS, before | Now | UD-Q2_K_XL, before | Now |
|---|---:|---:|---:|---:|
| Writing p1 to p3, a warm server, tok/s | 26.5 to 28.2 | **27.9 to 29.9** | 25.2 to 27.3 | **26.8 to 29.2** |
| The same without drafting | 22.6 to 22.7 | 22.6 to 22.7 | 22.2 | 22.2 |
| Four answers with drawn tokens (temperature 1), tok/s | 24.1 to 25.5 | **25.2 to 26.9** | 21.0 to 24.0 | **21.7 to 25.1** |
| B1, writing in all 20 turns, tok/s | 23.4 | **24.8** | 22.6 | **24.3** |
| A2, one step of writing after 32,847 tokens, ms | 78 | **74** | 82 | not run |
| A2, one step of writing after 122,960 tokens, ms | 87 | **76** | 87 | not run |
| A2, 122,960 tokens: the first word after, s | 1,167.9 | 1,166.9 | 1,177.6 | not run |
| B1, the first turn's wait, s | 210.7 | 210.6 | 218.1 | 212.0 |
| B1, the other 19 waits together, s | 359 | 359 | 362 | 361 |

- **Writing with drafting is 5 to 9% faster,** on short prompts and in the tool loop, and 3 to 7% where the tokens are drawn. The
  texts are the same: p1 to p3, the drawn answers, and all 20 turns of B1.
- **Reading and writing without drafts have not changed.** The raw numbers of both engines are equal bit for bit, in the default
  mode and with `--repeatable`. So the gate, D1 and E3 were not run again.
- The password of A2 was found both times, and no request failed. The most seen: 1,968 MiB of the card, 28.4 GB of RAM.

## The same tests with the tokens picked on the way

2 January 2027: the CPU's threads now find the likeliest tokens while they compute the output head's rows
([PLAN-2GB.md](PLAN-2GB.md#after-m4-the-tokens-are-picked-while-the-rows-are-computed)). A context of 131,072 tokens, UD-Q2_K_XL
with `MAYA_Q4_GPU_DENSE_Q6=1`. The first four rows are both engines by turns on the same day, medians of four runs and one answer
each in the fourth. For B1 "before" is the run of 31 December above, and "now" is one run.

| | UD-IQ2_XS, before | Now | UD-Q2_K_XL, before | Now |
|---|---:|---:|---:|---:|
| Writing p1 to p3, one draft a step, tok/s | 28.25 / 29.90 / 27.75 | **29.05 / 30.60 / 28.45** | 26.90 / 29.70 / 27.65 | **27.15 / 29.85 / 27.95** |
| The same with the default choice of drafts | 28.35 / 29.85 / 27.70 | **29.00 / 30.55 / 28.35** | 27.00 / 29.65 / 27.85 | **27.30 / 29.90 / 28.15** |
| The same without drafting | 22.60 / 22.55 / 22.55 | **22.80 / 22.80 / 22.80** | 22.10 / 22.05 / 22.10 | **22.35 / 22.40 / 22.40** |
| Four answers with drawn tokens (temperature 1), tok/s | 25.0 to 27.0 | **25.5 to 27.3** | 21.7 to 25.2 | **21.9 to 25.3** |
| B1, writing in all 20 turns, tok/s | 24.8 | **25.2** | 24.3 | **24.5** |
| B1, the first turn's wait, s | 210.6 | 211.0 | 212.0 | 212.4 |
| B1, the other 19 waits together, s | 359 | 360 | 361 | 362 |

All texts are the same, also those of B1's 20 turns and of 31 December. Reading has not changed. B1's two runs are not quite
alike: "now" the card had 8 MiB less than on 31 December, so 4,480 more of the head's rows are on the CPU.

## What is left

- **When to draft:** looked at on 28 December 2026 ([PLAN-2GB.md](PLAN-2GB.md#m6s-third-results-when-to-draft)). The steps without
  a draft are mostly right to have none. A few slow steps could end the drafts for a while, which is mended.
- **The drafter's reading of prompts:** mended on 28 December 2026
  ([PLAN-2GB.md](PLAN-2GB.md#m6s-fourth-results-reading-with-the-drafter)). It costs 0.5% now instead of 7.3%, on a prompt of 7,623
  tokens. The tables of 27 December are from before; [the later ones](#the-same-tests-once-more-with-the-cheaper-reading) show it.
- **The short end of a prompt.** Its last tokens are read in two steps of their own, so that the next request can go on from there.
  That takes about 0.2 s in every request, whatever its length.
