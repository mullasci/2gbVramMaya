# 2gbVramMaya: the plan for a 2 GB card

**Approved on 22 December 2026.** **M0 is complete**, run on the ML350 on 22 and 23 December 2026
([M0's results](#m0s-results)). **M1's code works** since 23 December 2026: UD-IQ2_XS runs on the 2 GB card with no flags.
One of its three criteria, llama.cpp's exact tokens, is not met ([M1's results](#m1s-results)). **M2 is complete** since
24 December 2026: 19.3 to 19.5 tok/s on the three test prompts, without drafting, against a bar of 19.0
([M2's seventh results](#m2s-seventh-results)). **M5 works** since 25 December 2026: contexts of up to 128K tokens fit, prompts
are read at 106 to 146 tok/s, and writing behind 120,000 tokens takes 64 ms a token
([M5's second results](#m5s-second-results-contexts-of-64k-and-128k)). **Stage A, the agentic tests, is done** since
26 December 2026, the results in [BENCH-2GB.md](BENCH-2GB.md): Claude Code works with it, a chat goes on after a side request in a
second, and three hours of a tool loop ran without an error ([Stage A's results](#stage-as-results-the-agentic-tests)).

**Decided on 22 December 2026:**
- **Model files:** GGUF only. FITQ is out of scope for the time being.
- **First model:** Qwen4-35B-A3B UD-IQ2_XS.
- **Upstream:** every change is shaped so it can be offered to Maya upstream as a pull request
  ("Shaped for upstream", below).

This fork takes Project Maya's Qwen4 engine, `maya-qwen4moe`, down to the card of the ML350: Qwen4-35B-A3B on a
**2 GB** GeForce GTX 1050. It is the same goal as `mullasci/2gbVramStrata` (branch `planner-2gb`), on Maya's engine
instead of Strata's. Its plan, measurements and milestones (`docs/PLAN-2GB.md`, `docs/BENCH-2GB.md` there) are the
model for this one, and their numbers are the reference to compare with.

> Qwen4 engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya

## The target machine

As for 2gbVramStrata, measured there:
- **Card:** GeForce GTX 1050, 2 GB, Pascal `sm_61`, headless. CUDA sees 1,992 MiB; it reads at 105.4 GB/s.
- **Host:** HPE ProLiant ML350 Gen9, one Xeon E5-2640 v4 (10 cores, 20 threads, AVX2, no AVX-512), 64 GB of DDR4-2133 on
  4 channels (57.1 GB/s read at 10 threads), PCIe 3.0 x16 (10.8 GB/s to the card, pinned).
- **Software:** Ubuntu 26.04, NVIDIA driver 580, CUDA 12.4, g++ 13.
- **Storage:** the models are on mirrored SATA SSDs behind the Smart Array P440.

The target use is the same as 2gbVramStrata's: agentic coding with long contexts (about 120K tokens) through an
Anthropic- or OpenAI-compatible endpoint. Maya's server provides both.

## The licence: what this fork must do

Maya's Qwen4 engine (`src/qwen4moe/`, `tests/qwen4moe/`, `tools/qwen4/`, `docs/qwen4moe/`, `tools/qwen4moe_*.py`,
`cmake/qwen4moe.cmake`) is under the **Project Maya Attribution License 1.0** ([LICENSES.md](../LICENSES.md),
[src/qwen4moe/LICENSE](../src/qwen4moe/LICENSE)). The rest of Maya is MIT. A public fork that changes the engine is a
"Derived Work" made available to others, so it must:

1. keep the copyright notice, the licence text and the Attribution Notice in the copies;
2. show the Attribution Notice:
   - in the first section of its README (done at the top of this page, and to be done in the README);
   - in its user interface wherever it describes its engines. The engine already prints it on the second line of
     `--version`: that stays unchanged;
   - in the release notes of each release that first adds, or substantially changes, parts that come from Maya;
3. not state or imply that this fork's authors wrote Maya's parts, and not use "Project Maya" or "Peasant Smith" to
   promote the fork beyond that notice.

**No code is copied from 2gbVramStrata, Strata or llama.cpp.** Maya's CONTRIBUTING.md accepts only original work
written for Maya: "Do not port code from another inference engine carrying a third-party licence or copyright
obligation". So 2gbVramStrata gives this fork its ideas and its measurements, never its code.

**What contributing upstream grants.** A pull request that changes a file in the engine's paths licenses that
contribution under the Project Maya Attribution License 1.0. It also grants Peasant Smith "a perpetual, worldwide,
non-exclusive, royalty-free, irrevocable licence to use, modify, sublicense and relicense the contribution under any
terms" ([CONTRIBUTING.md](../CONTRIBUTING.md#qwen4-engine-contributions)). That applies to each pull request this fork
opens upstream, automatically.

## Where Maya stands on a small Pascal card

What Maya's own sources and documents say (commit `51748ca`, v1.2.35):

- **Pascal runs Qwen4.** The setup takes a Pascal-only machine down to `sm_60` for Qwen4 (`maya.py`, `QWEN4_PASCAL_MIN_CC
  = 60`). `cmake/qwen4moe.cmake` builds dedicated Pascal kernels (`src/qwen4moe/gpu/q4g_p4.cu`, compiled only for
  `sm_6x`). The device backend has Pascal-specific choices for 8 GB cards (`src/qwen4moe/q4_dev_backend.cpp`).
  - Maya's README lists Qwen4 results reported by its users on Pascal: a Quadro P4000 8 GB, a Quadro P5200 16 GB and
    Tesla P100s. **These are self-reported user numbers in the project's own README**, not checked independently.
  - Maya's design document still calls Pascal "compile-checked only (plan: experimental)"
    ([GPU_DESIGN.md](../docs/qwen4moe/GPU_DESIGN.md), item 12), and its README says Pascal is "experimental, not
    validated yet".
- **Upstream Pascal work already in this fork's base** (`51748ca`; read from upstream's git history, since the pull
  request pages could not be read from here):
  - **#1685** (commit `4e46a8b7`, 12 December 2026), "qwen4moe: allow Pascal-only GPUs (sm_60/61) in setup and
    catalog". Before it, `maya.py` refused Qwen4 below `sm_70` and ran a Pascal-only machine on the CPU, although
    `cmake/qwen4moe.cmake` already built the Pascal kernels. Since it, `qwen4_min_cc()` allows `sm_60`/`sm_61` when no
    Volta or newer card is present. So on the ML350, Maya's setup takes the GTX 1050 for Qwen4 instead of falling back to
    the CPU. Changed: `maya.py`, `serve/model_pull.py` and their tests; no kernel or engine code.
  - **#1919** (commit `af974528` by Orly Andico, 19 December 2026), "nemochonk: keep nc_wait_flag's spin loop on
    Pascal (TP all-reduce never waited)". It is in the **Mistral 5 Nano** engine (`src/nemochonk/gpu/nc_gpu_backend.cu`,
    6 lines), for a model split across two cards (reported on 2× Tesla P40). On `sm_61`, `ptxas` deleted a spin loop
    whose flag load was `ld.global.cv`, so the all-reduce did not wait and wrote different garbage on every run. The fix
    uses `ld.volatile.global.u32` below `sm_70`. **It does not touch the Qwen4 engine and does not do any of M0.**
    It is a warning for this port: a search of `src/qwen4moe/` found no `ld.global.cv` loads, but any wait on a flag
    that this fork adds for Pascal must use a load that `ptxas` keeps.
- **What a small card gets today** (from [QWEN4.md](../docs/QWEN4.md), [FITQ.md](../docs/qwen4moe/FITQ.md) and
  [SWITCHES.md](../docs/qwen4moe/SWITCHES.md)):
  - routed experts that do not fit in VRAM are held in RAM and computed on the host by the **CPU lane**
    (`q4_dev_lane.h`), in the same arithmetic as the GPU kernels, so the results have the same bits;
  - the most used experts are kept in VRAM and swapped as use shifts; idle VRAM is lent to experts;
  - the KV cache pages can live in pinned RAM (`MAYA_Q4_GPU_KV_RAM`);
  - the token embedding stays in RAM when it does not fit; the n-gram (PLE) table is always read on the host.
- **What a small card cannot do today.** The weight planner (`q4w_make_plan`, `src/qwen4moe/q4_dev_weights.cpp`)
  places every trunk layer's dense weights and the whole output head on a GPU, and refuses a layer that does not fit.
  The smallest card Maya's documents name for Qwen4 is 8 GB.

## Why it does not fit 2 GB

What must be on the card under Maya's current rules: every trunk layer's dense weights, the output head, the MTP
block's dense part when drafting, Maya's scratch and decode graphs, and the KV pages it keeps there.

The weight sizes are those of the unsloth files, read from their headers in 2gbVramStrata
([its PLAN-2GB.md](https://github.com/mullasci/2gbVramStrata/blob/planner-2gb/docs/PLAN-2GB.md), "What the headers
say"). They are the same files Maya reads. The FITQ figure is Maya's own ([FITQ.md](../docs/qwen4moe/FITQ.md)).

| Model file | Dense weights | Output head | Together | The card's budget |
|---|---:|---:|---:|---:|
| Qwen4 UD-IQ2_XS | 1,492 MiB | 398 MiB (Q6_K) | 1,890 MiB | about 1,832 MiB |
| Qwen4 UD-Q2_K_XL | 1,607 MiB | 398 MiB | 2,005 MiB | about 1,832 MiB |
| Qwen4 UD-Q3_K_XL | 1,922 MiB | 398 MiB | 2,320 MiB | about 1,832 MiB |
| Qwen4 FITQ-4.0bpw (out of scope for now) | "without the routed experts: 2.6 GB" | | 2.6 GB | about 1,832 MiB |

The budget is 2gbVramStrata's measured one: 1,992 MiB seen by CUDA, less 96 MiB for contexts and 64 MiB of reserve.
M0 has since measured Maya's own: 1,815 MiB with the same 64 MiB of reserve, and 1,367 MiB with Maya's default reserve of
512 MiB. The state, scratch and KV pages come out of that too ([M0's results](#m0s-results)).

**So no Qwen4 file fits under Maya's current rules, before a single byte of scratch.** 2gbVramStrata faced the same
sizes and solved them by placing:
- the output head partly on the CPU (`--head-rows`);
- the dense weights requantized at load to Q5_K (`--dense-type q5_k`);
- every routed expert on the CPU;
- the attention caches in RAM, with a window on the card.

## The approach: the same rule, in Maya's planner

2gbVramStrata's rule carries over: **VRAM by bytes read per token.** Every token reads all the dense weights, the head
and, when drafting, the MTP block's dense part. A routed expert is read only when the router picks it. So the card is
filled in this order:

1. what the kernels need on the card: GDN state, a KV window (with Qwen4's indexer keys), decode scratch, a prompt
   chunk's scratch;
2. the trunk layers' dense weights, a whole layer at a time;
3. the MTP block's dense part;
4. the output head, by rows; the rows that do not fit are computed on the CPU at the same time;
5. routed experts, in what is left. 2gbVramStrata measured that this step does not pay while drafting.

What Maya needs for that, and what it already has:

| Piece | Maya today | Work |
|---|---|---|
| Experts on the CPU | FITQ only. A CPU lane for GGUF experts exists, but no step calls it ([M1's results](#m1s-results)) | **done:** the card reads RAM-held experts in blocks ([M2's first results](#m2s-first-results)), and the CPU computes most of a token's experts beside it, in the card's arithmetic ([M2's seventh results](#m2s-seventh-results)) |
| KV pages in RAM | `MAYA_Q4_GPU_KV_RAM=1`, pages read in place by the GPU | measure on Pascal over PCIe 3.0; a window on the card if reading in place is too slow (2gbVramStrata keeps 4,096 positions on the card) |
| Embedding and n-gram table on the host | yes | none |
| **Head rows on the CPU** | the head can be split across GPUs (`run_sharded_head`), not onto the host | **new:** a host shard of the head, computed by a CPU path in the lane's canonical arithmetic, so `--repeatable` keeps its promise |
| **Dense requantized at load** | BF16 → 8-bit at load exists (`dense8`); no Q8_0 → Q5_K | **new:** requantize Q8_0/BF16 dense matrices to a K-quant the device decodes, behind a KL check and the quality gate. It changes the answers, so it is an opt-in `MAYA_*` setting, off by default |
| **A 2 GB profile** | Pascal tunings for 8 GB cards | **new:** on a card where Maya today refuses the model, choose the settings above by themselves, as 2gbVramStrata's `small_card_settings()` does. Cards that work today keep their settings and answers |
| Dense layers on the CPU | no: a layer that does not fit is refused | only if the steps above are not enough (not needed by 2gbVramStrata) |

**Rules for every change:**
- Keep `--repeatable`'s promise: the same tokens on every backend and machine. Any new CPU path uses the canonical
  arithmetic of `q4_dev_lane.h`.
- Keep every change behind the small-card profile or an option, so other cards behave exactly as upstream. That keeps
  the fork easy to rebase on Maya's frequent releases, and it is what upstream asks (next section).
- Maya's test suite stays green. The M1–M7 drivers of the test plan (`maya-qwen4-cpu-test-plan.md`, section 7b) run
  it, plus Maya's CUDA tests on the GTX 1050 from M0 on.

## Shaped for upstream

Each change follows Maya's [CONTRIBUTING.md](../CONTRIBUTING.md) and its pull request template
(`.github/PULL_REQUEST_TEMPLATE.md`):

- **One topic per pull request, based on upstream `main`.** The fork's branch `planner-2gb` holds the work in progress
  and this plan; each pull request is cut from upstream `main` and carries only its own topic.
- **Original work only.** See "The licence", above.
- **Default parity:**
  - Cards that work today keep their answers and defaults.
  - A change that reproduces the same bits (the head's host rows, in the CPU lane's canonical arithmetic) can work on
    its own where Maya today refuses the model.
  - A change that alters answers (dense requantization at load) is an opt-in `MAYA_*` environment variable, off by
    default.
- **Settings documented:** every new setting gets a row in `docs/SETTINGS.md` (and `docs/FLAGS.md` for a new flag),
  is listed in `docs/qwen4moe/SWITCHES.md` as Maya does for its Qwen4 switches, and is claimed in
  `docs/qwen4moe/PARITY.md` (`tools/qwen4/parity_inventory.py --check` must pass).
- **Tests with each change:** new code is covered by Maya's own kinds of tests: the CPU-emulated GPU tests
  (`tests/qwen4moe/gpu/`), the CPU tests (`q4_test_*`) and the serve contract. CI (`tests.yml`) must pass; the M1–M7
  drivers run the same suite on the ML350.
- **Measured before and after** on the GTX 1050 with the same harness, the numbers in the pull request's description,
  and whether the output changes said plainly.
- **Backend coverage, as the template asks:** NVIDIA CUDA implemented and tested (on `sm_61`); CPU marked where the
  CPU lane changes; AMD HIP, Intel Arc SYCL and Apple Metal marked "Needs maintainer coverage (no hardware)", or the
  feature gated with an explicit message on those backends.
- **The fork's own text stays in the fork:** this plan, the benchmark report and the fork's README notice are not part
  of any upstream pull request.

The pull requests, in order (each also lands on `planner-2gb`):

| # | Topic | Milestone | Answers on cards that work today |
|---|---|---|---|
| 1 | The output head's rows on the host: a host shard in the weight plan and the head step, computed in the CPU lane's canonical arithmetic, on AVX2 for Q6_K | M1, M2 | unchanged (the shard is used only when the head does not fit) |
| 2 | GGUF experts in RAM read in blocks, automatic on Pascal | M2 | unchanged; speed only |
| 3 | Pascal: the tiled exact GEMV, and L1 caching of global loads | M2 | unchanged; speed only |
| 4 | The hyper-connection mixer by tiles, automatic on Pascal | M2 | unchanged; speed only |
| 5 | GEMVs with 8-byte loads, automatic on Pascal: the exact one of Q6_K, the decode one of Q8_0 | M2 | unchanged; speed only |
| 6 | A small-card profile: the settings chosen on a card where the model does not fit today | M2 | unchanged |
| 7 | GGUF experts of a small card shared by the card and the CPU: an AVX2 lane in the arithmetic of the card's fast passes | M2 | unchanged (only the small card's start uses it; the same bits) |
| 8 | Dense matrices requantized at load, opt-in (`MAYA_Q4_GPU_DENSE_Q6`, off by default) | M3 | unchanged unless set |
| 9 | Pascal: decode products of the attention, the shared expert and two tokens at once, the mixer for a few tokens, the recurrent state a row at a time; a small card's routers in 16 bits where nothing is lost | M4 | the same bits; speed only (the routers: only a small card's start) |
| 10 | Pascal: products of prompt steps that read the weights eight bytes at a time, the mixer for them, and the attention with a work-group for each token | M5 | the same bits; speed only. Except for a prompt's last step of 9 to 15 tokens, which now takes the attention kernel of the longer ones (last bits) |
| 11 | Prompts of a small card: experts on the CPU for several tokens at once, two steps at once, the KV pages copied in blocks, steps of 128 or 64 | M5 | unchanged (only the small card's start uses it) |
| 12 | Pascal: FP16 KV rows read 16 bytes at a time (choosing the cells of a token, its attention); the exact product of one token by the kernel of prompts | M5 | the same bits; speed only |
| 13 | A small card's long contexts: the indexer's raw keys in RAM with the KV pages | M5 | unchanged |
| 14 | MTP drafting with the head's rows split; drafts undone from notes and not from copies of the state; Pascal: the exact Q5_K product of one or two tokens, 16 bytes at a time, and Q6_K of two, and the products of prompts for Q4_K; the CPU's head rows for two tokens at once; the number of drafts by their worth on a small card; the next draft begun while the CPU is at its rows of the head; the tokens picked while those rows are computed | M6 | unchanged, but for a small card's start; the same bits |

## Milestones

**Status:** M0 complete; M1 implemented and tested, one criterion open (23 December 2026); M2 complete (24 December 2026): 19.3 to 19.5 tok/s on p1 to p3 after eight fixes, against 19.0; M5 (25 December 2026): the prompts of 32K, 64K and 120K tokens read, the password found every time, in single runs, and in three runs each in stage A; A (26 December 2026): every test run, results in [BENCH-2GB.md](BENCH-2GB.md); M6 (27 December 2026): drafting works on the card, 23.0 to 24.3 tok/s against 20.3 to 20.4 without, the text the same; M3 (30 December 2026) in a smaller form: with some matrices made smaller at load UD-Q2_K_XL drafts, 22.5 to 24.2 tok/s against 18.4 to 19.0 ([M3's results](#m3s-results-smaller-matrices-at-load)), UD-Q3_K_XL still does not fit; M4 (31 December 2026): faster products on the card and the routers at half their size, 25.2 to 28.0 tok/s with drafting and 22.1 to 22.6 without, 12 to 15% more than before, the text the same ([M4's results](#m4s-results-faster-products-on-the-card)); after it, on the same day, the next draft begins while the CPU is still at its rows of the head: 26.8 to 29.9 tok/s with drafting ([results](#after-m4-a-draft-begins-before-its-token-is-known)); since 2 January 2027 the tokens are picked while those rows are computed: 27.2 to 30.6 tok/s with drafting and 22.4 to 22.8 without, the text the same ([results](#after-m4-the-tokens-are-picked-while-the-rows-are-computed)).

The same shape as 2gbVramStrata's. "Done when" uses its measured numbers as **reference points**, not as predictions
for Maya. Every measurement is on the ML350, under the same rules as `BENCH-2GB.md`: clocks set, 3 runs, warm page
cache, the fork's lock. Results go into this fork's own `docs/BENCH-2GB.md`, not into 2gbVramStrata's.

| | Scope | Done when |
|---|---|---|
| M0 | **Build and baseline on the GTX 1050.** Not done by upstream: #1685 only lets the setup choose a Pascal-only card for Qwen4, and #1919 is in another engine ("Where Maya stands"). `maya-qwen4moe` built with CUDA 12.4 for `61-real` (Maya's Pascal-only path). Maya's CUDA tests that run on a single card, plus the CPU suite (M1–M7 drivers). Each Qwen4 file started as is, recording what Maya does: the plan it prints, or the error and its numbers. Maya's fixed VRAM measured with the tiny model: context, scratch, graphs | built; every test result recorded with its reason; the gap in MiB known for each file. Driver: `bench/2gb/drivers/m0.sh` (waits until the server is free, then runs) |
| M1 | **The head on the CPU, in part.** A host shard of the output head in the planner and the head step, computed by the CPU in canonical arithmetic, overlapped with the card's rows. Routed experts all on the CPU, KV pages in RAM | UD-IQ2_XS loads on the 2 GB card with no hand-picked flags; p2's 128 greedy tokens equal llama.cpp's reference (`m5/ref-p2.ids`), as 2gbVramStrata's M5 reached; `--repeatable` gives the same tokens as Maya's CPU backend (tokens, not logit bits: see [M0's results](#m0s-results)) |
| M2 | **The 2 GB profile.** On a card under 3 GiB the engine picks its settings itself: head split, experts on the CPU, the KV window, prompt chunk and decode scratch sized to the free VRAM | `maya-qwen4moe --model M` with no flags fits and decodes p1–p3; speed measured against 2gbVramStrata's Qwen4 UD-IQ2_XS without the draft (19.0 tok/s) |
| M3 | **Dense requantized at load, opt-in.** Q8_0/BF16 dense matrices to Q5_K (or what the device decodes best on Pascal), behind a `MAYA_*` setting off by default, for UD-Q2_K_XL and UD-Q3_K_XL | each fits; KL against llama.cpp's own file on the 14,000-token corpus of 2gbVramStrata's M4; the quality gate (22 prompts × 3) no worse than the file unrequantized on the CPU backend |
| M4 | **Pascal products and the CPU path.** Profile a token. If the card's dense products read well under its bandwidth, write Pascal matrix-vector products for `q4g_p4.cu`, clean-room: 2gbVramStrata's M3 measured that a warp a row reads the large matrices at 90–103 GB/s on this card, and that measurement is the reference, not its code. Tune the CPU lane's IQ/K-quant kernels for AVX2 on this Xeon | decode faster than M2 by a measured amount, the tokens unchanged under `--repeatable` |
| M5 | **Prompts and long contexts.** Prompt chunks sized for 2 GB; the KV in RAM with a window on the card; Qwen4's sparse-attention indexer within Pascal's 48 KB of shared memory a block; prompts of 32K, 64K and 120K tokens | the long prompts of 2gbVramStrata's M5 read, with the hidden password found in every run; prompt and decode rates recorded beside 2gbVramStrata's (49.6 / 45.1 / 39.0 tok/s prompt reads) |
| M6 | **MTP drafting on 2 GB.** The MTP block's dense part on the card, its head rows split like the trunk's | drafts accepted; with drafting, the tokens equal plain greedy decoding's; speed against 2gbVramStrata's M6 (UD-IQ2_XS 20.3 / 23.1 / 21.6 tok/s) |
| A | **The agentic tests** of 2gbVramStrata (A1–F1), against Maya's server | each run; results in this fork's [docs/BENCH-2GB.md](BENCH-2GB.md): done, and run again with drafting, C2 too |

**Order of work:**
1. M0 needs the ML350 only for building and measuring. Before that, the planner change of M1 can be written and
   tested off the ML350: Maya's CPU-emulated GPU tests (`q4_gpu_test_*`) run any planner and kernel code on a CPU.
2. M1 and M2 together make the first usable result.
3. M3, M4, M5 and M6 in that order. M5 comes before M6 because the target use needs long contexts more than drafting.

**What needs the ML350:** every build for `sm_61` that is measured, every timed run, every test on the card. As with
the test plan, nothing runs on it while the current performance tests are running.

## M0's results

Run on the ML350 on 22 December 2026, 22:26 to 22:36, at commit `c0d98553` (Maya 1.2.35), with nvcc 12.4.131 and g++ 13.4.
Results on the server: `~/maya-bench/results/M0/20261222-221725`, status `COMPLETE` with one failed build step. An earlier
attempt that day built nothing: nvcc 12.4 does not take g++ 15, which `c0d98553` works around.

**Build.** `maya-qwen4moe` is built for `sm_61` with its CUDA backend. The failed step is Maya's kernel lint, a style rule on
`q4g_fitq.cu:1142` (FITQ, out of scope).

**Tests of the CUDA build.** 63 passed, 0 failed, 0 skipped as a whole. What that does and does not cover:
- Five of the 63 are the CUDA tests: `q4_test_kvarn_gpu`, `q4_test_packed_attn`, `q4_gpu_test_dec_multi_device`,
  `q4_gpu_test_twice_small` (FITQ models only) and `q4_gpu_test_row_top_device`.
- The CPU-emulated kernel tests (`q4_gpu_test_*_w16/32/64`) were **not** run: Maya's CI script builds with
  `Q4_BUILD_EMU_TESTS=OFF`. `m0.sh`'s header says they are included; they are not. The CPU suite below ran them.
- 20 comparisons inside `q4_test_oracle` skipped, for want of the quantized tiny models (`LLAMA_QUANTIZE` not set). The
  CPU suite below ran them.

**The CPU suite** (drivers M1 to M7, 22 December 23:28 to 23 December 00:24, commit `f2535e40`, whose engine code is the
same, with `llama-quantize` of `c1ba741d`). Every stage is `COMPLETE`:

| Stage | Passed | Skipped | Failed | Notes |
|---|---:|---:|---:|---|
| M1, full CPU build | 272 | 5 | 0 | all 82 CPU-emulated `q4_gpu_test_*` tests and all 72 oracle dumps pass |
| M2 | 1 | 1 | 0 | `q4_real_oracle` skipped: no UD-IQ1_S file |
| M3 | 14 | 0 | 0 | |
| M4, AddressSanitizer | 2 | 0 | 0 | |
| M5, Maya's CPU-only CI steps | 25 | 0 | 0 | |
| M6, script checks | 75 | 0 | 0 | |
| M7, Python tests | 3,839 | 228 | 8 | 2 more are expected failures |

M7's 8 failures come from this server, not from the engine, and failed again in the driver's rerun:
- **Seven need a machine without a Pascal card.** Maya sees the GTX 1050, hides the files and options that need `sm_70` or
  newer, and the tests expect them listed. They pass with `nvidia-smi` hidden:
  `serve.test_ling_shared` (`test_same_as_v1180`), `serve.test_model_api` (`test_pull_takes_an_other_id`),
  `test_setup_ds1214_unsloth` (4 tests) and `test_setup_ds4` (`test_not_offered_before_they_are_published`).
- **One needs more free disk.** `test_setup_qwen4moe` (`test_preflight_before_build_includes_ple_flag`) wants 38 GB free where
  the temporary files go; `/tmp` has 33 GB. It passes when told that 500 GB are free.

Most of M7's skips are for things not installed or not configured here: a real engine and model for the contract tests,
Textual, Node.js, `gguf` and `torch`.

The suite's first start was voided by the watchdog on 13 to 15 pages of swap activity; swap was then switched off on the
server.

**Every Qwen4 file is refused at start**, before any weight is loaded, so there is no speed and no token to compare yet.
With `--ctx 4096` and Maya's defaults, in MiB:

| Model file | Available | State, scratch, KV | Weights besides the routed experts | Short by |
|---|---:|---:|---:|---:|
| UD-IQ2_XS | 1,367 | 615 | 1,895 | **1,143** |
| UD-Q2_K_XL | 1,367 | 615 | 2,010 | **1,258** |
| UD-Q3_K_XL | 1,367 | 615 | 2,325 | **1,573** |
| UD-Q4_K_M | 1,367 | 615 | 2,442 | **1,690** |

These are the engine's own planned figures, from its refusal.

**Where the memory goes** (UD-IQ2_XS, one setting changed at a time):

| Item | MiB | From |
|---|---:|---|
| CUDA context | about 98 | the card's peak use in a refused start |
| Maya's default reserve | 512 | `vram_reserve` in `q4_dev.h`; `--reserve-gb 0.0625` makes it 64 |
| KV pages at 4,096 positions | 83 | `MAYA_Q4_GPU_KV_RAM=1`: 615 to 532 |
| Prompt scratch, chunk of 512 against 32 | 313 | `--prefill-chunk`: 512 needs 615 in all, 256 needs 464, 128 needs 388, 32 needs 302 |
| Context from 4,096 to 131,072, KV in RAM | 315 | 532 to 847 |

The tiny model runs on the card, with a peak of 104 MiB over idle, context included. Its decode graphs were not measured
separately, and memory was sampled only every 100 ms. The driver's host memory figure (0 MiB) is not valid: these runs end
before its first reading.

**With the settings Maya already has** (KV in RAM, 64 MiB reserve, prompt chunk of 32), short by, in MiB:

| Model file | Context 4,096 | Context 131,072 |
|---|---:|---:|
| UD-IQ2_XS | **299** | **614** |
| UD-Q2_K_XL | 414 | 729 |
| UD-Q3_K_XL | 729 | 1,044 |
| UD-Q4_K_M | 846 | 1,161 |

**What this changes in the plan:**
- **M1 is feasible for UD-IQ2_XS at 4,096 positions**, with about three quarters of the 398 MiB output head on the CPU. It
  needs the small reserve and prompt chunk too, so M1 depends on settings that were planned for M2.
- **At 131,072 positions the head alone is not enough:** with all of it on the CPU, UD-IQ2_XS is still 216 MiB short. M5
  must also shrink the state that grows with the context (315 MiB from 4,096 to 131,072), or M3's requantizing must
  apply to UD-IQ2_XS too.
- **UD-Q2_K_XL misses by 16 MiB** at 4,096 positions with the whole head on the CPU; it and the larger files need M3, as
  planned.
- A prompt chunk of 32 costs prompt speed; how much is not measured. (Since M5's first results: 7,597 tokens take 70 s in
  steps of 32 and 62 s in steps of 64, now the small card's.)

**The card against the CPU backend** (tiny models, 64 greedy tokens): the same tokens. The logits are not the same bits even
with `--repeatable`: they differ by at most 2.1e-4 with f16 KV and 6.6e-6 with f32 KV, for logits up to about 4. Two runs on
the card are identical. This is Maya's design, not a Pascal fault: `--repeatable` promises the same bits between the GPU
kernels and the GPU backend's CPU *lane*, while the CPU *backend* is only a tolerance baseline
([GPU_DESIGN.md](../docs/qwen4moe/GPU_DESIGN.md), section 9, item 3). So M1's host rows are to be checked bit for bit
against the card's kernels, and against the CPU backend by tokens, where a near tie could in principle differ.

## M1's results

23 December 2026, on the ML350, UD-IQ2_XS.

**What was built**
- **The planner** keeps the last rows of the output head on the CPU when a start would otherwise be refused, and only as
  many as needed. If that is not enough it plans once more for a small card: prompt steps of 32 inputs, 64 MiB left free,
  KV pages in RAM. Settings given by the user stand.
- **The step** computes the CPU's rows while the card computes its own, both in canonical arithmetic. The logits do not depend
  on the split.
- **AVX2 rows for Q6_K**, the type of this head, with the same bits as the generic ones: 14 ms a token instead of 206 (10
  threads, 214,912 rows, a separate timing).
- **The server's `--drafting auto`** leaves the MTP block out when it has no room. An explicit `--drafting mtp` is refused as
  before.
- One new setting, `MAYA_Q4_GPU_HEAD_HOST`. CUDA with one card and GGUF only; other backends are unchanged.

**What starts now**

| Model file | Context | Head rows on the card | On the CPU |
|---|---:|---:|---:|
| UD-IQ2_XS | 32K (what it picks with no flags) | 33,408 | 214,912 |
| UD-IQ2_XS | 4,096 | 74,752 | 173,568 |
| UD-Q2_K_XL | 4,096 | 8,064 | 240,256 |

UD-IQ2_XS at 131,072 positions, UD-Q3_K_XL and UD-Q4_K_M are still refused. The card's peak use in the 32K run was 1,900 MiB.

**The three criteria**

| Criterion | Result |
|---|---|
| Loads with no hand-picked flags | **met**, one-shot and server |
| `--repeatable` gives the tokens of Maya's CPU backend | **met**: all 128 tokens of p2, against the CPU backend's exact path (`MAYA_Q4_CPU_LANE=off`). The CPU backend's default path rounds activations to 8 bits and leaves at the first token |
| p2's 128 greedy tokens equal llama.cpp's reference | **not met**: `--repeatable` equals it for 37 tokens, the default for 1 |

- At token 37 Maya's exact arithmetic, on the card and on the CPU alike, prefers another token by 0.21 in the logits. So the
  difference is between Maya and llama.cpp, not in the split head. Its cause is not known.
- The default leaves at the second token, a near tie (0.016). Upstream's fast kernel for the routed experts, which is
  documented as not bit-exact, moves the logits by about 2% there; the other fast classes tested move them by less than
  0.003%.

**Speed is far from the goal** (p2, idle server):

| | Prompt, 22 tokens | Decode |
|---|---:|---:|
| The card, default | 13.3 s | 2.5 tok/s |
| Maya's CPU backend, default | 0.9 s | 9.9 tok/s |
| 2gbVramStrata, without the draft (M2's bar) | | 19.0 tok/s |

**The plan was wrong about the experts.** It said that computing them on the CPU needs settings only. In Maya, only FITQ
experts are computed by the CPU beside a card; GGUF experts held in RAM are read by the card over PCIe, about 307 MB a token.
The CPU lane for GGUF experts exists and is tested, but no step calls it. The head takes 14 ms of a token's 400; the experts
take most of the rest, for a reason that [M2's profile](#m2s-profile) found: how the kernels read them, not the bus.

**Tests:** all 140 Qwen4 tests of the CPU build pass (the emulated kernels at the three widths included), and the 5 CUDA tests
on the GTX 1050. New ones cover the planner's decisions, the same bits at 1%, 50% and 100% of the rows on the CPU, the small
card's start, and the CPU rows against the canonical dot. The rest of the M2 to M7 suite was not run again.

## M2's profile

23 December 2026, UD-IQ2_XS on the GTX 1050, `nvprof` traces; the raw traces are on the ML350 in
`~/maya-bench/results/M2-profile`. No code was changed.

**The routed experts take most of the time, because of how the kernels read them from RAM.** Some kernels decode straight
from the expert's address, with small reads. Others first copy a block of rows into the card's shared memory. In VRAM the two
are about as fast. Over PCIe the small reads are far slower. Tiny models, time of the expert kernels in one layer's step:

| Expert type | VRAM, direct | VRAM, block copy | RAM, direct | RAM, block copy |
|---|---:|---:|---:|---:|
| IQ4_XS | 21 us | 23 us | 211 us | 39 us |
| IQ4_NL | 19 us | 25 us | 302 us | 40 us |
| Q6_K | 26 us | 26 us | 854 us | 53 us |

**Decoding.** `MAYA_Q4_GPU_DECMM=0` turns the direct-read decode kernels off (and some fused kernels with them):

| p2 | Decode | Experts, a token | Everything else, a token |
|---|---:|---:|---:|
| Default | 2.5 tok/s | 319 ms | 87 ms |
| `MAYA_Q4_GPU_DECMM=0` | **8.4 tok/s** | 31 ms | 94 ms |

The 32 tokens compared are the same. The speeds are from runs without the profiler, the split from traces.

**The prompt** has the same fault in other kernels (the canonical `q4k_moe_up` and `q4k_moe_down`), and no switch avoids it:
they take 11.8 s of the 13.4 s for 22 tokens. `--repeatable` decodes with the same two kernels.

**What this changes in M2**
1. **Decode:** use the block-copy kernels when an expert of the call is in RAM. Cards whose experts are in VRAM keep today's
   kernels. IQ4_NL and wider types at this model's row length exceed the block-copy kernels' 16 KiB budget and need care.
2. **Prompt:** give the canonical expert kernels a block copy for experts in RAM, with the same bits. `--repeatable` gains too.
3. **Then the rest of the token.** With the experts at 31 ms, 94 ms remain, and 19.0 tok/s allows 53 ms in all. So experts on
   the CPU, even if free, would not reach the bar. The largest remaining kernels are the recurrent layers' products
   (`q4k_gemvx`, 31 ms) and the hyper-connection mix (14 ms).

Maya's CPU backend takes about 104 ms for the same token, 39 ms of it for the experts.

## M2's first results

23 December 2026, on the ML350. Items 1 and 2 of the profile's list are in.

**What was built**
- **Decode:** an expert in RAM is read by kernels that first copy its rows into the card's shared memory. Most of them were
  there already. New is one for rows too long for that memory (Q4_K and wider at 2,048 values), which go through in pieces.
- **Prompt and `--repeatable`:** two new kernels do the same for the canonical arithmetic.
- **The same bits everywhere.** Each value is decoded and added in the same order as before; only the reads differ.
- One new setting, `MAYA_Q4_GPU_RAM_BLOCKS`. Unset, it is on for Pascal cards, the only ones measured. Experts in VRAM keep
  today's kernels on every card. SYCL and Metal are unchanged.

**Speed** (UD-IQ2_XS, p2, no flags, one run each)

| | Before | After |
|---|---:|---:|
| Prompt, 22 tokens | 13.4 s | **2.6 s** |
| Decode | 2.6 tok/s | **8.6 tok/s** |
| Prompt, `--repeatable` | 13.0 s | **2.5 s** |
| Decode, `--repeatable` | 1.3 tok/s | **3.4 tok/s** |

All 128 tokens are the ones from before, in both modes. With `--repeatable` they are also those of the CPU backend's exact
path. UD-Q2_K_XL at 4,096 positions gains as much: the prompt takes 3.6 s instead of 20.4, and it decodes at 7.8 tok/s instead
of 3.3, with the same 16 tokens.

The two passes of one layer, two experts in RAM per token, at the model's sizes:

| Expert type | Decode, before | After | 12 prompt tokens, before | After |
|---|---:|---:|---:|---:|
| IQ2_XS | 2.01 ms | 0.19 ms | 30.0 ms | 2.7 ms |
| IQ2_S | 0.90 ms | 0.21 ms | 32.7 ms | 2.8 ms |
| IQ3_XXS | 0.73 ms | 0.25 ms | 46.2 ms | 3.1 ms |
| IQ4_XS | 2.68 ms | 0.37 ms | 82.8 ms | 5.3 ms |
| Q4_K | 3.05 ms | 0.38 ms | 143.8 ms | 5.0 ms |
| Q5_K | 3.24 ms | 0.45 ms | 236.5 ms | 5.8 ms |

F16, BF16 and F32 experts gain nothing: their rows are too long even in pieces, so they keep the old kernels.

**What is left of M2's bar.** 8.6 tok/s is 117 ms a token; 19.0 tok/s allows 53. The rest of the token (94 ms in the profile)
is now the larger part, starting with the recurrent layers' products and the hyper-connection mix.

**VRAM for code.** The engine loads its kernels for every weight type at the start. That takes 54 MiB of this card, and the new
kernels add 2. Loading only what the model needs would leave room for up to about 30,000 more head rows, which the CPU computes
today.

**Tests.** New cases hold the new kernels to the old ones' bits: every weight type, the sizes of the real files, rows in pieces,
experts that are not on the card, and whole models with the setting on and off. They run in the emulation at the three widths and
on the GTX 1050. Eleven bugs planted on purpose were all caught. All 140 Qwen4 tests of the CPU build pass, 137 of them under WSL
on the development PC and 3 on the ML350, and so do the 6 CUDA tests on the card. The kernels also compile for compute capability
7.0, 8.0 and 9.0. Not compiled or tested: AMD HIP, where the setting is off unless asked for.

**Found on the way:** under WSL the 3 `test_tiers` programs fail, with and without this change: the rows differ when experts are
read from the drive. They pass on the ML350. The cause is not known.

## M2's second profile

23 December 2026, UD-IQ2_XS on the GTX 1050, after the expert fixes. No engine code was changed. Traces are on the ML350 in
`~/maya-bench/results/M2-profile2`, the kernel benchmark is `~/maya-bench/p1-bench.cu`.

**A token takes 115 ms** (120 under the profiler): 31 ms of experts, 75 ms of other GPU kernels, and 14 ms in which the card
waits, 13 of them for the CPU's rows of the output head. The largest of the other kernels read their weights far below the
104 GB/s that a plain read reaches on this card:

| Part | ms a token | Weights read at |
|---|---:|---:|
| Recurrent layers, q k v gate (Q5_K) | 22.2 | 23 GB/s |
| Hyper-connection mix (Q6_K) | 14.4 | 10 GB/s |
| Recurrent layers, output (Q6_K) | 8.4 | 25 GB/s |
| Attention q k v (Q6_K) | 6.3 | 25 GB/s |
| Hyper-connection down and inject (Q8_0) | 5.6 | 33 GB/s |

**The engine already has faster kernels for two of them, switched off on Pascal.** One call each, random weights:

| Matrix | Today | Alternative in the engine | Bits against today's |
|---|---:|---:|---|
| Recurrent q k v gate | 808 us | 291 us, tiled (on from compute capability 8.0) | the same |
| Hyper-connection mix | 213 us | 56 us, rank 256 (on from 7.0) | differ, 1.5e-6 relative |
| Attention q | 592 us | 323 us, today's kernel with L1 caching (below) | the same |

Together that is worth about 28 ms a token, so 11 to 12 tok/s. This is an estimate from single calls, not a measured run.

**The prompt** (22 tokens, 2.56 s): matrix products 52%, experts 34%, hyper-connection mix 12%. The product works in blocks of
16 inputs, so 22 cost as much as 32.

**L1 caching of global loads** is off by default on this chip. A build with `-Xptxas -dlcm=ca` gives the same 32 tokens: the
prompt takes 2.10 s instead of 2.56 and `--repeatable` 211 ms a token instead of 275, but the default decode gets slower, 119 ms
instead of 113. One kernel causes that: today's for the recurrent q k v gate, 1,208 us a call instead of 808. The tiled kernel
that would replace it does not mind (298 us). Most others gain or stay level:

| One call | Without | With L1 caching |
|---|---:|---:|
| Attention q | 592 us | 323 us |
| Attention output | 296 us | 164 us |
| Shared expert, down | 41 us | 20 us |
| Hyper-connection mix, today's kernel | 213 us | 178 us |
| Prompt, 22 inputs: recurrent q k v gate | 18.1 ms | 14.6 ms |

**Existing switches** do not help much: the best is `MAYA_Q4_GPU_FAST=1023` with 105 ms a token, at the cost of accuracy in the
recurrent layers.

**`--repeatable`** was traced too: about 180 of its 262 ms a token are the exact matrix product, `q4k_gemv`. It reads its weights
a byte at a time from VRAM, as the expert kernels did from RAM, so copying rows in blocks first should help there as well.

**Proposed order:** the tiled kernel and L1 caching together, both with today's bits ([done](#m2s-second-results)); a
hyper-connection mix with today's bits at the faster kernel's speed ([done](#m2s-third-results)); the CPU's head rows
([done](#m2s-fourth-results)); the recurrent output ([done](#m2s-fifth-results)); then the exact matrix product for
`--repeatable`.

## M2's second results

23 December 2026, on the ML350. The first item of that order is in.

**What was built**
- **Recurrent layers:** Pascal (compute capability 6.1) takes the engine's tiled kernel for the q k v gate. It is faster for 1 to
  8 inputs, for both of its weight types and both row lengths, 1.6 to 2.7 times, with the same bits.
- **L1 caching:** a build for Pascal alone compiles seven kernel files with `-Xptxas -dlcm=ca`: the matrix products, the exact
  attention, the hyper-connection mix and the experts in RAM. Traces of the model with and without it chose the files; the others
  gain nothing or lose.
- **One load had to change with it.** It reads what other thread blocks of the same launch have just written, which a cache could
  serve stale. It now goes past L1 on Pascal too, as it already did on newer cards.
- No new setting. Builds for newer cards are unchanged.

**Speed** (p2; UD-IQ2_XS one run each, its new decode twice; UD-Q2_K_XL three alternating runs each)

| | Before | After |
|---|---:|---:|
| UD-IQ2_XS: prompt, 22 tokens | 2.56 s | **2.10 s** |
| UD-IQ2_XS: decode | 8.7 tok/s | **10.3 tok/s** |
| UD-IQ2_XS: prompt, `--repeatable` | 2.62 s | **2.11 s** |
| UD-IQ2_XS: decode, `--repeatable` | 3.4 tok/s | **4.5 tok/s** |
| UD-Q2_K_XL, 4,096 positions: prompt | 2.6 s | **2.1 s** |
| UD-Q2_K_XL, 4,096 positions: decode | 7.9 tok/s | **10.0 tok/s** |

The tokens are the same as before: 128 in both modes for UD-IQ2_XS, 48 for UD-Q2_K_XL. The VRAM left for the model is unchanged.

**What is left of M2's bar.** A token takes 97 ms, and 19.0 tok/s allows 53. The largest parts are now the experts (about 30 ms),
the hyper-connection mix (14.6 ms) and the wait for the CPU's head rows (14 ms).

**Tests.** A new one on the card, `q4_gpu_test_gemvx_tiled_device`, holds the tiled kernel to the generic one's bits for 1 to 8
inputs, both types and both row lengths. All 7 CUDA tests pass on the card, the one for the changed load included. Of the 140
Qwen4 tests of the CPU build, 137 pass under WSL and the 3 `test_tiers` on the ML350, as before.

## M2's third results

23 December 2026, on the ML350. The hyper-connection mix, the second item of that order.

**What was built.** A new kernel, `q4k_hc_up_mix_tile`, that gives the bits of today's exact one. That one read every weight for
every token where it lies, a byte at a time. The new one copies the rows and the inputs into the card's shared memory first,
decodes a row once for up to 8 tokens, and spreads the sigmoids over all threads. It is automatic on Pascal, also with
`--repeatable`. No new setting; other cards are unchanged.

What made the difference, found by taking parts out one at a time: in the prompt most of the time went into loading the same
inputs again for every row, and then into threads waiting for the same bank of shared memory. Storing the inputs so that
neighbouring threads read neighbouring places removed that.

| One call, four streams of 2,048 rows | 1 token, before | After | 22 tokens, before | After |
|---|---:|---:|---:|---:|
| Q6_K (UD-IQ2_XS) | 178 us | 54 us | 3,655 us | 403 us |
| Q8_0 (the other files) | 168 us | 73 us | 3,386 us | 417 us |

**Speed** (p2, 32 tokens, alternating runs, median)

| | Before | After |
|---|---:|---:|
| UD-IQ2_XS: prompt, 22 tokens | 2.11 s | **1.84 s** |
| UD-IQ2_XS: decode | 10.4 tok/s | **11.8 tok/s** |
| UD-IQ2_XS: decode, `--repeatable` | 4.7 tok/s | **4.9 tok/s** |
| UD-Q2_K_XL, 4,096 positions: prompt | 2.10 s | **1.89 s** |
| UD-Q2_K_XL, 4,096 positions: decode | 9.8 tok/s | **10.7 tok/s** |

The tokens are the same as before: 128 in both modes for UD-IQ2_XS, 32 for UD-Q2_K_XL. The runs of UD-Q2_K_XL vary by up to
8%, those of UD-IQ2_XS by 3%. The new kernels take 2 MiB of VRAM, which moves about 1,150 more head rows to the CPU.

**What is left of M2's bar.** A token takes 85 ms; 19.0 tok/s allows 53. From a trace (89 ms under the profiler):

| Part | ms a token |
|---|---:|
| Experts, read over the bus | 29.5 |
| Recurrent layers, both products | 17.4 |
| Waiting for the CPU's head rows | 13 |
| Hyper-connections: down and inject 5.6, mix 4.4 | 10.0 |
| Attention products | 5.2 |
| The head's rows on the card | 3.1 |
| Everything else | 11 |

The experts are at the bus's limit: 321 MB a token at about 11 GB/s are 29 ms. No kernel makes that part shorter; computing
some of the experts on the CPU at the same time would. Everything else together takes 55 ms, so it has to shrink as well. The
CPU reads its head rows at 22 GB/s where the RAM gives 57, which makes that wait the largest single item to gain from next.

**Tests.** `mix_tile` holds the kernel to the CPU twin's bits for the 24 types it takes, 1 to 22 tokens, in the emulation at the
three widths; `q4_gpu_test_hc_tile_device` holds it to today's kernel on the card at the model's size. Eleven bugs planted on
purpose were all caught. All 8 CUDA tests pass on the card. Of the 140 Qwen4 tests of the CPU build, 137 pass under WSL and the 3
`test_tiers` on the ML350, as before. The kernels compile for compute capability 6.1, 7.0, 8.0 and 9.0. Not compiled: AMD HIP.

## M2's fourth results

23 December 2026, on the ML350. The rows of the output head that the CPU computes.

**What was built.** The function for Q6_K heads on CPUs with AVX2 now takes four rows at a time, turns the 6-bit codes into exact
weights without converting integers to floats, and asks the memory for the rows ahead in small portions throughout. The bits are
the same as before. A row whose result is zero or not finite is computed again by the generic function, because the shortcut could
give other bits there. No new setting.

| 217,000 rows of 2,048 values, 10 cores | Time | Read at |
|---|---:|---:|
| Before | 13.3 ms | 27 GB/s |
| After | **8.4 ms** | 43 GB/s |
| Reading the rows only | 6.4 ms | 57 GB/s |

**What held it back** was not what it looked like. In the cache the new arithmetic takes a third less time, but on the whole tensor
that alone gained little: a thread that reads four rows at once gets no help from the CPU's own prefetching, so it waited and
computed by turns. Spreading the memory requests brought the gain. The old function would have reached 9.6 ms with two threads a
core; the new one gains nothing from them.

**Speed** (p2, 32 tokens, alternating runs, median)

| | Before | After |
|---|---:|---:|
| UD-IQ2_XS: decode | 11.7 tok/s | **12.6 tok/s** |
| UD-IQ2_XS: decode, `--repeatable` | 4.9 tok/s | **5.1 tok/s** |
| UD-Q2_K_XL, 4,096 positions: decode | 10.6 tok/s | **11.7 tok/s** |

The tokens are the same as before: 128 in both modes for UD-IQ2_XS, 32 for UD-Q2_K_XL. Prompts do not change, they compute one row
of logits.

**What still disturbs it.** In the engine the CPU's rows take 8.5 to 9.3 ms, but 12.5 while the Linux kernel compacts memory: its
thread `kcompactd0` then keeps one CPU busy for seconds at a time. It did so in three of the nine runs that recorded it. Other
programs were not the cause; what starts it is not known.

**What is left of M2's bar.** A token takes 80 ms; 19.0 tok/s allows 53. From a trace on a quiet server (85 ms under the profiler):

| Part | ms a token |
|---|---:|
| Experts, read over the bus | 30.1 |
| Recurrent layers: q k v gate 9.0, output 8.4 | 17.4 |
| Hyper-connections: down and inject 5.6, mix 4.4 | 10.0 |
| Waiting for the CPU's head rows | 7.0 |
| Attention products | 5.2 |
| The head's rows on the card | 3.1 |
| Everything else | 11.8 |

One cheap item is left: the recurrent output, which reads its weights at 25 GB/s. The bar is 27 ms away and the experts take 30, so
most of their time has to go. The CPU is idle while the card computes the layers; it could compute part of a layer's experts at the
same time. That is the next larger piece of work.

**Tests.** The function's test now covers one to three rows left over, odd addresses, several inputs at once, and factors and
inputs that are zero, infinite or not a number, against the canonical dot. It catches all of 16 bugs planted on purpose. All 8 CUDA
tests pass on the card. Of the 140 Qwen4 tests of the CPU build, 137 pass under WSL and the 3 `test_tiers` on the ML350, as before.
The function and its test also build with Microsoft's compiler and pass on Windows.

## M2's fifth results

23 December 2026, on the ML350. The recurrent layers' output, the last cheap item of the section above.

**What was built.** A kernel for Q6_K weights, `q4k_gemvx_q6k_wide`, that gives the bits of today's exact one. A thread of that one
handles a single weight at a time and loads every byte by itself. In the new one a thread loads 8 bytes at a time and decodes the
four codes of a word together. It is automatic on Pascal. No new setting; other cards are unchanged. Only UD-IQ2_XS has this
matrix in Q6_K; in the larger files it is Q8_0, which takes another kernel.

| One call, Q6_K, 4,096 × 2,048 | Time | Weights read at |
|---|---:|---:|
| Before | 273 us | 25 GB/s |
| After | **84 us** | 82 GB/s |
| The new kernel's loads alone | 69 us | 100 GB/s |
| The new kernel with all weights in the cache | 60 us | |

**What held it back.** Instructions, and loads of single bytes: the old kernel spends about 18 instructions on a weight, the new
one 6. The card also starts only about 11 loads a cycle and multiprocessor, no more for one byte than for four. Two other ideas
made it slower: 16 weights a thread at a time, and two rows a thread that share their inputs. The first attempt to save
instructions saved none, which only showed when the compiled code was counted: the compiler had put them back.

**Speed.** In the engine a call takes 95 us instead of 281. That takes 5.7 ms off the card's work for a token, 69.9 instead of 75.6.
The tokens are the same as before: 128 in both modes for UD-IQ2_XS, 32 for UD-Q2_K_XL. The prompt is as fast as before.

UD-IQ2_XS decodes at **13.5 tok/s instead of 12.6** (p2, 32 tokens, three alternating runs each, median). With all 20 threads of
the CPU kept busy by other programs it is 12.0 instead of 11.2, because the CPU computes most of the head.

**What is left of M2's bar.** 19.0 tok/s allows 53 ms a token; about 74 are left. Under the profiler it is 78, made up of the new
trace and, for the wait, the earlier one of a quiet server:

| Part | ms a token |
|---|---:|
| Experts, read over the bus | 29.5 |
| Recurrent layers: q k v gate 9.0, output 2.8 | 11.8 |
| Hyper-connections: down and inject 5.6, mix 4.4 | 10.0 |
| Waiting for the CPU's head rows | 7.0 |
| Attention products | 5.2 |
| The head's rows on the card | 3.1 |
| Everything else | 11.7 |

It was not the last cheap item after all. Three more products read their weights far below the memory's rate. At 85 GB/s they
would save about 9 ms together (an estimate):

| Product | Reads at | Would save | Why it is slow |
|---|---:|---:|---|
| Hyper-connections, down and inject (Q8_0) | 33 GB/s | 3.4 ms | each row loads all 8,192 inputs again: 32 KB for 8.7 KB of weights ([done](#m2s-sixth-results)) |
| Recurrent layers, q k v gate (Q5_K) | 58 GB/s | 2.8 ms | not known: a trial with 27% fewer instructions was only 4% faster |
| Attention (Q6_K) | 43 GB/s | 2.5 ms | not looked at yet |

That would still leave 12 ms, and they have to come from the experts. The CPU is idle while the card computes the layers; it could
compute part of a layer's experts at the same time.

**Tests.** `q6k_wide` holds the kernel to the old one's bits in the emulation at the three widths: every code and scale; factors and
inputs that are zero, very small, infinite or not a number; every way to store the result; and the launches it must leave to other
kernels. It catches all of 41 bugs planted on purpose and is clean under the address and undefined-behaviour checkers.
`q4_gpu_test_gemvx_tiled_device` compares both on the card, for 1 to 8 inputs. All 8 CUDA tests pass on the card. Of the 140 Qwen4
tests of the CPU build, 137 pass under WSL and the 3 `test_tiers` on the ML350, as before. The kernel compiles for compute
capability 6.0, 6.1, 7.0, 8.0 and 9.0. Not compiled: AMD HIP.

## M2's sixth results

24 December 2026, on the ML350. The hyper-connections' down and inject product, the largest of the three items above.

**What was built.** A kernel for Q8_0 weights, `q4k_dec_q8_0_wide`, that gives the bits of today's. That one has a work-group for
every row, which loads all 8,192 inputs again. In the new one two work-groups a multiprocessor share the rows evenly, each with
one copy of the inputs in shared memory. A thread loads 8 bytes at a time and turns the codes into floats without a conversion.
It is automatic on Pascal, for 1 to 8 tokens. No new setting; other cards are unchanged. The output head's mixer and a small
matrix of the recurrent layers have the same type and take it too.

| One call, one token | Before | After | A plain read |
|---|---:|---:|---:|
| Down and inject, 8,192 × 260 | 67.3 us | **25.4 us** | 23.4 us |
| Recurrent layers, 4,096 × 64 | 8.0 us | **4.1 us** | |
| In the engine: down and inject | 69.5 us | **28.8 us** | |
| In the engine: recurrent layers | 8.0 us | **7.1 us** | |

**A kernel's code takes time to read as well.** In the engine dozens of other kernels run between two calls of one. By then its
instructions have left the card's cache, and they come from video memory again, about 5 us for 1,000 of them. A benchmark that
calls one kernel in a row does not show it: the new kernel's first form took 26 us there and 32 in the engine. With the row length
fixed when it is compiled, its code is a quarter shorter and the call takes 29. The recurrent layers' q k v gate loses about 12 of
its 298 us this way.

**Speed** (p2, 32 tokens, on a quiet server; UD-IQ2_XS three alternating runs each, median; UD-Q2_K_XL one run each)

| | Before | After |
|---|---:|---:|
| UD-IQ2_XS: decode | 13.5 tok/s | **14.1 tok/s** |
| UD-Q2_K_XL, 4,096 positions: decode | 11.8 tok/s | **12.2 tok/s** |

The card's work for a token is 66.6 ms instead of 69.9. The tokens are the same as before: 128 in both modes for UD-IQ2_XS, 32 for
UD-Q2_K_XL. Prompts and `--repeatable` use other kernels for this product and are as fast as before.

**What is left of M2's bar.** A token takes 71 ms; 19.0 tok/s allows 53. From the new trace (75 ms under the profiler):

| Part | ms a token |
|---|---:|
| Experts, read over the bus | 29.5 |
| Recurrent layers: q k v gate 8.9, output 2.8 | 11.8 |
| Waiting for the CPU's head rows | 7.0 |
| Hyper-connections: mix 4.4, down and inject 2.3 | 6.7 |
| Attention products | 5.2 |
| The head's rows on the card | 3.1 |
| Everything else | 11.5 |

Three products still read their weights far below the memory's rate. At 85 GB/s they would save about 6 ms together (an estimate):

| Product | Reads at | Would save | What is known |
|---|---:|---:|---|
| Recurrent layers, q k v gate (Q5_K) | 58 GB/s | 2.8 ms | reading its code is 0.4 ms of that; fewer instructions alone helped little |
| Attention (Q6_K) | 43 GB/s | 2.5 ms | not looked at yet |
| Shared expert, gate and up (Q8_0) | 41 GB/s | 1.1 ms | a work-group a row, as down and inject had; the new kernel's form suits it |

The other 12 ms have to come from the experts. The CPU is idle while the card computes the layers; it could compute part of a
layer's experts at the same time ([done](#m2s-seventh-results)).

**Tests.** `test_dec_q8_wide` holds the kernel to the old one's bits in the emulation at the three widths: every code; factors and
inputs that are zero, very small, infinite or not a number; from one row to more than a work-group takes; 1 to 8 tokens; every way
to store the result; and which launches the launcher gives it. It catches all of 55 bugs planted on purpose and is clean under
the address and undefined-behaviour checkers. `q4_gpu_test_dec_multi_device` compares both on the card at four sizes and prints
their times. All 8 CUDA tests pass on the card. Of the Qwen4 tests of the CPU build, now 143, 140 pass under WSL and the 3
`test_tiers` on the ML350, as before. The kernel compiles for compute capability 6.0, 6.1, 7.0, 8.0 and 9.0. Not compiled: AMD
HIP.

## M2's seventh results

24 December 2026, on the ML350. The routed experts, the largest part of a token: the CPU now computes a part of them while the
card computes the others.

**What was built**
- **The CPU's side** (`q4_dev_lane_fast.cpp`): experts in the arithmetic of the card's fast passes, bit for bit, with AVX2. It
  takes the six types of the three files planned for 2 GB: IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS and Q4_K.
- **The hand-over** (`q4_dev_moe_share.cpp`, `gpu/q4k_moe_share.h`): after the router the card writes the chosen experts and the
  layer's input into pinned memory, and then a flag. The CPU's threads wait for it, compute the first experts of the token and
  answer with a flag of their own. The card meanwhile computes the other experts and the shared expert, and waits for that answer.
  A token stays one captured graph.
- **The split** is measured at every start, in about a second: the MoE part of all layers with 0 to 8 of a token's experts on the
  CPU, with one thread a core and with all threads of the CPU but one. `MAYA_Q4_GPU_RAM_EXPERTS`, until now for FITQ only, sets
  the number of experts by hand.
- **When:** only on a card that holds no routed expert (the small card's start), for steps of up to 8 tokens, on a CPU with AVX2,
  and not with `--repeatable`. Everywhere else nothing changes.
- **The same bits for every split,** so the same tokens as before.

**Speed** (three alternating runs each, median; the 128 tokens one run each)

| | Before | After |
|---|---:|---:|
| UD-IQ2_XS, p2, 32 tokens: decode | 14.1 tok/s | **20.0 tok/s** |
| UD-Q2_K_XL, 4,096 positions, p2, 32 tokens: decode | 12.3 tok/s | **18.1 tok/s** |
| UD-IQ2_XS, 128 tokens of p1, p2 and p3: decode | 13.7, 13.7, 13.7 tok/s | **19.4, 19.3, 19.5 tok/s** |

**So M2's bar of 19.0 tok/s is met,** on all three prompts. The tokens are the same as before: 128 for each of them and with
`--repeatable`, 32 for UD-Q2_K_XL. Prompts and `--repeatable` are as fast as before.

UD-Q2_K_XL's runs scatter, from 16.0 to 18.6 tok/s: while a model has just been loaded afresh, the Linux kernel may still compact
memory. The engine may then also measure a split that is not the best, and it keeps that until the next start. In one more run it
took 5 experts to the CPU instead of 6 or 7 and got 15.1 tok/s.

**Who is faster at an expert.** UD-IQ2_XS has two kinds of layers; the CPU works on 6 at a time:

| One expert | 24 layers: IQ2_XS, IQ2_S (942 KB) | 16 layers: IQ2_S, IQ3_XXS (1,073 KB) |
|---|---:|---:|
| The card, reading it over the bus | 88 us | 99 us |
| The CPU, 10 threads | 48 us | 54 us |
| The CPU, 18 threads | **41 us** | **46 us** |
| The CPU, only reading it | 17 us | 19 us |

So on this Xeon the arithmetic is the limit, not the RAM. The best split is 6 on the CPU and 2 on the card (6 or 7 for
UD-Q2_K_XL). The test on the card times the routed experts of a layer, without the shared one:

| Experts on the CPU | 0 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|
| 10 threads | 745 us | 410 us | 319 us | 317 us | 365 us | 410 us |
| 19 threads | 745 us | 410 us | 320 us | **275 us** | 314 us | 356 us |
| 20 threads | 745 us | 413 us | 328 us | 300 us | 342 us | 362 us |

With all 20 threads of the CPU at work, every interruption of one of them holds up the whole layer. So one is left free.

**What is left of a token.** It takes 50 ms. From the new trace (55 ms under the profiler, where the start chose 10 threads):

| Part | ms a token |
|---|---:|
| Recurrent layers: q k v gate 8.9, output 2.8 | 11.8 |
| Experts: the card's two 8.6, waiting for the CPU's six and adding them up 2.0 | 10.6 |
| Waiting for the CPU's head rows | 7.4 |
| Hyper-connections: mix 4.4, down and inject 2.3 | 6.7 |
| Attention products | 5.2 |
| The head's rows on the card | 3.1 |
| Everything else | 10.5 |

The card needs about 295 us for its two experts and the shared one, the CPU 275 for its six with 19 threads. So the card's part of
a layer is the longer one now, and a faster shared expert would count in full. The three products listed in [M2's sixth
results](#m2s-sixth-results) would still save about 6 ms together (an estimate); they belong to M4. The wait for the head needs
more of its rows on the card: the CPU reads 348 MiB of them for every token. M3's requantized matrices would make that room.

**Tried and left out**
- **Unpacked experts:** 4 bits for each weight instead of the file's codebooks take the arithmetic to about half, but then the RAM
  is the limit: 38 us an expert, for 18 GB more RAM.
- **Fetching the next rows early,** with larger pieces of work: 2 to 3% less of the CPU's part, which the card's part hides.

**Found on the way**
- The lookups first loaded 32 bytes around each entry of the formats' tables, which often crosses a cache line or a page. Loading
  each entry alone made the CPU's part 5 to 8% faster.
- The test on the card found a fault that the emulation cannot show: when a token was given up halfway, the CPU's signal to let
  the card go could overwrite an answer that the card had not read yet, and the card waited forever. The card now takes any later
  signal as well.
- With no expert in VRAM and no room there for one, the engine still copied every token's choices to the CPU and looked for
  experts to swap. It no longer does.
- The 3 `test_tiers` programs that failed under WSL did so because the engine detects WSL and keeps experts in another kind of
  memory there. In a namespace where `/proc` does not name WSL they pass, so the whole suite now runs on the development PC.
  Whether that mode has a fault of its own is open.

**Tests.** `test_lane_fast` holds the CPU's code to the card's passes in the emulation at the three widths: every type, both
precisions, 1 to 8 tokens, inputs that are zero, very small, infinite or not a number, and any number of threads. `test_moe_share`
covers the hand-over: every split, errors on either side, a token given up while the card waits, and small models from start to
end. Of the bugs planted on purpose they catch every one that can show in the emulation. Both sides are clean under the address,
undefined-behaviour and thread checkers. On the card, `q4_gpu_test_lane_fast_device` and `q4_gpu_test_moe_share_device` repeat
this with the real kernels at the real sizes.

All 10 CUDA tests pass on the card, and all 149 Qwen4 tests of the CPU build pass under WSL. The kernels compile for compute
capability 6.0, 6.1, 7.0, 8.0 and 9.0. Not compiled: AMD HIP. Ctrl-C ends the engine as before. Killed while the card waits for
the CPU, the driver takes 2 s longer to free the card (3.8 s), and the next run gives the right tokens.

## M5's first results: prompts

24 December 2026, on the ML350. How fast a prompt is read, up to 32K tokens. Longer contexts did not fit yet
([they do now](#m5s-second-results-contexts-of-64k-and-128k)).

**Where the time went.** With steps of 32 tokens a prompt took 68.8 ms a token: 34.9 for the experts, 30.4 for the products of
the dense matrices and 3.5 for the rest. In longer prompts the attention came on top, because it reads the context from RAM.

**What was built**
- **Products for the card** (`gpu/q4k_gemm_wide.h`, `gpu/q4k_hc_wide.h`, for Pascal): the weights are read eight bytes at a
  time and unpacked once for eight tokens, without the conversions this card is slow at. The same bits as before.
- **A prompt's experts on the CPU.** Tokens of a step that want the same expert are multiplied together, so its weights are
  unpacked once for up to eight of them. In a step of 64 tokens an expert that is wanted at all is wanted by 4.7 on average.
- **Two steps at once.** While the CPU computes the experts of one step, the card computes a layer of the next. Both use the
  same scratch memory but for what a layer hands from its first half to its second, 41 KB a token.
- **The context in blocks** (`gpu/q4k_attn_near.h`). The KV pages stay in RAM. A step copies a layer's pages to the card, four
  at a time, and all its tokens use them there. Before, the attention read them again for every four tokens, two bytes at a
  time. Beyond 2,048 tokens of context each token keeps cells of its own choice, and the kernel is made for that.
- **Steps of 64 tokens instead of 32.** The exact attention, which prompts here no longer use, had 34 MB of the card reserved
  for 32 tokens at a time. It now takes 8 at a time, with the same bits, and that pays for the longer steps.

**Speed** (UD-IQ2_XS unless noted; before: commit `34240026`)

| | Before | After |
|---|---:|---:|
| 22 tokens (p2) | 1.84 s | **0.34 s** |
| 256 tokens | 17.8 s (14.4 tok/s) | **1.89 s (135 tok/s)** |
| 2,539 tokens | 221 s (11.5 tok/s) | **19.5 s (130 tok/s)** |
| 7,597 tokens | not measured | **62.3 s (122 tok/s)** |
| 31,960 tokens | not measured | **308 s (104 tok/s)** |
| UD-Q2_K_XL, 4,096 positions, 256 tokens | 18.4 s (13.9 tok/s) | **1.96 s (130 tok/s)** |

Alternating runs on a quiet server, medians of three for 256 tokens and of two for UD-Q2_K_XL and the new time of 2,539; the
others are single runs. Writing is as fast as before: 51.7 ms a token after 256 tokens, where it was 52.0. The prompt of 31,960
tokens is the first of 2gbVramStrata's three long ones: asked for the password hidden a tenth of the way in, the model gave it.

**The products on the card** (one call for 32 tokens; the new kernels in a file of their own, see below)

| Product | Before | After | |
|---|---:|---:|---:|
| Recurrent layers, q k v gate (Q5_K, 2,048 × 12,288) | 15,056 us | **2,064 us** | 7.3 times |
| Recurrent layers, output (Q6_K, 4,096 × 2,048) | 5,395 us | **924 us** | 5.8 times |
| Attention, q (Q6_K, 2,048 × 8,192) | 10,839 us | **2,376 us** | 4.6 times |
| Hyper-connections, down and inject (Q8_0, 8,192 × 260) | 866 us | **184 us** | 4.7 times |
| Hyper-connections, mix (Q6_K), 16 tokens | 292 us | **110 us** | 2.7 times |
| Shared expert, gate (Q8_0, 2,048 × 512) | 408 us | **147 us** | 2.8 times |
| Router (F32, 2,048 × 256) | 1,372 us | **100 us** | 13.7 times |

**The attention** (one layer, 64 tokens; every row gives the same bits)

| Tokens of context | 1,064 | 2,564 | 7,064 | 12,288 |
|---|---:|---:|---:|---:|
| The old kernel, 16 bytes at a time from RAM | 11.4 ms | 49.6 ms | 50.2 ms | 51.1 ms |
| The old kernel on blocks copied to the card | 5.2 ms | 17.2 ms | 18.3 ms | 20.0 ms |
| The new kernel on blocks | **2.4 ms** | **4.7 ms** | **6.0 ms** | **7.6 ms** |

**What made these fast,** found by trying about forty variants on the card:
- **Registers.** The first Q6_K kernel was hardly faster than the old one (4.3 ms instead of 5.4). It needed more registers than
  the compiler may use when two work-groups share a core, and one table was read at an index known only at run time. Both put
  values into slow memory. With its state shared by a thread's rows it takes 0.9 ms. The attention's first version had the same
  fault in one loop: 3.9 ms, and 3.0 without it.
- **Small work-groups:** four to seven of 64 or 128 threads a core instead of two of 256, so that one works while another waits
  for memory.
- **Short code:** a loop written out four times as long is a third slower, because it no longer fits the core's instruction
  cache.
- **The other way of loading.** On Pascal, Maya's build lets most kernels keep loaded values in the core's cache
  (`-dlcm=ca`). These kernels lose up to a third of their speed that way, so they are compiled without it.

**The answers can differ from before.** On the small card, a prompt's experts now take the arithmetic that writing has always
used. Before, a prompt took the exact one. The same goes for the attention of a prompt's last step when that has 9 to 15 tokens.
The results agree closely, but where two tokens are nearly equally likely the choice can change: p1, p2 and p3 give other words
after 8, 2 and 27 tokens. The 16 tokens after 2,539 are the same as before, and `--repeatable` gives the same bits as before.
Against the exact arithmetic, over 1,499 tokens of a text with code (`--kld`):

| | Mean KL | Same first choice | Perplexity |
|---|---:|---:|---:|
| Exact (`--repeatable`) | | | 2.284 |
| Prompts before | 0.0005 | 99.6% | 2.283 |
| Prompts now | 0.0029 | 97.9% | 2.289 |
| Writing, before and now | 0.0030 | 98.2% | 2.288 |

So prompts are now as far from the exact arithmetic as writing has always been, and a little further than they were.

**What the answers do not depend on:** the length of a step, whether the context is in RAM or on the card, the size of a block,
and how the work is split between CPU and card. The logits after prompts of 2,539 and 7,597 tokens and in the five tokens written
after them are the same bits with steps of 32, 64 and 128 tokens, and with the context read directly or by blocks.

**What is left of a prompt token** (2,539 tokens, steps of 64, from a trace): 7.3 ms, of which 5.5 for the dense products, 0.4 for
the attention, 0.4 for the recurrent layers' state, 0.6 waiting for the CPU and 0.4 for the rest.

**Tried and left out**
- **The CPU's weights made positive,** so that each token needs fewer operations: 31 instead of 51 for 256 weights. On the Xeon
  it is faster for four or more tokens an expert and slower for one, and a whole layer of 16 or 32 tokens came out 4 to 6%
  slower.
- **Sixteen tokens at a time** in the card's products: no faster than eight.
- **Steps of 128 tokens** read 6 to 10% faster still (`MAYA_Q4_GPU_UBATCH=128`), but leave the card room for 6,400 rows of the
  output head instead of 28,800, about 1 ms more for every token written. (Taken where they fit
  [since then](#m5s-second-results-contexts-of-64k-and-128k).)

**What is open for long contexts** (both [done](#m5s-second-results-contexts-of-64k-and-128k))
- **64K and 128K tokens do not fit:** with all of the output head on the CPU the start is still 134 and 297 MiB short. Of the
  163 MiB that every 64K tokens take, 160 are the raw keys of the attention's indexer. In RAM, like the KV pages, they would
  leave room for both.
- **Writing slows down behind a long prompt:** 52 ms a token at 256 tokens of context, 65 at 2,539, 75 at 7,597 and 122 at 31,960.
  A token's own attention still reads the context over the bus, two bytes at a time. Not profiled yet.

**Tests.** `test_gemm` (`wide`) and `test_hc` (`mix_wide`) hold the new kernels to the old ones' bits in the emulation at the
three widths, `test_lane_fast` the CPU's code for up to eight tokens an expert, and `test_moe_share` the hand-over with two steps
at once, errors on either side and small models from start to end. On the card, `q4_gpu_test_gemm_wide_device`,
`q4_gpu_test_hc_tile_device`, `q4_gpu_test_moe_share_device` and `q4_gpu_test_attn_near_device` compare the real kernels at the
real sizes, the attention also with one written out for the host. Of 104 bugs planted in the new code the tests catch 103, and
the other one changes nothing that is read. The memory, undefined-behaviour and thread checkers find nothing in the hand-over
and the CPU's code. The whole Qwen4 suite passes on the PC (149 of 149), and so do the 12 card tests. The new files compile for
compute capability 6.0 to 9.0.

## M5's second results: contexts of 64K and 128K

25 December 2026, on the ML350. Contexts of 64K and 128K tokens fit the card. Prompts of 64,000 and 120,000 tokens are read,
and writing behind them costs little more than behind a short prompt.

**What was built**
- **The index keys in RAM.** Of all that grows with the context on the card, nearly everything was one table of the
  attention's indexer, 160 MiB for every 64K tokens. A step only writes it. It is read when a conversation is cut back inside
  a group of four tokens, copied or saved. The small card's start now keeps it in RAM with the KV pages. In contexts that
  fitted before, the room goes to rows of the output head.
- **Choosing the cells to attend to** (`gpu/q4k_qsa_rows.h`). For every token the card compares the whole context, one key for
  each four tokens, and the keys lie in RAM. It fetched each key four times, two bytes at a time, and that was why writing
  slowed down behind a long prompt. Now it fetches a key once, 16 bytes at a time.
- **The attention of a written token** (`gpu/q4k_attn_rows.h`): the same for the 2,048 cells it has chosen.
- **The choice for a prompt's tokens** (`gpu/q4k_qsa_p4.h`): keys fetched 16 bytes at a time, once for 32 tokens instead of 16,
  and a fifth of the exchanges between threads.
- **The output head's rows on the card.** More rows on the card first made writing slower: it read them a byte at a time and
  took longer for them than the CPU for all the others. The kernel that prompts have used since M5's first results gives the
  same bits, so it now computes them too. Everything else that is exact for one token uses it as well.
- **Steps of 128 tokens** for prompts where the card has room for them, else 64 as before. A step copies the context to the card
  once, so longer steps save the more the longer the context is.

**Speed** (UD-IQ2_XS; before: commit `9bad7c53`)

| Tokens of context | Prompt, before | After | A written token, before | After |
|---|---:|---:|---:|---:|
| 256 | 1.89 s (136 tok/s) | **1.76 s (146)** | 52.3 ms | **50.4 ms** |
| 2,539 | 19.4 s (131) | **18.3 s (139)** | 63.5 ms | **53.0 ms** |
| 7,597 | 62.2 s (122) | **57.0 s (133)** | 73.7 ms | **52.2 ms** |
| 31,960 | 308 s (104) | **256 s (125)** | 122 ms | **57 ms** |
| 63,960 | did not start | **547 s (117)** | | **59 ms** |
| 119,960 | did not start | **1,137 s (106)** | | **64 ms** |

Medians of three alternating runs for 256 tokens, single runs for the others, with 16 to 64 tokens written. Each of the three long
prompts asks for the password hidden a tenth of the way in, and the model gave it every time.

**Beside 2gbVramStrata,** with the same model file and prompts (the means of its runs of 23 and 24 December: its `BENCH-2GB.md`,
Appendixes X and Y; this table first had its older numbers, which were much lower):

| Tokens | Prompt, Maya | Strata | Writing without a draft, Maya | Strata | Strata with its draft |
|---|---:|---:|---:|---:|---:|
| 31,960 | **125 tok/s** | 96.6 tok/s | 17.6 tok/s | 17.1 tok/s | **19.6 tok/s** |
| 63,960 | **117** | 91.3 | 16.9 | 16.7 | **19.7** |
| 119,960 | **106** | 85.1 | 15.7 | 15.8 | **19.5** |

Maya reads long prompts 1.2 to 1.3 times as fast. Without a draft the two write equally fast; Strata's draft makes it 1.1 to 1.2
times as fast there, and Maya does not draft on this card yet (M6).

**One layer on the card,** the KV pages in RAM (every row gives the same bits)

| | Before | After |
|---|---:|---:|
| A written token chooses its cells, 8,001 tokens of context | 1.55 ms | **0.10 ms** |
| ... 64,002 tokens | 12.4 ms | **0.50 ms** |
| ... 120,001 tokens | 23.1 ms | **0.89 ms** |
| Its attention over 2,048 cells | 0.94 ms | **0.43 ms** |
| 64 tokens of a prompt choose theirs, 120,064 tokens | 43.6 ms | **5.2 ms** |
| The output head (once a token, not a layer): 61,952 rows, from a trace | 9.8 ms | **3.3 ms** |

**The answers are the same as before.** After prompts of 2,539 and 7,597 tokens, the logits of 16 tokens are the same bits as
those of commit `9bad7c53`. Steps of 64 and of 128 tokens give the same tokens.

**Also gained**
- `--repeatable` writes 1.9 times as fast: 104 ms a token instead of 197, the same tokens.
- UD-Q2_K_XL now starts with contexts of 32K and 128K. Before, 32K was refused. It keeps steps of 64 tokens, because longer ones
  leave it no room.

**What still grows with the context**
- **Reading a prompt:** with steps of 64 a token took 8.3 ms at 6,000 tokens of context and 13.9 at 117,000. Steps of 128 read
  all 119,960 in 1,137 s instead of 1,329. A step still copies the whole context to the card for each of the ten attention
  layers, and its tokens together choose only a part of it: with steps of 64, 47% of the cells at 28,672 tokens and 24% at
  118,784. Copying only those would save up to about a tenth there (an estimate).
- **Writing:** the keys, 64 bytes a token of context and layer. At 120,000 tokens the bus needs 7 ms for them.

**Tried and left out**
- **Asking for a chunk's rows while the one before is worked on:** no faster, the bus is the limit.
- **More threads or fewer** for a prompt's choice (128 instead of 256 a work-group): 5% faster there, for a second form of the
  staging of 8-bit keys.

**Tests.** `test_qsa` (`qsa_rows`) and `test_attn` (`attn_rows`) hold the new kernels to the old ones' bits in the emulation at the
three widths, with every finite FP16 value. `test_tiers` covers the memory plan, the length of the steps, and the raw keys in RAM:
after cuts inside a group, a copy, a saved state and a restore, the state has to be that of a sequence which got the same tokens at
once. On the card, `q4_gpu_test_kv_rows_device` compares the kernels at the real sizes up to 131,072 tokens, those of a prompt with
the same sums on the host. Of 81 bugs planted in the new code the tests catch 75, and the other six change nothing that is used.
The whole Qwen4 suite passes on the PC (149 of 149), and so do the 13 card tests. The address and undefined-behaviour checkers
find nothing in the two new kernels. The new files compile for compute capability 6.0 to 9.0.

## Stage A's results: the agentic tests

26 December 2026. The numbers, beside 2gbVramStrata's, are in [BENCH-2GB.md](BENCH-2GB.md). The tests are in
[bench/2gb/agentic/](../bench/2gb/agentic/README.md).

**What was built**
- **Chats set aside in place** (`seq_park`, `src/qwen4moe/q4_dev_backend.cpp`). With all KV pages in RAM, a chat that another
  request interrupts keeps its pages where they are; only the recurrent state and the indexer's keys are copied. On such a card this
  needs no setting, and up to 16 chats are kept within a quarter of the free RAM.
- **Which chat and which restore point goes first** (`q4_convo.cpp`): the one that costs least to read again. Restore points lie
  close together near the end of a chat and ever further apart before it, and there is one where a prompt parts from a kept chat.
- **Recorded steps within the card's room.** Only steps that come again and again are recorded, and with less than 24 MiB free the
  oldest makes room. Before, long sessions ran out of the card's memory.
- **The server's billing line** (`serve/frontend.py`): the checksums that Claude Code puts at the start of its system prompt are
  made the same in every session, so the text after them need not be read again.

**Tests.** The Qwen4 suite passes on the PC (149 of 149), and the contract test on the PC and on the card (44 of 44), there with
the KV pages in RAM and without. `q4_real_aside` holds a chat set aside on the real model to one that never was. Of 62 bugs planted
in the new code the tests catch 60, and the other two change nothing. Two modules of the server's own tests fail on this machine,
as they do in the original code ([BENCH-2GB.md, D2](BENCH-2GB.md#d2-the-servers-own-tests)).

**Next**
- **M6, drafting.** It is what 2gbVramStrata has ahead where an answer is long.
- **The short end of a prompt,** about 0.2 s in every request.

## M6's first results: drafting

27 December 2026. The model's own drafter (its MTP block) now runs on the 2 GB card beside the model.

**What was built**
- **The drafter's output head is shared with the CPU,** like the model's. The card computes its rows, the CPU the next ones, up to
  the part of the vocabulary that the recent text needs, and the draft is picked from both.
- **Drafts are undone from notes.** When a draft is refused, the recurrent state must go back. Before, each token checked needed a
  copy of that state, 63 MiB, for which this card has no room. Now the state is written after the first token only, and for each
  draft the card notes what it would change, 4 MiB. The drafts kept are then applied from the notes, with the same bits
  (`q4a_gdn_log`, `MAYA_Q4_GPU_WINDOW_LOG`).
- **A faster exact Q5_K product on Pascal,** reading 16 bytes at a time, for one or two tokens: a 12,288 x 2,048 matrix takes 227
  µs instead of 305 for one token, and 284 instead of 503 for two.

**The comparison.** UD-IQ2_XS, a context of 131,072, 128 tokens of p1, p2 and p3, greedy. The median of three runs, tok/s:

| | p1 | p2 | p3 |
|---|---:|---:|---:|
| Without drafting | 20.4 | 20.4 | 20.3 |
| Drafter loaded, not used | 19.7 | 19.7 | 19.7 |
| **One draft a step** | **22.3** | **23.0** | **21.7** |
| Up to two | 20.4 | 22.2 | 19.8 |
| Up to three (the default) | 20.1 | 23.8 | 19.2 |
| 2gbVramStrata's M6 | 20.3 | 23.1 | 21.6 |
| Drafts kept, one a step | 56 of 63 | 61 of 65 | 55 of 65 |

- One draft a step is 7 to 13% faster than no drafting. On p1 it is ahead of 2gbVramStrata, on p2 and p3 level with it.
- With drafting and without, the text is the same, token for token, on the three prompts and for every length of the drafts.
- **The default of up to three drafts is not right for this card:** slower than no drafting on p1 and p3.
- The drafter takes room from the output head: 17,280 of its rows are on the card instead of 47,488. That costs 3%.
- All runs had seven of a token's eight experts on the CPU, with 19 threads. Left to itself, the start once chose five experts and
  10 threads, and wrote more slowly (17.6 tok/s, on another prompt).

**Tests.** `q4t_window.h` holds windows with notes to windows with whole copies, byte for byte: rows, drafts and states, for every
number of drafts kept, and with a copy, a restore point, a chat set aside or a new start right after. It runs in the emulation at
three widths and on the card (`q4_real_window`). `gdn_window` and `q5k_wide` test the new kernels. All 16 bugs planted in the backend
are caught, and six of seven in the fast kernels; the seventh changes nothing. The whole Qwen4 suite passes: 156 tests on the
PC, with one skipped that needs the real model, and `q4_golden`, which needs `numpy`, on the ML350. Both card tests pass.

**Next:** a cheaper step of two tokens (below), and the length of the drafts chosen for this card.

## M6's second results: a cheaper step of two tokens

27 December 2026. A step that checks one draft computes two tokens. It took 75 ms, where one token takes 50. Of the 23 to 25 ms that
the second token adds, the experts on the CPU take 8.5, the CPU's rows of the output head took 5, and the card the rest.

**What was built**
- **The CPU's rows of the head for two tokens at once** (`q6k_pair_avx2`, `src/qwen4moe/q4_dev_lane.cpp`). The weights were read
  once but made into numbers once for each token. Now that is done once: 10.1 ms instead of 13.3 for 231,040 rows, the same bits.
- **The Q6_K product for two tokens at once on Pascal** (`q4k_gemvx_q6k_wide`): 4096 x 2048 takes 113 µs instead of about 165.
- **The number of drafts by what they are worth** (`draft_len_by_rate`, `src/qwen4moe/q4_draft.cpp`). By default the engine offers
  more drafts after each success, whatever they cost, and here a third token costs 32 ms. On a small card it now takes the number
  that writes the most tokens a second, from the measured times and how often each draft is kept.

**Measured** as before, both engines in one slot, the median of three runs, tok/s:

| | p1 | p2 | p3 |
|---|---:|---:|---:|
| One draft a step, before | 22.4 | 23.0 | 21.9 |
| **One draft a step, now** | **23.6** | **24.3** | **23.0** |
| The default, before | 20.1 | 23.7 | 19.2 |
| **The default, now** | **23.7** | **24.3** | **23.0** |
| 2gbVramStrata's M6 | 20.3 | 23.1 | 21.6 |

- A step of two tokens is 4.4 to 4.8 ms shorter, so about 70 ms instead of 75 (from the time of whole answers).
- The text is the same as before, token for token. One token alone takes as long as before.
- Against no drafting (20.4, 20.4 and 20.3) the default is now 13 to 19% faster.
- With the experts' split left to the engine it chose six on the CPU, with 19 threads: 23.1, 24.1 and 22.6 tok/s.

**Looked at and left**
- **Another split of the experts for two tokens.** Seven of eight on the CPU is best for one token and for two; six is as good
  within 1%, five and eight cost 8 to 11% more time.

**Tests.** `q6k_wide` (`test_gemvx`) covers two columns, `matrix` (`test_dev_lane`) two inputs, `test_draft` the choice of the
number and that no answer depends on it. Of 21 bugs planted, 19 are caught; the other two only make the CPU take its slow path,
which has the same bits. The whole Qwen4 suite passes: 156 tests on the PC, one of them skipped for want of the real model, and
`q4_golden` on the ML350. Both card tests pass.

**Next**
- **When to draft:** done on 28 December 2026 ([below](#m6s-third-results-when-to-draft)). The agentic tests ran again with
  drafting on 27 December 2026
  ([BENCH-2GB.md](BENCH-2GB.md#the-same-tests-with-drafting)): the text is the same, writing 5 to 19% faster, reading 5 to 8%
  slower. In long answers more than half of the steps had no draft.
- **The drafter's reading of prompts:** done on 28 December 2026 ([below](#m6s-fourth-results-reading-with-the-drafter)).
- **The drafter's step,** 7 ms: it waits for the CPU's rows of the head before it starts. The card could begin with its own
  best guess.

## M6's third results: when to draft

28 December 2026. In long answers more than half of the steps had no draft. A temporary engine noted, for each token of real
answers, what the drafter would propose, how sure it was, and how likely the draft was to be kept. Every rule could then be
worked out from the same answers.

- **The rule is close to the best there is.** A step with a draft takes about 82 ms in short answers and 90 ms in the long one,
  drafting included, where a step without takes 50 to 52. In the long answer 71% of the first drafts would be kept. By those
  costs other floors for the drafter's confidence change little, and even knowing each draft's chance in advance would gain
  about 5% at most. Faster writing has to come from a cheaper second token or a cheaper draft.
- **It gave up after a few slow steps.** The engine kept a moving average of each step's time. A slow step with a draft raised it,
  the drafts stopped, and only every 16th step tried again. Now it takes the middle one of the last five times
  (`middle_time`, `src/qwen4moe/q4_draft.cpp`), and tries every 4th step while it has few times.
- **Drafts drawn from the drafter's own probabilities** (`draft_row`, which the card's backend lacks) were built, measured and left
  out: no clear gain, and a sampled answer would no longer be the one written without drafting.

**Measured:** C1 and C3 at a fifth of its length, two seeds, two rounds, 19 threads, tok/s over all tokens:

| | Before, round 1 | Now, round 1 | Before, round 2 | Now, round 2 |
|---|---:|---:|---:|---:|
| C3, first seed | 19.6 | 19.9 | 19.9 | 20.0 |
| C3, second seed | **18.1** | **20.0** | 19.9 | 19.9 |

In the bad run the old rule offered 688 drafts, otherwise 834. So a normal run is as fast as before, and the bad ones go away.

**Tests.** `test_draft` has a backend whose steps with a draft are slow now and then: the old rule keeps 23 drafts, the new one
197. The checks that measure real time now have three tries, as a busy machine could fail them.

## M6's fourth results: reading with the drafter

28 December 2026. The drafter reads every prompt along with the model, and that made reading 5 to 8% slower. Now it costs 0.5%.

**Where the time went.** A temporary engine left out parts of the drafter's reading. A prompt of 7,623 tokens, medians:

| | Seconds |
|---|---:|
| Without drafting | 58.2 |
| With drafting | 62.0 |
| ... the drafter not reading at all | 58.5 |
| ... only its first step: each token's embedding joined with the model's state | 61.6 |

So the first step took 3.1 s and the card's memory that the drafter needs cost 0.3 s. That step is one product,
4,096 x 2,048 for four rows a token. Its weights are Q4_K, a type that UD-IQ2_XS has only in the drafter, and
[M5's products for prompts](#m5s-first-results-prompts) did not take it.

**What was built.** Those kernels now take Q4_K, the product (`q4k_gemm_wide.h`) and the hyper-connection mix (`q4k_hc_wide.h`).
The same bits as before. One call on the card:

| Product | Before | After | |
|---|---:|---:|---:|
| Token and state (4,096 x 2,048), 32 rows | 4,002 us | **615 us** | 6.5 times |
| Hyper-connections, down and inject (8,192 x 260), 32 tokens | 1,195 us | **167 us** | 7.2 times |
| Hyper-connections, mix, 22 tokens | 419 us | **147 us** | 2.9 times |

**Measured,** the same prompt, both engines in one slot, the median of six:

| | Seconds | Against no drafting |
|---|---:|---:|
| Without drafting | 57.9 | |
| With drafting, before | 62.1 | +7.3% |
| **With drafting, now** | **58.2** | **+0.5%** |

Writing is as fast as before, and p1, p2 and p3 give the same text. Not measured again: longer prompts and the agentic tests.

**Tests.** `test_gemm` (`wide`) and `test_hc` (`mix_wide`) run every type these kernels take, so Q4_K too, against the old
kernels' bits. On the card `q4_gpu_test_gemm_wide_device` has the drafter's two products and `q4_gpu_test_hc_tile_device` the mix.
All 11 bugs planted in the new code are caught. All 11 card tests pass, and `q4_golden` on the ML350.
One timing check of `test_draft` had been left without three tries and failed once on a busy machine. Now it has them, and asks for
more than 15 drafts kept instead of 60: an idle machine gives 84, and 0 when the engine never tries again.

## M6: a correction of llama.cpp's that does not help here

28 December 2026. llama.cpp's #33778 changed how Qwen4's drafter normalises the model's state: all four parts together
(8,192 values) and no longer each part alone. It says that vLLM and SGLang do the same, and that more drafts are kept from the
second draft on. Maya does it part by part, as llama.cpp did at `c1ba741d`. A temporary engine had both ways, and noted at every
written token what the drafter would propose. The same texts, the drafts that would be kept:

| | Part by part | Together | Difference |
|---|---:|---:|---:|
| C1 greedy, first draft (617 tokens) | 84.1% | 83.5% | -0.6 ± 0.6 points |
| C1 sampled, first draft (600) | 85.8% | 85.2% | -0.6 ± 0.3 |
| C3 at a fifth, first draft (1,635) | 71.8% | 70.6% | **-1.1 ± 0.2** |
| C3 at a fifth, second draft after a kept one (879) | 65.8% | 65.2% | -0.6 ± 0.2 |

Writing p1, p2 and p3 with the default lengths: 23.7, 24.2 and 23.0 tok/s part by part, 23.3, 24.1 and 22.5 together. **So Maya's
way stays.** Why llama.cpp saw a gain is not known; it measured three drafts in a row, Q4_K_M and another card. The third draft was
not measured on its own here.

## After M6: going back in a chat, and the threads of a start

Both faults were found in the agentic tests ([BENCH-2GB.md](BENCH-2GB.md)).

**Going back a few turns could read half of the chat again.** The engine keeps restore points, and gives up the one that costs
least to lose: what lies before it, over its distance from the end. That distance was measured from the end of the old text while
room was made for the new prompt. The last turn's points lie right there, so they seemed worth more than all older ones. Each
prompt plans four or five points near its end, so after 20 turns all of them but the system prompt's lay in the last 5,000 tokens.

- The distance now counts from the end of the prompt that is about to be read.
- A card whose KV pages lie in RAM keeps 12 points instead of 8. Each takes 63 MiB of RAM there. More would leave less room for
  the chats set aside. `MAYA_Q4_SNAPSHOTS` sets another number.

A replay of the rule gives the place where the engine really went on in all four chats that were recorded. For nine chats of the
three-hour test it says, for going 1 to 8 turns back:

| | 8 points, before | 8 points | 12 points | 16 points |
|---|---:|---:|---:|---:|
| Tokens to read again, mean | 11,736 | 4,937 | 1,912 | 1,110 |

On the card, B1 with the prompts of its bad round:

| | Before | Now |
|---|---:|---:|
| "Five turns back": tokens read | 28,660 | 2,511 |
| First word after | 257.5 s | 27.2 s |
| The waits of turns 2 to 20 together | 367.7 s | 367.6 s |

**Going back does not make an answer worse, but its words may differ.** In the default mode the rounding depends on the pieces a
prompt is read in. For one prompt of 31,300 tokens, 64 tokens written, the log-probabilities up to the first different token:

| | First different token | Difference, mean and most |
|---|---:|---:|
| Read from 0 / reached by normal turns: no restore point in either | 5th | 0.128, 0.22 |
| Gone back to a restore point / read from 0 | 5th | 0.114, 0.23 |
| Gone back to a restore point / reached by normal turns | 62nd | 0.031, 0.30 |

With `--repeatable`, where the pieces do not matter, going back and reading from 0 gave the same bits (6,700 tokens).

**A start sometimes chose 10 threads instead of 19.** Each start times the thread counts with every split of the experts, and took
the fastest of three samples. On the ML350 the system's memory compaction (`kcompactd`) can run for 14 to 20 seconds after a start.
Meanwhile the CPU's part takes about 1.4 times as long, and it varies from sample to sample. In eight starts with 40 rounds each,
the four slow ones were those in which the system's compaction counter moved.

- The rounds now go on, up to 12, until the samples of every choice that can still be the best agree within 10%.
- No choice is left out for a single bad sample.
- No count is fixed. Each start compares one thread a physical core with all logical CPUs but one. `--cpu-threads N` sets it.
  Until 31 December 2026 the engine took that option but did not pass it on: every start still chose for itself. It came out when
  two logs of M4 were compared. A test now starts the whole engine on the emulated card with 7 threads and looks for them.

The rule replayed on the recorded samples, beginning at 10 places in each slow start and 16 in each quiet one:

| | Three rounds | Now |
|---|---:|---:|
| 10 threads chosen, of 40 during compaction | 3 | 0 |
| Another split than the best, of the same 40 | 6 | 1 |
| Either, of 64 on a quiet machine | 0 | 0 |

On the card the new engine chose 19 threads and six experts in all of 12 starts. Two of them were slowed by compaction. A start
takes 0.3 s longer, and about 1 s when it is disturbed. The old engine was right in its 12 starts too, but none of those was slowed.

## What is left of M3

30 December 2026. M3 was planned because UD-Q2_K_XL missed the card by 16 MiB at 4,096 positions. Since M1 it starts there, and now
with 131,072 too. Only the context has to be asked for. It is better than UD-IQ2_XS and slower
([BENCH-2GB.md](BENCH-2GB.md#a-larger-file-ud-q2_k_xl)).

| What M3 could still bring | To save on the card |
|---|---:|
| UD-Q2_K_XL with drafting, 131,072 positions | 96 MiB |
| UD-Q2_K_XL with prompt steps of 128 instead of 64, 16,384 positions, no drafting | 83 MiB |
| UD-Q3_K_XL, 4,096 positions, no drafting | 356 MiB |

These are the engine's own planned figures, with the whole output head on the CPU. The first two add up in part. A little more than
the 96 MiB would keep some of the head's rows on the card, as now.

- **First: drafting with UD-Q2_K_XL.** Drafting gave UD-IQ2_XS 12 to 19%. The same gain would make about 21 to 22 tok/s of 18.4 to
  19.0 (an estimate).
- **The check:** requantizing makes the dense matrices coarser. The KL to UD-Q4_K_M has to stay clearly below UD-IQ2_XS's 0.087;
  it is 0.051 now.

## M3's results: smaller matrices at load

30 December 2026. `MAYA_Q4_GPU_DENSE_Q6=1` turns seven kinds of the trunk's Q8_0 matrices into Q6_K while they are uploaded:
`attn_q`, `attn_k`, `attn_v`, `attn_output`, `ssm_out`, `hc_attn_up` and `hc_ffn_up`. UD-IQ2_XS has the same type there. It is off
by default, and the file stays as it is. All numbers: [BENCH-2GB.md](BENCH-2GB.md#the-larger-file-with-smaller-matrices).

| UD-Q2_K_XL, 131,072 positions | As it is | With the setting |
|---|---:|---:|
| Drafting | does not fit | fits |
| Prompt steps, tokens | 64 | 128 |
| KL to UD-Q4_K_M | 0.0511 | 0.0535 |
| Writing p1 to p3, tok/s | 18.4 to 19.0 | 22.5 to 24.2 |
| 122,960 tokens, the first word after, s | 1,389 | 1,179 |

- **The checks passed:** the KL stays clearly below UD-IQ2_XS's 0.087, and the quality gate gives 22 of 22. In E3 28 of 30 tasks
  passed instead of 30, which could be chance.
- **Q6_K instead of the planned Q5_K:** it was enough. The fit is written for this, and the list of types the engine can quantize
  to is unchanged.
- **With the setting off nothing changes:** the old and the new engine write the same texts with UD-IQ2_XS and UD-Q2_K_XL.
- **Tested** on the CPU, on the emulated card and on the GTX 1050. Of 13 mistakes planted in the code the tests found 11. They do
  not see the setting missing in the planning of the automatic prompt steps or of a split over several cards. There the plan would
  only count too much memory.
- **Open:** UD-Q3_K_XL is 356 MiB short, which this does not bring.

## M4's results: faster products on the card

30 and 31 December 2026, on the ML350, UD-Q2_K_XL with `MAYA_Q4_GPU_DENSE_Q6=1` unless it says otherwise.

**Where a token's time went.** From a trace of a token without a draft, six of its eight experts on the CPU, about 56 ms. The
largest parts beside the experts; a plain read of the card's memory reaches 104 GB/s:

| Part | ms a token | Weights read at |
|---|---:|---:|
| Waiting, mostly for the CPU's rows of the output head | 8.3 | |
| Recurrent layers, q k v gate (Q5_K) | 7.0 | 74 GB/s |
| Attention products (Q6_K) | 5.1 | 41 to 45 GB/s |
| Shared expert (Q5_K) | 4.7 | 17 to 21 GB/s |
| Hyper-connection mix (Q6_K) | 4.3 | 32 GB/s |
| Recurrent layers, the state's update | 2.6 | 49 GB/s, half of it written |

**What was built.** Kernels that load 8 or 16 bytes at a time and share the inputs among many rows, on Pascal only, without a
setting, each with the bits of the one it stands in for. One call on the card, µs:

| | A token, before | Now | Two tokens, before | Now |
|---|---:|---:|---:|---:|
| Attention, q k v | 344 | **192** | 481 | **263** |
| Attention, output | 164 | **82** | 218 | **117** |
| Hyper-connection mix | 54 | **28** | 63 | **30** |
| Shared expert, gate and up | 80 | **20** | 104 | **23** |
| Shared expert, down | 25 | **10** | 58 | **14** |
| Hyper-connections, down and inject | 26 | 26 | 49 | **30** |
| Recurrent layers, q k v gate | 232 | **221** | 295 | **278** |
| Recurrent layers, state and what is around it | 117 | **90** | 141 | **97** |

- **The attention's sums are of whole numbers.** The old kernel adds them up with an instruction that this card has to emulate. The
  sums stay below 2^24, so ordinary float operations give them exactly.
- **Two tokens side by side.** The hyper-connections' down and inject products of two tokens read their weights twice, one token
  after the other. Now both tokens run at the same time, and the second finds the weights in the card's cache.
- **The recurrent state** goes through a row at a time, the next one on its way while one is computed.

**The routers in 16 bits.** They are 32-bit numbers in the file, 86 MB, but not one of their 21.5 million values needs more than 16
bits, in both files. On a small Pascal card the engine checks that at the start and stores them at half the size. Nothing is
lost, and every sum keeps its order, so the bits stay the same. The 41 MiB go to rows of the output head, which the CPU then does
not compute: 64,000 on the card instead of 41,728, and 39,552 instead of 17,280 with UD-IQ2_XS.

**Whole answers.** p1 to p3, 128 tokens, a context of 131,072, the engine's own choices, both engines by turns, medians of four
runs. The 600 tokens are one run each:

| tok/s | Before | Now |
|---|---:|---:|
| UD-Q2_K_XL, drafting | 22.6 / 24.2 / 22.9 | **25.2 / 27.3 / 25.8** |
| UD-Q2_K_XL, no draft | 19.2 / 19.3 / 19.3 | **22.2 / 22.1 / 22.2** |
| UD-IQ2_XS, drafting | 23.3 / 24.4 / 23.0 | **26.9 / 28.0 / 26.4** |
| UD-IQ2_XS, no draft | 19.9 / 19.9 / 19.9 | **22.6 / 22.6 / 22.6** |
| 600 tokens, drafting: UD-Q2_K_XL | 21.2 / 23.7 / 23.2 | **23.4 / 26.7 / 26.1** |
| 600 tokens, drafting: UD-IQ2_XS | 23.6 / 23.9 / 22.3 | **26.8 / 27.2 / 25.6** |

The texts are the same, token for token. Long chats and long prompts are in
[BENCH-2GB.md](BENCH-2GB.md#the-same-tests-with-the-faster-products).

**Where a kernel's code lies on the card costs or saves time.** With the new kernels a long prompt first took about 1% longer to
read, though its long steps use none of them. The kernels these do use had the same machine code as before and were launched in the
same order, and the CPU needed the same time for its experts. The cause was the order at the start: the engine checks every kernel
there once, and its code goes to the card then. Eight of the new ones came ahead of a prompt's and moved them. Now they are checked
last, and on Pascal only. 6,144 tokens of UD-IQ2_XS, the engines by turns, each start left alone for 25 s until the system had
compacted its memory:

| | Seconds |
|---|---:|
| Before M4 | 45.6 / 45.6 |
| The new kernels ahead of a prompt's | 45.9 / 45.9 |
| The new kernels last | **45.5 / 45.5 / 45.3 / 45.5** |

**The CPU's part.** With UD-Q2_K_XL the engine now gives it six of a token's eight experts instead of seven. The shared expert's
faster kernels take 3 ms a token off the card's work, but only 1 ms off the whole: the CPU works on its experts at the same time
and takes as long. Its AVX2 kernels were looked at, not changed: for the codebook formats of this file they are held up by loads,
16 for every 32 weights where a core starts two a cycle, and no way around that was found on paper.

**What is left of a token.** From the new trace, 49 ms:

| Part | ms a token |
|---|---:|
| Experts: the card's two 11.0, waiting for the CPU's six and adding them up 4.0 | 15.0 |
| Recurrent layers: q k v gate 6.7, output 2.8, state 1.8 | 11.4 |
| Waiting for the CPU's rows of the head | 6.2 |
| Hyper-connections: mix 2.6, down and inject 2.3 | 4.9 |
| Attention products | 3.0 |
| The head's rows on the card | 2.7 |
| Shared expert | 1.7 |
| Everything else | 4.1 |

**Tried and left out.** The drafter computes all rows of the head that the card has, though the recent text may need fewer. With
only the needed ones p1 to p3 were no faster, with either file.

**Ideas, not built:**
- **Start the draft earlier.** Done on 31 December 2026 ([below](#after-m4-a-draft-begins-before-its-token-is-known)).
- **Take an accepted draft's change with the next step.** The recurrent state goes through the card twice for it: 1.5 to 1.8 ms.
- **Look for a better order of the kernels' code.** Only the two above were compared.

**Tests.** Each kernel is held bit for bit to the one it stands in for (the mixer to the CPU's), in the emulation at the three
widths and on the card at the real sizes. The weights take every code, in the products also factors that are zero, infinite or not
a number. The attention's inputs take the largest and the smallest codes, the shared expert's also zeros, infinity and what is not
a number. A new test makes a small model with 16-bit routers and compares whole runs. It found that two older kernels added such a
matrix up in another order. The emulation now refuses the wide loads of these kernels off their boundary: a card cannot do them,
and a PC does them without a word. Of 100 mistakes planted on purpose the tests find 99, and the address checker the last.

## After M4: a draft begins before its token is known

31 December 2026, on the ML350, UD-Q2_K_XL with `MAYA_Q4_GPU_DENSE_Q6=1`.

**Where a step with a draft waited.** A temporary engine noted the time at every point of a step. Medians of 449 steps that check
one draft, 128 tokens after p1 to p3 and 600 after p1:

| ms | UD-Q2_K_XL | UD-IQ2_XS |
|---|---:|---:|
| The new draft: the kept one's change taken to the state, and the drafter | 5.0 | 5.0 |
| The new draft: its rows of the head, and picking it | 3.1 | 1.9 |
| The step: getting ready, and the layers | 54.6 | 52.1 |
| The step: the CPU's rows of the head | 8.0 | 8.9 |
| Checking and picking the tokens, and the rest | 1.4 | 1.5 |
| **Together** | **72.1** | **69.4** |

The card is through with its own rows of the head after 3.5 ms (2.2 with UD-IQ2_XS). Then it waited, first for the CPU and then
for the tokens.

**What was built**
- **The draft begins in that gap** (`begin_ahead`, `src/qwen4moe/q4_dev_backend.cpp`). As soon as the card's rows have come, the
  engine takes the likeliest of them for the next token and starts the drafter with it. The CPU's threads go on with their rows
  meanwhile. If the token turns out to be another one, that draft is dropped and the right one computed, as before.
- **Nothing has to be undone after a wrong guess.** The drafter writes only behind the end of the text, and the one value it
  changes before that is put back at once.
- **A second draft is no longer tried for nothing** (`mtp_len_by_rate`, `src/qwen4moe/q4_draft.cpp`). Every 16th step tried one
  draft more, to see whether it pays. On this card a third token costs far more than it can bring, and such a step also kept the
  next draft from beginning early: about 30 ms each time. Now two such steps are enough to rule it out, and only every 256th looks
  again. The measured times are kept from one answer to the next.

**How often it fits.** In p1 to p3, 209 steps with each file, the draft begun early was the right one in 84% of the steps with
UD-Q2_K_XL and in 81% with UD-IQ2_XS. A step with one draft to check then takes 65.8 ms instead of 72.1, and 64.6 instead of 69.4.
In 4 and 9% the token was one of the CPU's rows, and in 10 and 9% a draft was refused, after which none begins early. The rest are
the first and last steps of an answer.

**Measured.** p1 to p3, 128 tokens, a context of 131,072, both engines by turns, medians of four runs (of two for the 600 tokens).
"Before" is the engine with M4's products:

| tok/s | Before | Now |
|---|---:|---:|
| UD-Q2_K_XL, one draft a step | 25.2 / 27.3 / 25.8 | **26.8 / 29.2 / 27.6** |
| UD-Q2_K_XL, the engine's own choice (the default) | 25.0 / 27.1 / 25.7 | **26.9 / 29.6 / 27.7** |
| UD-IQ2_XS, one draft a step | 26.8 / 28.2 / 26.5 | **28.4 / 29.9 / 27.9** |
| UD-IQ2_XS, the engine's own choice (the default) | 26.9 / 27.7 / 26.1 | **28.5 / 30.0 / 27.9** |
| 600 tokens, one draft a step: UD-Q2_K_XL | 26.2 / 26.7 / 26.2 | **28.2 / 28.7 / 28.0** |
| 600 tokens, one draft a step: UD-IQ2_XS | 26.9 / 27.2 / 25.5 | **28.6 / 29.0 / 27.0** |

Without drafts it is as fast as before. The texts are the same, token for token, also where the tokens are drawn (temperature 1).
Long chats: [BENCH-2GB.md](BENCH-2GB.md#the-same-tests-with-an-earlier-draft).

**Tests.** The new `--ahead` runs of `test_tiers` write an answer with and without the early start, and compare every row, draft and
state byte for byte: after right and wrong guesses and refused drafts, and when another text, a copy, a restore point or a new start
comes while a draft is under way. They run in the emulation at the three widths and, in `q4_real_window`, on the card. `test_draft`
checks when a draft is asked for early and that a second one is given up, `test_dev_lane` the CPU's rows with something else in
between. The first version of these tests failed on a busy machine: the other threads had taken all rows before the main one had its
turn, and no draft began early. Now it begins at the latest when the CPU is through. Of 32 mistakes planted on purpose the tests
find 30; the other two change nothing. The address checker finds nothing in the new code. It did find that the engine never gave
back the pinned memory of the shared head when it ended, which it now does.

**Ideas from then:** picking the tokens while the rows are computed, which is done (next section), and two more that are still
open (at its end).

## After M4: the tokens are picked while the rows are computed

2 January 2027, on the ML350, UD-Q2_K_XL with `MAYA_Q4_GPU_DENSE_Q6=1`.

Once the output head's rows were there, one CPU thread went through all 248,320 logits of each row: first to check that they are
plain numbers, then to find the likeliest token. That took 1.0 ms in a step with a draft and 0.5 in one without, and everything
else waited for it.

**What was built**
- **The threads that compute the rows keep the best of them on the way** (`q4_row_best.h`; `run_host_head` in
  `src/qwen4moe/q4_dev_backend.cpp`). Each looks through its share of a row as soon as it is there, and the main thread through the
  card's rows. At the end of the step the likeliest token is known, or the best 20 where the tokens are drawn.
- **The drafts are picked the same way.**
- **An early draft guesses better.** It begins with the likeliest token of the card's rows and of those that the CPU has by then,
  no longer of the card's alone.
- **Requests that need a whole row still get it:** with penalties, a bias or log probabilities, or with a `top_k` above 32. A logit
  that is not a plain number still ends the request with an error.

**What it saves.** In a step that checks one draft and took an early one, UD-Q2_K_XL writes its tokens 1.1 ms earlier (8.5 ms
after the layers instead of 9.6) and starts the next step 1.5 ms earlier (10.5 instead of 12.0). With UD-IQ2_XS it is 1.2 ms (9.4
instead of 10.6) and 1.6 (12.2 instead of 13.8). The early draft begins with the right token in 87% of the steps instead of 83,
and in 86% instead of 81 with UD-IQ2_XS. Not all of it reaches the whole step: with UD-IQ2_XS 1.6 ms do (63.2 ms instead of 64.8),
with UD-Q2_K_XL only 0.3 (65.4 instead of 65.7), because there the card is still busy with the draft.

**Measured.** p1 to p3, 128 tokens, a context of 131,072, both engines by turns, medians of four runs (of two for the 600 tokens).
"Before" is the engine with the early draft:

| tok/s | Before | Now |
|---|---:|---:|
| UD-Q2_K_XL, one draft a step | 26.90 / 29.70 / 27.65 | **27.15 / 29.85 / 27.95** |
| UD-Q2_K_XL, the engine's own choice (the default) | 27.00 / 29.65 / 27.85 | **27.30 / 29.90 / 28.15** |
| UD-Q2_K_XL, no draft | 22.10 / 22.05 / 22.10 | **22.35 / 22.40 / 22.40** |
| UD-IQ2_XS, one draft a step | 28.25 / 29.90 / 27.75 | **29.05 / 30.60 / 28.45** |
| UD-IQ2_XS, the engine's own choice (the default) | 28.35 / 29.85 / 27.70 | **29.00 / 30.55 / 28.35** |
| UD-IQ2_XS, no draft | 22.60 / 22.55 / 22.55 | **22.80 / 22.80 / 22.80** |
| p1, 600 tokens, the default: UD-Q2_K_XL / UD-IQ2_XS | 28.20 / 28.25 | **28.45 / 29.00** |

With drafting that is about 1% more with UD-Q2_K_XL and 2.3 to 2.8% with UD-IQ2_XS, without it 0.9 to 1.6% with either file.

Both engines had 8 MiB less of the card than on 31 December: since a restart the ML350's login screen holds 21 MiB. The card
therefore keeps 59,520 of the head's rows with UD-Q2_K_XL instead of 64,000, and 35,072 with UD-IQ2_XS instead of 39,552. So
compare speeds only within a day.

The texts are the same, token for token, also where the tokens are drawn (temperature 1), and the raw numbers of both engines are
equal bit for bit. Long chats: [BENCH-2GB.md](BENCH-2GB.md#the-same-tests-with-the-tokens-picked-on-the-way).

**Tests.** `test_dev_lane` compares the picks with a plain sort of the row and with what the sampler takes from it: many equal
logits, zeros of both signs, the largest and smallest numbers, shares in any order and on four threads. The new `--picks` runs of
`test_tiers` and `q4_real_window` (on the card) ask the engine for picks and for whole rows, and compare tokens, lists, drafts and
states, also with a head whose logits are now and then infinite. `test_draft` writes answers from picks and from whole rows, for
every kind of request. 41 mistakes planted in the code were all noticed. On the ML350 the 12 card tests and the 62 tests without a
card pass.

**Ideas, not built:**
- **The card's rows of the head for one or two tokens.** They still go through the prompts' kernel, which reads the weights at 32
  to 38 GB/s. With UD-Q2_K_XL it is now the card that the next step waits for. A kernel for one or two tokens, like M4's, could
  save about 1.5 ms a step there.
- **Begin a draft after a refused one too.** The card's rows show that as well, but the drafter would have to start from the state
  before the refused draft.

## Decisions

| Question | Decision (22 December 2026) |
|---|---|
| The first model file | UD-IQ2_XS |
| FITQ | out of scope for the time being; GGUF only |
| Upstream | every change shaped for an upstream pull request |
| This plan | approved |
| Upstream issue | an issue first, to agree the small-card design with Maya's maintainers: drafted for review, not yet filed |
| Pull requests | none is opened until explicitly instructed |

## Sources

- Project Maya at `51748ca`, written by its own authors: [README](https://github.com/mw00/project-maya/blob/main/README.md),
  [CONTRIBUTING.md](https://github.com/mw00/project-maya/blob/main/CONTRIBUTING.md),
  [the pull request template](https://github.com/mw00/project-maya/blob/main/.github/PULL_REQUEST_TEMPLATE.md),
  [LICENSES.md](https://github.com/mw00/project-maya/blob/main/LICENSES.md),
  [docs/QWEN4.md](https://github.com/mw00/project-maya/blob/main/docs/QWEN4.md),
  [docs/qwen4moe/FITQ.md](https://github.com/mw00/project-maya/blob/main/docs/qwen4moe/FITQ.md),
  [docs/qwen4moe/GPU_DESIGN.md](https://github.com/mw00/project-maya/blob/main/docs/qwen4moe/GPU_DESIGN.md),
  [docs/qwen4moe/SWITCHES.md](https://github.com/mw00/project-maya/blob/main/docs/qwen4moe/SWITCHES.md),
  `src/qwen4moe/q4_dev_weights.{h,cpp}`, `src/qwen4moe/q4_dev_backend.cpp`, `src/qwen4moe/q4_dev_lane.h`,
  `cmake/qwen4moe.cmake`, `maya.py`.
- Upstream commits, read from its git history: #1685
  ([4e46a8b7](https://github.com/mw00/project-maya/commit/4e46a8b7)) and #1919
  ([af974528](https://github.com/mw00/project-maya/commit/af974528), the pull request's head; its change reached `main`
  in another commit), with the pull requests at https://github.com/mw00/project-maya/pull/1685 and
  https://github.com/mw00/project-maya/pull/1919.
- 2gbVramStrata, branch `planner-2gb`:
  [docs/PLAN-2GB.md](https://github.com/mullasci/2gbVramStrata/blob/planner-2gb/docs/PLAN-2GB.md),
  [docs/BENCH-2GB.md](https://github.com/mullasci/2gbVramStrata/blob/planner-2gb/docs/BENCH-2GB.md).
