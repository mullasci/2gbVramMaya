# Drivers for M0 of the 2gbVramMaya plan, stages M1–M7 of the Maya test plan, and M8

These scripts run section 7b of `maya-qwen4-cpu-test-plan.md`: every test in the Project Maya repository that can
run on the ML350 with a CPU-only build. The inventory of those tests is `maya-test-inventory.md`.

Copy this folder to the ML350 as `~/maya-bench/drivers/`. **Run nothing before the current performance tests have
finished.** Every stage checks that itself and refuses to start otherwise.

## Prerequisites

| | How |
|---|---|
| Maya checkout | the checkout these drivers sit in (`bench/2gb/drivers` of 2gbVramMaya) is used by itself; otherwise `~/maya`, or set `MAYA_DIR` |
| llama.cpp's `gguf-py` at `3cf0325` | `lib/gguf_py.sh` (once; a 36 MB partial download from GitHub) puts it in `~/maya-bench/llama.cpp-3cf0325`, where the drivers find it. Maya's setup's copy (`third_party/llama.cpp`) or `MAYA_GGUF_PY` work too |
| Build tools | `cmake`, `ninja`, `g++` (Ubuntu: `sudo apt-get install -y cmake ninja-build g++ python3-venv`) |
| The test venv | `lib/venv.sh` (once; downloads from PyPI): `~/maya-bench/venv`, separate from Maya's own `.venv`, with the packages Maya's CI installs for its tests. `lib/venv.sh --extra` also adds `openai` |
| `llama-quantize` of llama.cpp `c1ba741d` (recommended) | `lib/llama_quantize.sh` builds it (CPU only, from GitHub) into `~/maya-bench/llama.cpp-c1ba741d`; then `export LLAMA_QUANTIZE=~/maya-bench/llama.cpp-c1ba741d/build/bin/llama-quantize`. With it, the tiny-model step also makes the 20 quantized tiny Qwen4 models, so the tests that read them run too. It must be that commit: it is the one Maya's `tests/qwen4moe/tiny_manifest.json` names. In a check on 21 December 2026, its copies matched the manifest bit for bit; with `3cf0325` (`setup.py`'s pin, your fork's build), 8 of the 20 differed, built with native tuning or without. A mismatch stops the stage. Without `LLAMA_QUANTIZE`, the drivers use Maya CI's setting `Q4_TINY_OPTIONAL=1`: those parts skip, and `env.txt` says so |
| For M2's real-model test | `Q4_REAL=<…/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf>`, part 2 beside it (plan P8). Without it, that one test is recorded as skipped |
| Clocks | iLO Power Regulator in OS Control Mode, then as root `echo 0 \| tee /sys/devices/system/cpu/cpu*/power/energy_perf_bias` and `echo performance \| tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor` (the fork's `bench/2gb/README.md`) |

## Running

Run as your normal user, not root: the drivers refuse root, because root changes what some tests see (one checks
that a memory lock fails without the `CAP_IPC_LOCK` capability). Only the clock settings need root, beforehand.

```bash
cd ~/maya-bench/drivers
lib/venv.sh                 # once (needs python3-venv: sudo apt-get install -y python3-venv python3-pip)
lib/gguf_py.sh              # once
lib/llama_quantize.sh       # once (recommended), then: export LLAMA_QUANTIZE=~/maya-bench/llama.cpp-c1ba741d/build/bin/llama-quantize
nohup ./m0.sh > m0.out 2>&1 &   # M0: waits until the server is free, then runs (uses the GTX 1050)
./run_all.sh                # M1 .. M7 in order; stops at the first stage that does not complete
./run_all.sh M5 M6          # some stages only
RUN_M8=1 ./run_all.sh       # M1 .. M7, then M8: llama.cpp's own speed (off by default)
./m3.sh                     # one stage
lib/summary.sh              # the latest result of each stage
```

M6 uses the engine M1 builds, so run M1 first.

| Stage | Driver | What it runs |
|---|---|---|
| M0 | `m0.sh` | **The 2gbVramMaya plan's M0** (`docs/PLAN-2GB.md`), the one stage that uses the GTX 1050. It **waits until the server is free** by default, so it can be started now and left to run. It builds `maya-qwen4moe` for `sm_61` with Maya's own CI script (`tools/qwen4/ci/build_backend.sh cuda 61`), runs CTest on that build (the tests on the card included), measures the engine's fixed use of the card on the tiny model, then starts each Qwen4 file of the fork as Maya is (`--backend cuda --ctx 4096`, prompt p2, 32 greedy tokens), recording what Maya prints, the exit code and the card's and the process's peak memory, in `baseline.csv`. It needs the CUDA 12 toolkit (`nvcc`), `nvidia-smi` and a C++ compiler that `nvcc` takes: CUDA 12.4 does not take g++ 15, Ubuntu 26.04's default, so it tries `c++`, then `g++-14` to `g++-11`, and uses the first that works (`CUDAHOSTCXX` overrides). The tools, the compiler, `gguf-py` and the clocks are checked before the wait. CTest runs one test at a time, since some use the card |
| M1 | `m1.sh` | Maya's full CPU-only build with `MAYA_BUILD_TESTS=ON`, plus the test programs its CMake leaves out of a plain build (`EXCLUDE_FROM_ALL`), then every CTest test (277 at v1.2.35): 4 in parallel, 900 s each, as Maya's CI. A target that fails to build does not stop the stage: it is listed in `build-failures.txt`, and its tests are recorded as `not_run` |
| M2 | `m2.sh` | the standalone Qwen4 build's `q4_golden` and `q4_real_oracle` |
| M3 | `m3.sh` | the standalone NemoChonk build's 13 CTest tests, then `tests/nemochonk/test_kv_dynamic.py --backend cpu` |
| M4 | `m4.sh` | the AddressSanitizer build's `q4_test_convo_asan`, `q4_test_serve_asan` |
| M5 | `m5.sh` | the 25 "CPU only" steps of Maya's CI (`.github/workflows/tests.yml`), each exactly as written there |
| M6 | `m6.sh` | the 6 script checks of Maya's CI, including the serve contract on M1's engine |
| M7 | `m7.sh` | every Python test folder: `serve/`, `tools/` (as Maya's CI runs them), then `tools/*/`, `tests/`, `tests/qwen4moe/`, `tests/nemochonk/`; `tests/inkling2_ref_test.py` only when `M7_INKLING_PYTHONPATH` is set |
| M8 | `m8.sh` | **Off by default.** llama.cpp's own speed on this machine, as a reference beside Maya's: `llama-bench` on Qwen4 UD-IQ2_XS with the card hidden, reading 512 tokens and writing 64, three times each. It does not test Maya, which `llama-bench` cannot run, and its result changes only with llama.cpp, the model file or the machine. It comes last, since the other stages end VOID when they see a `llama-bench`. About 4 to 7 minutes: 80 seconds for the benchmark, the rest for the idle check and for reading the 24 GB file into memory |

## What every stage does

1. Runs in a session of its own, so an abort stops everything it started.
2. Takes `~/2gbvram/bench.lock`, waiting at most 15 seconds: if a fork driver holds it, the stage refuses. Nothing else is
   written under `~/2gbvram`.
3. Refuses if a Strata, llama.cpp or Maya engine process is running. It waits up to 10 minutes (`IDLE_WAIT`) for
   the 1-minute load average to drop below 1.0.
4. Refuses unless the governor is `performance` and `energy_perf_bias` is 0 on every CPU.
5. Checks with `nvidia-smi`, before and after, that no Maya process is on the GPU. The builds are CPU-only, so no
   Maya program can use it. The tests otherwise get the environment they are started with, as in Maya's CI.
6. Starts a watchdog that marks the stage **VOID** and stops it on any of these:
   - any swap-in or swap-out;
   - `MemAvailable` under 4 GiB;
   - a clock setting changing;
   - a Strata or llama.cpp process appearing that the stage did not start itself.
7. Runs failed tests once more, alone, and records that result in the `rerun` column.

Results go in `~/maya-bench/results/<stage>/<date-time>/`, with `latest` pointing to the newest run:

| File | Content |
|---|---|
| `STATUS` | `COMPLETE`, `ERROR: …` (e.g. a build failed), `VOID: …` (an abort condition), `REFUSED: …` (a preflight check failed; nothing ran) |
| `env.txt` | the Maya commit, the clocks, CPU and memory, the compiler, cmake and Python versions, `gguf-py`'s commit, the settings and any partial-run options |
| `results.csv` | one row per test: `stage, id, result, seconds, detail, rerun, source`. `result` is one of passed, failed, error, skipped (with the reason the test printed), timeout, expected_failure, unexpected_success, not_run (its program was not built) |
| `log.txt`, `watch.txt` | the driver's log; memory, swap and load every minute |
| `configure.log`, `build.log` | the build |
| `ctest.log`, `junit.xml`, `ctest-rerun.log`, `rerun.xml` | the CTest stages |
| `NN.log`, `NN-rerun.log`, `steps/` | M5 and M6: each step's output; M5 keeps the scripts taken from the workflow |
| `llama-bench.json`, `llama-bench.log`, `speeds.txt` | M8: what `llama-bench` wrote, and the two speeds in words |
| `py/<suite>/` | M7: one `.json` (every test's result) and one `.log` per module, `modules.csv`, `rerun/` |

These results belong to the separate Maya report (plan, section 10). Nothing here writes to the fork's
`results/bench.db` or to `BENCH-2GB.md`.

## Options (environment variables)

| Variable | Default | Effect |
|---|---|---|
| `MAYA_DIR` | the checkout the drivers sit in, else `~/maya` | the Maya checkout |
| `MB` | `~/maya-bench` | where builds, results and the venv go |
| `LOCK` | `~/2gbvram/bench.lock` | the shared lock |
| `BUILD_JOBS` | 10 | compile jobs |
| `CTEST_JOBS`, `CTEST_TIMEOUT` | 4, 900 | as Maya's CI |
| `IDLE_WAIT` | 600 | seconds to wait for the load average |
| `MAYA_GGUF_PY` | `$MAYA_DIR/third_party/llama.cpp/gguf-py` | llama.cpp's `gguf-py` |
| `LLAMA_QUANTIZE` | unset | `llama-quantize` of llama.cpp `c1ba741d`, for the quantized tiny models (see Prerequisites) |
| `Q4_REAL` | unset | M2: part 1 of the UD-IQ1_S file |
| `CTEST_REGEX` | unset | M1, M3: only the matching tests. A partial run, recorded in `env.txt` |
| `M1_SKIP_BUILD` | 0 | M1: reuse the build tree as it is (recorded) |
| `M7_SUITES` | all | M7: only these folders, e.g. `"serve tools"` (recorded) |
| `M7_INKLING_PYTHONPATH` | unset | M7: run `tests/inkling2_ref_test.py` with this `PYTHONPATH` |
| `RUN_M8` | 0 | `run_all.sh` without stage names: 1 runs M8 after M7 |
| `M8_LLAMA_BENCH`, `M8_MODEL` | `~/2gbvram/llama.cpp/build-sm61/bin/llama-bench`; `Qwen4-35B-A3B-UD-IQ2_XS-llama.gguf` in `~/2gbvram/models` | M8: the program, and the model in one file with the tensor names llama.cpp reads |
| `M8_THREADS`, `M8_PROMPT`, `M8_GEN`, `M8_REPS`, `M8_TIMEOUT` | the physical cores, 512, 64, 3, 1800 | M8: the threads, the tokens read and written, the repetitions, the time limit in seconds |
| `WAIT_FOR_FREE`, `FREE_QUIET` | 1 for M0, 0 for the others; 600 | wait until the server is free instead of refusing: no Strata, llama.cpp or Maya engine process and the load under 1.0 for `FREE_QUIET` seconds, then the lock if it is free; the lock is never held while waiting, so your own drivers can still start. The clock check still refuses |
| `M0_MODELS`, `M0_MODEL_DIR`, `M0_PROMPT`, `M0_REF` | the fork's four Qwen4 files in `~/2gbvram/models`; `~/2gbvram/m5/p2.ids` and `ref-p2.ids` | M0's model files, prompt and reference tokens |
| `MAYA_DRYRUN_OFF_HOST` | 0 | **only for trying the drivers on another machine**: skips the clock and load checks and marks every result `NOT VALID`. Never set it on the ML350 |

## How the drivers were checked

On 21 December 2026 the drivers were dry-run in a 4-core cloud container, **not on the ML350**, against Maya
`51748ca`, with `MAYA_DRYRUN_OFF_HOST=1`. Those results are not results of the plan. What was checked:

- the abort paths:
  - the watchdog voiding a stage and stopping its session;
  - refusal when the lock is held;
- each stage alone, then `run_all.sh` M1–M7 in one chain (about 15 minutes); every stage `COMPLETE`.

| Stage | Result of the final dry run |
|---|---|
| M1 | 271 passed, 3 skipped, 3 not run |
| M2 | 1 passed, 1 skipped |
| M3–M6 | everything passed |
| M7 | 3,879 passed, 193 skipped, 2 expected failures, 3 failed |

The 3 tests not run in M1 belong to `glm_pipe_embed_spill_test` and `glm_dsa_spec_test`, which need CUDA's
`cuda_runtime.h` even in Maya's CPU-only build. M2's skip is `q4_real_oracle`, without the real file. The 3 M7
failures came from the container: its git settings (2), and running as root (1).

The dry runs changed the drivers:
- they require `gguf-py`;
- they use `llama-quantize` of `c1ba741d`;
- they build the `EXCLUDE_FROM_ALL` test programs;
- they keep going past failed targets;
- they don't set `CUDA_VISIBLE_DEVICES`;
- they refuse root.

The test plan, section 7c, has the details.
