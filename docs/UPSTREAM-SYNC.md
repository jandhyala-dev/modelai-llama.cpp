# Upstream Sync Process

modelai-llama.cpp tracks [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) and merges upstream changes on a regular cadence. This document describes the process and what has been validated.

---

## Branch Model

| Branch | Purpose |
|--------|---------|
| `modelai-main` | Working branch. All development, PRs, and releases. |
| `upstream-master` | Clean upstream tracking. Read-only mirror of `ggml-org/llama.cpp:master`. |
| `upstream-sync` | Single reusable sync staging branch. All merge history in one place. |

Three long-lived branches, no sprawl. Feature work uses short-lived branches off `modelai-main`.

## Sync Cadence

- **Weekly, by hand:** update `upstream-master`, merge it into `upstream-sync`, build and test the merge, review it with Appendix B of `docs/review-standards/hostile-review-protocol.md`, fast-forward `modelai-main`, rebuild, and check that `build/bin/llama-server --version` has the `HEAD` SHA.
- **Emergency:** Security patches (e.g., RCE fixes) are synced and merged same-day.
- **Automatic sync:** `modelai-upstream-sync.yml` does the same without the review, on Saturdays or via `workflow_dispatch`, and opens a GitHub Issue on failure. GitHub has disabled it for inactivity, so it does not run (checked on 2026-12-28).

## What Gets Validated on Each Merge

1. **Build on `upstream-sync`:** `cmake -B build -DGGML_METAL=ON && cmake --build build --config Release`
2. **Tests on `upstream-sync`:** `ctest --test-dir build -L 'main|behavior' -LE 'model|python' --output-on-failure` — all CI-gated tests must pass; the full gate list is Appendix B (B7) of `docs/review-standards/hostile-review-protocol.md`
3. **Fast-forward `modelai-main`:** The validated `upstream-sync` commit is promoted without a new merge commit
4. **Rebuild on `modelai-main`:** CI reruns configure + build after the fast-forward so generated build metadata is refreshed on the stable branch
5. **Binary stamp verification:** `./build/bin/llama-server --version` must report the current `modelai-main` `HEAD` SHA
6. **COT resolver verification:** CI clones the `cot` repo as a sibling checkout and verifies `InferenceServer.find_binary()` auto-resolves the freshly rebuilt sibling `modelai-llama.cpp/build/bin/llama-server` with no env var and no `engines.yaml` override
7. **Conflict resolution:** Merge conflicts in compaction files are resolved manually and re-tested
8. **CI workflow audit:** New upstream workflows are disabled to prevent billing drain on the fork. Only files named `modelai-*` are enabled in the tree (nine), and GitHub runs six of them, see CI Workflow Management below
9. **Upstream KV cache watch:** Check for open PRs or merged changes that touch KV cache internals (see Weekly Upstream Watch below)

## Tests That Only Upstream's Workflows Run

Upstream starts some tests from its workflows and from `ci/run.sh`, not from `ctest`. The fork disables these workflows, so nothing ran them here until 2026-12-28. Run them at every sync, on a build of all targets. `M` is a small Q4_0 model such as `stories15M-q4_0.gguf`, and the generated models are in `build/tests/test-models` after the main gate.

| Test | Command | 2026-12-28, on Metal |
|------|---------|----------------------|
| Shifts on every architecture | in the main gate since `02b1e8b0e`: `test-llama-archs-kv-shift` | passes. Before `c0280daf7`, 244 of 248 cases failed, but only with the cases that this change adds (YaRN, and a magnitude factor of 1.25): the test as upstream has it passes on the faulty code |
| One model over several devices | `GGML_METAL_DEVICES=N ./build/bin/test-llama-archs -s 1` with N from 1 to 4 | passes |
| State, graph reuse and offload | `./build/bin/test-llama-context --model M -ngl 99 -c 1024 -fa on`, also `-fa off`, and both with `-ngl 10 --no-op-offload` | passes |
| Fused operations | `./build/bin/test-fusion --models build/tests/test-models --device MTL0 --check tests/fusion/MTL.csv` | 381 pass. 17 fail: 16 are models that only the fork generates, which the table does not have, and one fails on upstream too |
| Several contexts in threads | `./build/bin/test-thread-safety -m M --parallel 2 -t 2 -p hello` | passes |
| A remote device | `./build/bin/test-llama-archs --rpc HOST:PORT -s 1`, also with `--kv-shift` | not run: it needs a build with `GGML_RPC=ON`. The fork changes nothing in that backend |
| The server tests with sampling in the backend | `LLAMA_ARG_BACKEND_SAMPLING=1` for the server tests | 1,006 passed, 9 skipped, the one failure is known. In the hosted checks since `e3eb5a7b4` |
| Graphs that need a plan that was not reserved | `GGML_SCHED_DEBUG_REALLOC=1 ctest -L 'main\|behavior'`: the first one stops the program | Six tests of the fork stop (23 of 120 in the output of ctest, which runs some of them for several models). Two do it on purpose (`test-alloc`, `test-kv-compact-memory`: allocations that fail). The other four stop at a plain decode that needs a new plan on upstream too: `test-kv-compact-state-load` (two chats in one cache with flash attention), `test-kv-compact-archs` and `test-kv-compact-archs-decoding` (Beam with a part of a prompt that has no outputs, MiniMax-01 with two chats in a ubatch) and `test-seq-cp` (DeepSeek V4.1 with four chats). To see what a sync changes, compare the plain decodes of all generated models with those of an unmodified upstream build |

## Local Developer Rebuild

GitHub Actions can verify that the workflow's `modelai-main` build matches the branch `HEAD`, but it cannot update a developer's already-built local binary. After pulling a synced `modelai-main`, rebuild locally if you will launch `./build/bin/llama-server` from your workstation:

```bash
git checkout modelai-main
git pull --ff-only
cmake -B build \
  -DCMAKE_BUILD_RPATH='@loader_path' \
  -DGGML_METAL=ON \
  -DLLAMA_BUILD_TESTS=ON \
  -DLLAMA_BUILD_EXAMPLES=ON \
  -DLLAMA_FATAL_WARNINGS=ON
cmake --build build --config Release -j $(sysctl -n hw.logicalcpu)
./build/bin/llama-server --version
```

## Weekly Upstream Watch

Checks for upstream activity that could affect our compaction code. `modelai-upstream-watch.yml` is meant to run it every Saturday, but GitHub has disabled it for inactivity (checked on 2026-12-28), so it is a part of the sync by hand:

**1. Open PRs touching KV cache:**
```bash
gh search prs --repo ggml-org/llama.cpp --state open -q "kv cache" --json number,title
```

**2. Recent upstream commits to KV cache files:**
```bash
gh api "repos/ggml-org/llama.cpp/commits?path=src/llama-kv-cache.cpp&since=$(date -v-7d +%Y-%m-%dT%H:%M:%SZ)" --jq '.[].commit.message | split("\n")[0]'
gh api "repos/ggml-org/llama.cpp/commits?path=src/llama-kv-cache.h&since=$(date -v-7d +%Y-%m-%dT%H:%M:%SZ)" --jq '.[].commit.message | split("\n")[0]'
```

The workflow would create a GitHub Issue tagged `upstream-watch` with the findings.

## Sync History

| Date | Commits Synced | Notable Changes | Merge Commit |
|------|---------------|-----------------|-------------|
| 2026-12-28 | 19 upstream commits (`2da0b0247`..`b66ba0933`) | A tier in the RAM between the MoE cache and the model files, `--moe-cache-host-mib` (#33248), kernels for few rows of quantized and FP8 experts on CUDA (#34310, #35548), `llama serve` without a model runs the service (#35585), the converter merges weights with a shared input of pre-quantized Qwen3.5 and Qwen4 checkpoints (#36048), MiniCPM-o 5.5 (#35686), voice setup in the web UI (#36114), cpp-httplib 0.73.0 (#36021; its new default, which parks idle connections outside the threads, does not apply: the server has a task queue of its own), and backend work for Vulkan (10) and Hexagon (1), which the fork does not build. No conflict, no workflow. `llama_context_params` has a new field in the middle (`moe_cache_host_size`): programs outside the repository have to be compiled with the new header. In the same candidate: the memory and the speed of compacted tokens (`b547f7b3c`), errors for a decode without memory (`b4b7fb343`), saves on Windows (`c5ace479b`), `/compact` through `llama serve` (`c13a852b5`), hosted checks that run (`e3eb5a7b4`) | `5f2be9506` |
| 2026-12-28 | 32 upstream commits (`a08d6ab72`..`2da0b0247`) | BF16 activations with `--act-type` (#33975), top-k straight from the logits (#32458), the prompt cache saves a conversation when a request of another one takes its slot (#35898), the scheduler reservation after device embeddings (#36083), `--moe-cache-fit` (#35961), the jinja float filter (#35831), a tokenizer hash (#35855), MiniMax-M3.1 files without indexer metadata (#36061), chat template filters over string parts and dotted attributes (#36066, #36069), PLaMo-2 with a scaled `ssm_out` in BF16 or F32 (#35798, #36123), conversion of LoRA halves with a shared input (#33869) and of DistilBERT classifiers with ReLU (#35946), and backend work for SYCL (10), CUDA (5), OpenCL (2) and Vulkan (1). One conflict, `AGENTS.md`, which stays the one of the fork. No workflow. #33975 adds the field `type_act` to `llama_context_params`: a program outside this repository that links the library must be compiled again, with the older `llama.h` it crashes at its first context. Fork adaptation: query capture reads BF16 (`3ac7b3ae6`). In the same candidate: `slot_revision` (`0e4de4765`), decisions on a compacted slot (`9312b8cf2`), the compaction methods that decode (`e254d85d5`), and the changes of six pull requests that upstream has not merged yet ([#35292](https://github.com/ggml-org/llama.cpp/pull/35292), [#34974](https://github.com/ggml-org/llama.cpp/pull/34974), [#34757](https://github.com/ggml-org/llama.cpp/pull/34757), [#36012](https://github.com/ggml-org/llama.cpp/pull/36012), [#35577](https://github.com/ggml-org/llama.cpp/pull/35577), [#35597](https://github.com/ggml-org/llama.cpp/pull/35597)), see Upstream Defects Fixed Locally | `6a4fe9ff0`, `466145933`, `6b09cc4c4`, `fa310dc2d`, `0e49a318e` |
| 2026-12-26 | 9 upstream commits (`26d4e0308`..`a08d6ab72`) | KV rows for flash attention on SYCL (#33487), `POOL_1D` for OpenCL (#35878), fewer subgroup reductions in `GATED_DELTA_NET` on Vulkan (#35618), no multiplication by a scale of 1 in Granite (#35790). No conflict, no workflow. In the same candidate: the fixes for findings R1 and R2 of the review of `996427333` (`0c2695fb9`, `6f6bbf210`) and for copies after a rollback (`fb261a785`) | `3abe96a09` |
| 2026-12-25 | 26 upstream commits (`29bf7a1b2`..`26d4e0308`) | Union-typed tool arguments in the Muse parser (#35590), fused `soft_max` sweeps (#26468), the embeddings pool span API (#34451), videos in `/v1/systemone` (#35240), `n_rot` for PLaMo2 (#35789), contiguous per-layer inputs for Gemma 4 (#31793), backend work for OpenCL (Adreno matmuls, #35464), SYCL, Vulkan and WebGPU. One conflict, a blank line in `tools/server/server-common.cpp`. In the same candidate: the fixes after the independent review of `660f7c105` (sequence operations on a compacted sequence `175f8d5a1`, the numbers of a slot and contract 0.2.0 `bff041d41`, streamed tool arguments `699a37d28`), the reviewer's guard for empty copies (`ea623eec2`, merged in `97918498b`), and the defects of upstream that the fork now fixes (table below). No workflow changed | `83e91a34c`, `518247c1d`, `cde976427` |
| 2026-12-24 | 465 upstream commits (`e73bdeb34`..`29bf7a1b2`) | Prompt sharing between slots (#32358), disk prompt cache (#32303), draft contexts that share compute buffers (#34202), chat dialects (#35332), memory creation in the model classes (#35070), `test-backend-ops` split into files, new models (Aion, Clef2, GLM Loop, Nemochonk, Quark). Fork adaptations (`158987403`, `4dc992a19`): a copy of a compacted sequence keeps its compacted prefix, a compacted slot does not share its prompt, the disk-cache key covers the compacted state, Nemochonk is refused. Older bugs fixed on the way: a server crash when stats are read during a decode (`2abd9cbe3`), query capture on a reused graph (`905f4992b`), beta ignored by the server (`819eda5ec`), the compacted K after a position shift (`2847f968c`), a compaction before a pending shift or copy (`511163b05`, completed in `8c17a1b29` and `846c4a549`), a crash on Gemma 4 E2B/E4B (`19eb038ee`), Qwen4Exp and tensor split over several GPUs now refused (`9835a81c6`), an old beta after a cut (`c8a6b6dfc`), slow reads from private GPU memory (`62f7369dc`), a state load that could mix two texts (`fad451d6f`), a compaction while a Gemma 4 draft reads the cells (`6496e5696`). 3 new workflows disabled | `0d4b73368` |
| 2026-12-12 | 293 upstream commits (`7d58ebd90`..`e73bdeb34`), atop 10 staged fork commits | Metal mixed K/V kernel dispatch and alignment, Qwen4Exp sparse-attention and LFM2 empty-cache gates, Cohere ASR self-attention query capture, COT version stamp. Disabled the inherited HRX workflow. | Merge parents `e91879d2c` and `e73bdeb34` |
| 2026-12-02 | 2,808 upstream commits (`d67c0b410`..`7d58ebd90`) in 6 checkpoints of ~470 | llama_batch_ext / llama_process (old batch API deprecated), FP8 KV with scales, kv_rows attention, attention bias added to the KQ mask, KV-cell token IDs, SvelteKit UI, 20 new workflows disabled. Fork adaptations: compacted prefix on the new attention paths, beta divided by the ALiBi slope, Gemma 4 stringified containers, Qwen3-Coder repeated calls. Compaction fixes found on the way (`c11cfd786`): beta scale, NaN bias, missing synchronization, V overflow, F32 cache, hybrid inputs, MLA refusal | `2d3da676e` |
| 2026-04-15 | 1 local compatibility fix | Qwen3.5 / OpenClaw repeated XML tool-call parsing and streaming diff recovery | `14600dfbe` |
| 2026-04-14 | 34 upstream commits + 2 local compatibility fixes | Qwen/Gemma tool-call parser hardening, Qwen3.5 tokenizer crash fix, short-session checkpoint reuse, Metal mixed `q8_0/q4-q5` FA K/V support | `d9fa2c6ff` |
| 2026-03-23 | 223 | Metal mul_mv_ext, CUDA bf16 flash attention, grammar fixes | `356b23be3` |
| 2026-03-23 | 2 (emergency) | **RPC RCE security patch** (#20908), PR template | `6618b8889` |
| 2026-03-23 | 8 | Per-platform CI split, server improvements | `d4a3d9ae9` |
| 2026-03-23 | 14 CI workflows disabled | Upstream split build.yml into per-platform files | `4e618aac9` |

## Upstream Issues Fixed Locally in This Fork

The fork carries local fixes for these because they hit ModelAI / COT hot paths. Upstream status checked 2026-12-31: #21495, #21384 and #21450 were closed for inactivity. #21450 has no fix upstream. The other two do, and the fork handles a case more (see the table): #21384 since 2026-04-04 ([#21418](https://github.com/ggml-org/llama.cpp/pull/21418)), #21495 since 2026-04-22 ([#22217](https://github.com/ggml-org/llama.cpp/pull/22217)). Upstream has fixed the rest: #20260 on 2026-05-04 ([#22654](https://github.com/ggml-org/llama.cpp/pull/22654)) in the same way as the fork, #21919 on 2026-05-14 with a splitter equivalent to the fork's, and #21831 / #21903 on 2026-05-25 ([#22929](https://github.com/ggml-org/llama.cpp/pull/22929)). For these the fork runs upstream's code and keeps a regression test.

| Upstream Issue | Local Commit | Local Status | Notes |
|----------------|--------------|--------------|-------|
| [#21495](https://github.com/ggml-org/llama.cpp/issues/21495) | `14600dfbe` | Upstream's fix, and one case more | The Qwen3.5 tagged XML parser also accepts repeated `<tool_call>` blocks when the request has `parallel_tool_calls: false`, and keeps monotonic streaming diffs for OpenClaw-style `exec(command)` turns |
| [#20260](https://github.com/ggml-org/llama.cpp/issues/20260) | `edba5ae49` | Fixed upstream 2026-05-04; the parser code is upstream's again | Required-tool PEG parsers tolerate short bridge text before the first `<tool_call>`; tested in `tests/test-chat.cpp` |
| [#21384](https://github.com/ggml-org/llama.cpp/issues/21384) | `edba5ae49` | Upstream's fix, and one case more | Schema-declared arrays / objects are coerced back when the model writes them as stringified JSON, on every parse of a message since `699a37d28`: a streamed call got `Invalid diff` when only the complete message was coerced |
| [#21450](https://github.com/ggml-org/llama.cpp/issues/21450) | `d9fa2c6ff` | Fixed locally on Metal FA path | Practical mixed `q8_0` with `q4_0/q4_1/q5_0/q5_1` K/V pairs now work on `FLASH_ATTN_EXT` |
| [#21919](https://github.com/ggml-org/llama.cpp/issues/21919) | `edba5ae49`, dropped in `7443c3856` | Fixed upstream 2026-05-14; `src/unicode.cpp` is upstream's again | `tests/test-unicode-split.cpp` keeps the fork's long combining-mark regression test, which passes on upstream's splitter |
| [#21831](https://github.com/ggml-org/llama.cpp/issues/21831), [#21903](https://github.com/ggml-org/llama.cpp/issues/21903) | `edba5ae49`, dropped in `d68e26f04` | Fixed upstream 2026-05-25 | Short hybrid / SWA sessions keep reusable checkpoints instead of forcing full prompt re-processing next turn; tested by `test_short_session_on_a_hybrid_model` |

## Upstream Defects Fixed Locally

Found during the syncs of 2026-12-24 to 2026-12-28 and on 2026-12-31, by the fork's tests and by the independent reviewer. They are in upstream's code at `b66ba0933`. The fork has reported none of them. Upstream's tracker was searched on 2026-12-28, and on 2026-12-31 for the last two: 15 of the 40 have a pull request of somebody else, and upstream has merged one of them (#36012) since the last sync. The tests of eleven of these pass on the fork, and #35230 and #29671 have no tests. The other two (#34323 and #34910) change more than the defect and are not taken over. Each row is a place where a later sync can conflict, and can be dropped when upstream fixes it: run the named test on upstream's version first.

At every sync, search the tracker again for each row, and run the tests of a pull request that fixes one against the fork's own fix. On 2026-12-28 that found a regression in the fork: `353a22f1c` removed a whole sequence when only a checkpoint of it had failed to load (`ce2311da0`).

| Defect | Where | Local Commit | Test | In Upstream's Tracker |
|--------|-------|--------------|------|-------------------------|
| A decode call of several ubatches lost a part of the sliding window (Gemma 3 and 4, EXAONE 4) | `llama_kv_cache::prepare()`, `get_purged_cells()` | `4b9a59ea4` | `test-kv-cache-ubatches` | none found |
| A state saved while a K-shift or a copy between streams waits | `llama_context::state_settle()`, `llama_kv_cache::state_write()` | `353a22f1c` | `test-kv-compact-state-load` | issue [#33345](https://github.com/ggml-org/llama.cpp/issues/33345), [#34049](https://github.com/ggml-org/llama.cpp/pull/34049) (open) |
| `pos_div()` recorded the move of a cell with the wrong sign | `src/llama-kv-cells.h` | `353a22f1c` | `test-kv-compact-seq-ops` (division) | [#32975](https://github.com/ggml-org/llama.cpp/pull/32975) (open) |
| A K-shift that the abort callback stopped was applied twice to the finished layers | `llama_context::memory_update()` | `353a22f1c` | `test-kv-compact-shared-cache` (abort during the shift) | none found |
| A slot file that is cut off aborted the process | `llama_file::read_raw()` (POSIX) | `353a22f1c` | `test-kv-compact-state-load` | none found |
| A failed load left the parts of a memory that had loaded (iSWA, hybrid and others). On a hybrid model, a checkpoint that failed to load removed the attention cells too | `state_read()` and `state_clear()` of each memory | `353a22f1c`, replaced by the change of the pull request in `ce2311da0` | `test-kv-compact-state-load`, `test-llama-context` (`rf`) | [#34974](https://github.com/ggml-org/llama.cpp/pull/34974) (open) |
| `seq_keep` kept the tokens of the other streams | `llama_kv_cache::seq_keep()` | `353a22f1c` | `test-kv-compact-seq-ops` | [#34527](https://github.com/ggml-org/llama.cpp/pull/34527) (open) |
| A copy replaced a recurrent state whatever its range was: for a range without a token of the source, and for one that ends before the last token | `llama_memory_recurrent::seq_cp()`, `seq_cp()` of the hybrid memories and of DeepSeek V4, `llama_memory_seq_cp()` | `353a22f1c` (only a source without a state), `6f6bbf210` | `test-seq-cp` | none found |
| A copy between two streams compared its range with the size of the stream: `[n_ctx - 1, inf)` copied everything, a range with all tokens or with none stopped the process | `llama_kv_cache::seq_cp()` | `6f6bbf210` | `test-seq-cp` | none found for the copy of everything; issue [#29718](https://github.com/ggml-org/llama.cpp/issues/29718) for a range with a part of the tokens, closed as not planned |
| A copy of a rolled-back recurrent state lost the rollback, and a save of the whole context then stopped the process. A rollback outlived its state | `rs_idx` in `llama-memory-recurrent.cpp` and `llama-kv-cache-dsv4.cpp` | `fb261a785` | `test-seq-cp` (rollbacks) | none found for the copy; issue [#29726](https://github.com/ggml-org/llama.cpp/issues/29726) has the same stop by another route, closed as not planned |
| A failed save destroyed the old state file, and one that failed on close was reported as a success | `llama_context::state_save_file()`, `state_seq_save_file()`, the slot save of the server | `0c2695fb9` | `test-state-file`, `test_slot_save_failed.py` | none found |
| A copy of an empty range replaced a stream or a recurrent state | `llama_memory_seq_cp()` | `ea623eec2` (the reviewer) | `test-kv-compact-shared-cache`, `test-kv-compact-seq-ops` | none found |
| The idle timer of the server queue was written without its lock | `server_queue::start_loop()` | `7fbc9a7d0` | ThreadSanitizer run of the server tests | none found (harmless) |
| With debug logging, the number of waiting tasks was read for the log without its lock | `server_response::add_waiting_task_id()`, `remove_waiting_task_id()` | `515f5e50c` | ThreadSanitizer run of the server tests with `--verbose` | none found (harmless) |
| `ggml_set` and `ggml_acc` on Metal copied only 1024 values of a row | `ggml-metal-ops.cpp` | `1887c0fca` | `test-backend-ops` (`SET`, `ACC`) | none found |
| Metal stopped the process at a ubatch of 32 tokens or more if each token uses a number of experts that has no kernel (3, 7, 11 to 15 and others) | `ggml_metal_op_mul_mat_id_use_mm()` in `ggml-metal-common.cpp` | `0e706c59e` | `test-backend-ops` (`MUL_MAT_ID`) | none found for every number. Issue [#30610](https://github.com/ggml-org/llama.cpp/issues/30610) for 9 experts, closed with a kernel for 9 |
| On processors with AMX, a multiplication of several matrices by the same weights wrote behind the end of its result and gave wrong numbers | `ggml-cpu/amx/mmq.cpp`, `amx.cpp` | `d533b1c24`, the change of the pull request | `test-cpu-buffer-types`, on a processor with AMX only | issue [#29670](https://github.com/ggml-org/llama.cpp/issues/29670), closed for inactivity, [#29671](https://github.com/ggml-org/llama.cpp/pull/29671) (open) |
| On processors with AMX, weights with a single block for each row (32 inputs in Q8_0, Q4_0 or Q4_1) added their result to what the memory had before | `tinygemm_kernel_amx()` in `ggml-cpu/amx/mmq.cpp` | `b8de67cc7` | `test-cpu-buffer-types`, on a processor with AMX only; `test_systemone.py` (`noncausal_parallel`) there too | none found |
| A failed buffer reservation left a freed pointer with the other ids of the buffer type | `ggml_gallocr_reserve_n_impl()` | `7576dcdd4` | `test-alloc` | [#34766](https://github.com/ggml-org/llama.cpp/pull/34766) (open) |
| After a compute buffer that contexts share could not grow, the next graph got a smaller one, and the other context placed its tensors behind the end: the process stopped | `ggml_gallocr_needs_realloc()` | `6e307369e` | `test-alloc` (`smaller_buffer_after_grow_fail`) | none found |
| An input that no operation reads kept its place when it had become larger, and overwrote the inputs after it | `ggml_gallocr_needs_realloc()` | `49ba1bd56`, the change of the pull request | `test-alloc` (`reallocation_orphan_leaf`) | issue [#35474](https://github.com/ggml-org/llama.cpp/issues/35474), [#33921](https://github.com/ggml-org/llama.cpp/pull/33921) (open) |
| An empty tensor in an empty buffer was placed again for the second operation that reads it, and the process stopped: a ubatch without outputs on a device that computes only the output layer, after a compute buffer could not grow | `ggml_gallocr_init_tensor()` | `0b843421c` | `test-alloc` (`empty_tensors_in_empty_buffer`) | none found |
| Chameleon aborted on a ubatch without outputs; PLM aborted with flash attention and with a tensor split | `src/models/chameleon.cpp`, `src/models/plm.cpp`, `llm_arch_supports_sm_tensor()` | `831878b31` | `test-llama-archs-chameleon`, `test-llama-archs-plm` | none found |
| A chat shorter than the sliding window did not use the live state of its slot: the last reply was computed again with every turn | `server_prompt::get_reuse()` | `a627942fb`, the change of the pull request | `test-server-component` (`swa, prompt shorter than n_swa`), `test_prompt_reuse.py` | [#35292](https://github.com/ggml-org/llama.cpp/pull/35292) (open) |
| Cache reuse shifted the text of a recurrent state, which cannot give up what it has read: removed text came back in the answer (Mamba, RWKV, Jamba, Nemotron-H, Granite hybrid) | `load_model()` and the prompt processing in `server-context.cpp` | `34ed4f8fa`, the change of the pull request; tests `6abf3a85f` | `test_completion.py` (`cache_reuse`), `test_prompt_reuse.py` | [#34757](https://github.com/ggml-org/llama.cpp/pull/34757) (open) |
| A K-shift multiplied all cached keys by the RoPE magnitude factor again (YaRN, LongRoPE) | `llama_kv_cache::build_rope_shift()` | `c0280daf7`, the change of the pull request; tests `02b1e8b0e` | `test-llama-archs-kv-shift`, `test-kv-compact-shared-cache` | issue [#35930](https://github.com/ggml-org/llama.cpp/issues/35930), [#36012](https://github.com/ggml-org/llama.cpp/pull/36012) (merged as `d28954c3c`, the next sync brings it) |
| A context shift or cache reuse on the slot of a finished answer moved the cells of another answer to the same request | the two shifts in `server-context.cpp`, `llama_kv_cache::seq_shares_cells()` | `8ab694512` | `test_shared_cells.py`, `test-seq-cp` (shared cells) | issue [#34885](https://github.com/ggml-org/llama.cpp/issues/34885) for the library, not for the server. [#34910](https://github.com/ggml-org/llama.cpp/pull/34910) (open) copies the cells inside `llama_memory_seq_add()`, which cannot report a full cache: not taken over |
| The second answer to a request got the prompt before all of it was decoded, if the batch was split. All running requests ended with an error | `decode()` in `server-context.cpp` | `92cbd836a`, the change of the pull request | `test_kv_preempt.py` (`n_cmpl`), `test_many_requests.py` | issue [#35576](https://github.com/ggml-org/llama.cpp/issues/35576), [#35577](https://github.com/ggml-org/llama.cpp/pull/35577) (open) |
| The old text in the slots of requests that wait could not be freed when the cache was full. All running requests ended with an error, although they fitted | `try_clear_idle_slots()`, `try_clear_waiting_slots()` in `server-context.cpp` | `f9a7d8ce6` | `test_many_requests.py` | [#34323](https://github.com/ggml-org/llama.cpp/pull/34323) (open) does it as a part of a larger change that ends requests: not taken over |
| Several answers to one request got the same first token with `--backend-sampling`: the backend samples once for the shared prompt | `launch_slot_with_task()` in `server-context.cpp` | `2d4c18172` | `test_shared_cells.py` (`each_answer_samples_its_first_token`) | none found |
| A chat with `n_probs` or `logprobs` got no probabilities, or 0 as the log probability, while another one sampled in the backend | `get_token_probabilities()` in `server-common.cpp` | `4b5896fbf` | `test_completion.py` (`n_probs_next_to_backend_sampling`), `test_shared_cells.py` | none found |
| Kimi Linear stopped while the context was created with one stream for each sequence and 3, 5 or 6 of them (`--no-kv-unified -np 3`) | `llama_context::sched_reserve()` | `a92d9d45b` | `test-seq-cp`, `test-kv-compact-memory` (`kimi-linear`) | none found |
| CogVLM computed logits for every token, and the context read those of the first ones as the outputs | `src/models/cogvlm.cpp` | `c829f1063` | `test-llama-context` (`multi_seq`) | none found |
| PLaMo 2 mixed up the tokens of several chats in a ubatch, and wrote their states at a wrong place | `build_plamo2_mamba_layer()` in `src/models/plamo2.cpp` | `6f608c415` | `test-llama-context` (`multi_seq`) | none found |
| A ubatch had one chat, and with it one token, more than `n_ubatch` | `llama_batch_allocr::split_equal()` | `7ad3802ba`, the same change as in the pull request | `test-batch-alloc` (`split_equal_more_seqs_than_tokens`) | [#35230](https://github.com/ggml-org/llama.cpp/pull/35230) (open) |
| A K-shift without memory was only logged, and the decode went on with the keys of the old positions | `llama_kv_cache::update()`, `llama_context::memory_update()` | `b4b7fb343` | `test-kv-compact-memory` (failing allocations) | none found |
| `llama_decode()` threw a C++ exception through the C API when a changed setting needed larger buffers and there was no memory | `llama_context::decode()`, `encode()` | `b4b7fb343` | `test-kv-compact-memory` (failing allocations) | none found |
| With cache reuse, a model with a sliding window went back to a context checkpoint of the text that was at that place before | the prompt processing in `server-context.cpp` | `a85f9c731` | `test_prompt_reuse.py` (`checkpoint_of_a_text_that_moved`) | none found (2026-12-31) |
| A request with another LoRA adapter that was refused, or waited, left the cells of its slot without a text. No other chat could get them | `launch_slot_with_task()` in `server-context.cpp` | `119a1dc92` | `test_lora.py` (`failed_request_with_another_scale`) | none found (2026-12-31) |
| Several questions about an image stopped the server on a decision model with non-causal attention | `server_decision_context::can_share_prompt()` | `0fe1d3827`, the change of the pull request | `test_systemone.py` (`noncausal_many_questions`) | issue [#35409](https://github.com/ggml-org/llama.cpp/issues/35409), [#35597](https://github.com/ggml-org/llama.cpp/pull/35597) (open) |

## Fork Changes in ggml

Apart from the seven defects in the table above (two in `ggml-metal`, two in `ggml-cpu/amx`, three in `ggml-alloc.c`), the fork adds a small interface to the allocator and the scheduler. A sync that changes these places needs a look at `test-alloc` and `test-kv-compact-memory`:

- `ggml_gallocr_set_keep_sizes()`: a buffer that is reallocated does not shrink. Upstream does this only for buffers that several allocators share.
- `ggml_gallocr_plan_save()` and `_use()`, `ggml_backend_sched_plan_save()` and `_use()`: a scheduler can go back to the plan of an earlier graph. The plan is the content of `node_allocs`, `leaf_allocs`, `plan_sizes`, `node_backend_ids` and `leaf_backend_ids`. A new field that belongs to a plan has to be saved with it.
- `ggml_gallocr_needs_realloc()` compares the buffers with `plan_sizes`, the size that the plan needs of each. It decides if a saved plan can be used, so nothing that upstream checks there may get lost in a merge.
- `ggml_backend_sched_alloc_splits()` waits for the last graph after the plan was changed.

They are used by `llama_context::sched_reserve_compacted()` (integration guide, Compute Memory).

Two open pull requests of upstream change the same places. [#31156](https://github.com/ggml-org/llama.cpp/pull/31156) keeps the graphs of several shapes allocated, each with a scheduler of its own in the same buffers. If it is merged, look if it can replace the saved plans. [#35039](https://github.com/ggml-org/llama.cpp/pull/35039) lets a draft with `--split-mode tensor` use its graphs again, which is a matter of speed on several GPUs. The fork has not taken it over, because nobody here can measure it.

## Upstream Issues Verified Compatible

Before shipping compaction, we audited every upstream KV cache change that could interact with our code:

| Issue | Title | Verification |
|-------|-------|-------------|
| [#10873](https://github.com/ggml-org/llama.cpp/issues/10873) | KV cache defrag corruption | Safe — defrag was removed upstream; compaction uses `seq_rm()` not defrag |
| [#12695](https://github.com/ggml-org/llama.cpp/issues/12695) | KV guard refactor | Compatible — fork uses current post-refactor API (`used_max_p1`, `is_empty`, `seq_has`, `pos_get`) |
| [#13194](https://github.com/ggml-org/llama.cpp/issues/13194) | SWA KV cache support | Compatible — SWA sub-cache correctly rejected at runtime (`n_swa > 0` check) |
| [#17450](https://github.com/ggml-org/llama.cpp/issues/17450) | Unified KV buffer | Compatible — all tests use `kv_unified=true` |
| [#12253](https://github.com/ggml-org/llama.cpp/issues/12253) | Shift/defrag correctness | Safe — `has_shift()` guard prevents interaction with compaction |
| [#11213](https://github.com/ggml-org/llama.cpp/issues/11213) | KV cells unified | N/A — decomposed into #12695 and #13194 |

## Upstream Features Targeted for Sync

| Feature | Upstream PR | Impact |
|---------|-----------|--------|
| Fused multiply-add for Q4/Q5/Q6_K | [#20032](https://github.com/ggml-org/llama.cpp/pull/20032) | 16–28% faster quantized matmul |
| Metal mul_mv_ext | [#20250](https://github.com/ggml-org/llama.cpp/pull/20250) | Metal performance improvement |
| High-throughput mode | [#14363](https://github.com/ggml-org/llama.cpp/pull/14363) | Multi-user serving optimization |

## Open Upstream Bugs Affecting This Fork

| Issue | Severity | Description |
|-------|----------|-------------|
| [#19679](https://github.com/ggml-org/llama.cpp/issues/19679), [#19304](https://github.com/ggml-org/llama.cpp/issues/19304) | Critical | Grammar stack crash on Apple Metal (flash attention + jinja, or 86K context + 50 tool calls). As of 2026-12-02: #19304 fixed upstream, #19679 closed for inactivity (not re-tested) |
| [#11970](https://github.com/ggml-org/llama.cpp/issues/11970) | Medium | KV cache truncation on chat completions — silent context loss (still open 2026-12-02) |
| `tests/test-backend-sampler.cpp:906` (not reported) | Low, test only | With `LLAMACPP_TEST_MODELFILE` set, the test adds a bias of +10 to one token, samples with seed 88 and expects that token. With stories15M-q4_0 the token has a probability of 0.32 and the sampler returns 4755 instead of 2787, on `660f7c105` and on the 2026-12-25 candidate alike (found by the reviewer). Upstream lowered the bias from +100 because of a Vulkan failure (the TODO above the line). Without the variable the test exits 0 without running, as do `test-autorelease` and `test-model-load-cancel`, which pass with it |
| `test_systemone.py::test_systemone_audio_then_text_no_realloc[lfm2-d1-omni]` on Metal (not reported) | Low | The server stops with `unexpected graph reallocation` at the first audio request, only with `GGML_SCHED_DEBUG_REALLOC=1`, which the test sets. Without it the graph is allocated once more. The same on upstream's `6a1e889f7`: `llama_context::encode()` does not reserve the scheduler again after device embeddings, as `decode()` does since #36083 |
| A program that uses Metal ends with SIGBUS while it starts (macOS, not llama.cpp) | Low, test runs only | The crash report has `MTLCompilerFSCache` in the thread that failed, with `FS pagein error`: Apple's cache of compiled shaders, when several of these programs start at the same time on a busy Mac. Seen four times in December 2026, on macOS 27.2. Run fewer tests at once, and repeat the one that stopped. If the report names another function, it is something else |
| `test-model-resolution` stops at line 2821 with `LLAMA_ARG_OFFLINE=1` in the environment (not reported) | Low, test only | The test asks a server that it starts itself for the files of a model. The variable forbids that. Run it without the variable, `HF_HUB_OFFLINE=1` does not matter |
| `test-arg-parser` stops at line 83 with `LLAMA_ARG_THREADS` in the environment (not reported) | Low, test only | The test expects the number of threads from a configuration file that it writes, and the variable overrides it. Set the variable for the server tests only (they need it if several run at once), not for `ctest` |

## Build Provenance and Web UI Version

`cmake/build-info.cmake` takes the upstream base as the merge-base of `HEAD` and `origin/upstream-master` (falling back to the local `upstream-master`), so a build during a sync, when `upstream-master` is ahead of what is merged, still reports the merged base. `/props` reports it as `modelai.contract.upstream_base_commit`. Its commit count is upstream's build number, which upstream uses for its release tags (`b<N>`), so the prebuilt web UI is requested as `b<N>` of the upstream base; a version not yet published falls back to `latest`, as an upstream build does.

## CI Workflow Management

Forking llama.cpp inherits all upstream GitHub Actions workflows. We disable inherited workflows to prevent:
- CI billing drain (minutes consumed on every push)
- Self-hosted runner queue failures (runners don't exist in the fork)

- **Enabled in the tree (9 files):** `modelai-ci`, `modelai-server-smoke`, `modelai-perf-smoke`, `modelai-ci-windows`, `modelai-upstream-sync`, `modelai-upstream-watch`, `modelai-dashboard`, `modelai-auto-label`, `modelai-stale`
- **Active on GitHub (6 of them, checked on 2026-12-28):** `modelai-ci`, `modelai-server-smoke`, `modelai-perf-smoke`, `modelai-ci-windows`, `modelai-dashboard`, `modelai-auto-label`. GitHub has disabled `modelai-upstream-sync`, `modelai-upstream-watch` and `modelai-stale` for inactivity, so the weekly sync and the watch are done by hand. `gh workflow enable <file>` turns one on again
- **Disabled in the tree:** all inherited upstream workflows (renamed to `.disabled`)

When upstream adds new workflow files (e.g., splitting `build.yml` into per-platform files), they are disabled in the next sync commit.

Renaming only covers `modelai-main` and `upstream-sync`. The `upstream-master` branch carries upstream's workflows unchanged, and a push to it runs every workflow with a `push` trigger that has no branch filter (in the 2026-12 window: `copilot-setup-steps`, `pre-tokenizer-hashes`, `python-check-requirements`, `python-type-check`, `update-ops-docs`). Before pushing `upstream-master`, disable every inherited workflow at the repository level, which applies on every branch:

```bash
R=jandhyala-dev/modelai-llama.cpp
gh workflow list -R $R --all --json path,state -q '.[] | select(.state=="active") | .path' \
  | grep -v '/modelai-' | xargs -n1 basename | xargs -I{} gh workflow disable {} -R $R
```

A workflow that upstream adds in the window is not registered until its first push, so check the new tree first: a new workflow with a `push` trigger and no branch filter needs a decision before the push.

The 2026-12 sync disabled 20 more: `behavior-check`, `build-apple-daily`, `build-wasi`, `build-wasm`, `ci-self-hosted-{cpu,cuda,kleidiai,metal,openvino,vulkan,webgpu}`, `make-release`, `models-check`, `pr-draft-label`, `pr-video-demo-label`, `release-publish`, `server-speculative`, `ui-chat-publish`, `ui-lib-publish`, `ui-storybook` (and upstream deleted `build-cmake-pkg`, `build-rpc`, `build-self-hosted`). The 2026-12-24 sync disabled `build-hexagon-stub`, `build-riscv-spacemit` and `ci-self-hosted-vulkan-intel`.

### What the Hosted Checks Run

| Check | Machine | What it runs | Time |
|---|---|---|---|
| `build-linux-cpu` | Linux, 4 CPUs | Every target with warnings as errors, and the main gate: `ctest -L 'main\|behavior' -LE 'model\|python'`, the same as here | 13 to 31 min |
| `build-windows-cpu` | Windows, 4 CPUs | Every target, and the main gate. Nothing else runs the code for Windows | 25 to 45 min |
| `build-macos-metal` | Mac, 3 CPUs, virtual GPU | Every target with warnings as errors, and the main gate without `test-llama-archs`, `test-llama-context` and `test-mtmd-model`, which take too long there. The GPU has no flash attention, no BF16 and no operations across a SIMD group, so it takes paths that a real one does not. With a sampler in the backend, for example, it returns the candidates and no token | 42 to 60 min |
| `server-pytests-linux` | Linux, 4 CPUs | All server tests with the generated models, then once more with sampling in the backend, as upstream does | 15 min |
| `server-smoke-macos` | Mac | Qwen3-0.6B behind the server: health, slots, metrics, a chat, a stream, and `smoke_compact.py`: a compaction of a chat whose next answers have to know what was kept, and not what was dropped | 4 to 6 min |
| `perf-smoke-macos` | Mac | `llama-bench` and `llama-perplexity` with a small real model | 4 min |

- They run after a push to `modelai-main` and for pull requests to it. A push is not stopped by a check that fails (only the merge of a pull request is, by four of them), so read the results after each push: how many tests ran, how many were skipped, and why.
- `gh workflow run <file> --ref <branch>` starts one for another branch. The Mac machines are scarce: a job can wait for an hour, or is cancelled after 15 minutes without a machine (`gh run rerun <id> --failed`).
- The machines are not all the same: on 2026-12-28 one Linux machine took twice as long as another for every test. So the time limits need room for twice the usual time.
- The `model` tests download models, and the `python` ones need torch, transformers and jinja2, which the images do not have. Both run here only, like everything that needs a real GPU.
