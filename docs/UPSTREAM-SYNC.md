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

- **Weekly:** Automated CI sync every Saturday 2PM PDT (`modelai-upstream-sync.yml`). Updates `upstream-master`, merges `upstream/master` into `upstream-sync`, builds and tests the merge, fast-forwards `modelai-main`, then rebuilds `modelai-main` and verifies `build/bin/llama-server --version` carries the current `HEAD` SHA before pushing. Opens a GitHub Issue on failure.
- **Emergency:** Security patches (e.g., RCE fixes) are synced and merged same-day via `workflow_dispatch`.

## What Gets Validated on Each Merge

1. **Build on `upstream-sync`:** `cmake -B build -DGGML_METAL=ON && cmake --build build --config Release`
2. **Tests on `upstream-sync`:** `ctest --test-dir build -L 'main|behavior' -LE 'model|python' --output-on-failure` — all CI-gated tests must pass; the full gate list is Appendix B (B7) of `docs/review-standards/hostile-review-protocol.md`
3. **Fast-forward `modelai-main`:** The validated `upstream-sync` commit is promoted without a new merge commit
4. **Rebuild on `modelai-main`:** CI reruns configure + build after the fast-forward so generated build metadata is refreshed on the stable branch
5. **Binary stamp verification:** `./build/bin/llama-server --version` must report the current `modelai-main` `HEAD` SHA
6. **COT resolver verification:** CI clones the `cot` repo as a sibling checkout and verifies `InferenceServer.find_binary()` auto-resolves the freshly rebuilt sibling `modelai-llama.cpp/build/bin/llama-server` with no env var and no `engines.yaml` override
7. **Conflict resolution:** Merge conflicts in compaction files are resolved manually and re-tested
8. **CI workflow audit:** New upstream workflows are disabled to prevent billing drain on the fork. Only files named `modelai-*` are enabled in the tree (nine). Which of them GitHub runs is another question: on 2026-12-26 six were active (`ci`, `ci-windows`, `server-smoke`, `perf-smoke`, `auto-label`, `dashboard`), and `upstream-sync`, `upstream-watch` and `stale` were disabled by GitHub for inactivity
9. **Upstream KV cache watch:** Check for open PRs or merged changes that touch KV cache internals (see Weekly Upstream Watch below)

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

Runs every Saturday at 2 PM MT via GitHub Actions (`modelai-upstream-watch.yml`). Checks for upstream activity that could affect our compaction code:

**1. Open PRs touching KV cache:**
```bash
gh search prs --repo ggml-org/llama.cpp --state open -q "kv cache" --json number,title
```

**2. Recent upstream commits to KV cache files:**
```bash
gh api "repos/ggml-org/llama.cpp/commits?path=src/llama-kv-cache.cpp&since=$(date -v-7d +%Y-%m-%dT%H:%M:%SZ)" --jq '.[].commit.message | split("\n")[0]'
gh api "repos/ggml-org/llama.cpp/commits?path=src/llama-kv-cache.h&since=$(date -v-7d +%Y-%m-%dT%H:%M:%SZ)" --jq '.[].commit.message | split("\n")[0]'
```

If either check finds results, the workflow creates a GitHub Issue tagged `upstream-watch` with the findings. No email — just an issue to review during the next sync.

## Sync History

| Date | Commits Synced | Notable Changes | Merge Commit |
|------|---------------|-----------------|-------------|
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

The fork carries local fixes for these because they hit ModelAI / COT hot paths. Upstream status checked 2026-12-24: #21495, #21384 and #21450 were closed for inactivity without a fix. Upstream has fixed the others: #20260 on 2026-05-04 ([#22654](https://github.com/ggml-org/llama.cpp/pull/22654)) in the same way as the fork, #21919 on 2026-05-14 with a splitter equivalent to the fork's, and #21831 / #21903 on 2026-05-25 ([#22929](https://github.com/ggml-org/llama.cpp/pull/22929)). For these the fork runs upstream's code and keeps a regression test.

| Upstream Issue | Local Commit | Local Status | Notes |
|----------------|--------------|--------------|-------|
| [#21495](https://github.com/ggml-org/llama.cpp/issues/21495) | `14600dfbe` | Fixed locally | Qwen3.5 tagged XML parser now accepts repeated `<tool_call>` blocks and preserves monotonic streaming diffs for OpenClaw-style `exec(command)` turns |
| [#20260](https://github.com/ggml-org/llama.cpp/issues/20260) | `edba5ae49` | Fixed upstream 2026-05-04; the parser code is upstream's again | Required-tool PEG parsers tolerate short bridge text before the first `<tool_call>`; tested in `tests/test-chat.cpp` |
| [#21384](https://github.com/ggml-org/llama.cpp/issues/21384) | `edba5ae49` | Fixed locally | Schema-declared arrays / objects are coerced back from stringified JSON, on every parse of a message since `699a37d28`: a streamed call got `Invalid diff` when only the complete message was coerced |
| [#21450](https://github.com/ggml-org/llama.cpp/issues/21450) | `d9fa2c6ff` | Fixed locally on Metal FA path | Practical mixed `q8_0` with `q4_0/q4_1/q5_0/q5_1` K/V pairs now work on `FLASH_ATTN_EXT` |
| [#21919](https://github.com/ggml-org/llama.cpp/issues/21919) | `edba5ae49`, dropped in `7443c3856` | Fixed upstream 2026-05-14; `src/unicode.cpp` is upstream's again | `tests/test-unicode-split.cpp` keeps the fork's long combining-mark regression test, which passes on upstream's splitter |
| [#21831](https://github.com/ggml-org/llama.cpp/issues/21831), [#21903](https://github.com/ggml-org/llama.cpp/issues/21903) | `edba5ae49`, dropped in `d68e26f04` | Fixed upstream 2026-05-25 | Short hybrid / SWA sessions keep reusable checkpoints instead of forcing full prompt re-processing next turn; tested by `test_short_session_on_a_hybrid_model` |

## Upstream Defects Fixed Locally, Not Reported Upstream

Found during the syncs of 2026-12-24 to 2026-12-26, by the fork's tests and by the independent reviewer. They are in upstream's code at `a08d6ab72`. None is reported upstream yet. Each row is a place where a later sync can conflict, and can be dropped when upstream fixes it: run the named test on upstream's version first.

| Defect | Where | Local Commit | Test |
|--------|-------|--------------|------|
| A decode call of several ubatches lost a part of the sliding window (Gemma 3 and 4, EXAONE 4) | `llama_kv_cache::prepare()`, `get_purged_cells()` | `4b9a59ea4` | `test-kv-cache-ubatches` |
| A state saved while a K-shift or a copy between streams waits | `llama_context::state_settle()`, `llama_kv_cache::state_write()` | `353a22f1c` | `test-kv-compact-state-load` |
| `pos_div()` recorded the move of a cell with the wrong sign | `src/llama-kv-cells.h` | `353a22f1c` | `test-kv-compact-seq-ops` (division) |
| A K-shift that the abort callback stopped was applied twice to the finished layers | `llama_context::memory_update()` | `353a22f1c` | `test-kv-compact-shared-cache` (abort during the shift) |
| A slot file that is cut off aborted the process | `llama_file::read_raw()` (POSIX) | `353a22f1c` | `test-kv-compact-state-load` |
| A failed load of an iSWA or hybrid memory left the parts that had loaded | `llama_context::state_read_memory()` | `353a22f1c` | `test-kv-compact-state-load` |
| `seq_keep` kept the tokens of the other streams | `llama_kv_cache::seq_keep()` | `353a22f1c` | `test-kv-compact-seq-ops` |
| A copy replaced a recurrent state whatever its range was: for a range without a token of the source, and for one that ends before the last token | `llama_memory_recurrent::seq_cp()`, `seq_cp()` of the hybrid memories and of DeepSeek V4, `llama_memory_seq_cp()` | `353a22f1c` (only a source without a state), `6f6bbf210` | `test-seq-cp` |
| A copy between two streams compared its range with the size of the stream: `[n_ctx - 1, inf)` copied everything, a range with all tokens or with none stopped the process | `llama_kv_cache::seq_cp()` | `6f6bbf210` | `test-seq-cp` |
| A copy of a rolled-back recurrent state lost the rollback, and a save of the whole context then stopped the process. A rollback outlived its state | `rs_idx` in `llama-memory-recurrent.cpp` and `llama-kv-cache-dsv4.cpp` | `fb261a785` | `test-seq-cp` (rollbacks) |
| A failed save destroyed the old state file, and one that failed on close was reported as a success | `llama_context::state_save_file()`, `state_seq_save_file()`, the slot save of the server | `0c2695fb9` | `test-state-file`, `test_slot_save_failed.py` |
| A copy of an empty range replaced a stream or a recurrent state | `llama_memory_seq_cp()` | `ea623eec2` (the reviewer) | `test-kv-compact-shared-cache`, `test-kv-compact-seq-ops` |
| The idle timer of the server queue was written without its lock | `server_queue::start_loop()` | `7fbc9a7d0` | ThreadSanitizer run of the server tests |
| `ggml_set` and `ggml_acc` on Metal copied only 1024 values of a row | `ggml-metal-ops.cpp` | `1887c0fca` | `test-backend-ops` (`SET`, `ACC`) |
| A failed buffer reservation left a freed pointer with the other ids of the buffer type | `ggml_gallocr_reserve_n_impl()` | `7576dcdd4` | `test-alloc` |
| Chameleon aborted on a ubatch without outputs; PLM aborted with flash attention and with a tensor split | `src/models/chameleon.cpp`, `src/models/plm.cpp`, `llm_arch_supports_sm_tensor()` | `831878b31` | `test-llama-archs-chameleon`, `test-llama-archs-plm` |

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
| `tests/test-backend-sampler.cpp:905` (not reported) | Low, test only | With `LLAMACPP_TEST_MODELFILE` set, the test adds a bias of +10 to one token, samples with seed 88 and expects that token. With stories15M-q4_0 the token has a probability of 0.32 and the sampler returns 4755 instead of 2787, on `660f7c105` and on the 2026-12-25 candidate alike (found by the reviewer). Upstream lowered the bias from +100 because of a Vulkan failure (the TODO above the line). Without the variable the test exits 0 without running, as do `test-autorelease` and `test-model-load-cancel`, which pass with it |

## Build Provenance and Web UI Version

`cmake/build-info.cmake` takes the upstream base as the merge-base of `HEAD` and `origin/upstream-master` (falling back to the local `upstream-master`), so a build during a sync, when `upstream-master` is ahead of what is merged, still reports the merged base. `/props` reports it as `modelai.contract.upstream_base_commit`. Its commit count is upstream's build number, which upstream uses for its release tags (`b<N>`), so the prebuilt web UI is requested as `b<N>` of the upstream base; a version not yet published falls back to `latest`, as an upstream build does.

## CI Workflow Management

Forking llama.cpp inherits all upstream GitHub Actions workflows. We disable inherited workflows to prevent:
- CI billing drain (minutes consumed on every push)
- Self-hosted runner queue failures (runners don't exist in the fork)

**Active workflows (9):** `modelai-ci`, `modelai-server-smoke`, `modelai-perf-smoke`, `modelai-ci-windows`, `modelai-upstream-sync`, `modelai-upstream-watch`, `modelai-dashboard`, `modelai-auto-label`, `modelai-stale`
**Disabled:** All inherited upstream workflows (renamed to `.disabled`)

When upstream adds new workflow files (e.g., splitting `build.yml` into per-platform files), they are disabled in the next sync commit.

Renaming only covers `modelai-main` and `upstream-sync`. The `upstream-master` branch carries upstream's workflows unchanged, and a push to it runs every workflow with a `push` trigger that has no branch filter (in the 2026-12 window: `copilot-setup-steps`, `pre-tokenizer-hashes`, `python-check-requirements`, `python-type-check`, `update-ops-docs`). Before pushing `upstream-master`, disable every inherited workflow at the repository level, which applies on every branch:

```bash
R=jandhyala-dev/modelai-llama.cpp
gh workflow list -R $R --all --json path,state -q '.[] | select(.state=="active") | .path' \
  | grep -v '/modelai-' | xargs -n1 basename | xargs -I{} gh workflow disable {} -R $R
```

A workflow that upstream adds in the window is not registered until its first push, so check the new tree first: a new workflow with a `push` trigger and no branch filter needs a decision before the push.

The 2026-12 sync disabled 20 more: `behavior-check`, `build-apple-daily`, `build-wasi`, `build-wasm`, `ci-self-hosted-{cpu,cuda,kleidiai,metal,openvino,vulkan,webgpu}`, `make-release`, `models-check`, `pr-draft-label`, `pr-video-demo-label`, `release-publish`, `server-speculative`, `ui-chat-publish`, `ui-lib-publish`, `ui-storybook` (and upstream deleted `build-cmake-pkg`, `build-rpc`, `build-self-hosted`). The 2026-12-24 sync disabled `build-hexagon-stub`, `build-riscv-spacemit` and `ci-self-hosted-vulkan-intel`.

`modelai-ci` runs `ctest -L 'main|behavior' -LE 'model|python'` (the same set as the local gate): upstream moved many former `main` tests to a `behavior` label; `model` tests download models, and the `python` ones need torch / transformers / jinja2, which the CI image does not install.
