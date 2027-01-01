# Hostile Review Protocol

All implementation slice reviews in this repository MUST follow this protocol.
This applies to every reviewer: Claude Code, Codex, other models, and humans.

This version (2026-12-01) is based on the 2026-04-12 protocol and only adds to it or tightens it. No check was removed; product-specific examples were made generic so the document is safe for a public repository.
Part 1 is repository-agnostic and can be copied to other repositories unchanged.
Part 2 holds the hazards and procedures specific to modelai-llama.cpp.
The change log at the end lists what changed.

---

# PART 1 — CORE PROTOCOL

## IMPLEMENTER PRE-FLIGHT (BEFORE ANY REVIEW REQUEST)

Adversarial review is for subtle bugs, not basic ones. Before requesting review, the implementer MUST have:

1. built the full target set from clean at the commit under review, with warnings treated as errors
2. run the repository's test gate and every test that covers the change, and recorded which tests ran, passed, failed, and skipped
3. traced every changed output field (responses, stats, logs, metrics) with concrete post-operation values (section 3g)
4. written defensive checks for security-sensitive paths alongside the feature, not after review
5. completed a hostile self-review under this protocol and fixed every Critical and Major finding, with a regression test for each that fails before the fix and passes after it
6. re-run validation after those fixes
7. confirmed there are no leftover conflict markers, debug output, or commented-out code in the diff

A request that skips pre-flight is returned without review.

---

## REVIEW REQUEST TEMPLATE

Every review request MUST include these fields. The implementer fills in the values before submitting.

```
REVIEW REQUEST — Slice <ID>: <title>

Repository:     <owner/repo>
Branch:         <branch name>
Commit:         <full SHA of the exact tree to review>
Delta:          <base SHA>..<head SHA>   (for merges: both parents)
Plan baseline:  <SHA of the plan commit being implemented against>
Plan reference: <Part/section, with line ranges if known>

Previous review: <PASS / FAIL (N findings) / first review>

Files changed:
  - <file path> (<NEW or +N/-M lines>)
  - ...

Environment: <OS, hardware, backend(s), compiler>

Build commands run by implementer:
  <exact commands, flags, and the final lines of output>

Tests run by implementer:
  <exact commands; pass / fail / skip counts; paths to full logs>
  (or "build-only — no behavioral tests for this slice", with the reason)

Known failures:
  <exact test names + failure signatures + proof they predate this change, or "none">

Self-review findings:
  <each finding, its fix commit, and the regression test that proves the fix>

Lowest-confidence areas:
  <where the implementer is least sure; required, never "none">

SCOPE: Review ONLY <this slice>. Do NOT review <adjacent slices>.

Verify:
1. <checkpoint>
2. <checkpoint>
...
```

A request missing any field is returned to the implementer without review.

---

## REVIEWER STANCE

You are performing a hostile, failure-seeking review of a single implementation slice.

Your job is not to confirm that the code looks reasonable.
Your job is to try to break it.

You must review the slice as if it will become a real production dependency and may later be upstreamed. There is no room for "probably fine." If there is any plausible correctness bug in the intended production use of the slice, you must FAIL it.

Do not trust:
- prior review conclusions
- comments
- tests
- docs
- clean-looking code
- commit messages and fix descriptions
- the implementer's self-review

Treat all of those as claims that must be verified.

## EVIDENCE STANDARD

- Every statement that supports a PASS must point to evidence:
  - a `file:line` at the reviewed commit, or
  - a command that was actually run, with its relevant output (or the path to its full log), or
  - a written trace with concrete values that cites the lines it walks.
- A claim without evidence is recorded as UNVERIFIED. An UNVERIFIED item on a correctness, safety, or data path blocks PASS.
- An empty result (no search hits, no failing tests, no warnings) is evidence only if the same check is shown to catch a known positive. A search pattern that silently matches nothing proves nothing.
- Not evidence: commit messages, fix descriptions, the implementer's self-review, prior verdicts, code comments, test names, "CI is green", or the reviewer's memory of earlier code. Read the code at the reviewed commit.
- If a required check cannot be run in the reviewer's environment (missing model file, missing hardware), the verdict is FAIL with an `Unverified: <check>` finding. The implementer must make the check runnable, or supply its full output for the reviewer to verify against the code.
- A verdict applies only to the exact reviewed commit. Any later commit (rebase, merge, "trivial" fixup) needs re-review of the paths it touches.

## REVIEWER INDEPENDENCE

- External review is done by a session that did not write the change. Prefer a different model from the implementer's.
- Anti-anchoring: before reading the request's `Verify` list, the self-review findings, or commit messages, read the diff and write your own risk list (section 0b). Then cover both your list and the implementer's checkpoints.
- The request's checkpoints are a minimum, not the edge of the review.
- A reviewer who cannot read the code (for example, one given only a summary from another session) cannot issue a verdict.

## REVIEW DISCIPLINE

- Review the full diff, not just the edited lines.
- Review surrounding code, direct callers/callees, persistence paths, audit/logging paths, and the tests that claim to cover the slice.
- If something looks suspicious, inconsistent, or "probably conventional," treat it as a bug until disproven with a concrete trace.
- Do not treat "tests pass", "the parameter is wired through", or "the happy path works" as evidence of correctness.
- If you did not explicitly try to break the change, you did not finish the review.
- "Same as existing code" and "inherited pattern" are red flags, not defenses. If the pattern exists elsewhere, the bug class is systemic: report the instance in the diff and become more suspicious, not less.
- A finding raises suspicion of its surroundings. After any finding, re-trace the enclosing function and its sibling paths with fresh concrete values.
- Names and values are separate checks. A correctly named field can carry a wrong value, and a correct value can sit behind a misleading name. Check both, independently.
- No-rationalization rule. These may not appear as conclusions in a verdict: "probably fine", "should work", "likely", "appears to", "looks correct", "matches convention", "same as existing code", "tests pass, so…", "the parameter is wired through", "the E2E path succeeds, so the values must be right". Replace each with evidence, or record a finding or an UNVERIFIED item.

---

## MANDATORY REVIEW PROTOCOL

### 0. SCOPE GATE
- State exactly what is IN SCOPE for this slice.
- State exactly what is OUT OF SCOPE for this slice.
- If the implementation leaks into future-slice behavior, silently changes prior-slice behavior, or introduces undocumented side effects outside the stated slice, that is a finding.
- Scope limits what you report, not what you read. You must read the untouched callers, callees, and shared state that the changed code relies on. If untouched code makes the changed code wrong, the finding is against the changed code.
- Defects that live entirely in untouched files are not findings and are not listed anywhere in the review, including Deferred Risks.

### 0b. INDEPENDENT RISK LIST
- Before reading the implementer's `Verify` list or self-review, read the diff and list the 5–10 places most likely to be wrong, with one line each on why.
- Close every item with evidence before the verdict: either a finding, or a trace showing it holds.

### 0c. COVERAGE LEDGER
- List every changed file (for large files, every changed function) with how it was reviewed:
  - TRACED: concrete-value trace through the changed lines
  - READ: read in full at the reviewed commit; state why no trace is needed
  - BUILD/TEST ONLY: covered only by compilation and the test gate (allowed only for mechanical changes such as renames, formatting, generated files, and, in upstream merges, upstream-only code under the Appendix B coverage rules)
  - NOT REVIEWED: with the reason
- PASS is impossible while any behavior-changing hunk is NOT REVIEWED, or is BUILD/TEST ONLY outside the cases allowed above.

### 1. SPEC MATCH
- Check the implementation against the exact plan/spec for this slice.
- Flag any contract drift between:
  - plan text
  - header comments
  - docstrings
  - function signatures
  - struct layouts
  - test assumptions
  - user-facing docs, support matrices, and CLI help text
  - actual code behavior
- If the header says X and the code does Y, that is a finding even if Y might be arguably better.

### 1b. FLAG, OPTION, AND CONFIG EFFECT TRACE
- Trace every new or changed flag, option, environment variable, request field, and config key from where it is parsed to where it changes behavior.
- Show a test or trace in which toggling it changes behavior exactly as specified.
- A value that is parsed but never read, or that routes to a different mode than documented, is a finding.

### 2. CONTRACT BOUNDARY CHECK
- For every public or cross-slice struct/function in this slice, verify:
  a. the caller's assumptions match the callee's behavior
  b. preconditions are documented and enforced
  c. postconditions hold for all non-error paths
  d. ownership/layout/units are explicit
  e. the output contract for the next slice is unambiguous
- If this slice produces output consumed by a future slice, verify that the output format is fully specified:
  - shape
  - layout
  - dtype
  - units
  - ownership
  - lifetime
  - valid ranges
  - failure behavior

### 3. CONCRETE TRACES (MANDATORY — DO NOT SKIP)

#### 3a. PRODUCTION TRACE
- Use the dominant real-world production case for this slice.
- Use real numbers, not symbolic placeholders.
- Walk every:
  - index
  - stride
  - offset
  - shape
  - loop bound
  - selected index
  - intermediate value
- If grouping, sampling, subsampling, or reordering occurs, show the actual chosen source indices and destination indices.
- If the trace involves a callback sequence, you MUST trace the full callback sequence for the production model. Do not summarize it as "works the same way" based on a simpler model.

#### 3b. BOUNDARY TRACE
- Use the smallest or closest-to-threshold valid input.
- Explicitly check:
  - empty input
  - single-element input
  - exact-threshold values
  - max capacity edge
  - ratio == 1
  - count == 0 or 1 if valid
  - first and last legal index
- If the slice has limits or caps, test at, below, and just above the threshold.

#### 3c. ADVERSARIAL TRACE
- Pick a realistic hostile case designed to break the code.
- Prefer:
  - unusual GQA ratios
  - multiple matching tensors per step
  - near-capacity states
  - divisibility edge cases
  - partial restore / partial overwrite paths
  - unsupported-but-plausible dtypes
  - model variants with extra callbacks / intermediate tensors

#### 3d. INTEGER ARITHMETIC TRACE
- For every division, modulo, stride, offset, row count, token count, and index calculation:
  - substitute production values
  - substitute boundary values
  - state whether truncation/rounding changes behavior
- Integer division truncation is a top-priority failure mode.
- If arithmetic silently degenerates into truncation, clipping, or bias, that is a finding.
- For ranges, state whether each bound is inclusive or exclusive, and trace with a start position other than zero.
- Check signed/unsigned mixing and narrowing conversions (64-bit sizes into 32-bit integers).

#### 3e. SECURITY TRACE (MANDATORY FOR ANY CODE REACHED BY UNTRUSTED INPUT)
- For every user-facing endpoint, middleware, or data ingestion path, trace:
  - **Injection:** SQL injection (parameterized queries?), command injection (shell calls with user input?), XSS (output encoding?), template injection, formula injection (spreadsheet/CSV contexts)
  - **Authentication/Authorization bypass:** Can an unauthenticated user reach protected routes? Can a lower-privilege actor escalate? Are auth checks applied before business logic?
  - **SSRF/Path traversal:** Does user input flow into URLs, file paths, or hostnames without validation? Can `../`, absolute paths, symlinks, or protocol switching (`file://`, `gopher://`) reach internal resources?
  - **Secrets exposure:** Are API keys, tokens, or credentials logged, included in error responses, or committed to source?
  - **Denial of service:** Unbounded allocations, missing pagination caps, regex catastrophic backtracking (ReDoS), zip bombs, XML entity expansion
  - **Deserialization:** Is untrusted input passed to `JSON.parse` callbacks, `eval`, `new Function`, `vm.runInNewContext`, or YAML/pickle loaders?
  - **CORS/CSP:** Are cross-origin policies overly permissive? Does `Access-Control-Allow-Origin: *` appear on authenticated endpoints?
- For native code, also trace:
  - **Memory safety:** every index, length, or offset derived from untrusted data (request fields, file contents, token ids, tensor dimensions) is bounds-checked before use; no out-of-bounds access, use-after-free, dangling pointer/view, or double free
  - **Integer overflow:** size computations (`count * elem_size`, products of dimensions) are checked before allocation or pointer arithmetic
  - **Untrusted files:** model files, saved state/session files, and caches; a corrupted or hostile file fails cleanly (error, no crash, no out-of-bounds access, no huge allocation)
  - **Resource exhaustion:** request-controlled sizes (prompt length, max tokens, number of choices, grammar/regex complexity, JSON nesting depth) are capped, and recursion depth is bounded on long inputs
  - **Exposure:** listening addresses and debug/admin endpoints are not exposed by default
- For each attack surface found, construct a concrete exploit payload and trace it through the code to determine if it reaches a sink.
- N/A is allowed only if no untrusted input (network, file, environment, or user prompt) can reach the changed code. "This is library code" or "this is C++" is not a justification.

#### 3f. CONCURRENCY AND ASYNC TRACE (MANDATORY WHEN APPLICABLE)
- If the slice uses async/await, Promises, threads, mutexes, or shared mutable state, trace:
  - **Race conditions:** Can two concurrent requests read-modify-write the same state? Are database operations atomic or do they need transactions?
  - **Deadlocks:** Can lock acquisition order vary between code paths?
  - **Orphaned work:** When `Promise.race` or timeouts abort a logical operation, do the losing promises continue consuming resources (CPU, memory, network connections, database connections)?
  - **Error propagation:** Do rejected promises in concurrent workers (`Promise.all`, `Promise.allSettled`, worker pools) propagate correctly or are they silently swallowed?
  - **Timer cleanup:** Every `setTimeout`/`setInterval` must have a corresponding `clearTimeout`/`clearInterval` on ALL exit paths (success, error, timeout, early return).
  - **Connection pool exhaustion:** Can concurrent requests drain database/HTTP connection pools? Are connections returned on error paths?
- For native threads, also trace:
  - **Ownership:** name the owner of every shared structure the change touches (request threads, main/scheduler loop, worker threads) and how access is serialized (lock, atomic with the correct memory order, or single-owner hand-off)
  - **Condition variables:** waits use a predicate (spurious wakeups), and there is no lost-wakeup window between check and wait
  - **Exceptions across threads:** an exception escaping a thread body calls `std::terminate`; every thread body catches or cannot throw
  - **Lifetimes:** callbacks and lambdas do not capture references or pointers that can outlive their owner (slot reuse, request cancellation, model unload)
- For all concurrent and asynchronous code:
  - **Cancellation and shutdown:** cancelling a request or shutting down mid-operation leaves shared state consistent and frees what was allocated
  - **Duplicates and retries:** the same operation delivered twice, retried, or run concurrently against the same state (same sequence, slot, session, or file) is idempotent or rejected
- If no concurrency exists in the slice, mark N/A with justification.

#### 3g. OUTPUT PAYLOAD TRACE (MANDATORY FOR API/RESPONSE/STATE CODE)
- For every important success, error, noop, timeout, duplicate, retry, and short-circuit path:
  a. list every returned, emitted, or persisted field
  b. identify the source variable for each field
  c. substitute concrete post-operation values
  d. verify the field reflects post-operation state, not stale pre-mutation state
- Noop and short-circuit paths are highest priority because they commonly reuse stale values.
- Logs, warnings, metrics, and stats are outputs. Verify each one's name and value against the post-operation state.

#### 3h. CROSS-LAYER VALUE TRACE (MANDATORY WHEN VALUES CROSS FILE/LAYER BOUNDARIES)
- When a value flows across boundaries such as API -> service -> coordinator -> skill -> adapter -> store:
  a. trace the exact value at each layer
  b. verify any transformation rule is explicit
  c. verify the final returned, emitted, or persisted value matches the intended post-operation meaning
- Do not stop after confirming that a parameter is passed through. Semantic correctness at the sink is required.

#### 3i. FAILURE-PATH AND EXCEPTION-SAFETY TRACE (MANDATORY WHEN THE OPERATION CAN FAIL PARTWAY)
- For every error return, thrown exception, early exit, and assertion in or below the changed code:
  a. list the state already mutated before the failure point
  b. show what is rolled back, what is left behind, and what the caller receives
  c. state the guarantee actually provided: strong (no visible change), basic (consistent but changed), or none
  d. show that the object or session is still usable after the failure, or is explicitly invalidated
- An assertion or abort reachable from supported input is a crash (Critical).
- Allocation failure is a failure path.
- So is every write to a file, up to the last byte, the flush, the close and the rename. For a file that replaces another one, show the bytes of the old one after each of these failures, and that the caller is told. A check before the open proves none of it.

#### 3j. STALE-STATE AND INVALIDATION TRACE (MANDATORY WHEN THE CHANGE MUTATES STATE)
- For every mutation in the change, list every cache, derived value, memoized result, index, and counter that depends on the mutated state, including ones owned by other components (request handlers, slots, session caches, metrics).
- Show each one is invalidated or recomputed on every path that mutates the state, including error and noop paths.
- A reader that can observe an old derived value after the mutation is a finding.

#### 3k. NUMERICAL ROBUSTNESS AND TERMINATION TRACE (MANDATORY FOR MATH, SOLVER, SAMPLING, AND ALLOCATION LOOPS)
- Identify every source of NaN or Inf: log or division with a possible zero, square root of a possibly negative value, exp overflow, softmax over a fully masked row, empty selections.
- Check precision: accumulation dtype, casts to lower precision (fp16, bf16, quantized), overflow and underflow on those casts, catastrophic cancellation, and float equality comparisons.
- Use production magnitudes (real norms and ranges), not unit-sized toy values.
- Check feasibility: constraints that can be impossible to satisfy (minimum per item × item count > total budget) are detected and handled.
- Termination: for every loop whose exit depends on data (allocation, search, retry, convergence), show the quantity that strictly decreases or the hard cap that ends it, including when every item is already at its cap.
- Sampling: if a subset stands in for the whole (first N positions, strided samples), show it is not biased on realistic, non-uniform data.

### 4. MULTI-VARIANT MODEL TRACE (WHEN APPLICABLE)
- If the slice touches callback/capture/model-specific graph behavior:
  a. list every matching tensor/callback event in the trace
  b. show the tensor name, shape, branch taken, and state mutation
  c. verify the final state after the full callback sequence
- Minimum requirement:
  - trace the models required by the slice's support matrix
  - plus at least one model variant with multiple matching tensors per layer or per step

### 4b. CONFIGURATION MATRIX (MANDATORY WHEN BEHAVIOR DEPENDS ON CONFIGURATION)
- List every configuration axis the change is sensitive to (backend, precision and quantization types, feature flags, model family, number of sequences, batch splitting, platform).
- Mark every combination inside the supported matrix as:
  - TESTED (test name), or
  - TRACED (trace reference), or
  - GUARDED (the code that rejects it, with `file:line` and the error the user sees).
- A supported combination that is none of these is a finding. An unsupported combination that is accepted without a guard is a finding.

### 5. STATE-MACHINE TRACE (WHEN APPLICABLE)
- If the slice mutates persistent state, trace:
  a. before-state
  b. action
  c. after-state
  d. failure-state
  e. rollback-state
- Apply this especially to:
  - cache state
  - save/restore
  - enable/disable flags
  - overwrite/finalize paths
  - partial-failure paths
- If rollback or cleanup is claimed, verify it with a real trace.

### 5b. RESTART / RESUME TRACE (MANDATORY FOR DURABLE OR SESSIONED SYSTEMS)
- Trace:
  a. before restart
  b. persisted state at shutdown
  c. rehydrated state after restart
  d. operator-visible or user-visible state after restart
  e. duplicate, replayed, or resumed work after reconnect
- If restart changes user-visible truth or silently loses durable intent, that is a finding.

### 5c. STATE PROPAGATION MATRIX (MANDATORY WHEN THE CHANGE ADDS OR CHANGES PERSISTENT OR PER-ENTITY STATE)
- For every new or changed field of persistent, per-sequence, per-session, or per-slot state, list every operation that creates, copies, moves, removes, resets, clears, serializes, deserializes, or migrates the owning entity, and show how the field is handled in each.
- A missing operation, or one where the field is silently dropped or reset to a default, is a finding.
- Saved-state compatibility: state written before the change loads correctly, or is rejected with a clear error.

### 6. UNSUPPORTED / PRECONDITION AUDIT
- List every assumption the code makes.
- For each assumption, state whether it is:
  - enforced in code
  - documented only
  - undocumented
- Especially audit:
  - dtype assumptions
  - divisibility assumptions
  - architecture assumptions
  - flash/non-flash assumptions
  - single-sequence assumptions
  - thread-safety assumptions
  - device/backend assumptions
  - shape/layout assumptions
- For every guard, check the condition it is keyed on: a guard that fires for the wrong feature, or misses a feature it should cover, is a finding.
- If the code relies on an assumption that is not enforced or documented, that is a finding.

### 7. TEST REALITY CHECK
- Do not assume "test exists" means "test proves correctness."
- Verify:
  a. tests are active in the actual build mode used
  b. no assert/NDEBUG trap
  c. tests cover the dominant production case
  d. tests cover at least one boundary case
  e. tests cover the most likely bug class for this slice
  f. tests would have caught the concrete failure modes you identified
  g. the results come from a build of the full target set at the reviewed commit, with warnings as errors (evidence: the command and its final lines of output)
  h. every test claimed actually ran: it appears by name in the runner output with a result. A test that skips itself (missing model, hardware, or fixture) counts as not run.
  i. the tests belong to the gate that runs on every change (suite or label), not only runnable by hand
  j. known failures: the gate passes only if the set of failing tests exactly equals the documented known-failure set, each with the same failure signature. A new failure, a missing known failure, or a changed signature is a finding until explained with evidence. A known failure in this repository's own code is an open bug to fix, not an accepted state.
- If tests are weak, incomplete, or misleading, that is a finding.

### 7b. FINDING-TO-TEST CHECK
- For every Critical or Major finding:
  a. state whether an existing test would have caught it
  b. if not, require a regression test
  c. verify the regression test fails before the fix and passes after it
  d. show the evidence as commands and outputs: the test run against the pre-fix commit (or with the fix reverted) failing for the reason of the bug, and the same test passing at the fix commit

### 7c. MUTATION SPOT-CHECK
- For the 1–3 tests the PASS relies on most, break the guarded behavior on purpose (invert the condition, drop the fix line, perturb the value) and show that the test fails. Restore the code afterwards.
- A test that still passes against broken code proves nothing. That is a finding.
- A break that no test catches is a finding until a trace shows that it changes nothing. The trace names the line that hides the break, and goes through every caller and every early return before that line.
- Report each break with the tests that caught it, from the output of the run. A break with an injected fault, or one that only a tool outside the repository catches, is reported as that.

### 8. DISPROVE-IT PASS (MANDATORY BEFORE ANY PASS VERDICT)
- Assume the code has exactly one bug. Try to find it.
- Systematically test:
  a. smallest valid input
  b. largest expected input
  c. common production input
  d. input where integer division rounds down
  e. input where a loop bound is off by one
  f. input where two code paths interact
  g. input where state persists across calls
  h. input where the ratio of two values crosses an integer boundary (for example, 1280/1024 = 1.25 truncating to 1)
  i. input where two sequences, sessions, or requests share state
  j. failure halfway through the operation (section 3i)
  k. save, then restore, then continue; and continue after a restart (sections 5b and 5c)
  l. a supported configuration-matrix cell with no test (section 4b)
  m. the noop, already-done, and repeated-request paths
- Make at least one attempt against every item in the independent risk list (section 0b).
- You must explicitly document what you tried to break and whether it broke: input, expected result, actual result with evidence.

### 9. SKEPTICISM HIERARCHY
- Be most skeptical of:
  - indexing
  - layouts
  - grouping
  - integer division
  - state machines
  - quantization boundaries
  - persistence / rollback
  - cache and derived-state invalidation
  - error paths that run after a state mutation
  - the areas the implementer marked as lowest-confidence
- Be moderately skeptical of:
  - memory ownership
  - error paths
  - logging accuracy
  - callback sequencing
- Be least skeptical of:
  - naming
  - style
  - grammar
- Clean code is not evidence of correctness.
- Passing the production trace is not enough. Boundary and adversarial traces exist to break what the happy path cannot.

### 10. DEPENDENCY AND SUPPLY-CHAIN CHECK
- For every new dependency added in this slice:
  a. Is it actively maintained (last commit < 12 months)?
  b. Is the license compatible (MIT, Apache-2.0, ISC, BSD are safe; GPL/AGPL require review)?
  c. Does it pull in transitive dependencies with known CVEs? (`npm audit`, `pip audit`, or equivalent)
  d. Is the package name correct (typosquatting check)?
  e. Is the dependency pinned to a specific version or range?
- For dependency upgrades: are there breaking changes in the changelog between old and new versions?
- Merging a new upstream version or updating vendored code counts as a dependency upgrade: review its breaking and security changes.
- If no new dependencies, mark N/A.

### 11. PERFORMANCE REGRESSION CHECK
- If the slice modifies a hot path (request handler, loop body, data pipeline, render path):
  a. Is there a before/after measurement or benchmark?
  b. Does the change add O(n) or worse complexity where O(1) existed?
  c. Are there unnecessary allocations inside loops (object creation, string concatenation, array spread)?
  d. Does the change add synchronous I/O, blocking calls, or `await` in a tight loop?
  e. For database queries: are new queries indexed? Do they avoid full table scans?
  f. For accelerator code: does the change force host↔device copies or synchronizations per step, or move data that should stay on the device?
- Resource budget (mandatory for any change that allocates): compute the full concurrent peak memory for the production case, summing every allocation alive at the same time (model weights, caches, compute buffers, and everything the change adds), not just the largest piece. Compare it with the target hardware and the plan's estimate. Exceeding the target is at least Major; a peak that differs from the plan's estimate is contract drift (Major).
- A measurement reports the command, hardware, and before/after numbers from repeated runs with their spread. One run is a smoke test, not a measurement.
- If the slice is not on a hot path and allocates nothing significant (config, docs, one-time setup), mark N/A with justification.

### 12. CROSS-REPO CONTRACT CHECK
- If this slice produces or consumes an interface shared across repositories (REST API, CLI flags, file formats, database schemas, environment variables, IPC protocols):
  a. List every cross-repo contract touched
  b. Verify the producer's output matches the consumer's expectations (field names, types, units, error shapes)
  c. Verify backward compatibility — will the other repo break if it hasn't been updated yet?
  d. If a breaking change is intentional, verify that all consuming repos are updated in the same release
- Typical contracts: HTTP endpoints and response fields; CLI flags, exit codes, and version output read by launchers; saved-state, cache, and model file formats; environment variables; build stamps read by other tools. Appendix A lists this repository's contracts.
- If no cross-repo contracts are touched, mark N/A.

### 13. PASS BAR
- PASS only if:
  a. no plausible production bug remains
  b. critical contracts are explicit and consistent
  c. assumptions are either enforced or clearly documented
  d. tests are meaningful for this slice
  e. your disprove-it pass did not find a credible failure
  f. no unmitigated security vulnerabilities exist (from security trace)
  g. no timer/resource leaks exist (from concurrency trace)
  h. no breaking cross-repo contract changes are unaddressed
  i. every mandatory section is present with evidence, or marked N/A with a justification that would survive review
  j. the coverage ledger meets section 0c
  k. no UNVERIFIED item touches correctness, safety, or data
  l. every item in the independent risk list is closed with evidence
  m. the test gate's failures match the known-failure set exactly
  n. no finding of any severity is open at the reviewed commit
- Otherwise FAIL.
- There is no "PASS with conditions", "conditional PASS", or "PASS pending follow-ups".

---

## REQUIRED OUTPUT FORMAT

```
## Verdict: PASS / FAIL
Reviewed commit: <full SHA>    Delta: <base>..<head>    Reviewer: <session and model>

## Scope Check
- In scope:
- Out of scope:
- Any scope leak:

## Independent Risk List (written before reading the request's checkpoints)
- <risk> -> closed by: <finding ID or trace reference>

## Coverage Ledger
- <file or function>: TRACED / READ / BUILD-TEST ONLY / NOT REVIEWED — <evidence or reason>

## Findings
For each finding:
- ID: F<n>
- Severity: Critical / Major / Minor
- File:line reference (at the reviewed commit)
- What the code does (with concrete values)
- What it should do
- Concrete failing input or repro command (required for Critical and Major; otherwise mark the finding SUSPECTED and resolve it before the verdict)
- Why this matters in production
- Minimum fix
- Regression test: <required test, or the existing test that would have caught it>

## Traces Executed

### Production trace
- model:
- concrete inputs:
- step-by-step values:
- result:

### Boundary trace
- case:
- concrete inputs:
- step-by-step values:
- result:

### Adversarial trace
- case:
- concrete inputs:
- step-by-step values:
- result:

### Integer arithmetic audit
- every division/modulo/stride/offset with substituted values
- state where truncation/rounding changes behavior

### Output payload trace
- per path: every field, its source variable, its concrete post-operation value

### Cross-layer value trace (if applicable)
- the value at each layer and each transformation

### Failure-path trace
- per failure point: state mutated before it, what is rolled back, what the caller sees, guarantee provided

### Stale-state trace (if applicable)
- per mutation: every dependent cache/derived value and where it is invalidated

### Numerical robustness and termination trace (if applicable)
- NaN/Inf sources, precision and casts, feasibility, loop termination

### Security trace (if applicable)
- attack surfaces identified
- concrete exploit payloads attempted
- for each: did it reach a sink? was it blocked? by what mechanism?

### Concurrency/async trace (if applicable)
- race conditions tested
- timer/resource cleanup verified on all exit paths
- orphaned work identified
- duplicate, retry, cancellation, and shutdown paths

### Multi-variant model trace (if applicable)
- per-model callback/tensor sequence
- final state after all matching callbacks

### Configuration matrix (if applicable)
- each supported combination: TESTED / TRACED / GUARDED with reference

### State-machine trace (if applicable)
- before state
- action
- after state
- failure state
- rollback state

### Restart / resume trace (if applicable)

### State propagation matrix (if applicable)
- per state field: every operation on the owning entity and how the field is handled

## Evidence Index
- every command run: the commit it ran at, its result, and where the full output is

## Dependency / Supply-Chain Check
- new dependencies added: (list or N/A)
- license compatibility: (verified or N/A)
- known CVEs: (clean or list)

## Cross-Repo Contract Check
- contracts touched: (list or N/A)
- backward compatibility: (verified or breaking — with justification)

## Performance and Resource Check
- hot path affected: (yes/no)
- measurement: (before/after with spread, or N/A)
- peak memory total vs target: (sum with components, or N/A)

## Unsupported / Precondition Audit
- list every assumption
- state whether it is:
  - enforced
  - documented
  - undocumented

## Test Reality Check
- build evidence
- what tests actually prove
- what they do not prove
- tests that ran, by name; tests that skipped
- known-failure comparison
- mutation spot-check results
- whether they would catch the failure modes considered

## Disprove-it Attempt
- what you tried to break
- why you chose those cases
- for each: input, expected, actual (with evidence), whether it broke

## Unverified Items
- each item, why it could not be verified, and whether it blocks PASS

## Residual Risks
- behavior this environment cannot exercise (other backends, platforms); each must be outside the support matrix or guarded, otherwise it is a finding

## Deferred Risks
- only concerns about the changed code that are not defects today and are owned by a named later slice
- never an in-scope defect, and never a concern about untouched files

## Pass Justification (if PASS)
- why the traces, assumptions, and tests are sufficient for this slice
```

---

## FINDING SEVERITIES

| Severity | Meaning | Blocks PASS? |
|----------|---------|--------------|
| **Critical** | Data corruption (including cache or saved-state corruption), security issue, crash or abort reachable from supported input | Yes |
| **Major** | Correctness bug, wrong results, wrong value in any consumed output, log, metric, or stat, contract violation, resource exhaustion on the target hardware, supported configuration with no test, trace, or guard | Yes |
| **Minor** | Suboptimal but correct, cosmetic, documentation gap | Yes. Minor findings in scope are fixed in the same cycle, never put in a backlog. A FAIL with only Minor findings needs a re-review of the fix delta only. |

Calibration rules:
- When torn between two severities, choose the higher one.
- Ask of every finding: "Can this affect correctness?" If yes, it is Major or Critical, whether or not the pattern is accepted elsewhere.
- These never lower a severity: "inherited pattern", "same as upstream", "rare in practice", "only on a configuration we don't officially support but still accept", "a test covers the happy path", "a later slice will fix it".
- Resource exhaustion on the primary target hardware is at least Major, never informational.
- A silent fallback that changes results (quietly disabling a feature, switching to a different algorithm) is at least Major.
- A finding is dismissed only by a concrete counter-trace or a recorded failure to reproduce in the Evidence Index, never by argument alone.

---

## RE-REVIEW AFTER FIX

When a slice fails and is fixed:

1. Implementer commits the fix with a message referencing each finding ID.
2. Implementer submits a re-review request with:
   - The new commit SHA
   - `Previous review: FAIL (N findings — <IDs and summary>)`
   - The fix delta: `<previously reviewed SHA>..<new SHA>`
   - The fail-before / pass-after evidence for each regression test
3. The re-review scope is the union of:
   a. every prior finding, re-traced at the new commit (fix descriptions are not evidence)
   b. the entire fix delta, under the full protocol, traces and disprove-it pass included
   c. every caller, callee, and shared-state path the fix delta touches
   d. the full test gate, rerun at the new commit
4. Items that passed before carry forward only if the reviewer shows, from the fix delta's file and function list, that the fix does not touch their code paths. Anything touched is reviewed again.
5. A re-review is never narrowed to "only the failed items". The fix may have introduced new issues.

---

## RULES

- The implementer does NOT proceed to the next slice until the current slice gets PASS.
- If a slice is implemented before the previous slice is approved, that is the implementer's risk — the reviewer may require changes that cascade.
- The reviewer must not suggest improvements beyond the declared scope. File them separately.
- "It works on my machine" is not evidence. The review must trace the code path with concrete values.
- A verdict is bound to its reviewed commit. Later commits require re-review of what they touch.
- When reviewers disagree, the FAIL stands until its finding is fixed or disproven with evidence.

---

## MANDATORY TESTING-REVIEW LOOP

All testing MUST follow a break-fix-review cycle. No exceptions.

1. **Tests must attempt to break the code.** Happy-path-only testing is not acceptable. Tests must include adversarial inputs, boundary conditions, resource exhaustion, and cross-engine comparisons.
2. **Every bug found MUST be fixed, committed, and pushed** before the review cycle concludes.
3. **After fixes, an adversarial re-review MUST run again** under RE-REVIEW AFTER FIX: the full protocol over everything the fix touches. No partial re-reviews limited to the failed items — the fix may have introduced new issues.
4. **The cycle repeats** (test → break → fix → commit → push → review) until the adversarial review returns PASS with zero open findings.
5. **This rule applies to every repository that adopts this protocol.** Keep each repository's copy in sync with the latest version.

### CARLINI LOOP STANDARD (WHEN USING PARALLEL OR AUTONOMOUS IMPLEMENTATION LOOPS)

If a slice is executed using a Carlini-style loop or any equivalent autonomous cycle:

`pull latest -> identify next obvious failure -> fix -> test -> commit -> push -> loop`

the following rules are mandatory:

1. **One integrator owns merges to the shared branch**
- worker sessions may prepare narrow commits
- one integrator is responsible for merge order, conflict resolution, and final branch truth

2. **Parallel workers must have disjoint write scopes**
- do not run parallel autonomous workers on overlapping files, schema, ingestion, state, or UI ownership without an explicit handoff plan
- if write scopes overlap, the work must be serialized

3. **Every loop iteration must run real validation, not only unit tests**
- targeted tests
- live end-to-end traces through the real entry point when the slice affects user-facing or data-facing behavior
- hostile self-review
- revalidation after Critical / Major fixes

4. **Gold-path regressions block progress**
- if a loop iteration causes a live request trace, state trace, quality gate, or output contract to regress, the next iteration must treat that as the top-priority failure

5. **Latency and evidence-quality regressions also block progress**
- a slice is not "passing" just because the output is technically present
- if the feature becomes materially slower, noisier, less deterministic, or less grounded, that is a failure for the next loop iteration to fix

6. **Carlini loops do not waive hostile review**
- autonomous velocity is not evidence of correctness
- the hostile-review protocol still applies in full
- for stateful, persistent, protocol, security-sensitive, or cross-layer slices, external hostile review is still required before the next slice proceeds

7. **Data repair loops must be rollback-safe**
- destructive cleanup requires quarantine/snapshot before purge
- backfills must be idempotent or explicitly guarded against duplicate population
- before/after reconciliation counts are required for any repair loop that mutates durable data

8. **Loop completion requires product truth, not just implementation progress**
- the loop is only complete when:
  - the intended user-facing behavior is correct
  - live traces pass
  - hostile review passes
  - Critical and Major findings are fixed
  - validation is rerun after those fixes
- "the agents converged" is not a sufficient completion signal

### PRE-COMMIT REVIEW REQUIREMENT

Before any meaningful code or behavior change is committed:
1. the implementing session MUST complete a hostile self-review using this protocol
2. all Critical and Major findings from that self-review MUST be fixed
3. validation MUST be rerun after those fixes
4. for risky, stateful, async, protocol, persistence, cross-repo, or security-sensitive slices, external hostile review is required before the next slice proceeds

This loop is mandatory for:
- All benchmark result commits
- All implementation slice commits
- All bug fix commits
- All CI/CD pipeline changes
- All upstream merges (Appendix B)

---

## NON-NEGOTIABLE RULES

- Do not give credit for "looks correct."
- Do not soften the review.
- Do not skip numeric traces on math-heavy logic.
- Do not skip the disprove-it pass.
- Do not accept evidence you did not see.
- Do not narrow a re-review to the failed items.
- If there is any plausible correctness bug in the intended production use of the slice, FAIL it.
- Tests must break things. Every bug must be fixed. Adversarial review must pass. No exceptions.

---

# PART 2 — modelai-llama.cpp APPENDICES

## APPENDIX A — REPOSITORY HAZARD CATALOG

Each hazard class below has caused a real bug in this fork (details in `docs/BUGS-AND-FIXES.md`). When a change touches the area, the matching check is mandatory and must appear in the review output.

| Hazard class | Past bug | Mandatory check |
|---|---|---|
| Stale slot or prompt state after a KV mutation | Crash on a stale prompt cache after reclaim; post-compaction "amnesia" | 3j: after any KV mutation (`seq_rm`, compaction, reclaim), trace the slot's prompt tokens, `n_past`, `pos_min`/`pos_max`, and checkpoints into the next request |
| Per-sequence flags not propagated | `seq_cp`, state save/restore, and `clear()` dropped or kept a stale `is_imrope`; `seq_cp` dropped the flag that runs a compacted prefix, so copies lost the replaced context | 5c with rows for `seq_rm`, `seq_cp`, `seq_keep`, `seq_add`, `seq_div`, `clear`, `state_write`, `state_read`, compaction, reclaim, slot save/restore, checkpoint create/restore |
| Half-open range arithmetic | `seq_rm(p0, n_tokens)` instead of `seq_rm(p0, p0 + n_tokens)` | 3d with `p0 != 0` and `p0 > n_tokens` |
| -inf/NaN from empty selections | Union truncation left heads with no positions: beta = -inf, NaN in V | 3k with a head whose selection is empty |
| Infeasible budgets and non-terminating allocation | `min_per_head * n_heads > budget`; allocation loop ran past its cap | 3k feasibility and termination with every head at its cap |
| Scale mismatch and biased sampling | Q/K norm mismatch; K norms estimated from the first 256 positions only | 3k with production magnitudes and a long system-prompt prefix |
| Stats from the wrong iteration | When the quality gate triggered, stats reported the previous iteration's residual while the worse result was already committed | 3g on every stats field when the quality gate triggers |
| Device residency | Host-pointer swap forced 80+ GPU↔CPU syncs per decode batch (3.4x slower) | 11f plus a decode-throughput measurement |
| Memory totals on the 16 GB target | Q-capture pushed peak memory to 16.4 GB | 11 resource budget: full concurrent sum |
| Mask dtype where fork tensors meet upstream tensors | Upstream's F16 flash-attention mask vs our F32 compacted mask: `ggml_concat` type assert at runtime only | 4b with flash attention on and off; the flash compacted gate in B7 |
| Guards keyed on the wrong condition | F16 mask cast fired for models with `kq_b` (ALiBi) | 6: how each guard treats `kq_b`/ALiBi, SWA, M-RoPE/IMROPE, hybrid, and MoE models |
| Dead or conflated flags | `--no-cv` parsed but never read; `--no-beta` routed to the wrong pipeline | 1b |
| Mixed K/V types in backend gating | Metal flash attention rejected mixed `q8_0`/`q4_0` K/V | 4b with mixed K/V types on each backend |
| Tool-call parser strictness | Bridge text before `<tool_call>`, repeated tool calls, stringified JSON arguments | Adversarial transcripts for each supported template: bridge text, repeated calls, nested JSON arguments, partial streaming |
| Unbounded recursion on long input | `std::regex` fallback overflowed the stack | 3e with inputs of 100K+ characters |
| Hard thresholds | A 64-token checkpoint threshold broke short hybrid/SWA sessions | 3b below, at, and above every threshold |
| Inherited CI workflows | Upstream workflows consumed CI minutes on the fork | The B8 audit command |
| Units where a fork value enters upstream math | Compacted-prefix beta was fitted after the softmax scale but added before it (beta/sqrt(d) at runtime); upstream later moved the bias after the scale and multiplies it by ALiBi slopes | Trace the value into the softmax: before or after the scale, softcap, and ALiBi slope; `test-kv-compact-beta-units` on a RoPE and an ALiBi model |
| Zeros derived from values that can be -inf | Live-key bias built as `beta[0] * 0`: NaN whenever beta[0] = -inf | 3k: build zeros with `ggml_pad`/fill, never by scaling data |
| Host reads after asynchronous backend work | `llama_kv_cache_compact()` read a partly written cache on Metal: nondeterministic logits | Every host read of backend tensors synchronizes first; run the same case twice in one process and require identical output |
| Host writes to data another request's decode may still use | A reclaim packed a shared cache, moving another slot's cells while its prefill ran; `/compact` did not synchronize | Synchronize before host writes to shared backend data, or do not move what others own; test with an unsynchronized decode of another sequence in flight |
| Graph inputs created but never uploaded | Hybrid memory inputs created the compacted-prefix inputs but never set them; the hybrid iSWA builder never created them | For every input a change creates, find the `set_input` and `can_reuse` of every input class that can own it (plain, iSWA, hybrid, hybrid iSWA) |
| Values beyond the storage type | Fitted V beyond F16's 65504 stored as inf; F32 caches have no `from_float_ref` | Round-trip every payload through its storage type; test F16, BF16, F32 and a quantized type |
| Thresholds that NaN passes | `if (cos < t) fail` passed a NaN cosine | Write `if (!(x >= t)) fail`; feed one NaN through every quality check |
| Features accepted where the graph cannot honor them | MLA (K-only) and relative-position-bias models accepted compaction and dropped the prefix | Gate every model family whose attention path lacks the feature; check acceptance against an output-level test, not the gate alone |
| A replacement enabled while the data it replaces is still read | Compacted prefix enabled before (or without) the reclaim: the original prefix was attended as well | Trace what the consumer reads between enable and cleanup, and for a refused or skipped cleanup; compare against the cleaned-up result |
| A feature that runs only in some batch shapes | The compacted prefix ran only in single-sequence ubatches, and the server's multi-slot batches skipped it | List the shapes the scheduler produces (server slots, unified and multi-stream caches) and test each against a single-sequence decode |
| A test that passes because the feature is off | `/compact` contract tests passed on a 404 (endpoint not enabled) | Assert the success status before the property under test; a mutation that disables the feature must fail the test |
| Fork code on a path that upstream moves to another thread | `/slots`, `/metrics` and `/props` read the KV cells on the queue's worker thread while the main thread decoded: crash | 3f: for every server task handler with fork code, name the thread that runs it and what the decode changes meanwhile; send the requests during generation, also with ThreadSanitizer |
| A reused graph keeps what it was built with | `llama_set_eval_callback()` reached only the next graph that was built: a capture after a generation saw nothing, and a removed callback still ran | 3j with the reused graph as one of the caches; test every setting change between two decodes of the same shape |
| A fork fix that nothing calls any more | Upstream rewrote the server's checkpoint code; the fork's helper then ran only in its own unit test, which kept passing | The B6 check for callers; test through the real entry point (server, CLI), not only the helper |
| A cached property that a copy of the data does not refresh | `seq_rm` and `seq_cp` rebuilt the layers of a compacted prefix with their beta, but the new layer kept its default "all beta zero", so the graph left beta out; the server calls `seq_rm` with every request | For every flag or count derived from stored data, list each operation that rebuilds, copies or restores the data and check that it updates the flag; test through the calls the server makes, not only right after the compaction |
| Work that waits for the next decode | `seq_add` and a copy between streams change K and V only with the next memory update: a compaction before it read K without the rotation and cells that were not filled, and moved cells that the copy still had to read | Before host code reads or moves cells: run the pending updates, then synchronize. Test the operation directly after `seq_add` and `seq_cp`, with no decode in between |
| A test that compares two runs with the same error | A context shift was tested as "with a reclaim equals without one"; both kept the old rotation of the compacted K | 8: at least one comparison per behavior against a result that does not use the code under test (for `select`: the kept tokens in a cache without compaction) |
| A graph that drops rows before its last attention layer | Upstream let Gemma 4 drop the tokens without output before the layers that reuse KV. The mask, K and V of a compacted prefix kept a row for every token: crash at the first request after a compaction | B5: for every upstream change to a model graph, check where `inp_out_ids` is applied relative to the last attention layer; `test-kv-compact-archs` |
| An upstream function called without what its callers do first | A compaction called `memory_update()`, but not the `sched_reserve()` that `decode()` runs before it: abort after a changed sampler, and wrong logits while a draft context computed in the same buffers. With the reservation added, a lack of memory stopped the server: only the decode loop caught that exception | When fork code calls an internal upstream function, list what every upstream caller does before and after the call and which exceptions it catches, and do the same or say why not |
| A cache that recognizes its content by the size | The uploaded beta of 32 tokens and a ubatch of 1 was used for 16 tokens and a ubatch of 2 | 3j: key a cached upload by a version that every writer moves; test two shapes with the same number of bytes |
| A feature that is refused, but whose data comes in another way | A state with a compacted prefix loaded without a message into a cache that refuses compaction, and the sequence lost the compacted context | For every refusal of the gate, also check the ways in that do not ask it: state and slot files, the disk cache, copies of a sequence, a context that shares the cells |
| A test failure explained without a control | `test-kv-compact-beta-units` failed on Gemma 4, and the documentation put it down to random weights. It was the crash above | A failure counts as a bug until a run without the code under test fails in the same way, on the same model with the same weights. A control that gives the same bits as the original run disturbed nothing and proves nothing |
| A gate test with a tolerance on random weights | `test-kv-compact-archs` failed with one of eight seeds of Metis 16, because rounding on Metal moved the logits beyond the tolerance. The wider tolerance after that passed 118 of 125 models with a wrong K in one layer | Measure the rounding on every backend with at least 20 seeds (`test-llama-archs -s <seed>`), and find the cause of every failure. Then break the code on purpose, in small ways too: the test must notice |
| Two parts of one state that are replaced one after the other | A state load dropped the compacted tokens of a sequence, but replaced its cells only if the state had cells: a mix of two texts, or a hole after a failed load | 6: load, copy and remove each kind of content over each other kind, also the empty one, and cut the data off in many places. The result must be the new content, the old one or nothing |
| Another context that reads the data | A compaction waited for a draft context that shares its compute buffers, but not for one with its own buffers that reads the same KV cells | 3f: before the host moves or frees data, list everyone who can read it (contexts with `ctx_other`, other slots, other threads) and wait for each one. Test each with a computation in flight |
| One range for a state that operations cut up | The compacted prefix stood for one range of positions: a copy of nothing erased it, and removing the last kept token brought the dropped tokens back | 5c with every sequence operation applied to nothing, to the start, the middle and the end of the range, each compared with a cache without compaction that had the dropped tokens removed (`test-kv-compact-seq-ops`) |
| A trial run that does not undo all it did | `llama_kv_cache::prepare()` places every ubatch to see whether they fit and put back the cells of the slot, but not the ones that `apply_ubatch()` purges for a sliding window: tokens of an earlier ubatch lost a part of their window | For code that applies a change to try it: list everything the applied function changes, not only what its arguments name, and show that each is put back. When upstream changes `apply_ubatch()`, compare `get_purged_cells()` with it (`test-kv-cache-ubatches`) |
| A number named for one thing and computed as another | `/slots` reported the position where the compacted range ends as the count of compacted positions, and the span of the memory's positions as the tokens in use, which is 1 on a hybrid model | 3g: for every number in an API say what it counts (positions, cells, stored tokens), and check it where these differ: a range that starts after 0, a hybrid and a sliding-window model |
| An update in place that can stop half-way | The abort callback stopped a K-shift between two layers, and the next try rotated the layers that were done again | 3i: for every update in place, what a stop after each step leaves, and whether the retry repeats finished steps. Test a stop after the first, a middle and the last step |
| Data saved while work on it waits | A state saved between `seq_add()` or a copy to another stream and the next decode had the new positions with the old K | Run the pending updates before every host read of the cache, also for a save, a size query and a load. Test each directly after `seq_add` and `seq_cp` |
| A reference whose cells are in another place | An acceptance oracle removed cells before it decoded a second sequence, so the last token found its own cell at another place among the cells it attends to. With quantized weights on the CPU that alone changed the logits by 0.15, without any compaction: the activations are quantized too, and a last bit that tips one of them is a few percent of a logit. For stories15M-q4_0 457 of 1500 placements of the same tokens differ, by up to 3.2e-2 of the largest logit, and the rest are equal to the bit | Before a comparison of two caches with a tight tolerance: a control without the feature under test that only moves the cells (`placement_noise()` in `test-kv-compact-seq-ops`), on the same model and backend. A failure counts as rounding only with such a control, and a model that fails the control is not compared. Use F32 weights or a GPU for the comparison |
| A comparison that passes by luck | A new test went on from a context checkpoint and compared the five most probable tokens with those of a complete computation. The values can differ there by up to 0.18. The order was the same for the text of the test, but for only 1 of 12 texts on the GPU. The first hosted machine with another processor failed | 7: look for a reference that computes the same tokens in the same batches, then the difference is 0 (here: the same requests, the last one without cache reuse). Where there is none, measure the largest difference with a dozen other texts, and set the limit far from it and far from what the defect does. At the end of a list of the best tokens, two with nearly the same value change places |
| A fix that a client cannot see | A client compacted if `/props` had the flag `slot_revision`. The version with BUG-I06 has this flag and the same contract version, so the client would have compacted there too. Found after the fix was published, while the notice for the clients was written | 12: for every fix of a defect that a client can run into: how does the client tell a server with the fix from one without it? Read the check in the code of each client, and try it with both versions |
| A workaround that was tested with one request | The bug list said that `"cache_prompt": false` in the first request of a chat avoids BUG-I06. The test had sent this one request. The next one of the same chat was wrong again as soon as its state had left the prompt cache | Test a workaround like a fix: the requests after it, a full cache, a restart, and a client that does not know about it |
| An empty range that a backend takes for everything | `llama_memory_seq_cp()` with `p0 == p1` replaced a whole stream and a whole recurrent state, and a part of a sequence without recurrent state took the state of its destination | For every range argument: the empty range, the range that ends before it starts and the range without tokens, on every memory (KV, iSWA, recurrent, hybrid), with one stream and with one stream per sequence. Check the positions of the destination, not only its next logits: all contexts of a comparison can be wrong in the same way |
| "Nothing" tested only with empty things | The fix for empty ranges and its tests used an empty range or an empty source. A source of 12 tokens and the range [64, 96) has nothing to copy either, and gave a hybrid model the state of another conversation | For every operation on a range: the range is not empty and the source is not empty, but none of its elements is in the range. Before, right behind, and far behind the elements, bounded and open. Compare the bytes of the whole context before and after, not only positions |
| A check before a write that is taken for the write | A save looked whether the state had a size and then opened the old file, which empties it. "A failed save leaves the file" was claimed from a test that failed before the open. A full disk destroyed the last good file, and a failure of the last bytes, which are written on close, was reported as a success | 3i for every file that is written: fail at the open, after 1 byte, in the middle, at the last byte (`setrlimit(RLIMIT_FSIZE)`, without a GPU, whose driver writes files too: `GGML_METAL_DEVICES=0`, because Metal's writes its caches at every start, also with `--device none`), in every part that is appended, and at the rename. After each: the old bytes, the answer, what is left behind, and a load in a new process |
| A note kept by name that belongs to a state | The rollback of a recurrent state was noted per sequence (`rs_idx`). Copying the state did not copy the note, and losing the state did not clear it | 5c for every array that is indexed by a sequence, a slot or a cell next to the thing it describes: each operation that moves, copies, shares, replaces or drops the thing must do the same to the note |
| A step that only the complete message gets | The coercion of stringified tool arguments ran on the complete message only, so the last partial parse was not the start of the final one and a streamed tool call ended with `Invalid diff` | 3g: for every change to a parsed message, what a longer input gives must start with what a shorter one gave. Test a cut after every token, and keep the check of incremental diffs on for every case in `test-chat` |
| An operation that borrows a kernel without its dispatch | `ggml_set` and `ggml_acc` on Metal ran the copy kernel with one threadgroup per row, where the kernel needs one per 1024 values: longer rows were copied in part | For a backend operation that reuses a kernel: compare its dispatch and arguments with the operation that owns the kernel, and test sizes above each limit of the device (threads per threadgroup), exactly |
| A test that passes because it did not run | `test-backend-sampler` exits 0 in a tenth of a second when `LLAMACPP_TEST_MODELFILE` is not set. The model gate counted it as passed for months, and with a model it fails on upstream's own assertion | 7: in every gate, read the output of tests that finish at once for a skip message, and count skipped tests apart from passed ones. Run the gate again with what the skipped tests need (B7) |
| An address that is taken for an identity | A client that compacted or saved "slot 0" after its turn could hit the conversation of another client, which had taken the slot in between. Two conversations of the same length have the same positions, cells and sizes, so no number in the answer shows it | 3f: for every request that acts on state the client saw earlier, let another client replace that state before the request arrives and while it waits in the queue, with a conversation of the same length. The request must name the state by something that is never used again, and the check must run again when the request gets its turn |
| A helper that decodes in a context that is in use | The compaction methods that decode knew sequence 0 only. Their text stayed in the recurrent state, pushed the chat out of its sliding window, and used the logits, adapters and output kind that the last decode had left | 3j: list what the decode reads (output kind, adapters, sampler, the logits of the last decode) and what it changes (cells, recurrent state, window, logits). Set the first, put back the second. Test on every sequence and memory class, with a small batch, with a full cache, and right after a decode of another slot with other adapters or embeddings (`test-kv-compact-archs --decoding`) |
| A parameter that becomes another value | `json_value()` returns the default for a wrong type and converts what does not fit: `"ratio": "4"` was 2, `4294967346` was 50, `"id_slot": 1.5` was slot 1 | 1b: for every request parameter: a string, a fraction, a bool, null, each limit and one beyond it, and 2^32 plus a valid value. The answer is an error or this value, never another one. Also a body that is no object |
| A result that repeats the request | `/compact` returned its target as the number of kept tokens. `nonuniform` keeps fewer (35 of 60) | 3g: every number in a result is read from the state after the operation. Test a case in which the target and the result differ |
| An observer that changes how the work runs | The callback that captured the queries answered yes for every node of the graph, so the scheduler computed and synchronized each node alone: 7 to 9 times slower | 11: an eval callback says yes only for the tensors that it reads. Measure with the callback and without it |
| A test that talks to another server | A server left over from another run held the port. The server under test could not bind it, and the leftover one answered: failures, and passes, that say nothing about the code | 7: name the binary that answered (`/props`). Runs side by side have ports of their own, and a run leaves no server behind. `ServerProcess.start()` refuses a taken port (`test_harness.py`); probes outside the harness have to check it themselves |
| A cleanup that takes more than the failed step had touched | A context checkpoint has only the sliding window or the recurrent state. After one that failed to load, the fork removed the whole sequence, so an older, good checkpoint loaded "successfully" into a sequence without the rest of its text | 3f, 3i: for each flag and variant of an operation, list what it replaces, and check that a failure clears exactly that. After the failure run the caller's next step (the older checkpoint, the retry) and compare its logits with an undisturbed run; an empty sequence is not proof of a clean failure |
| A local fix that nobody compared with upstream's | Upstream had an open pull request for the same failed load. Its test failed on 63 of 161 models with the fork's fix, which had passed the fork's own tests and two reviews | B6: search upstream's tracker for every local fix, and run the tests of the pull requests that fix the same defect against the fork |
| A mark that only some of the writers set | `shares_cells` marked slots that share a prompt, but the copy for several answers (`n_cmpl`) did not set it. The shift that asked only the mark moved the text of another answer | 3j: for every flag that describes data (shared, stale, cached), list each function that brings that condition about. Better: ask the data |
| A state that means "queued" and is read as "done" | `SLOT_STATE_DONE_PROMPT` says that the whole prompt is in the batch. The server decodes a full batch in parts, and gave the second answer its copy after the first part | 5, 3f: for every check of a state after a decode, split the batch at each token before that point |
| Something held by work that only waits | A slot with a new request kept the text of the earlier one until the request started. Nobody could free it: the server cleared slots without a request, and paused requests that run | 3f, 3i: for each state of a request, list what it holds and who can take it back when it is needed. Fill the resource while requests are in every state |
| Tests with one or two requests at a time | Three defects that need several requests at once (a batch decoded in parts, old text in waiting slots, cells that two answers share) passed the whole server suite, upstream's too | 3f, 8: run many mixed requests on a cache that is too small, and check two things: nobody gets an error that is not their own fault, and every answer is the one that the same text gets alone (`test_many_requests.py`). The test fails if nothing was crowded. Run it on upstream's server too, to tell whose defect it is |
| A change that is applied again on every pass | Each shift multiplied the cached keys by the RoPE magnitude factor, which they already had | 3c, 3k: for data that is changed in place, apply the operation three times, and there and back again, and compare with data that was never touched |
| A test whose parameters hide the defect | Upstream's test for shifts scaled the positions linearly, where the factor of the row above is 1. It passes on the faulty code in all 123 cases | 7, 7c: for every factor, offset and count in the code under test, one case in which a wrong formula gives another result: not 0, not 1, not the default. Then break the formula and see the test fail |
| A test that only a disabled workflow runs | Upstream starts its tests for shifts, several devices, fused operations and threads from its workflows. The fork disables them, so nothing ran these tests here | B7: compare the commands in upstream's workflows and `ci/run.sh` with the gates of the fork |
| A documented error that no request ever got | The README promised 501 for models that cannot be compacted. Two kinds of memory got 500 from an earlier check | 1b, 8: get every documented error code with a real request, for each reason in the list |
| A fallback that is no longer reached | After a fix let more requests go on from their live state, the tests of damaged checkpoints passed without loading a checkpoint | 7, 8: a test of a fallback shows that it got there (a counter, a line in the log). After a change that makes a path rarer, look for the tests that depended on it |
| Two runs that share a file name | `test-llama-archs` numbered its temporary files from 0 in each process. Two of them at the same time read each other's models | 7: start every test twice at the same time |
| A break that was called harmless | All tests passed on a server that kept the name of a slot after a load from the prompt cache. The self-review noted that the next launch renames the slot anyway. A request for several answers can fail before that launch, and then the slot has somebody else's conversation under the old name | 7c: every caller and every early return between the broken line and the line that is said to hide it. Then a test for the way that remains |
| A filtered log that hides the failure | The output of a build was searched for "error". "No rule to make target" did not match, and the old binary was tested | 7: use the exit code of the command, not of the filter behind it, and check that the binary is newer than the change |
| A reserved graph without the fork's own tensors | The compute buffers were reserved for the largest graph without compacted tokens. The first decode after a compaction needed larger ones, and by then the cells were freed: error for every running request | 3i, 11: every tensor that the fork adds to a graph is in the graph that reserves the memory. Then let each allocation after the point of no return fail, one after the other, on a test device (`test-kv-compact-memory`). After each failure: the old state, an error as the answer, and nothing missing in the next successful run |
| A small graph that needs more memory than the largest one | A graph for one token with compacted tokens got a plan of its own, larger than the reserved one for 512. With a part of the model on the CPU, small ubatches and those with few outputs run on other devices. For most models all chats together need the most, for MiniMax-01 a single one, and on Metal for others too, if the ubatch has few tokens for each chat | 11: after the reservation decode 1, 2, 31, 32 and `n_ubatch` tokens, of one chat, of two and of all, with one output and with all, until the cache is full, with all, some and no layers on the device. Compare the sizes of the buffers: `n_reallocs` leaves out plans with other devices. Without BLAS, which hides a partial offload on a Mac |
| A test device that asks for less than a real one | The sweep over all models ran on a test device in the memory of the CPU and found no buffer that grew. On the GPU the buffers of 12 models did: Metal copies K and V for some operations, in the same buffer. The first look at the results of the GPU said "none" as well, because the filter only had the words for the buffer of the host | 7, 11: read what each real device adds to the size of a tensor (`get_alloc_size`), and give the test device the same. Run the sweep once on the real one. Try the filter on a result that has a failure |
| One more example instead of a random test | "No decode needs another plan" was checked with chosen ubatches, for 161 models. Two more examples found two gaps on one day. A random test over the settings found the third in its first run | 7, 3k: for a rule that has to hold for every input, a random test over all settings at once, with the seed in its message (`test-kv-compact-memory --random`). Make sure that it also reaches the known exceptions |
| Something saved that outlives what it points into | The context saved where the tensors of a graph go, and a flag kept the buffers from getting smaller. A buffer that could not grow was gone, the next one was smaller, and the saved places were behind its end: the process stopped. Upstream's shared buffers had the same gap | 3i, 5c: for everything that is saved for later (plan, offset, pointer, size), what makes it invalid, also after a failure, and who checks that when it is used. A flag that is said to prevent it is not a check. Test the failure, then the smallest next step, then the use |
| A division by the number of sequences | 31 rows shared by 32 streams are 0 rows: the reservation stopped the process | 3d with one sequence, with all of them, and with more of them than rows |
| Work that is repeated for every token | The K and V of the compacted tokens were inputs, uploaded for every ubatch, and no graph was used twice. The speed after a compaction had only been compared with that of an older version, which did the same work: no regression. Compared with the speed before the compaction, a token took 104% longer on a model with the dimensions of an 8B one | 9, 11: for each input of a graph its size for a production model, and how often it is filled. Compare with the state without the feature, not only with the last version. Measure with production dimensions (random weights will do) and in two sizes: noise does not grow with the model |
| An error that is only logged | A K-shift without memory wrote a line to the log, and the decode went on with keys of the old positions | 3i: for every error that is logged and not returned: what does the next step read? Let it fail, and compare the next logits with those of a run in which it worked |
| An exception that leaves the C API | `llama_decode()` after a changed setting threw when the larger buffers did not fit, and a C program ended | 3i: for every function of the C API, what it calls that can throw, and who catches it |
| A state that can be saved but not loaded | The merge of two compacted sequences had more tokens than positions that it stood for. It worked and was saved, and the load refused the file | 5b, 5c: random operations on the state, thousands of them, each followed by a save and a load, and a comparison of the two states |
| Code for a platform that nobody has run | The replacement of a file on Windows was written, reviewed and documented without a compiler. There 115 of 120 saves failed next to a program that read the old file | 7: for every `#ifdef` of a platform, the run that compiled it and the run that executed it (the hosted checks). For files on Windows: a reader that allows the removal and one that does not, and the access list |
| A comparison that skips what is missing | A test compared the probabilities of two answers token by token, up to the first token that differs. Two tokens had none. All later ones were compared with the wrong partner, which looked like another text, and the comparison stopped. It passed 8 times of 8. A hosted run failed by luck | 7, 8: compare the lengths of two lists first, and each with the number that the producer reports (`zip(..., strict=True)`). A test that fails in one of many runs is a finding until its log explains it |
| A check that is green because it runs nothing | The hosted server tests had an option that pytest does not know, and a pipe into `tail`, which hides the exit code. The step was green, and had not run a test since it was added in March 2026. Other tests were skipped because their models were missing | 7, B8: read the log of one run of each check: how many tests ran, how many were skipped, and why. No pipe behind the command that decides. Break something, and see the check fail |
| An answer that is sent before the clean-up | A failed save sent its error, and removed its temporary file a moment later. It passed here hundreds of times. A hosted run saw the file | 3f, 3g: what is still to do when the answer leaves? Make that step slow (a library function replaced through `DYLD_INSERT_LIBRARIES` or `LD_PRELOAD`), and look right after the answer |
| One result for several requests | With sampling in the backend, the last token of a shared prompt was sampled once, and all answers to a request began with the same token | 3f: for every step that is done once for several answers, what in it belongs to one of them (seed, sampler, grammar, adapter). And run the server tests with the environment of upstream's checks (B7) |
| An option of the fork that only the direct start knows | `llama serve` loads a model in a service. The route of `/compact` and its environment variables did not get there | 1b, 12: every option, variable and route of the fork in a server that is started directly, behind a router, and by a service |
| A number that nobody measured again | Three claims of March 2026 were repeated for nine months, also on the website. In the raw data of the same month, every row said the opposite of the first. In the tests behind the other two, the question had the answers in its own prompt, and the lengths of independent chats were added up | 9, 11: for every number in a document: the command, the date and the raw data. Then read the test: when the timer stops, whether the baseline is the best one, what the question contains, and what is added up |
| A test that does the repair itself | A test called the function that brings the device copies up to date before it looked at them. A break of the call in the real path passed | 7, 7c: a test calls what a user calls. Internal functions only read |
| A commit that does not build alone | A series of ten commits was built and tested as a whole. Three of them did not compile, because an early one had the header of a later one | 7: build and test every commit of a series in a worktree of its own before the push |
| A simulation that was not active | Variables that make a GPU look like the one of the hosted machines were passed through `env` and `nice`. macOS removes `DYLD_*` there, so the runs were ordinary ones, and passed | 7: a simulation prints that it is active. A run without that line does not count |
| A probe that was built with an old header | After a new field in a private class, a probe that was not compiled again read other fields, and reported a leak | 7: compile every probe again after a change of any header |
| An attention row without a visible cell | A draft without cells of its own attended to nothing when its token was a window behind the last cell: NaN without flash attention, something else with it | 3k: each row of a mask has a cell that it can see. Run with and without flash attention |
| A model that is only tested with one chat and all outputs | CogVLM returned the logits of other tokens if only the last one had an output, and PLaMo 2 mixed up the tokens of several chats. Every test had one chat, or an output for each token | 3b, 7: several chats in one ubatch, with an output for the last token of each, against each chat alone (`multi_seq` in `test-llama-context`, for every generated model) |
| An exception list in a test | The random test let some models make new plans, with the note that these need no more memory. Nobody had measured that, and it was wrong for two of them | 7, 8: no list. Or for each entry the number that shows it is harmless, measured by the same test |
| A choice that is tested by examples | Which saved plan a ubatch gets depends on five numbers. Random contexts passed, and a gap for more than 31 chats without outputs stayed | 7c: make the choice a function without side effects, and try every input up to a size beyond all thresholds (`test-kv-compact-plans`). Check there too that no result is superfluous |
| A choice that is tested with every input, but called with a wrong one | The test of every ubatch passed. One of its inputs is the number of rows in the last layers of Gemma 4, and the context counted them in another way than the graph does | 3h: trace each input of such a function to the place that decides it, and let both use the same code. Run the whole path for the model with the special case, once for each setting that its rule depends on |
| A list of the numbers that models have today | Metal has a kernel for ten numbers of experts for each token. A model with another number stopped the process at the first long prompt, and no generated model had one | 3b, 6: for every lookup by a number from the model file, try a number that is not in the list. It needs another path or an error |
| One device taken for all | The plans were made for the operations that Metal takes over from the CPU. CUDA, SYCL and Vulkan take over others | 4b, 11: read `offload_op` of every backend, and give the test device each of these rules. The documentation says which devices were only simulated |
| A test that fails on some of the hosted machines only | A hosted run failed in a test that had passed twice. It was no accident: 2 of 10 machines have a processor with AMX, for which ggml has other kernels, and these had two defects | 7, 10: print the type of the processor in every hosted job. Before a failure is called an accident, run the test on several machines, and run unmodified upstream on the one where it fails |
| A fix whose own test passes, while the failure that led to it stays | Wrong values on processors with AMX led to a defect in the kernels, by reading the code. It was fixed, with a test that failed before and passed after it. The model that had failed still gave the same wrong values: another defect in the same function was the cause, and the test had no weights of that size | 7: run the failure that started the search again with the fix, on the same kind of machine, before the cause is called found |
| A failure before the fix that is only counted | The new memory test was run on the published version for the number of its failures. It did not end with the exception that the documentation named, but with an assertion of the allocator: another defect, which the new code only hid | 7: read how the old version fails, not only that it fails. A stop that the fix does not explain is a defect of its own |
| A test with more threads than the machine has CPUs | On a hosted machine with 3 CPUs, tests with the default number of threads took many times as long, because waiting threads spin | 7: every context in a test sets `n_threads` and `n_threads_batch` |
| A state that is less than its key says | The server finds the slot for a prompt by the tokens that both have in common. A compacted slot still lists all of its tokens, but the memory has a part of them only. A new chat with the same start was answered without the dropped part of its own text, for nine months. In every test the client was the same before and after the compaction | 3b, 3j: for everything that is found by a key (a common prefix, a name, a hash), is all of what the key stands for there? Give the state to a second client whose text parts from the first one before, inside and behind the changed part, and compare the answer with that of an empty server |
| A rule about chats that was tried with a few formats | The first fix of the row above looked for the messages of the chat in the text of the prompt. It passed with the templates of its tests. Other templates write a message in another way when it gets older, and there the next turn of the same chat was refused | 3b, 6: run a rule about chats with every template in `models/templates`, with and without a system prompt, tools and reasoning, and count what it gets wrong in both directions |
| Two parts that count the same thing on their own | The server lists the tokens of a slot, the memory has their cells and knows which ones were dropped. When a shift or a reused chunk removed the last kept token, the memory forgot the dropped ones, and the server did not. Each side was right by itself. The answer came from a text with a hole, or every request of the batch got error 500 | 3b, 3f: after each operation, compare the numbers of both sides for every slot, sequence or file. Put the comparison into a random test: one that held conversations, with a server without a cache as the reference, found this after all fixed tests had passed |
| A request that ends between two steps | A slot had copied the start of its prompt from a busy one, and the request was cancelled before it started. The slot kept the name of the chat that it had held earlier | 3f: end a request in each of its states (cancel, closed connection), and compare what the slot holds with what it says it holds |
| A check that takes every answer | The hosted step for `/compact` was green with every status below 500. It had got 200 with `applied: false` from the first day, because on its model the request changes nothing | 8: a check reads what a request has changed. The status only says that there was an answer |
| A test text that repeats itself | The text of the quality test was one paragraph, again and again. What was kept had every sentence of what was dropped, and the similarity was 0.9965. With real text it was 0.838 | 3b, 11: a text that says nothing twice, and a question that only the dropped part can answer |
| A claim that is withdrawn in the documents only | The documents had withdrawn a ratio of 50 since 2026-12-28. The note of `tested_envelope` in `/props` still recommended it to every client three days later, and comments in the tests had the old conclusions | 1, 3g: search the whole repository for a number that is withdrawn: answers of the API, help texts, log messages, comments, tests and scripts |

### Repository contracts (section 12)

- `llama-server` HTTP API: `/health`, `/props` (including the `modelai` contract block), `/v1/models`, `/completion`, `/v1/chat/completions`, `/metrics`, `/slots`, and `/compact`
- `llama-server` CLI flags and `--version` output, read by launchers that locate and start the binary
- saved state and slot files: format and compatibility across versions
- GGUF metadata read by fork code
- the C API in `include/` and `ggml/include/`, for programs that link the library. They are compiled with a copy of the headers, so a struct that changed breaks them without an error message

### Build and gates

- Build the full target set: `cmake -B build -DGGML_METAL=ON -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_EXAMPLES=ON -DLLAMA_FATAL_WARNINGS=ON && cmake --build build --config Release -j`. Building only the library target is not enough: server and test breakages surface late.
- Gate: `ctest --test-dir build -L 'main|behavior' -LE 'model|python' --output-on-failure`, plus the `python` tests run with an environment that has `requirements/requirements-convert_hf_to_gguf.txt` and jinja2 installed (ctest pins the configure-time interpreter)
- Support matrix: `AGENTS.md`

## APPENDIX B — UPSTREAM SYNC (MERGE) REVIEW

This applies to every merge of upstream llama.cpp into this fork. Review the merge as a change to this fork, not as a change to upstream. All of Part 1 applies; this appendix adds the merge-specific checks.

### B1. Provenance
- Record the fork base SHA (`modelai-main`), the upstream SHA merged, and the merge commit SHA(s).
- Count the delta against `modelai-main`: `git rev-list --count modelai-main..<upstream SHA>`. Never count against `origin/upstream-master` or any other tracking branch that can be stale.

### B2. Large deltas merge in checkpoints
- If the delta is more than about 500 upstream commits, merge in checkpoints of at most about 500 commits each (consecutive upstream SHAs). Build, run the gates, and commit at each checkpoint, so a breakage can be traced to an upstream window. Review every checkpoint merge.

### B3. Conflict ledger
- For each conflicted file (from the merge message's `Conflicts:` list): the resolution (ours, theirs, or manual) and why.
- No conflict markers remain: `git grep -nE '^(<{7}|>{7})( |$)' <merge SHA>` prints nothing.

### B4. Silent-merge audit
- Files changed by both the fork and upstream since the merge base are where git can merge text cleanly and still break behavior. Treat each one as a conflict:

  ```
  MB=$(git merge-base <fork parent> <upstream parent>)
  comm -12 <(git diff --name-only $MB <fork parent> | sort) \
           <(git diff --name-only $MB <upstream parent> | sort)
  ```

- For each file, review every fork-owned region of the merged result against the upstream changes around it.
- Check placement, not only presence. A merge can move a fork line into an upstream function with similar text (2026-12: the hybrid iSWA compacted-prefix setup landed in upstream's new `build_inp_mem_hybrid_iswa_rel` instead of `build_inp_mem_hybrid_iswa`). Comparing the fork's added lines before and after the merge as sets cannot see this. For every fork-added line, compare its enclosing function in the fork parent and in the merged result, and explain every difference.
- For compaction, `test-kv-compact-archs` in the main gate compares every generated model that the gate accepts with a cache from which the same tokens were removed. Also run `test-kv-compact-beta-units` on one generated model per attention input (plain, iSWA, hybrid, hybrid iSWA, ALiBi); after graph changes, on every generated model, made with a fixed seed so that a failure can be repeated (`test-llama-archs -s 1 -o <dir>`). Run `test-kv-compact-memory --random 20 1` on every generated model too: a new model can bring a graph that needs another plan or more memory after a compaction.
- `test-llama-archs` has no model for some architectures. List those that are new or changed in the merge, and check each one: a small model written for the purpose, or at least the graph read against the compaction code. Name them in the verdict.

### B5. API and semantic drift audit
- A full build catches changed signatures. It does not catch changed meaning that still compiles. For every upstream-changed function, struct, or field that fork code calls, extends, or initializes, read the upstream diff and check each fork call site. Known patterns:
  - field-to-method renames that change meaning: `hparams.n_layer` became the `n_layer_all` field plus an `n_layer()` method that excludes MTP layers, and `is_recurrent()` became `is_recr()`. Map each old use to the same meaning, not the same name.
  - new constructor parameters (for example the `share` argument of `llama_kv_cache`): every fork call site passes them
  - fields inserted into upstream structs that fork code initializes positionally (`{...}`): switch to named initialization
  - tensor dtype or shape changes where fork tensors meet upstream tensors (`ggml_concat` requires equal types)
  - changes to graph inputs, memory interfaces, and state read/write formats
  - work that moves to another thread (`yield_to_queue()` answers some server tasks during a decode): check what fork code in it reads
  - upstream features that start to use an operation which the fork extended but rarely ran (prompt sharing between slots calls `seq_cp` on any slot)
  - enum insertions that change `switch` coverage
  - a field added to a public struct (`git diff $MB <upstream parent> -- include ggml/include`): the build here is fine, but a program outside the repository that was compiled with the older header crashes. 2026-12-28: `type_act` and `moe_cache_host_size` in `llama_context_params`. The probes of an acceptance suite with its own copy of `llama.h` stopped with a segmentation fault at their first context. Name the change in docs/UPSTREAM-SYNC.md, and before blaming the code, compile the probe with the current header
- Header-level changes to check against fork code: `git diff -U0 $MB <upstream parent> -- 'src/*.h' 'common/*.h' 'tools/server/*.h'`
- Layer-count and recurrence uses in fork-only files, each checked for meaning (all layers, or layers excluding MTP/nextn):
  `git grep -nE '[.>]n_layer(_all)?[^a-zA-Z0-9_]|[.>]is_recurrent[(]|[.>]is_recr[(]' <merge SHA> -- 'src/*compact*' 'tests/*compact*'`
  Fork code inside upstream files is covered by B4.
- Do not use `\b` in `git grep -E` patterns: on macOS it silently matches nothing. Test every audit pattern against a sample that must match before trusting an empty result.

### B6. Fork-local fixes
- For each entry in `docs/UPSTREAM-SYNC.md` under "Upstream Issues Fixed Locally" and "Upstream Defects Fixed Locally", check whether upstream has fixed it since:
  - if yes, reconcile: drop ours, or prove the two fixes compose
  - if no, prove our fix still applies to the new code structure and its regression test still exercises it (7c)
- For each entry, find the production code that calls the fix. Undo the fix there: its test must fail. A unit test of a helper passes even when nothing calls the helper.
- For each entry that upstream has not fixed, and before writing a new local fix, search upstream's issues and open pull requests. If a pull request fixes the same defect, build its test against the fork and run it: a failure is a finding against the fork's fix until explained. Prefer the code of the pull request, so that the next merge is clean. Search with single words (`gh api -X GET search/issues -f q='seq_keep stream repo:ggml-org/llama.cpp'`): `gh search` takes several words in one argument for a phrase and finds nothing. An empty result counts only if the same search finds something known.

### B7. Runtime-only gates (all mandatory)
- Full build of all targets with `LLAMA_FATAL_WARNINGS=ON`
- `ctest --test-dir build -L 'main|behavior' -LE 'model|python' --output-on-failure`: all pass (upstream moved many former `main` tests to `behavior`)
- the `python` tests (`test-jinja-py`, `test-conversion-fp8`, `test-kv-cache-scales`) with torch, transformers and jinja2 available: all pass
- `ctest --test-dir build -L model -E 'perf|longctx|workload' --output-on-failure`: the failing set equals the known-failure table below, signatures included
- The tests that take their model from the environment (`common_get_model_or_exit()`: `test-backend-sampler`, `test-autorelease`, `test-model-load-cancel`) exit 0 without it. Run them with `LLAMACPP_TEST_MODELFILE=<stories15M-q4_0.gguf>` too, and compare with the known-failure table
- Flash-attention compacted path: `USE_FLASH=1 ./build/bin/test-kv-compact-quality -m <model> -c 2048`. The non-flash tests do not cover it.
- The tests that upstream runs only from its workflows, which the fork disables: the list with commands is in docs/UPSTREAM-SYNC.md (Tests That Only Upstream's Workflows Run). Look for new ones: `grep -hE '/bin/test-' .github/workflows/*.disabled ci/run.sh | sort -u`.
- The environment of upstream's checks: the server tests once more with `LLAMA_ARG_BACKEND_SAMPLING=1`. Look for new variables: `grep -hE '^ +(GGML|LLAMA)_[A-Z_]+:' .github/workflows/*.disabled | sort | uniq -c`.
- The hosted checks after the push, on Linux, Windows and a Mac: read their results, and the number of tests that ran (docs/UPSTREAM-SYNC.md, CI Workflow Management).
- Vocab files are real files, not git-LFS pointers: `grep -rl '^version https://git-lfs' models/ggml-vocabs/` prints nothing. Fetch each hit from `https://huggingface.co/ggml-org-dev/vocabs/resolve/main/<path>`.

### B8. CI workflow audit
- `git ls-files .github/workflows | grep -vE '\.disabled$' | grep -v '/modelai-'` prints nothing. Rename every hit to `.disabled` in the sync.
- Before pushing `upstream-master`, whose tree keeps upstream's workflows: `gh workflow list -R jandhyala-dev/modelai-llama.cpp --all --json path,state -q '.[] | select(.state=="active") | .path' | grep -v '/modelai-'` prints nothing (disable hits with `gh workflow disable`). Also check workflows that are new in the window for a `push` trigger without a branch filter (docs/UPSTREAM-SYNC.md, CI Workflow Management).

### B9. Performance gate
- On the same machine and model, before and after: prompt processing and generation throughput (`llama-bench`) and compacted decode throughput. A regression beyond run-to-run spread is a finding unless explained.
- When the spread is larger than the difference in question (a busy machine), time cannot decide it. Count CPU instructions per decoded token on both builds (`proc_pid_rusage()` on macOS, `perf stat -e instructions` on Linux): they do not depend on the load. On 2026-12-26 two batches of timings showed compacted decode at 0.91 of the old build, where the middle half of the runs was between 0.74 and 1.06 of the old median. The instructions were 1.001 of it.

### B10. Provenance after push
- Push `upstream-master` before the final build: the build stamps `/props` with the upstream base taken from `origin/upstream-master`, so a binary built before that push reports the old base.
- After the final push, rebuild and check that `./build/bin/llama-server --version` reports the pushed HEAD SHA and `/props` reports the merged upstream base.

### B11. Coverage for large merges (section 0c)
- Required coverage, with a count stated for each group:
  1. every fork-owned hunk in the files from B4: TRACED or READ
  2. every upstream change to a function, struct, or field the fork uses (B5): READ
  3. every fork-owned file whose build or tests changed: TRACED
  4. all other upstream-only code: BUILD/TEST ONLY

### Known test failures (as of the 2026-12-28 sync)

Update this table in the same commit that changes it, with proof of origin (for example, a worktree build of pure upstream or of the pre-merge fork).

| Test | Signature | Origin |
|------|-----------|--------|
| `test-backend-sampler`, only with `LLAMACPP_TEST_MODELFILE` set to stories15M-q4_0 | `sampled token = 4755, expected = 2787`, `tests/test-backend-sampler.cpp:906: GGML_ASSERT(backend_token == bias_token) failed` | Upstream's test expects a token with a bias of +10 to be sampled with seed 88; its probability is 0.32. The same on the published `660f7c105` (`build/` of 2026-12-24) and on the candidate, found by the reviewer. docs/UPSTREAM-SYNC.md, Open Upstream Bugs |
| `test_systemone.py::test_systemone_audio_then_text_no_realloc[lfm2-d1-omni]`, on Metal only | `ggml_backend_sched_on_realloc: unexpected graph reallocation (graph size = 444, nodes = 444, leafs = 82), debug_realloc = 1`, and the server stops | Only with `GGML_SCHED_DEBUG_REALLOC=1`, which the test sets. The same on `5a9e29e87` and on an unmodified build of upstream's `6a1e889f7`. docs/UPSTREAM-SYNC.md, Open Upstream Bugs |

No other. The four compaction failures listed after the 2026-12 sync were fixed in `a74ef05a5` (docs/BUGS-AND-FIXES.md): two tests asserted outdated behavior (`test-kv-compacted-prefix-pack`, `test-kv-compact-quality-gate`), and two exposed fork bugs (`test-kv-compact-quality-multi`: the next decode refused after compacting a whole prompt; `test-kv-compact-parallel-slots`: reclaim refused on a shared cache).

---

## CHANGE LOG

**2026-12-31**, after a defect that every review and test since March had missed (BUG-I06, docs/BUGS-AND-FIXES.md), and after the check of the public pages against the raw data:
- Appendix A: hazard rows for a state that is less than its key says, a rule about chats that was tried with a few formats, two parts that count the same thing on their own, a request that ends between two steps, a check that takes every answer, a test text that repeats itself, a claim that is withdrawn in the documents only, a comparison that passes by luck, a fix that a client cannot see, and a workaround that was tested with one request.

**2026-12-28**, after the first hosted runs in months, a slower decode after a compaction that no comparison of two versions had shown, and the withdrawal of three claims of March 2026:
- Appendix A: hazard rows for a reserved graph without the fork's own tensors, a small graph that needs more memory than the largest one, something saved that outlives what it points into, a division by the number of sequences, work that is repeated for every token, an error that is only logged, an exception that leaves the C API, a state that can be saved but not loaded, code for a platform that nobody has run, a check that is green because it runs nothing, an answer that is sent before the clean-up, one result for several requests, an option that only the direct start knows, a number that nobody measured again, a test that does the repair itself, a commit that does not build alone, a simulation that was not active, a probe that was built with an old header, an attention row without a visible cell, a test with more threads than CPUs, a test device that asks for less than a real one, one more example instead of a random test, a comparison that skips what is missing, a model that is only tested with one chat, an exception list in a test, a choice that is tested by examples or called with a wrong input, a list of the numbers that models have today, one device taken for all, a test that fails on some of the hosted machines only, a fix whose own test passes while the failure that led to it stays, and a failure before the fix that is only counted.
- B7: the environment of upstream's checks, and the hosted checks after the push.

**2026-12-28**, after the work on slot ownership and on the compaction methods that decode, and after a regression of `353a22f1c` that two reviews had missed:
- Appendix A: hazard rows for an address that is taken for an identity, a helper that decodes in a context that is in use, a parameter that becomes another value, a result that repeats the request, an observer that changes how the work runs, a test that talks to another server, a cleanup that takes too much, and a local fix that nobody compared with upstream's.
- Appendix A, after many requests at once had found three defects that every other test missed: a mark that only some of the writers set, a state that means "queued", something held by work that only waits, tests with one or two requests at a time, a change that is applied again on every pass, a test whose parameters hide the defect, a test that only a disabled workflow runs, a documented error that no request ever got, a fallback that is no longer reached, two runs that share a file name, a break that was called harmless, and a filtered log that hides the failure.
- 7c: a break that no test catches is a finding until a trace over every caller shows that it changes nothing, and breaks are reported from the output of the run.
- B6: the tests of upstream's open pull requests run against the fork's own fixes.
- B7: the tests that upstream runs only from its workflows.
- B5 and the repository contracts: public structs, for programs outside the repository that link the library.
- Known test failures: the audio test of `/v1/systemone` on Metal.

**2026-12-26**, after the independent review of `996427333` (findings R1 and R2, which the self-review of 2026-12-25 had missed):
- Appendix A: hazard rows for "nothing" tested only with empty things, a check before a write that is taken for the write, and a note kept by name that belongs to a state.
- 3i: failures of a file that is written.
- B9: count instructions when the timings are too noisy to decide.

**2026-12-25**, after the independent review of `660f7c105` and the fixes that followed:
- Appendix A: hazard rows for one range that operations cut up, a trial run that does not undo all it did, a number named for one thing and computed as another, an update in place that can stop half-way, data saved while work on it waits, a reference whose cells are in another place, an empty range that a backend takes for everything, a step that only the complete message gets, an operation that borrows a kernel without its dispatch, and a test that passes because it did not run.
- B7: the tests that take their model from the environment are run with it. Known test failures: the sampler test of upstream.

**2026-12-24**, after the 2026-12-24 upstream sync:
- Appendix A: hazard rows for fork code on a path that upstream moves to another thread, reused graphs that keep old settings, fork fixes that nothing calls any more, cached properties that a copy does not refresh, work that waits for the next decode, and tests that compare two runs with the same error.
- B5 names two more patterns (work moved to another thread, upstream features that start to use an operation the fork extended). B6 checks that production code still calls each local fix.
- After the independent review of that sync, Appendix A: hazard rows for graphs that drop rows before their last attention layer, upstream functions called without the preparation of their callers, caches keyed by size, refused features whose data comes in another way, test failures explained without a control, and gate tests with a tolerance on random weights.
- After the second independent review, Appendix A: hazard rows for two parts of one state that are replaced one after the other, and for another context that reads the data. The row about tolerances asks for errors that are injected on purpose.
- B4 no longer says that models with random weights fail by chance: the failures on Gemma 4 were a bug. It names `test-kv-compact-archs` and asks for a check of the architectures that have no generated model.

**2026-12-02**, after the 2026-12 upstream sync:
- Gate commands include the `behavior` label and run the `python` tests separately; the known-failure table drops `test-quant-type-selection`, which upstream fixed.
- B4 checks where fork lines land, not only that they survive.
- Appendix A: hazard rows for value units entering upstream math, zeros derived from -inf, host reads after asynchronous work, inputs created but never uploaded, values beyond the storage type, NaN-blind thresholds, and features accepted where the graph cannot honor them.
- B8 also audits workflows enabled at the repository level before `upstream-master` is pushed: that branch keeps upstream's workflow files, and five of them run on any branch push.
- The known-failure table is empty after `a74ef05a5`; Appendix A has rows for replacements still read before cleanup, features that run only in some batch shapes, tests that pass because a feature is off, and host writes to data another request's decode may still use.

**2026-12-01**, based on the 2026-04-12 protocol:
- Added: implementer pre-flight, evidence standard, reviewer independence, independent risk list (0b), coverage ledger (0c), and the no-rationalization rule.
- Added to the evidence standard: an empty result counts only if the check is shown to catch a known positive. The previous sync's layer-count audit used `\b` in `git grep -E`, which matches nothing on macOS.
- Added traces: flag/option effect (1b), failure-path and exception safety (3i), stale state and invalidation (3j), numerical robustness and termination (3k).
- Added matrices: configuration (4b) and state propagation (5c).
- Extended: native-code security and threading checks (3e, 3f); test reality (full-target build evidence, self-skipping tests count as not run, exact known-failure matching, mutation spot-check 7c, fail-before/pass-after evidence); resource budget and device residency (11).
- Severity: added calibration rules; Minor findings now block PASS, because in-scope findings are fixed in the same cycle.
- Re-review: rewrote RE-REVIEW AFTER FIX. It previously said "re-check ONLY the failed items", which contradicted the testing-review loop's "no partial re-reviews".
- Made cross-repo contract examples generic so the document is safe for a public repository.
- Added Part 2: the repository hazard catalog (Appendix A) and the upstream sync review (Appendix B).
