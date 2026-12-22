# Signals Analyzer (SA clone)

Cross-platform (macOS first, then Linux/Windows) modern clone of Signals Analyzer 6.2.6.7 (radioscanner.ru) for offline analysis of recorded radio signals.

- Requirements: [REQUIREMENTS.md](REQUIREMENTS.md) — every feature has an ID (`T-19`, `O-10`…) and priority.
- Architecture and stack: [ARCHITECTURE.md](ARCHITECTURE.md) — Rust workspace, egui/eframe + wgpu, milestones M0–M8.
- UI language: English only. The user communicates in Russian.
- `sa_full.exe` is the original Windows program, kept for comparison only.

## Team workflow (subagents in `.claude/agents/`)
For each task (one milestone step / set of requirement IDs):
1. **developer** implements it, with unit tests, and gets fmt/clippy/test green.
2. **reviewer** (read-only) reviews the diff → APPROVE or CHANGES REQUESTED.
3. On CHANGES REQUESTED, send the findings back to **developer**; repeat until approved.
4. **tester** writes golden/edge-case/workflow tests against the requirements and runs the suite; bugs go back to **developer**.
5. The task is done when the reviewer approves and the tester's suite passes. Then summarize to the user and commit (only when the user agrees).

## Testing rules (keep runs short)
- `scripts/test.sh fast` (~5 min): every test except the OFDM sweeps (`m6*`) and the slow sweeps (`slow_*`). Developers run it, or only the touched packages (`cargo test -j 4 -p <crate>`), after each change.
- `scripts/test.sh ofdm` (~12 min): only when code under `sa-analysis/src/ofdm`, `sa-gen/src/ofdm.rs` or `sa-cli/src/ofdm_cmd.rs` changed, and once before a milestone commit.
- `scripts/test.sh slow`: only the heavy signal sweeps, kept in `crates/*/tests/slow_*.rs` (release build). Excluded from `fast`, run in CI and by `all`. Put any test that sweeps 100+ generated signals or takes over ~30 s there, and any perf/runtime test or check that only means something in release: no release-only branches outside `slow_*.rs` and `m6*` (no `if cfg!(debug_assertions) { return; }`, no assertion gated on `!cfg!(debug_assertions)`; the fast suite runs in debug, so such code runs nowhere). `m6*` files may have release-only checks: the CI OFDM job runs them with `--release`. A fast test may use a reduced case set (fewer seeds / SNRs / records, a looser time bound that holds in debug) only if the full set or the release budget also runs in a `slow_*.rs` file; share the code through a `<name>_common/mod.rs` module (e.g. `m3t_adp.rs` + `slow_m3t_adp_matrix.rs`). Time limits in `slow_*.rs` are the requirement's on a desktop; where the local time is close to it, give the shared CI runners (`CI` set, about 3× slower) a looser limit that only catches a gross slowdown (see `slow_m2_resample_runtime.rs`). CI splits them into jobs by file name (`SLOW_ONLY` / `SLOW_SKIP` in `.github/workflows/ci.yml`): X^N tester, QAM hint + ADP, classifier A / B (all `slow_k*.rs`: the classifier goldens and sweeps), PhasePlane residual carrier (`slow_p12t*.rs`), rest — keep each under ~25 min. The fast suite keeps only the classifier smoke test (`k_smoke.rs`), `kt_rules.rs`, `k_classify_cli.rs` and `crates/sa-cli/tests/k4_real_records.rs` (all `#[ignore]`: run it with `SA_TEST_S4285` / `SA_TEST_BAUDOT` / `SA_TEST_FAX_FM` naming real records and `-- --ignored`); after a change under `sa-analysis/src/classify` also run `SLOW_ONLY='^slow_k' scripts/test.sh slow`.
- `scripts/test.sh all` (~16 min): the lead runs it once when merging branches. Subagents do not run the full suite.
- Review rounds on small fixes: run only the tests of the touched files and a short repro set. Full signal sweeps (CLI runs over hundreds of files), Windows clippy and perf tests are done once per task, before the merge, not after every fix — unless the fix touches platform code or the hot path.
- At most two test runs on the machine at a time (two lock slots, `-j 4` each). Wait on your own process (PID or output file), never on `pgrep cargo`, which matches other agents' runs.

Give every subagent the requirement IDs and the list of relevant files; they start without this conversation's context.
