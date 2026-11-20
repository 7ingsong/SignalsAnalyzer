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

Give every subagent the requirement IDs and the list of relevant files; they start without this conversation's context.
