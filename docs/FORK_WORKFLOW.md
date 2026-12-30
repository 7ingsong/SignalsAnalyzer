# Fork workflow: working alongside upstream

This repository (`alto-develop/SignalsAnalyzer`) is a fork of
`7ingsong/SignalsAnalyzer` ("upstream"). Upstream keeps releasing; we add our
own features on top. This page describes how to keep both moving without
painful merges.

Terms: **upstream** = the original repository, **origin** = our fork,
**main** = our default branch (upstream's work plus ours).

## Rules in short

1. Sync with upstream often, in small steps, through a `sync/upstream-X.Y` branch and a PR.
2. Keep our changes small and separate (new modules rather than edits of shared files).
3. One feature = one branch = one PR. `main` is always green.
4. Our version numbers continue after upstream's. Never push upstream's tags.
5. Merge a PR only when CI is green on all platforms.

## 1. Syncing with upstream (small steps, GitHub Desktop)

How often: about once a week, and always before starting a big feature and
before a release. The longer you wait, the more conflicts appear (the first
sync was 552 commits behind and took a full day).

### 1.1 One-time setup

GitHub Desktop detects that the repository is a fork and adds the remote
`upstream` by itself. To check: **Repository → Repository settings → Remote**
(only `origin` is shown there; that is fine). In the **Current Branch** list
you should see `upstream/main` under the "Remote" part after the first fetch.

If `upstream/main` is not listed, add the remote once in a terminal
(**Repository → Open in Terminal**, or any shell in the repository folder):

```
git remote add upstream https://github.com/7ingsong/SignalsAnalyzer.git
```

Tell Git not to download upstream's tags into our clone (they clash with our
release numbers, for example upstream's `v0.7.0` is not our `v0.7.0`):

```
git config remote.upstream.tagOpt --no-tags
```

### 1.2 Each sync

1. Make sure everything is committed or stashed (**Changes** tab is empty).
2. Switch to `main` (**Current Branch → main**) and press **Fetch origin**
   (also **Repository → Fetch**, which fetches all remotes), then **Pull origin**
   so local `main` equals our `main` on GitHub.
3. Create the sync branch from `main`:
   **Branch → New Branch…**, name `sync/upstream-X.Y` (X.Y = upstream's latest
   version, e.g. `sync/upstream-0.18`), base on `main`, **Create Branch**.
4. Merge upstream: **Branch → Merge into Current Branch…**, choose
   `upstream/main`, **Create a merge commit**.
   - "No conflicts": go to step 6.
   - "Conflicts": go to 1.3.
5. (If you do not see `upstream/main` in the list, run `git fetch upstream` once
   in the terminal and reopen the dialog.)
6. Press **Push origin** (publishes the branch).
7. **Create Pull Request** (or open
   `https://github.com/alto-develop/SignalsAnalyzer/compare/main...sync/upstream-X.Y`).
   Make sure the **base repository is `alto-develop/SignalsAnalyzer`, branch `main`**,
   not upstream.
8. Wait for CI. If it is red only because of upstream's own code (for example a newer
   clippy), fix it in the same branch with a small commit, and push again.
9. Merge the PR with **Create a merge commit** (do not squash: squashing hides
   upstream's history and the next sync would conflict again).

The "Sync fork" button on the GitHub web page of the fork does the same merge
straight into `main`. Use it only when you know there is nothing of ours that
touches the changed files; it cannot resolve conflicts and it skips CI.

### 1.3 Resolving conflicts in GitHub Desktop

Desktop lists the conflicted files and offers **Open in Visual Studio Code**
(or another editor). In the file, look for the markers:

```
<<<<<<< HEAD          our side (main)
...
=======
...
>>>>>>> upstream/main  upstream's side
```

Decide for each block. Typical cases in this project:

| File | What to do |
|------|-----------|
| `Cargo.lock` | Take upstream's, then run `cargo check`: Cargo fixes it |
| `Cargo.toml` (version) | Keep our version number, see section 4 |
| `CHANGELOG.md` | Our entries go in our own `## [X.Y.Z]` section above upstream's; keep upstream's sections unchanged |
| Code in `wav.rs`, `probe.rs`, `explorer.rs`, `app.rs`, `settings.rs` | Keep both sides: upstream's new code and our additions. Never drop one side wholesale |
| Tests | Keep both; if both added a test with one name, rename ours |

After editing, save, return to Desktop (the file leaves the list), then press
**Commit merge**. Before pushing, run the checks in section 5.

If it gets too tangled, **Branch → Abort merge** (or `git merge --abort`) gives
you the clean state back, nothing is lost.

### 1.4 If upstream has moved a lot (more than ~100 commits)

Do not merge all at once. Merge an upstream tag or commit in several steps, for
example one release at a time (in the terminal, `git merge v0.12.0`,
then `v0.14.0`, and so on, each time compiling and testing). Smaller steps give
smaller conflicts.

## 2. Keeping our changes easy to merge

- Put new features in new modules or files (`aid.rs`, `annotations.rs`, a future
  `batch.rs`). A new file never conflicts.
- In shared files make small, local edits: a one-line call into our module, a new
  field, a new match arm. Avoid reformatting or reordering existing code; formatting
  noise is the top source of conflicts.
- Do not rename or move upstream's functions and files.
- Generic fixes (clippy, bugs, RF64) can be offered upstream as a pull request to
  `7ingsong/SignalsAnalyzer`. Once accepted there, they come back to us in the next
  sync and our diff gets smaller.
- Keep a list of "where we differ" in the CHANGELOG (our entries are marked as ours
  in their own version sections).

## 3. Branches

- `main`: upstream plus our work. Always builds and passes the tests. No direct
  commits; everything goes through a PR.
- `feat/<name>`: one feature each, started from the latest `main`
  (**Branch → New Branch**, base `main`).
- `fix/<name>`, `chore/<name>`, `docs/<name>`: same idea.
- `sync/upstream-X.Y`: upstream merges, as in section 1.

If `main` moves while your feature branch is open (a sync was merged, for example),
bring it in: switch to your branch, **Branch → Merge into Current Branch… → main**,
resolve conflicts if any, push. Use merge, not rebase, once the branch is pushed:
rebasing rewrites history that GitHub and others already have.

Delete a branch after its PR is merged (GitHub offers a button; in Desktop
**Branch → Delete…**).

## 4. Versions and tags

- Our version continues after upstream's latest one. After syncing with upstream 0.17.0
  our first release was `0.18.0`, so numbers never clash with upstream tags.
- If a new sync brings upstream 0.19.0 and our version is still 0.18.x, bump ours
  above it in the sync PR (for example 0.20.0).
- Releases: after the PR with the version bump is merged, switch to `main`, pull, then
  in the **History** tab right-click the merge commit → **Create Tag…** →
  `vX.Y.Z` → push (**Push origin**). The Release workflow (`release.yml`) builds the
  binaries and takes the notes from the CHANGELOG.
- Never run `git push --tags`: your clone may contain upstream's tags and they would be
  published to our repository. Desktop pushes only tags you created in it.
- A wrongly pushed tag has to be deleted on GitHub (**Releases → Tags → delete**) and
  locally (`git tag -d vX.Y.Z`) before re-creating it.

## 5. Before every PR

Run in the repository folder:

```
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
scripts/test.sh fast
```

- CI uses a newer clippy than many local installations. If CI reports a new lint,
  fix it even if it is in upstream's code (small commit, say so in its message).
- OFDM code changed: also `scripts/test.sh ofdm`.
- Classifier code changed: `SLOW_ONLY='^slow_k' scripts/test.sh slow`.
- Known upstream flakes (not caused by us): `p13_clock_track::burst_after_noise_pulls_in`
  on some machines, and a temp-directory race in `e6_save_real_cli` (passes with
  `--test-threads=1`).

## 6. Quick checklist for a weekly sync

- [ ] Working tree clean, on `main`, pulled
- [ ] New branch `sync/upstream-X.Y`
- [ ] Merge `upstream/main` (no squash), resolve conflicts keeping both sides
- [ ] `cargo check`, fmt, clippy, fast tests
- [ ] Push, open PR into **our** `main`, CI green on all platforms
- [ ] Merge commit (not squash)
- [ ] Open feature branches: merge the new `main` into them
- [ ] Need a release: bump version above upstream's, CHANGELOG, tag after merge
