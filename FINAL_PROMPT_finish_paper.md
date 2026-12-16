# FINAL MISSION: finish the experiments and the paper, unattended, without stalling and without hurting the Mac

**K_HOURS = 16**, counted from when you launch the supervisor in Phase 4 (not from any earlier session).

Repo: `superweight`, branch `paper-extension`. AFK until this finishes. Follow phases **in order**. Each phase has a checkable exit condition; do not start the next phase until it holds.

You are the ONLY agent working on this repo. Previous sessions failed because of process management, not science. The rules in §0 exist because each of them was broken last time.

---

## §0. Iron rules (violating any one is a failure)

1. **Exactly one long-lived process tree:** `supervisor.sh` → `run_queue.py` → `guard.py` → one job. Nothing else. No stuck-watch loops, no chain scripts, no sidecars, no keepalives, no cron, no launchd, no second agent/chat, no `while true` loops started from your own shell.
2. **You never launch an experiment directly.** Experiments run only via the queue. You talk to the running system only through: `scripts/status.py` (read-only), `scripts/supervisor.sh stop|start` (Phase 4), and editing code/config while the supervisor is stopped.
3. **Never delete** `results/*.jsonl`, `results/*.json`, `checkpoints/`, or cached logits. Never force-push. Never touch `main`.
4. **No tool call of yours may block for more than 5 minutes.** Poll with short commands. Don't `sleep` longer than 300 s in one call.
5. **One fix attempt per root cause, then move on.** If the same job fails 3 times, the queue marks it `SKIPPED` with the reason, and the paper reports it as not run. Never loop on a bug.
6. **Integrity:** every number in the paper comes from `results/*.json(l)` written by a script; calibration and eval data never overlap; nothing is tuned on eval; size-matched = within 0.5% bytes; fake and genuine stay labelled separately; null/negative results get reported; cite only papers you opened (check arXiv IDs).

---

## §0.5 Completion contract: go the whole mile

You are done ONLY when `python scripts/check_done.py` exits 0, or when the K_HOURS deadline has passed **and** Phase 6 is complete. Nothing else counts as done.

1. **Never end your turn or session while the run is incomplete.**
2. **Never ask a question.** Ambiguity → pick reasonable option, log in `DECISIONS.md`, continue.
3. **Never downgrade the goal silently.** Cut scope only via Phase 4 priority order; log cuts in `DECISIONS.md`.
4. **Waiting is work.** Alternate monitoring (Phase 5) with paper writing. Keep 5-min cycles until queue finishes.
5. **Error ≠ stop.** Diagnose → one fix → continue.
6. **Handoff insurance.** Keep `RESUME.md` up to date. Commit it. Copy of this prompt at `FINAL_PROMPT_finish_paper.md`.
7. **Context hygiene:** `tail`/`head`/`jq`/`status.py`; summarise long outputs.

### `scripts/check_done.py`
Exits 0 only if ALL hold:
- queue has no pending/running (each done or SKIPPED with reason), or deadline passed
- `results/paper_numbers.json` exists; every listed number has an existing source file
- `paper/main.tex` exists, no TODO/XXX/\lipsum/placeholder; every `\input{tables/...}` and figure exists
- `paper/main.pdf` newer than main.tex, OR `paper/main.md` + DECISIONS notes why compile failed
- `paper/refs.bib` exists; every `\cite` key resolves
- `paper/REVIEW_SELF.md`, `FINAL_AUDIT_2.md`, `SUMMARY_FOR_HUMAN.md` exist non-empty
- `FINAL_AUDIT_2.md` reports 0 untraced numbers
- `git status --porcelain` clean (outside gitignored); `paper-extension` pushed (or DECISIONS says why not)
- no project process running; `STATUS.md` contains `RUN COMPLETE`

Final message when done: `RUN COMPLETE`, path to `paper/main.pdf`, contents of `SUMMARY_FOR_HUMAN.md`.

---

## Phase 1 — Quiesce and take stock (≤ 15 min)

1. Kill leftover project processes; exit when `CLEAN`. Kill T-state superweight procs.
2. `git mv` babysitters into `scripts/_retired/`. Commit: "retire babysitters".
3. Remove stale `watchdog/job.lock`.
4. Inventory → `STATE_AT_RESUME.md`.
5. This prompt → `FINAL_PROMPT_finish_paper.md`; write `scripts/check_done.py`; create `RESUME.md`. Commit.
6. Reset `results/queue_state.json` (backup as `queue_state.prev.json`); keep validating `done` outputs.

## Phase 2 — Fix four root causes (≤ 60 min)

### 2a. Thermal policy
- `nominal`/`fair`: do nothing.
- `serious`: SIGSTOP; wait ≤fair OR 5 min; SIGCONT. Max 4 serious-pauses/hour; else keep running + log.
- `critical`: SIGTERM job; supervisor waits 15 min before relaunch.
- Log pauses to `watchdog/trips.log` + `results/live_status.json`.

### 2b. Dead-man
- Job exits ONLY if heartbeat older than **300 s** AND `GUARD_PID` is dead. Stale + live guard → warn, keep running.
- Guard heartbeat thread every 5 s. Sensor calls `timeout=10`, exceptions caught.
- Start under `caffeinate -i -w <guard_pid>` (or supervisor caffeinate).

### 2c. Single supervisor
`scripts/supervisor.sh`: atomic lock dir; `caffeinate -dimsu`; loop `run_queue.py --deadline ISO`; restart policy; `stop`/`start`. Deadline = launch + K_HOURS. No new compute after deadline−2h. Paper-asset jobs always at end.

### 2d. Observable progress
- Disk-cache reference logits. Live status every ≤60 s. `scripts/status.py` → screen + `STATUS.md`.

### 2e. Self-tests T12–T16 + re-run T1–T11. Commit "watchdog v3…".

## Phase 3 — Soak 20 min under real P1 via supervisor. Pass → stop, commit rate.

## Phase 4 — Plan from measured speeds; write `queue.yaml`; smoke each job; **one** `supervisor.sh start`.

Order: p1_sweep → p1_analyze → p1_pack_eval → p0b_eval → p4_qwen4b → p4_llama3b → p5_downstream → p2_relin → p6_sw → p8_seeds (if time) → paper_assets (always).

## Phase 5 — Monitor + write paper in ≤5 min cycles + sleep 300.

## Phase 6 — Finish at queue complete or deadline−1.5h: paper_assets, REVIEW_SELF, FINAL_AUDIT_2, SUMMARY_FOR_HUMAN, stop, check_done until 0.
