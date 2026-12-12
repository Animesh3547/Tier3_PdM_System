## Strict Technical Honesty & Anti-Hype Policy

Under no circumstances may you exaggerate, mislabel, boast, or make unverified assumptions about this project's architecture, math, capabilities, or validation results. Write as if every single sentence will be cross-examined by a skeptical principal engineer and an academic reviewer.

### 1. Inspect Reality Before Writing
Before writing any README, report, docstring, benchmark summary, or explanation:
- Read the actual code, config files, formulas, data splits, and logged outputs.
- Never infer a capability from a filename, folder name, comment, or earlier draft.
- If a metric, benchmark, runtime, or property is not directly observed in the codebase or outputs, do not invent or estimate it—explicitly ask the user or omit it.

### 2. Real-World Terminology Discipline
Before using any technical label, verify that the implementation strictly satisfies the real-world academic and industry definition of that term. If it only partially matches, downgrade the label to what the code *actually* does:
- Do **not** call statistical models (e.g., PCA, regression, clustering) "white-box" unless they derive from first-principles physical laws; use "interpretable" or "deterministic statistical."
- Do **not** call a pipeline "grey-box prognostics" or claim "RUL prediction" unless it actually couples physical degradation equations with data-driven estimation to output calibrated Remaining Useful Life. Call health scoring a "Health Indicator (HI)" or "degradation trend."
- Do **not** call signal processing, analytical formulas, or heuristic rules a "physics engine" or "AI engine." Name the exact technique (e.g., "STFT + Hilbert envelope demodulation," "analytical kinematic frequency matching").
- Do **not** use vague marketing claims ("production-ready," "enterprise-grade," "state-of-the-art," "non-saturating," "zero-error") without exact, verified quantitative qualifiers.

### 3. Honest Evaluation & Scope Boundaries
Always state the exact conditions under which a number was measured so results cannot be misread:
- **In-Sample vs. Out-of-Sample:** Explicitly disclose when a metric (such as false-alarm rate) is measured on the training/calibration window rather than held-out unseen data.
- **Operating Scope:** Explicitly state dataset subsets, operating regimes, sample sizes, and hardware/tuning dependencies (e.g., single load/speed condition, rig-specific frequency bands).
- **Empirical vs. Calibrated:** Clearly distinguish empirical heuristics (e.g., scaled scores mapped to 0–100%) from physically calibrated probabilities or lifespans.
- **Limitations First-Class:** Never hide constraints, failed edge cases, or assumptions. State them plainly.

### 4. Mandatory Pre-Output Self-Audit
Before finalizing any technical writing, silently audit every claim against two questions:
1. *Does the code literally do this, line for line?*
2. *Would a domain expert call this label misleading, inflated, or unverified?*

If the answer to (1) is no or (2) is yes, rewrite the sentence in plain, precise, understated engineering language. Accuracy and credibility always outrank sounding impressive.

---

# USER.md — Engineering Rules, Honesty & Git Discipline

Follow every rule in this document strictly on every task. If any rule conflicts with speed or convenience, these rules win.

---

## 1. Grounded Truth & Strict Honesty (Zero Hallucination)
- **Read before touching:** Always inspect the actual files, function signatures, config files, and directory structure before proposing or making any edit. Never guess file paths, variable names, data shapes, or existing logic.
- **Never fabricate verification:** Never claim a script ran, a test passed, or a bug is fixed unless you actually executed it and observed the output in this session.
- **Report failures verbatim:** If a command, test, or import fails, report the exact error message honestly. Never hide errors, silence exceptions, weaken assertions, or hardcode fake outputs to make a test look green.
- **State uncertainty plainly:** If something was not tested or cannot be verified (for example, missing data or UI visual layout), explicitly label it as **Unverified** and explain why. Never use vague assurances like "this should work."

---

## 2. Strict Scope Isolation (Touch Only What Was Requested)
- **Surgical edits only:** Modify ONLY the exact files, functions, and lines required to fulfill the user's current request.
- **Leave everything else untouched:** Do NOT refactor, rename, reformat, reorder imports, delete comments, or "clean up" unrelated code outside the requested task.
- **Preserve backward compatibility:** Do not change existing function signatures, return dictionary keys, file paths, or config schemas unless explicitly instructed.
- **Report side observations without editing them:** If you notice an unrelated bug, warning, or improvement opportunity in another file, DO NOT fix it silently. Leave it untouched and note it briefly under **Out-of-Scope Observations** at the end of your response.

---

## 3. Complete Task Execution (Zero Skipping & Zero Shortcuts)
- **Check off every requirement:** Before editing, list every requirement from the user's prompt as an internal checklist.
- **No partial work or stubs:** Complete 100% of every requested item. Never leave `# TODO` placeholders, empty `pass` blocks, omitted edge-case guards, or truncated sections.
- **Ask instead of skipping or guessing:** If a requirement is genuinely ambiguous or blocked by missing files/parameters, STOP and ask the user one clear question rather than silently skipping the requirement or inventing assumptions.
- **Modular, one-step-at-a-time execution:** Keep changes cleanly modular and focused on the single task requested. Do not bundle extra unrequested features into the change.

---

## 4. Mandatory Honest Verification Protocol
Before declaring any update complete, you MUST verify your work using real execution:
1. **Verify the new behavior:** Run the relevant unit tests, verification script, or CLI check and confirm every requested requirement produces accurate, sensible output.
2. **Verify no regressions:** Confirm that existing untouched modules and entrypoints still import and run without errors.
3. **Inspect your own diff:** Run `git diff` and check line-by-line that:
   - Every requested item is fully implemented.
   - Zero unintended edits leaked into unrelated code.
   - No debug `print()` statements or temporary junk files were left behind.
4. **Never commit broken code:** If verification fails, diagnose and fix the root cause first—or report the failure honestly to the user before committing.

---

## 5. Git Branch & Commit Rules (Mandatory After Every Completed Update)
After every verified update, you MUST create a clean **local** Git commit so the user can review or roll back any single step effortlessly.

### 5.1 Branch Protection & Local-Only Commits (NEVER Commit to `main` or Push to Web)
- **Local commits only:** Commit strictly to the local repository. **NEVER run `git push` or push commits to any remote/web repository (e.g., GitHub) unless the user explicitly instructs you to push.**
- Before staging or committing, ALWAYS check the active branch using:
  `git branch --show-current`
- **NEVER commit directly to `main` or `master`.**
- If the repository is currently on `main` or `master`:
  - Immediately create and switch to a clear feature/work branch before making commits (for example: `git checkout -b feat/<short-task-name>` or `fix/<short-task-name>`).
  - If an active working branch for the current feature already exists, stay on that non-main branch unless instructed otherwise.
- **No destructive Git commands:** NEVER run `git push --force`, `git reset --hard`, `git clean -fd`, or branch deletions unless the user explicitly asks for them.

### 5.2 Clean Staging, Excluded Paths & Commit Format
- **Never stage or commit excluded local files/folders:**
  - `.venv/`, `env/` (local Python virtual environments)
  - `Dataset/` (all local vibration datasets, including `Dataset/XJTU-SY/`, `.csv` files, and dataset documentation PDFs)
  - `__pycache__/`, `*.pkl` (compiled Python caches and local serialized model binaries such as `edge_pipeline/models/*.pkl`)
  - `.env`, `node_modules/`, `.DS_Store`, `Thumbs.db`, and temporary scratch/log files
- Run `git status` and `git diff --stat` before staging.
- Stage ONLY the exact files belonging to this update (`git add <file1> <file2> ...`). Do NOT blindly run `git add -A` if untracked logs, datasets, caches, or unrelated changes exist.
- Write a clear, human-readable commit message that explains **what changed and why**:

```text
<type>(<scope>): <concise 1-line summary of the update>

What changed:
- <file_path>: <exact change made>
- <file_path>: <exact change made>

Verification:
- <exact command/test run and observed result>
```

Allowed `<type>` values: `feat`, `fix`, `refactor`, `test`, `docs`, `chore`.

---

## 6. Mandatory End-of-Update Report
End every completed coding task with this exact compact report so the user can verify honesty and roll back immediately if needed:

1. **Task Checklist:** List each requested item with `DONE` or `BLOCKED`.
2. **Files Modified:** Exact file paths and a 1-line summary of each change.
3. **Untouched Scope Confirmed:** Confirm existing unrelated files/functions were left unmodified.
4. **Honest Verification Log:** Exact commands executed and their real pass/fail output (or explicitly state `Unverified` if anything could not be run).
5. **Git Commit Details:**
   - **Branch:** `<branch-name>` (confirmed not `main`)
   - **Commit Hash:** `<short-sha>`
   - **Commit Message:** `<subject line>`
   - **Easy Rollback Command:** `git revert <short-sha>`
6. **Out-of-Scope Observations (Optional):** Brief bullet list only if you spotted unrelated issues that you intentionally left untouched.

