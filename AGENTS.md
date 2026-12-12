# AGENTS.md

Guidance for coding agents working on `codebench.py`.

## Git rules

- Never commit or push without authorization or explicit instruction to do so.

## What this is

`codebench.py` is a single-file, standard-library-only Python benchmark that compares local LLMs on programming tasks. It talks to an OpenAI-compatible endpoint served by llama.cpp (default `http://127.0.0.1:9931`), asks the model to solve 21 tasks, compiles and runs every answer against hidden tests, and writes a Markdown report with a 0-100 score.

- **Grading is objective only.** A test passes or fails by program. No visual judgement, no LLM judge, no style scoring.
- **Partial credit matters.** Tasks have many independent tests so that near-identical models land on different scores.
- **Noise is the enemy.** Anything that makes the same answer score differently on two runs or two machines is a bug.
- **Target: small models (under 35B parameters).** Larger models may come close to 100: that is expected and is not a reason to make tasks harder. The user decided to keep the current tasks.

## Commands

```bash
python3 codebench.py --selftest            # validate toolchains and every task (no model needed, ~2 min)
python3 codebench.py --selftest --only sql # subset: comma-separated ids or substrings
python3 codebench.py --list                # task ids, languages, categories
python3 codebench.py                       # full run against the server
python3 codebench.py --runs 3              # mean of 3 answers per task, reports the standard deviation
python3 codebench.py --compare             # ranking of all stored results
python3 codebench.py --resume results/<model>/<timestamp>   # refuses other model/settings; --force overrides
python3 codebench.py --migrate results/<model>/<timestamp>   # copy to <timestamp>-v<version> without the changed tasks
```

Toolchains on Debian: `sudo apt install default-jdk-headless dotnet10 gcc g++ mono-mcs php-cli`. SQL uses Python's built-in `sqlite3` (needs SQLite >= 3.35).

**Verify each change with what exercises it.** The self-test grades the reference, `given` and extraction cases; it never runs `--compare`, the report or the HTML converter. A self-test must end with `Self-test PASSED.`

| Change | Check |
|---|---|
| Tasks, tests, `ref_*`, `given`/`fixes`, prompts, weights | `--selftest --only <ids>` of the tasks touched |
| Grading and execution (`build_program`, `run_case`, `grade_program`, `extract_code`, `SQL_ENGINE`, toolchain detection) | full `--selftest`; C# on both toolchains (`--csharp mcs`, `--csharp dotnet`) when touching C# tasks or the build code |
| Reports, `--compare`, HTML, metadata, command-line options | run the affected command (`--compare`, `--migrate`, ...) on a copy of `results/` and read the output; no self-test |

Run the full `--selftest` once before committing a change to grading or tasks, not after every edit.

## Hard constraints

- One file, Python standard library only, no install step. The user runs one script.
- Linux only (`resource`, process groups, `/proc/cpuinfo`).
- Prompts and reports are in English.
- The script never sends sampling parameters unless asked (`--temperature`, `--top-p`, `--extra-json`). The user configures the model on the server; the benchmark only sends `seed` and `max_tokens`.
- Each task is an independent request with no history.

## File layout (in order)

1. **Core**: `Rng`, `norm_out`, toolchain detection, `build_program`, `run_case`, `Server` (streaming client), `extract_code`, the `TASKS` registry and `task()`.
2. **Write tasks**: one per language, each with a Python reference function (`ref_*`), test builders and a reference solution in the target language.
3. **Bugfix tasks**: `*_GIVEN` (buggy program), `*_FIXES` (list of `(old, new)` replacements), `ref_*`, tests.
4. **Optimize tasks**: `*_GIVEN` (slow program), `*_FAST` (reference), tests with timed tiers.
5. **SQL tasks**: helpers (`sql_statements`, `run_steps`, `grade_behaviour`, `grade_query`) and six tasks with custom `grade` functions.
6. **Main**: prompts, `grade_program`, `grade_answer`, `selftest`, `write_report`, the Markdown-to-HTML converter (`md_to_html`, `comparison_html`: standard library only, favicon embedded in base64), `compare` (writes `comparison.md` and `comparison.html`), `main`.

## Task model

A task is a dict registered with `task(...)`:

| Key | Meaning |
|---|---|
| `id`, `title` | `id` prefix encodes language and kind (`java_bugfix_sensors`) |
| `lang` | `python`, `c`, `cpp`, `csharp`, `php`, `java`, `sql` |
| `category` | `write`, `bugfix`, `optimize`, `sql` |
| `spec` | Specification text shown to the model |
| `given` | Buggy or slow source shown to the model (bugfix, optimize, some SQL), or the skeleton to complete in a write task (`cs_write_sheet`) |
| `fixes` | `(old, new)` pairs turning `given` into a correct program (self-test only) |
| `solution` | Reference answer, string or callable (self-test only) |
| `tests` | Callable returning a list of `T(...)` cases (program tasks) |
| `grade` | Callable `(answer_sql, scale) -> [R(...)]` (SQL tasks) |
| `raw_prompt` | `True` when `spec` is already the complete prompt (all SQL tasks) |

Program tasks are stdin/stdout programs. Expected outputs are computed at run time by a Python reference (`ref_*`), never stored. A test is `T(name, input, expected, limit, weight, timed)`; `input` may be `str` or `bytes`.

- Non-timed tests check correctness. For C/C++ they run on an ASan+UBSan build, so memory errors fail the test.
- Timed tests (`timed=True`) run on the `-O2` build with `limit * --time-scale + STARTUP_ALLOWANCE[lang]`.
- Task score = passed weight / total weight. Final score = plain mean over tasks x 100.

## Invariants (enforced by `--selftest` or by convention)

1. **Every reference scores 100%.** For bugfix tasks the reference is `apply_fixes(given, fixes)`; each anchor must occur exactly once.
2. **Every `given` program scores below 50%**. In bugfix tasks only a few "base" tests may pass on the buggy code; in optimize tasks the small correctness tests weigh 0.5 each so that the unchanged program gets about 25%.
3. **Time limits are far from both sides.** Reference solutions take well under 1 s against limits of 2-4 s; slow originals do not finish at 5x the limit. Never add a tier where a plausible solution sits near the limit: that turns CPU speed into score noise. Measure before choosing sizes.
4. **Determinism.** Generate test data only with `Rng` (a fixed LCG) or closed-form arithmetic, never `random`. Results must be identical on every Python version.
5. **Each bug has isolated tests.** A test should fail because of one bug where possible, so fixing k of n bugs yields proportional credit. When bugs unavoidably interact, order tests from independent to combined. `--selftest` grades each bugfix task once per fix with that fix left out (`without fix i:` line) and fails when one still scores 100%: that bug is masked or untested. `dep` marks a fix whose anchor only exists after another fix.
6. **Specs are complete and unambiguous.** If two reasonable readings of the spec give different outputs, either fix the spec or keep that case out of the tests.
7. **Large expected values without slow references.** Where a Python reference would take seconds (inversions for n = 2,000,000, BFS on 10^6 cells), build inputs whose answer has a closed form (`_inv_blocks`, `_maze_serpentine`).

## Pitfalls already hit

- **`RLIMIT_FSIZE` kills the .NET runtime** (SIGXFSZ at start-up). C# and Java run without it; `run_case` polls the output file size instead. Keep `DOTNET_EnableWriteXorExecute=0`.
- **`dotnet build` needs NuGet restore (network).** C# is compiled by calling Roslyn directly (`dotnet <sdk>/Roslyn/bincore/csc.dll`) with a hand-written `runtimeconfig.json`. Do not switch back to MSBuild.
- **The C# target is part of the prompt** (`lang_requirements`): .NET if an SDK exists, otherwise Mono `mcs` (C# 7). Scores from different C# toolchains are not comparable.
- **Rounding ties.** Averages printed with two decimals must never land exactly on `x.xx5`: C, Python, .NET and Mono round ties differently. `avg_is_tie()` rejects such generated tests.
- **Accidentally masked bugs.** Surrounding code can hide a planted bug (a later loop reusing a variable name). After editing a `given` program, check with `--selftest` that its score did not rise.
- **Runtime-dependent behaviour.** Avoid bugs that differ between runtimes (`Dictionary.Remove` during enumeration throws on Mono but not on .NET Core 3+; culture-aware string comparison; PHP 7 vs 8 loose comparison of non-numeric strings).
- **Programs run with `LC_ALL=C.UTF-8`** so that number formatting does not depend on the user's locale.
- **Python runs with `-I`** (no user site-packages, no `PYTHON*` variables). Packages installed system-wide stay importable; `-S` would hide them but also removes `exit()`, which answers use.
- **C# memory is capped by the GC, not by `RLIMIT_AS`** (which kills the .NET runtime): `DOTNET_GCHeapHardLimit` (3 GiB, in `child_env`) turns a runaway allocation into a fast `Out of memory` crash instead of swapping the machine. Mono ignores it. A crash does not count toward the "timed out on 3 simple tests" skip, so later tests still run: that is intended (the skip only saves time). An answer that loops on some inputs while allocating can therefore score higher than before: the inputs that trigger the loop crash fast instead of timing out, and later tests that avoid them run and may pass.
- **SQLite and correlated subqueries.** The slow query in `sql_opt_events` is only slow enough at the current tier sizes; re-measure the unchanged query if you touch them.
- **The JVM logs warnings to stdout.** In containers (Google Colab) it prints `[0.001s][warning][os,container] ...` before the program's output, failing every Java test. Java runs with `JVM_QUIET` (`-Xlog` sent to stderr); `is_jvm_noise()` filters the same lines from `javac` output.
- **ASan start-up failures.** On some kernels and containers a sanitizer build exits with status 1 at random, before `main`, because of address-space randomization. Sanitizer runs disable ASLR (`personality`, best effort) and a crash without a sanitizer report is retried up to `SAN_RETRIES` times. A real crash reproduces, so this cannot turn a failure into a pass by luck alone.
- **Reasoning loops.** Small models often get stuck repeating one block of reasoning until `max_tokens`. Raising the cap does not help; `LoopWatch` stops the answer early (finish reason `loop`, counted as cut off) once the tail of the stream is thousands of characters of exact repetition. A second rule catches loops that change a little on every turn: the last `LOOP_Z_WINDOW` characters compress (zlib) below `LOOP_Z_RATIO` on `LOOP_Z_CHECKS` checks in a row. A low ratio alone is not enough: models repeat themselves for a while and still recover and score 100%, so only lasting repetition counts. Replay stored answers through `LoopWatch` before changing the thresholds. Keep both rules strict: a false positive would change a score. `--no-loop-detection` turns them off.
- **One mistake must not void a whole task.** The first tests need one feature each (sort without constraints, constants without references), and outputs carry no header that a single omission would break in every test. Keep new tasks that way.
- **SQL scripts run statement by statement** (`run_script`), like the `sqlite3` shell: a statement that fails is skipped and the rest still runs, so one invalid trigger does not void the tables next to it. A `fail` step that fails with `no such table/column` does not count as a rule being enforced. Every connection comes from `sql_connect` (an authorizer denies `ATTACH` and `VACUUM INTO`, which would write files) and every run of the model's script goes through `sql_guard`.
- **Failed requests are not answers.** A request error, or a stream that ends without a finish reason (server stopped), is stored with an error and score 0; `--resume` asks those again (`request_failed`).
- **A missing code fence must not cost points**: a person reading the answer would not be stopped by it. `extract_code` parses fences line by line (a fence starts a line; an inline ``` does not count; CRLF is normalized). A block left open runs to the end. A lone closing fence after code without its opening fence (an odd fence, possibly followed by prose or another block) makes the text before it a block, minus introductory prose lines, when it reads more like code than what the fence would open (`_code_likeness`). `selftest_extraction` covers these cases; replay the stored answers through old and new `extract_code` before changing it.
- **Row comparison** normalizes integral floats to `int` (`TOTAL()` vs `SUM()`), so do not write tests that depend on that difference.

## Adding or changing a task

1. Write the spec, a Python `ref_*`, hand-made edge cases and `Rng`-based random cases.
2. Write a reference solution in the target language (and `given` + `fixes` for bugfix tasks).
3. Register with `task(...)`; keep the categories balanced across languages.
4. Run `--selftest --only <id>`, check the original's score, and inspect per-test results for the `given` program to confirm each bug or tier behaves as designed.
5. For timed tiers, measure the reference, a typical "good enough" solution, and the slow original with `--time-scale 5`.
6. Avoid well-known puzzle problems (models know them by heart). If most answers to a write task would not compile, give the scaffolding and ask only for the core.
7. After real runs, a task where every model scores 0 or 100 adds no discrimination: make it easier or harder, or replace it. Only models of the target size count here: a larger model scoring 100 everywhere does not justify a change.

**Changing tasks, tests, prompts or weights changes what a score means.** Bump the minor version (`1.1`) whenever you do. The version is stored in `results.json` (`meta.version`) and shown in `report.md`; `--compare` lists it per model and warns when versions differ, and `--resume` refuses a run created by another version.

**`COMPAT` lists the versions (full strings, e.g. `"1.0"`, `"1.0.1"`) whose scores are interchangeable with the current version.** A change that leaves tasks, tests, prompts and weights alone (reporting, `--compare`, bug fixes outside grading) bumps the patch version (`1.0.1`), and the new version is appended to `COMPAT`. A change that alters what a score means bumps the minor version and resets `COMPAT` to the new version alone. Versions inside `COMPAT` do not trigger the `--compare` warning and can be resumed (`version_group`).

**`MIGRATE_FROM` and `MIGRATE_REDO` let old runs survive a task change.** `--migrate DIR` copies a run whose version is in `MIGRATE_FROM` to `DIR-v<version>` (`version_slug`; an older `-v…` suffix is replaced), drops the records and answer files of the tasks in `MIGRATE_REDO`, stamps the current `VERSION` and a `meta.migrated_from` note (kept by `--resume`, shown in `report.md`), and leaves `DIR` untouched; `--resume` then asks only the dropped tasks. When a change alters some tasks and leaves every other task, test, prompt and weight alone, set `MIGRATE_FROM` to the old `COMPAT` (plus the older versions already there, if `MIGRATE_REDO` still covers what changed since them) and add the changed task ids to `MIGRATE_REDO`. When a change alters what every score means (a prompt, the grading), empty `MIGRATE_FROM`. Runs that store task hashes are also migrated for every task whose hash changed. `--compare` breaks date ties by version (`version_key`: 1.0 < 1.0.1 < 1.1), so a migrated copy wins over its source.

## Documentation site (`gh-pages` branch)

The orphan branch `gh-pages` holds the GitHub Pages site (Jekyll): home page, leaderboard and user guide.

**Keep the documentation up to date.** Whenever a change to `codebench.py` affects what the site describes (options, defaults, commands, tasks, languages, requirements, scoring, output files, reports or limitations), update the matching pages on `gh-pages` in the same piece of work:

| Page | Covers |
|---|---|
| `index.html` | what the benchmark is, task count, languages, categories, grading |
| `getting-started.html` | requirements, toolchains, self-test |
| `running.html` | server, run options, limits |
| `managing-runs.html` | `--resume`, `--records`, `--remove`, `--migrate` |
| `results.html` | output files, `--compare`, scoring, report columns |
| `options.html` | every command-line option and its default |

A new page also needs a menu link in `_layouts/default.html`. Check the site with `jekyll build`. Pages are in English. `comparison.html` is generated by `codebench.py --compare`: never edit it by hand. The rules on commits and pushes apply to `gh-pages` too.

## Results format

`results/<model>/<timestamp>/` holds `results.json` (meta + per task-run records), `report.md`, and `answers/<task>_run<k>.md|.<ext>` (prompt, reasoning, answer, extracted code). `--compare` and `--resume` read `results.json`; keep it backward compatible or bump `VERSION`.

`results.json` and `report.md` are written through `write_atomic` (temporary file, then `os.replace`), so an interruption never leaves a truncated file.

**Provenance.** `meta.sessions` lists every session that produced answers (start time, version, llama.cpp build number without the commit hash (`short_build`), model path, server command, machine (CPU, RAM, GPUs with VRAM from `nvidia-smi` or sysfs and `lspci`, distribution from os-release, kernel, architecture, glibc), toolchains); each record's `session` is its index there. Records of older runs have no `session` (build unknown), and the first entry of an older run (`legacy: true`) only describes its last session. The top-level `meta` keeps the run's settings: `--resume` compares them (`RESUME_SETTINGS`: model, server sampling, overrides, seed, max tokens, time per answer, time scale, system prompt, loop detection, C# target) and refuses a mismatch unless `--force`, which keeps the stored values and records the differences in the session (`forced`). A changed build or server command is allowed and noted; `report.md` then counts answers per build. Changing `--runs` is allowed (that is how a run grows from 5 to 10).

**Server command.** `/props` does not report most server options (GPU layers, KV cache type, flash attention, speculative decoding). `server_command` reads the command line of the process listening on the server's port from `/proc`, if that process is a llama.cpp server (`llama`, `llama-server`, `server`; a proxy such as docker-proxy is ignored) (`meta.server.launch`, also per session), with the values of options named like keys, tokens or passwords masked. Only a server on the loopback address, run by the same user in the same network namespace, is found; otherwise nothing is stored. `--compare` ends with a "Server and settings" section: parameters, size, context, sampling (without the server's `reasoning_format`, which only says how reasoning is returned), builds, the full server options of each model (minus the model), and the benchmark settings, shown once when every model used the same value.

**Task hashes.** `meta.task_hashes` holds, per task, a SHA-256 (16 hex digits) of what the task asks and checks (`task_hash`): the prompt (with the C# target) plus every test of a program task (name, input, expected output, limit, weight, timed), or for a SQL task the source of its `grade` function and of every module-level function, class and constant it reaches, minus the generic engine in `SQL_ENGINE`. The grading engine (`grade_program`, `extract_code`, `SQL_ENGINE`) is not hashed: a change there still has to be judged by hand for `COMPAT`. `--resume` refuses a task whose hash changed (a `COMPAT` mistake; `--force` keeps the stored hash); a run without hashes adopts the current ones. `--migrate` also redoes every task whose hash changed, even within one `COMPAT` group. `--compare` names the tasks whose hash differs between the listed models. A cosmetic edit to a SQL grade function (a comment) changes its hash.

## Known limitations

- Single-shot only: no repair round after a compile error.
- Model-written code runs with the user's privileges (temporary directory, time and memory limits, no sandbox).

## Versioning

`codebench.py` 1.0 is the first final version (the earlier betas are gone; every stored run is 1.0). The user will provide results to the agent so that it can keep improving the test.

Whenever the agent changes the script, it bumps `VERSION`:

- **Patch (`1.0` -> `1.0.1`)**: scores keep their meaning (reporting, `--compare`, provenance, bug fixes outside grading). Append the new version to `COMPAT`.
- **Minor (`1.0.x` -> `1.1`)**: tasks, tests, prompts, weights or grading change. Reset `COMPAT` to the new version alone and use `MIGRATE_FROM`/`MIGRATE_REDO` when only some tasks changed.
- **Major (`2.0`)**: only when the user decides the benchmark is redone.

It is not necessary to notify the user about the increments. Exception: a change that corrects or completes the current, still-unpublished version keeps its number (and `COMPAT`/`MIGRATE_FROM`) and, once the user authorizes it, is squashed into that version's commit.