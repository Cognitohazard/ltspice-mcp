# Testing

This document covers the checks to run before a push or a release, the LTspice
recordings and other committed records the suite checks against, and test
conventions. The standard `pytest`, `ruff` and `pyright` commands are in
`CLAUDE.md`; the design principles and the architecture are in
`docs/DESIGN.md`.

## Privacy checks before pushing

Enable the repository hooks once per clone:

```bash
git config core.hooksPath .githooks
```

The pre-push hook checks commit messages, annotated tag messages, filenames and
each file revision the push introduces, including content added in one commit
and removed in a later one. For a new branch it compares against the receiving
remote's current refs, and it refuses the push when it cannot read the history
it needs. Each finding names its category and location and does not print the
matched value.

To check without pushing:

```bash
uv run python scripts/privacy_scan.py tracked   # the tracked working tree
uv run python scripts/privacy_scan.py local     # unpublished history against local remote-tracking refs
```

`local` compares against the last fetched refs, while the pre-push hook checks
the remote it is pushing to. The release gate runs both commands.
`tests/test_tracked_file_privacy.py` runs the same scanner
(`tests/privacy_scan.py`) over the tracked tree in the ordinary suite. The
scanner reads each file as UTF-8 and as UTF-16 in both byte orders, so it also
finds a match in a simulator's UTF-16 output.

## Platforms and the release gate

The suite is developed on WSL2 and gated on Linux CI, but most users run
Windows natively, which neither host reproduces. A Linux container on a WSL2
machine inherits the WSL kernel signature, so `is_wsl()` is true there and
every WSL branch runs.

The release gate, `scripts/release_gate.sh`, runs the suite locally before a
push in each configuration the CI runners and the users have. Before tagging
a release, also review the source as *Code paths that answer one question*
below describes; the script does not do that.

| configuration | reason |
|-|-|
| Linux, serially | CI runs one xdist worker per logical core; a serial run puts every test in one process, so state a test leaves behind reaches every later test |
| Linux with WSL detection forced off (`scripts/nonwsl_plugin.py`) | Linux CI is not WSL; on a WSL2 machine the non-WSL branches otherwise never run |
| Ubuntu container, non-root, `--init` | a fresh machine with ngspice and libcairo2. `--init` is needed because a container whose PID 1 is `bash` never reaps a killed child, and `os.kill(pid, 0)` succeeds on a zombie |
| Windows native, Python 3.12 and 3.13, checkout with line-ending conversion on | the primary platform; both supported interpreters (3.13 changed how `Path.resolve` handles a NUL byte); and the files as a checkout with `core.autocrlf=true` writes them |
| the publisher's own metadata check | the PyPI action's bundled `twine` can reject a metadata version the build backend emits by default |

The matrix has no Windows machine whose code page is not cp1252, because no
runner has one. On such a machine, text read or written without a named
encoding uses its code page, such as cp936 on a Simplified Chinese install or
cp932 on a Japanese one. Name the encoding in every text read and write, in
tests and in the source; `PYTHONWARNDEFAULTENCODING=1` makes Python warn at
each one that does not.

The Windows run needs a clone on a Windows disk and the Windows `uv` on PATH;
set `LTSPICE_MCP_WINDOWS_CLONE` to the clone's WSL path. Without it the script
reports SKIP instead of a pass. The container run clones the local `master`,
so it tests that branch's last commit.

The native Windows integration tier also needs:

- LTspice installed, `LTSPICE_MCP_RUN_LTSPICE_INTEGRATION=1`, and
  `LTSPICE_MCP_SYMBOL_PATHS` pointing to its symbol directory.
- For the comparison with the recordings (*Recorded LTspice behaviour*): the
  current build and LTspice XVII, each in its standard install location or
  named in `LTSPICE_MCP_RECORDER_EXES`, and each started once so that it has a
  settings file. A missing build is skipped, and the skip reason names it.
- The console build of ngspice on PATH as `ngspice.exe`, with its DLLs. The GUI
  executable does not write the console output these tests read.
- Native Cairo DLLs with their dependencies, for the tests of the `cairosvg`
  path, which skip without them (`cairosvg` itself is a dev dependency). For
  a portable installation, set `CAIROCFFI_DLL_DIRECTORIES` to the DLL
  directory.

With those set in the test shell, run

```bash
uv run --locked --extra raster --python 3.12 pytest tests/ -v -ra
```

and repeat with Python 3.13 in a separate environment. Read the skip reasons,
because a passing run without these dependencies has not tested simulation or
PNG rendering. The tests of the worker processes behind result parsing and
`run_code` (`test_parser_process.py`, `test_run_code.py`), which cover
timeouts, cancellation and the cleanup of child processes, need no simulator
and run in the ordinary suite.

The server parses every `.raw` and `.log` file in a separate parser process
with a deadline and a memory limit (`lib/parser_process.py`), and kills that
process and every process it started when a read ends, times out or is
cancelled. On Linux and native Windows this is the supported path. On macOS
it is experimental: the parser's entry module (`lib/parser_bootstrap.py`)
limits its own address space, core files and process count, proves each limit
holds, and starts a thread that ends the parser when the server's end of a
pipe closes, before it reads its first request or imports any decoding code.
It refuses to run as root, which the process limit does not bind, and any
other platform. There the memory limit is headroom over the address space the worker
has mapped when it starts, and the worker can start no process. Before the
limits it checks that it started with its allocator setting
(`DARWIN_ALLOCATOR`); whether the system applied it is not checked, since
one it ignores can only make a decode fail inside the budget.
`test_parser_darwin_containment.py` checks each step: a missing allocator
setting is refused on any host, the
pipe, the thread and the limit proofs run on any POSIX host, and the cases
that need the macOS kernel (a refused owner pipe, an inherited lower address
space limit, a decode just under and one over the budget, a run as root) run
only on macOS and skip elsewhere.

Every CI tier but docs (*CI tiers* below), so every landing that changes code
and every release, runs the suite on a native Windows runner
(`check-windows` in `.github/workflows/checks.yml`): Python 3.12, one xdist
worker per logical core, no coverage gate, and the official Windows build of
ngspice, the one users install, pinned by version and SHA-256, unpacked to
`C:\Spice64` as its install notes say. Its console program,
`ngspice_con.exe`, is put on PATH as `ngspice.exe`, as above. That build's
`spinit` loads the code models and sets `filetype=ascii`, so on Windows ngspice
writes ASCII raw files, as it does for its users; the job fails before the
suite runs unless ngspice reads it. The runner's code page is cp1252 and its
paths have no spaces, so a run on a user's machine still covers what this job
cannot.

The release gate in `publish.yml`, and a pull request that changes the
parser's containment (*CI tiers* below), also run the suite on a native macOS
runner on Apple silicon (`check-macos (arm64)`, in
`.github/workflows/checks.yml`): Python 3.12, ngspice and Cairo from Homebrew,
one xdist worker per logical core, and no coverage gate. No job tests macOS on
Intel since December 2026: Homebrew no longer builds bottles for macOS on
Intel, so installing ngspice and Cairo on that runner built 21 formulae from
source, and the job reached its 60-minute limit in that step, before a test
ran. On a host whose parser refuses (another platform, or macOS as root),
`tests/parser_refusal.py` reports a test that fails because of that refusal as
skipped, with the refusal as its reason. It records each refusal the
supervisor's check raises while a test runs, and reports a test that fails
after one as skipped; the check itself still runs and raises. A test that meets
the refusal and passes is reported as passed, and any other failure stays a
failure. The plugin cannot see a refusal in a process the test started itself
(a program that runs the supervisor, the `run_code` worker, or the parser's
entry module started directly), so such a test carries the plugin's `needs_parsing` mark, which
skips it with the same reason; the tests of a warm parser, which is called past
the supervisor's check, skip in their shared fixture. Where the parser runs the
plugin changes no report, and `test_parser_refusal.py` checks both behaviours
on every platform.

The server also refuses a recoverable ngspice run on macOS, because its
controlled startup is verified on Linux and Windows only (the capability
table's `controlled_startup` entry; `recovery_startup_unsupported`). A test
that runs one carries `needs_controlled_startup` from `tests/conftest.py`, or
skips on `CONTROLLED_STARTUP_REFUSED` there, which asks the server's own check,
so it skips where the server refuses and runs wherever the table says the
startup is verified.

Everything else runs on macOS and must pass. The job runs with `-ra`, so its
summary lists every skip with its reason.

The optional Sky130 integration tests find a `sky130A` root containing
`libs.ref` and `libs.tech` through `LTSPICE_MCP_TEST_PDK_ROOT`, and need
console ngspice. `test_nested_targeting.py` changes the width and threshold of a transistor
inside one subcircuit instance and checks with ngspice that only that
instance changes, then reads that transistor's operating point through
`analyze_results`.

`test_native_experiments.py` tests the `pdk_native` variation of
`run_experiments`, which samples the PDK's own statistical models (guide
section 'sky130'). It needs a Sky130A installation that matches the profile
`sky130-e6f9c887-ngspice-v1`, because the server checks the PDK's model files
against that profile's hashes. It runs each of the four modes (`nominal`,
`mismatch`, `process`, `combined`) and compares the result with ngspice run
directly on the same prepared input. It also checks that a sample gives the
same values whether it runs alone, serially or in parallel; that an edit to a
device in an included file is applied to a copy of that file; that a case
whose prepared input or included file changed after preparation fails before
launch; that a case cancelled before launch records no submission; and that
each case's record of its seed, inputs and model files (`native_statistics`)
is stored and read back. The model files are not bundled with the server, so
a `pdk_native` variation also needs that PDK installed at runtime.

A test that depends on a POSIX facility skips on Windows with the reason
(symlinks need a privilege; `wslpath` does not exist) instead of failing. Write
a fixture that must be byte-exact with `newline="\n"` and read it with
`encoding="utf-8"`, because the platform newline and codec differ on Windows.
`.gitattributes` turns line-ending conversion off for the whole repository, so
a checkout has the committed bytes on every platform.

The upload step has no local check. To test trusted publishing and the
metadata check without a release tag, dispatch the publish workflow by hand
against TestPyPI with an explicit version.

### CI tiers

CI (`.github/workflows/ci.yml`) calls the reusable `checks.yml`, which the
publish workflow's release gate also calls, with a tier that decides which of
its jobs run:

| trigger | tier | jobs that run |
|-|-|-|
| the release gate in `publish.yml`; a run of `ci.yml` started by hand | release | `static`, `audit`, `check (3.11)`, `check (3.12)`, `check (3.13)`, `check-windows`, `check-macos (arm64)` |
| push to `master`; a pull request whose title starts with `Rollup` or that carries the `full-ci` label | full | `static`, `changelog` (pull requests only), `audit`, `check (3.11)`, `check (3.12)`, `check (3.13)`, `check-windows` |
| a pull request that changes only documentation | docs | `static`, `changelog`, `check (3.12)` |
| any other pull request | pr | `static`, `changelog`, `audit`, `check (3.12)`, `check-windows` |

A pull request changes only documentation when every file it adds, changes,
deletes or renames (both names count) is under `docs/` or `changelog.d/`, is
a top-level `*.md`, or is a `README.md` under `packaging/`. The agent guide
under `src/ltspice_mcp/assets/guide/` is shipped code, with size and delivery
tests and line endings that matter on Windows, so a change there runs the pr
tier. Adding the `full-ci` label to a pull request starts a full run; a later
push to it runs full again while the label stays. Adding any other label
starts a run that skips every check and cancels nothing. A pull request retitled to `Rollup…` after it was opened runs
full from its next push, or at once if it is labelled `full-ci`.

The `static` job runs ruff, then pyright three times, once for each platform
(`--pythonplatform` Linux, `Windows` and `Darwin`), since names such as
`os.fork` or `signal.SIGKILL` exist on some platforms only. Each run fails the
job on any error.

The `audit` job fails on any known vulnerability in the locked runtime
dependencies, except an advisory that `checks.yml` ignores by its id. An
advisory is ignored only with a dated comment there that says why the project
is not exposed and when the line goes. One is ignored now: the crash in the
integer division of pillow's ImageMath, which no pillow release fixes yet.

A landing is held to Linux and Windows; macOS is checked at release. The
exception is a pull request that changes `lib/parser_bootstrap.py`,
`parser_process.py`, `parser_worker.py`, `parser_service.py` or `proc_kill.py`:
`ci.yml` then passes `macos` to `checks.yml`, which runs the macOS job at
whatever tier the pull request gets. Otherwise a macOS regression first shows
when a release is cut, and holds the release until it is fixed. To run the
release tier on a branch before then, start CI by hand on it: the Actions
tab, the CI workflow, "Run workflow", or `gh workflow run ci.yml --ref
<branch>`.

A job a tier leaves out is skipped by its own condition, so it reports as
skipped under the same name it has in a release run, and a required check of
that name still passes. That is why the Linux suite is three jobs with fixed
names, `check (3.11)`, `check (3.12)` and `check (3.13)`, which share one list
of steps, instead of a matrix: a matrix job skipped by its condition reports
once, under a name that is not any leg's.

A pull request therefore proves Windows and Linux on 3.12 only. A failure
only on 3.11 or 3.13 first shows on the push to `master`, or on a rollup;
label a pull request `full-ci` when it touches code whose behaviour depends on
the interpreter version.

## Code paths that answer one question

A question about a circuit or a run, such as which cards of a deck LTspice
reads, which points of a sheet are one net, or whether a job's runs are done,
is often answered in more than one place: by two tools or ops, by a recipe and
the analysis attached to `run_experiments`, by the Python API and a resource.
A fix to one answer leaves the others as they were, and a test of one path
does not notice. `CLAUDE.md` ("Working practice") says how a fix avoids this.
Before a release, review the source for the cases that slipped through:

1. List every regular expression in `src/` and where each named pattern is
   used, and the functions in more than one module that read, parse, resolve
   or decide the same thing (`read_`, `parse_`, `resolve_`, `find_`, `is_`,
   `normalize`).
2. List the fields that more than one input model takes (a `ToolInput` and
   every model it contains) whose type, default, bounds or strictness differ,
   and every message that refers the caller to another tool, checked against
   that tool's arguments.
3. Search for the simulator conventions every reader must agree on: ground
   names, the `§` in an instance name, the element letter, and the hierarchy
   separators `.` and `:`.
4. For each question answered in more than one place, run one input through
   every answer, using a recording from `tests/fixtures/ltspice_recorded/`
   where one exists.

Confirm a finding by running both paths on its input before acting on it,
preferably by someone given the code locations and the input but not the
conclusion. A difference documented as intended is not a finding. Fix each
finding where the question is decided. When only the owner may call a
function, or a replaced function keeps callers for a while, ban its name as
`CLAUDE.md` describes; Ruff then flags each allowed use whose marker is no
longer needed.

## Tests of the design principles

These design principles in `docs/DESIGN.md`, "Principles", are each held by a
test that fails when a tool breaks it, except run speed, which a benchmark
script measures.

Separately, one reply check (`tests/reply_check.py`, a plugin `tests/conftest.py`
registers) holds every reply the suite produces to the same rules: its shape
against the tool's output schema (a failure the server raised and turned into a
result against `server.TOOL_ERROR_SCHEMA`), no field that says nothing, a place
for each finding, a way on for each list cut short, pages held to their tool's
schema, and every call a text names one its tool takes
(`tests/call_check.calls_refused`). The product has no switch for it; the
plugin wraps the code each reply leaves through, at five points:

|point|what it reads|armed test|
|-|-|-|
|a tool's reply as a handler builds it (`format_response`)|every handler's payload, held to the nearest declared contract|`tests/test_conformance_hook_armed.py`|
|the server's answer to a tool call (`server._answer_tool_call`)|the result an MCP client gets, its text block included, which must be its structured data serialized|`tests/test_reply_check_armed.py::test_every_tool_reaches_the_mcp_exit` and the tests after it|
|the Python API (`_CataloguedMethod._run`, `Api.wait`)|each result and each `ApiCallError` payload; the message of any other error is read for calls|`tests/test_reply_check_armed.py::test_every_operation_of_the_python_api_reaches_its_exit`|
|the end-to-end client (`tests/test_e2e.py`, `_connect`)|each tool result as it arrived over stdio|`tests/test_e2e.py::test_a_tool_result_whose_text_is_not_its_data_on_the_wire_is_refused`|
|the recovery hints (`errors.ERROR_HINTS`, the argument hint, the guide reminder)|each hint, read once whether or not a test raises its failure|`tests/test_documented_calls.py::test_each_recovery_hint_names_calls_the_tools_take`|

A reply that breaks a rule raises where it is built, and the raise is also kept
for the test, so a test whose reply broke a rule fails at teardown even when
product code caught the raise (`tests/test_reply_check_armed.py`, the pytester
test). A test that hands the Python API a stand-in payload, not a reply a tool
built, carries `@pytest.mark.reply_stand_in("what it stands in for")`, which
turns off the server and Python API points for that test;
`tests/test_test_hygiene.py` holds the marked tests to a closed list.

|principle|test|
|-|-|
|Refusals say how to fix the request|`tests/test_validation_errors.py` pins what each argument refusal names; `tests/test_refusals_name_the_fix.py` generates a misspelled, missing and misplaced argument for every tool|
|A finding gives its place|`tests/reply_check.py` (`unplaced_findings`) refuses any reply in the suite whose finding gives no line, coordinates or part reference|
|Every check reports what's not covered|`tests/test_check_scope_is_stated.py`; `tests/test_capped_lists_say_how_to_continue.py` and `tests/reply_check.py` hold a list cut short to saying how to read the rest; `tests/test_analyze_results_signal_listing.py`|
|One call for one intent|`tests/test_one_call_per_task.py` counts the calls each task takes|
|Jobs and results are stored on disk and requests are repeatable|`tests/test_short_reply_data_behind_an_id.py`, and the presenter tests (`tests/test_presenter.py`, `tests/test_reply_cuts.py`); `tests/test_argument_names_are_kept.py` holds renamed arguments to one release and to a refusal that names the new name|
|Simulator and file-format quirks are recorded from real LTspice builds and covered by tests|`tests/test_files_ltspice_reads_are_recorded.py` ties each file the server writes for LTspice to a recording of LTspice reading it|
|A recording comes before the code that uses it|`tests/test_ltspice_readers_are_recorded.py` requires every module that reads an LTspice format to name its recording|
|A small run is fast enough to try|`scripts/benchmark_small_runs.py` compares small runs with a local baseline; tests do not time anything (`CLAUDE.md`, "Working practice")|

## Behaviours users rely on

Users have reported these behaviours as working well. Each has a test that
goes through the tool surface or the Python API, so it holds whatever code
answers underneath; a change that makes one fail has broken something users
rely on. They are grouped by the outcome each confirms. A test not named with its module is in
`tests/test_reported_behaviours.py`.

|behaviour|guarded by|
|-|-|
|**One call does the whole job**||
|`jobs(action="place_beside_sheet")` copies a case's results beside its sheet|`test_one_call_per_task.py::test_a_cases_results_go_beside_its_sheet_in_one_call`|
|One `edit_schematic` batch removes a comment, rewrites a directive and checks equivalence|`test_one_batch_removes_a_comment_rewrites_a_directive_and_checks_equivalence`|
|`edit_schematic` with `compare` changes `.model` lines and comes back equivalent|`test_an_edit_that_changes_model_lines_compares_equivalent_with_its_reference`|
|A reused `request_id` replays the earlier job at once (`replayed: true`)|`test_one_call_per_task.py::test_repeating_a_request_id_answers_from_the_job_in_one_call`|
|**Results are durable and addressed by id**||
|A job recorded on disk reloads by id without simulating again|`test_short_reply_data_behind_an_id.py::test_a_job_reloads_by_id_in_a_new_session_without_simulating_again`|
|A receipt gives the exact raw and log paths|the same test (`jobs(action="runs")` rows read back as the recorded files)|
|`api.load_raw(path)` reads a raw file from a standalone LTspice run|`test_recorded_ltspice_results.py::TestSteppedRuns::test_the_api_reads_an_operating_point_as_one_number_a_step`, on both builds' recordings|
|A run's summary comes back in the reply, and the data stays behind a job id that Python reduces|`test_short_reply_data_behind_an_id.py::test_a_sweeps_receipt_and_its_analysis_stay_short`, `test_one_call_per_task.py::test_a_jobs_results_are_reduced_in_python_in_one_call`|
|**A refusal or finding says exactly what to do and where**||
|A refused `move` region names the fields it takes (`x1, y1, x2, y2`)|`test_a_refused_move_region_names_its_fields_x1_y1_x2_y2`|
|Text drawn across a wire comes back with the text's anchor and the wire's ends|`test_a_parts_name_drawn_across_a_wire_gives_the_names_anchor_and_the_wires_ends`; a value's text: `test_verify_circuit.py::test_layout_reports_attribute_text_drawn_across_a_wire`, `test_edit_schematic.py::test_a_value_that_makes_an_overlap_is_the_batchs`|
|The ngspice `remediation` block in `capabilities` says what is missing and where to set it|`test_capabilities_says_what_ngspice_is_missing_and_where_to_set_it`|
|Failures, warnings and observations are structured data|`test_failures_warnings_and_observations_come_back_as_structured_records`, `test_a_failed_edit_names_the_op_by_index_and_writes_nothing`; every finding in the suite is held to a place by `tests/reply_check.py`|
|**Checks run where the work happens**||
|The equivalence check runs on the commit, and a mismatch is reported without undoing the edit|`test_one_call_per_task.py::test_an_edit_is_compared_with_its_reference_in_the_same_call`, `test_one_call_per_task.py::test_a_mismatch_is_reported_in_the_same_call_without_undoing_the_edit`|
|After a rewire, the export diff shows no component change|`test_a_rewired_sheets_export_diff_shows_no_component_change`, on both builds' exports of each benchmark circuit drawn with wires and with labels|
|**Works with LTspice's own tools**||
|`set_plot_panes` writes the `.plt` in the sheet's own transaction|`test_set_plot_panes.py::test_one_batch_edits_the_sheet_and_its_panes`, `::test_a_sheet_rename_that_fails_puts_the_old_panes_back`, `::test_a_plot_settings_write_that_fails_leaves_both_files`|
|`verify_circuit(in_ltspice=true)` starts LTspice with the sheet in front|`test_verify_in_ltspice.py::test_the_sheet_is_opened_in_the_window_and_put_in_front`, `::test_with_no_window_open_ltspice_is_started_and_shows_it`, against the stand-in bridge replayed from a recording of LTspice 26.1.1|

## Recorded LTspice behaviour

Development and CI run on Linux, where there is no LTspice, so the suite checks
the server against files LTspice wrote.

**Every LTspice behaviour the server models has a recording from the current
build and from LTspice XVII, or a written reason it cannot have one.** When
code newly encodes "LTspice does X", add an input that makes LTspice do X,
record it, and test against the recording. An expected value derived by hand
from the assumption under test is not evidence for it.

### File layout

All files are under `tests/fixtures/ltspice_recorded/`.

- `inputs/` holds the decks and sheets, kept small, and the inventory
  `inputs/cases.toml`. Each `[behaviour.<key>]` table names a behaviour, the
  code that models it, and the inputs that record it. A sheet is exported with
  `-netlist`; anything else is run with `-Run -b`. A `plot` case runs a sheet
  in LTspice's window instead (*Plot settings* below), a `save` case opens a
  sheet there and saves it (*Saved sheets* below), and a `draw` case opens one
  there and has it write an image (*Drawn sheets* below). A `[[case]]` with
  `cwd` starts the build in that folder under the case's own, so a case can
  ask what a relative path is relative to. A `kill` case is stopped once its
  raw reaches `kill_after_bytes` or `kill_after_s` has passed, and a `rerun`
  case runs its deck, writes the input `then` over it and runs the build
  again in the same folder, so it records what the second run leaves beside
  the first run's files. A behaviour with no
  input of its own names in an `evidence` key where it is recorded instead (a
  manifest field, the files of other cases, or the bridge recordings), or
  gives in an `unrecordable` key the reason it cannot be recorded. A behaviour
  whose inputs were written where no LTspice runs carries a `pending` key
  saying how to record them, and so does a `[[case]]` written so for a
  behaviour that is otherwise recorded. One that only a window shows, with no input here,
  carries a `pending` key naming the recorder that asks a window
  (`tests/ltspice_bridge_recorder.py`) and what it has yet to ask. The tree checks excuse it from having a
  recording and fail once it has one, so the key comes out with the
  recording, and a test that reads the recording skips while it is pending.
- `ltspice26/` and `ltspice17/` hold each build's output, one file per output,
  and a `manifest.json` with the executable's digest, size and version; the
  build name its own output reports; the build's defaults for the settings the
  recorder removes; facts about its library (its location, the encoding of each
  `standard.*` file, the pins of the stock symbols); and, per case, the command
  line, the digest of every input, the exit code, the files written, and the
  text of any message box the build stopped on.

The directory is named for the build's major version; XVII is 17.

### Tests that read the recordings

These tests run on any machine, without LTspice:

|test module|checks|
|-|-|
|`test_recorded_ltspice_schematics.py`|pin positions in all eight placements, wire and label connectivity, node names that differ only in case and a `GND` label as ground, the same-instance wire rule, wires at the pins of a transistor from the build's own library, the pins of one part that share a point, where a symbol is found beside a sheet and in a library, an export's spelling and encoding, how text of more than one line or holding a backslash is exported and written, a value's spaces on export, a WINDOW line short of its justification or size, where a hierarchical block's own sheet is found, how Z, O, U, T and W parts are exported, and the effect on an export of a data label, a bus tap, a bus label, an empty line and an unknown keyword|
|`test_recorded_ltspice_decks.py`|value suffixes, deck encodings, the title line and comments, the card forms that lint and arity checks accept or refuse, how a deck is interpreted where simulators differ, how a three-node transistor card is read, which words of a source that plays a .wav file and of a Z, O, U, T, W or `@` card are its nodes, that a recoverable run refuses a source that plays a file, and a `.step` with nothing to step|
|`test_recorded_ltspice_unread_cards.py`|that every reader of a deck's cards (the components listing, variation targets and rules, the mismatch plan, staging and the recovery of a staged closure, the `.op` option a run adds, the measurement kinds and noise unit read off a run's deck, an export's pin nodes) reads neither the title line nor a card after `.end`, and reads an included file up to its own `.end`|
|`test_recorded_ltspice_results.py`|every raw layout, stepped runs, measurements and the angle unit of trigonometric functions in them, Fourier and device operating-point blocks, a frequency response analysis's results file, and how a failed run is classified|
|`test_recorded_ltspice_sheet_save.py`|the sheet each build writes on save (line endings, encoding, record order), and that `asc_document` reads it, writes it back byte-identical, and formats a record as the build does|
|`test_recorded_ltspice_drawing.py`|what each build draws for a sheet: the ground triangle at each orientation and text size, where part text lands and how high it is, a text holding a backslash, a WINDOW line short of its justification or size, a hidden or moved window, a flag named GND, where a net label's text goes, on a wire and on a part's pin, a port's outline, the text the scene leaves out, and the suite's own sheets drawn with its stand-in symbols|
|`test_recorded_ltspice_plot_settings.py`|the plot settings file each build saves (encoding and line endings, pane order, the Log line) and what each build displays for a file the server wrote|
|`test_recorded_ltspice_servo_bench.py`|that each loop-gain bench listing of the guide is the deck both builds ran; the conductance each build puts across a capacitor and an inductor, at the operating point and in an AC analysis; that the bench reads an amplifier's gain and phase margin and holds a divider tap at its closed-loop point, and what the old servo values read; and the same listings live on ngspice|
|`test_build_benchmark.py`|the benchmark's net reading of every sheet it builds, pin by pin; the fourth node of a transistor drawn with three pins; and that each export matches the benchmark's reference circuit|
|`test_log_condition_grid.py`|which condition each recorded log line states, through the rules of its build, the reader, the decoded log, the summary by path and by job, the run rows and the Python API, the rules a producer with no recording reads with, and `classify_line`; every rule a recording matches is a cell's; and the same routes live on ngspice|
|`test_step_value_grid.py`|which step each recorded `.step` value names, through the log's step rows, the decoded raw, `steps_with`, the step selector of `analyze_results`, `plot_waveform` and `run_experiments`, and the Python API|
|`test_results_layout_grid.py`|how each recorded results file is laid out and what its plot is (writer, analysis, storage, order, value widths, precision, stepped kind, steps, axis), through the header reader, the run row's reader, the decoder, `inspect`, `analyze_results`, `plot_waveform` and the Python API; every stepped kind and LTspice analysis the code declares is shown on each build or counted; and the layout of ngspice raws live|
|`test_trace_name_grid.py`|which trace each name a user writes reads, and what it holds, through `naming_for`, `find_trace`, `trace_keys`, `read_in_plot`, `trace_quantity`, `node_voltages`, the unit, `inspect`, `analyze_results`, `plot_waveform` and the Python API; every recorded trace of the grid's cases is found under the name a user writes; and ngspice's dotted names live|
|`test_value_number_grid.py`|what number each recorded value is, through `parse_spice_value`, `is_scaled_number`, `plain_number`, `parse_plain_value`, the Monte Carlo nominal, the netlist comparison, a `.step` value, an `analyze_results` time and frequency, a window bound of the Python API, a directive's leading numbers, the evaluator and `inspect(kind="hierarchy")`; the lint's reading of a capital M; every suffix the reader knows is an axis value; and the server's reading for ngspice against ngspice live, in each mode|
|`test_expression_value_grid.py`|what each recorded parameter expression evaluates to, through `Environment`, `load_hierarchy` and `inspect(kind="hierarchy")`; a cell of one plain operator declares what arithmetic gives; every operator the evaluator takes is an axis value; and the server's reading for ngspice against ngspice live, in each mode|
|`test_deck_card_grid.py`|which lines of each recorded deck are cards and which directive each is (a title, a `+` line, a comment, a `.end` and a `.ends`, a line break, each directive the server acts on in each spelling and case), through the lexer and a deck read for an edit, the lexer's reading of an included file, the netlist reading of `services`, the netlist graph, the hierarchy, the dangling-node check, a run's source amplitudes, a variation's targets, `inspect` and the Python API; every directive the lexer knows is an axis value; and the server's reading for ngspice against ngspice live, in each mode|
|`test_element_nodes_grid.py`|which words of each recorded element card are its nodes and which its model, for each letter by what follows its nodes, a node count that varies, a switch's state and a call's `params:`, through the same routes; every letter the views and the dangling-node check know is an axis value; and the same live on ngspice|
|`test_declaration_grid.py`|what each recorded `.param`, `.model` and `.subckt` card declares (each form of an assignment, a model's parameters and level, a subcircuit's defaults), through `ParamCard`, `assigned_params`, `ModelCard`, `SubcktCard`, a variation's targets, a run's source amplitudes and the hierarchy's value of the element each sets; every form the card readers tell apart is an axis value or listed outside the grid; and the same live on ngspice|
|`test_sheet_net_grid.py`|which pins of each recorded sheet LTspice puts on one node, and that node's name, for every pin of every sheet, through the sheet's own model, the view the findings read, spicelib's editor, the signature, the net trace of `inspect`, the pin legend of `edit_schematic` and the layout check of `verify_circuit`; and that every pin of a part whose card the export holds has an exported node or a cell that says why not|
|`test_pin_place_grid.py`|where each recorded sheet's pins are, through the sheet's own model, the drawing, spicelib's editor, the components and symbol listings and the net trace of `inspect` and the pin legend of `edit_schematic`: at the point LTspice labelled on each orientation sheet, and at one point on every route elsewhere|
|`test_recorded_ltspice_grids.py`|the grids' index: every cell names a case and an item of it with the coordinates its deck has, every coordinate has a cell, the functions a grid names exist and a behaviour names them, and the count of coordinates not yet recorded only falls|
|`test_ltspice_recorder.py`|the recorder, and the tree: every listed file is present with its recorded digest, every input matches the one that was run, and every behaviour is recorded on every build or has a reason|

They read the recordings through the same code that reads a live result (the
parser process for `.raw` and `.log` files, the schematic editor and the
netlist lexer). Each sheet is copied to a temporary folder with the symbols
LTspice used for it. A symbol from the build's own library is written there
from the pins the manifest recorded, so the server places the sheet's pins
from the same symbol LTspice did, on a machine without LTspice.

A difference between the server and a recording is a finding. If the fix is
small, fix the server, with the recording as the regression test (it must fail
before the fix). Otherwise pin LTspice's behaviour and the server's side by
side in the test, under a name that states the difference
(`READ_AS_CP1252_BY_THE_SERVER_ONLY` in `test_recorded_ltspice_decks.py`;
`EXPORTED_BY_LTSPICE_AND_REFUSED_BY_THE_EDITOR` and
`JOINED_BY_A_BUS_LABEL_IN_LTSPICE_ONLY` in
`test_recorded_ltspice_schematics.py`).

### Grids

A recording settles the case it was written for; a grid makes sure the cases
cover a question. **A grid is the full cross of the input forms that the
functions deciding one question depend on, recorded on both builds, and each of
those functions is tested on every cell.** It is declared in `cases.toml`
beside the behaviours, as `[grid.<key>]`, and is an index over their cases: it
names no file of its own. `tests/_recorded_grids.py` reads it.

A grid states its `question`; the `functions` that decide it, as
`module:name`, each also named in the `model` of a behaviour (a behaviour's
`model` may name a function beside its module, `lib/log_parser.py:printed_form`,
and `test_ltspice_recorder.py` checks that each named function exists); its
`axis` table, each axis with its values and an optional `default`; its
`groups`, the axes crossed together, each group standing apart from the others
(a short list of forms tested on their own is a group of one axis); the
`exclude` entries, the coordinates no input can have, each with its reason; and
`expect`, what its test expects by axis value, written from what the input
means rather than from the code under test. A cell is one item of a case: a
measurement of a deck, a trace of a raw, a line of a log. Its table names its
`cases`, the coordinates its items share under `at`, and its `items`; a cell
may give other coordinates for one build (`on`) and the builds that do not take
the item at all (`refused`, with the reason), which the test checks as such.

An `exclude` entry with `builds` holds on those builds only: a rule of the
code that claims one LTspice build has no coordinate on the other. A grid that
names the `behaviours` it covers indexes every case of them as a cell, or lists
the case under `outside` with the reason. A cell's own keys (`item_keys`) may
say what it is expected to give where `expect` cannot (the log-condition grid's
`states`, the step-value grid's `steps`), a prediction no recording yet shows
(`not_established`, which fails once its case is recorded, until it is settled
and removed), and a route that answers otherwise (`differs`, with the route and
the reason, counted in the test's `KNOWN_DIFFERENCES`, which only falls).

`test_recorded_ltspice_grids.py` checks the index: each cell's case and item
exist with the coordinates the cell declares (for the printed-measurement grid,
its `.meas` card, form, analysis and stepping, read through the lexer); every
coordinate of every group has a cell, recorded or pending; and the count of
coordinates with no recorded cell, pinned per build in `UNRECORDED`, only falls.
The grid's own test reads every recorded cell through every route that answers
its question: for the printed-measurement grid,
`test_measurement_answer.py::test_every_recorded_cell_of_the_grid_reads_as_its_form_means`;
for the log-condition grid (which condition a log line states),
`test_log_condition_grid.py`; for the step-value grid (which step a value
belongs to), `test_step_value_grid.py`; for the results-layout grid (how a
results file is laid out, and what its plot is), `test_results_layout_grid.py`;
for the trace-name grid (which trace a name reads, and what it holds),
`test_trace_name_grid.py`; for the value-number grid (what number a value
is), `test_value_number_grid.py`; for the expression-value grid (what a
parameter expression evaluates to), `test_expression_value_grid.py`; for the
deck-card grid (which lines of a deck are cards, and which directive a card
is), `test_deck_card_grid.py`; for the element-node grid (how many nodes an
element takes, and what follows them), `test_element_nodes_grid.py`; for the
declaration grid (what a `.param`, `.model` or `.subckt` card declares),
`test_declaration_grid.py`; for the sheet-net grid (which pins of a sheet are
one node, and its name), `test_sheet_net_grid.py`; for the pin-place grid
(where a placed part's pin is), `test_pin_place_grid.py`. The three deck grids
read a deck through every route with `tests/_deck_readings.py`, and the two
sheet grids read a sheet with `tests/_sheet_readings.py`. A sheet grid indexes
the pins that carry a form, and its sweep reads every pin of every recorded
sheet: a difference a route shows on any pin is declared on that pin's cell.
A cell where the server answers differently from the recording is pinned there
under a name that states the difference, until a fix lands.

To add a cell to a grid:

1. Find the case that records it, or write a deck under a behaviour (with
   `pending` until it is recorded). A form a build may refuse goes in a deck of
   its own, since a refusal stops the run; each cell needs an effect in the log
   of its own, so that it can be told apart.
2. Add a `[[grid.<key>.cell]]` table, or an item to one, naming the case, the
   item and its coordinates.
3. Run `test_recorded_ltspice_grids.py` and the grid's test. When the cell
   fills a coordinate that had no recording, lower the pin in `UNRECORDED`.

To add a grid:

1. Name the question and every function that answers it (all of them: a grid's
   test runs each cell through each). Read their branches: each input form a
   branch depends on is an axis, and an axis no branch reads is not one.
2. Declare `[grid.<key>]` with its axes, groups, exclusions and `expect`; index
   the recorded cases as cells; and write the decks for the coordinates no
   recording fills, under a pending behaviour.
3. Name each function in the `model` of the behaviours whose recordings are
   evidence for it, pin the count of unrecorded coordinates in `UNRECORDED`,
   and write the grid's test, which reads every recorded cell through every
   route that answers the question.

### Recording again

On a Windows machine with the builds installed, from the repository root:

```bash
uv run python scripts/record_ltspice_fixtures.py
```

With no argument it records every build it finds in the standard install
locations. Pass executables to choose builds; set `LTSPICE_MCP_RECORDER_EXES`
to name builds installed elsewhere; pass `--only 'raw/*'` to re-record matching
cases and keep the rest; pass `--check` to record into a temporary directory
and print the differences from the committed files. Re-recording the same build
is byte-identical, so `git diff` after a re-record shows what changed in
LTspice's behaviour.

The recorder keeps a recording reproducible and free of personal data:

- **No settings of the person recording.** Each case runs against a copy of
  the build's settings file with the keys that change a result
  (`BEHAVIOUR_KEYS` in `tests/ltspice_recorder.py`) removed, so the build uses
  its defaults. A case that tests a setting sets it
  (`ini = { NoGreekMus = "true" }`). The build must have been started once so
  that it has a settings file to copy.
- **No path, name, date or duration.** The run directory, the home directory,
  dates, elapsed times and the thread count are replaced with fixed values in
  the file's own encoding; a raw file's samples are not changed. The recorder
  fails if a user name, host name or local path remains. It searches for a path
  in UTF-8 for LTspice 26, and for LTspice XVII in cp1252 on a machine of any
  code page, with a question mark for each character cp1252 lacks (a home
  folder named in Chinese appears in an XVII export as `C:\Users\??`). It also
  searches in the machine's own code page.
- **No interaction.** LTspice opens a window even for a batch run, takes the
  keyboard focus while it runs, and on some inputs shows a message box that
  waits for OK. The recorder starts LTspice on a separate desktop with the
  server's launch code (`lib/hidden_desktop.py`), where it cannot take focus
  and nobody can answer a box; when a build stops on a message box, the
  recording notes that it stopped and keeps the box's text. The LTspice
  integration tier uses the same launch code, and
  `test_ltspice_integration.py::TestWindowStaysOffTheDesktop` checks that no
  LTspice window appears on the desktop the tests run on.
- **No update.** A build whose last update check is old asks in a box titled
  "Web Sync" whether to update now. Both builds asked it in every window case
  with a check 48 days old. The committed recordings were made with one about
  40 days old and stopped on no such box, and no batch run has shown it. A
  window case answers the box No, never Yes, so that a build does not update
  itself or its library under the recordings, and the recorder prints each
  case it answered one in. The manifest does not record it.

- **No file left in the person's library.** A case that needs a file in the
  build's own model library names it with a `library` key, destination to
  input (`library = { "sub/ltmcp_probe_a.lib" = "deck/libname/probe/a.lib" }`).
  A destination must be named `ltmcp_probe_*` and lie in `lib`, `lib/sub` or
  `lib/cmp`, or the case is refused when the cases are loaded. Such cases run
  only after the person at the machine agrees to every file they would write,
  listed by full path at a prompt or with `--write-library` on the command
  line; without that they are left out. Before any of them runs, a
  `ltmcp_probe_*` file already in the library stops the recording and is named
  for the person to remove. Nothing is written over an existing file. Each
  file is removed when its case ends, however it ends, and only while it still
  holds the bytes written; a file that changed is left and reported. The
  manifest entry of the case lists the files written and removed.

Command-line details:

- `-ini <file>` goes after the input. Given before it, LTspice 26 exits 0
  without running anything and XVII opens its window.
- The settings copy is never empty. A build started on an empty one behaves as
  on first launch, and XVII then runs its updater.
- `-ini` is ignored, with no error, when the deck's path holds the letters
  `ini` in either case, in its name or in any folder above it. The build then
  runs on the recording user's own settings, so the recorder refuses such a
  path: rename the case, or pass `--work-dir` to record somewhere else. The
  path to the executable does not count.
- `-ascii` is ignored when a settings file is also named, and when the deck's
  file name contains "ascii". So the two cases that test it
  (`raw/tran_as_text`, `raw/ac_as_text`) run on the recording user's own
  settings, and a new recording is compared with them on the raw header
  alone.

### Plot settings

LTspice writes a plot settings file (`.plt`) only from its waveform window, so
a `plot` case drives that window (`ltspice_recorder.drive_plot`). It runs an RC
sheet with `-Run`, as opening it by hand does, and finds the waveform window of
the sheet's raw file. The case's `steps` are sent as the window's menu commands
(Add trace, Add Plot Pane Below Active Pane), each by the command id the
build's menu resource assigns to its label, read from the executable. A trace
is typed into the Add Traces dialog. The case ends with File > Save Plot
Settings, which writes `<sheet>.plt`. A case with a `plot` input first puts
that file beside the sheet and saves immediately, so the saved file shows what
the build read from it. Commands are posted to the waveform pane's own window
instead of LTspice's main window, because after a run the schematic pane can
be active, and a Save sent to the main window would then save the sheet. A
dialog the case did not open is recorded as a message box the build stopped
on, and no `.plt` is kept. If the window completes none of these steps
within the timeout, the recording fails.

The committed plot entries were recorded on Windows with
`uv run python scripts/record_ltspice_fixtures.py --only 'plot/*'`, and are
byte-identical to an earlier recording of the same executables under Wine 11.
Only an entry recorded under Wine has a `host` field, which records that it
was made under Wine. A partial recording keeps the library facts and settings
defaults of the rest of the recording, reports when this machine's differ, and
adds any default a run writes back that the manifest lacks.

The waveform window's grid (the `grid` key of the settings file) is the one
user setting that affects a plot settings file. With the grid on, each build
writes a `GridStyle` line in every pane it creates and extends the Y axis with
fewer divisions to match the other (`plot/ac_grid_on`, `plot/math_grid`). A
pane read from a file keeps the file's line (`plot/read_grid`,
`plot/read_two_panes_grid`). The recorder removes the key, so each build uses
its default, which is off.

Under Wine, the windows on the recorder's separate desktop cannot be listed, so
the recorder launches on Wine's display and searches the started process's
windows for a message box or the waveform window. When both builds are
re-recorded under Wine with `--check`, LTspice 26's files match the committed
ones except for the two `-ascii` cases, which run on the recording user's own
settings and are expected to differ, and XVII's logs lack the blank line after
the matrix compiler report.

### Saved sheets

A build writes a sheet only from its window, so a `save` case drives the window
(`ltspice_recorder.drive_save`). The recorder starts the build with only the
sheet, sends the schematic window's Save by its menu command id, and ends the
case when the file has been written and stops changing. The sheet is not
edited first. If the build stops on a message box, the box is recorded and no
sheet is kept.

These are the only sheets in the suite written by LTspice. Both builds save a
sheet the same way except for its first line. A saved sheet has these
properties:

- Line endings are LF, whatever the sheet had.
- The text is 8-bit. A UTF-16 sheet is saved as 8-bit text, and UTF-8 bytes
  are kept as they are without being decoded.
- Records are grouped by kind in a fixed order (wires, flags each with its
  port line, symbols, text, drawn lines, other shapes). The build reorders
  wires by its own rule; other records keep their order.
- LTspice 26 writes `Version 4.1` for a sheet that had `Version 4`.
- Neither build opens a sheet that starts with a byte order mark.

They were recorded on Windows, so their manifest entries have no `host`.

### Drawn sheets

What a build draws for a sheet is in no file it writes for a run, an export or
a save. A `draw` case has the sheet window write an image of the sheet
(`ltspice_recorder.drive_draw`). The recorder starts the build with only the
sheet, sets the frame to 1280x800, sends Zoom to Fit, sends Write image to .emf
file by its menu command id, and fills in the Save As dialog. The case ends
when the file has been written and stops changing. If the build stops on a
message box, the box is recorded and nothing is kept.

The frame has a fixed size because the numbers in an image depend on how far
the sheet is zoomed, and a frame left at its opening size would make them depend
on the recording display. The image itself is not kept, since its header names
that display. `ltspice_recorder.read_emf` reads the strokes, ellipses and texts
it draws, and `<case>.drawn` holds those as text, in the image's own units. A
record of any other drawing type is counted under `other`.

`test_recorded_ltspice_drawing.py` takes the scale to sheet units from the two
longest wires of each sheet. Coordinates in an image are whole numbers, so a
small sheet, which zooms further, gives finer numbers. A text's box is its cell,
so the recordings give where a text lies and how long it is, but not how far
its glyphs reach inside the cell.

Both builds draw these sheets alike. At the default text size a ground flag is
a triangle with its base through the flag's point, 18 units either side, and
its apex 18 units away. `SchFontSize` scales both the text and the triangle, so
it and the other two font settings are in `BEHAVIOUR_KEYS`.

The sheets under `inputs/draw/` hold floating parts and flags laid out to be
measured, so they are left out of the records below, as the screenshot sheets
are.

### An open window and the bridge

`edit_schematic` keeps a sheet open in an LTspice window in sync with its file
through the MCP bridge that LTspice ships from 26.1 (`lib/ltspice_bridge.py`,
`lib/ltspice_window.py`). Recording it needs an open window, so the bridge has
its own recorder:

```bash
uv run python scripts/record_ltspice_bridge.py
```

It starts LTspice with its window on a separate desktop and connects with the
server's client, whose bridge runs on another desktop, so every recording also
tests a bridge reaching a window on a different desktop. It opens each sheet in
`tests/fixtures/ltspice_bridge_recorded/inputs/`, with the symbols that folder
holds beside it, and writes under `ltspice26/` the window's copy of each sheet
(`sheets/`), every call and its reply (`conversation.json`), and a manifest of
digests. `cases.toml` lists these behaviours with that tree as their
`evidence`. LTspice XVII has no bridge, so only LTspice 26 is recorded here.
With `--keep-reader` the recorder does not ask LTspice's results reader
anything and keeps its recorded replies, which is enough after a change to the
sheets and takes about ten minutes, most of it the questions about sheets
LTspice shows only part of.

`edit_schematic` decides whether a window's copy differs from the file by
passing both through `sheet_content` (`lib/ltspice_window.py`), which ignores
what LTspice writes another way when it loads a sheet. The module's docstring
lists each of these rewrites: among them, LTspice turns every wire to one
direction, joins wires on one line, cuts a wire where another wire's end, a pin
or a label is on it, and leaves out an attribute that repeats its symbol's own.
Which wires a sheet then holds is read from `lib/connectivity.py`, which merges
and cuts wires for the netlist by the same rules.
`test_ltspice_bridge.py` checks `sheet_content` against the recorded pairs of
file and window copy. A sheet that LTspice only opened must compare equal to
its file even when the text differs (when 700 of the example sheets LTspice
ships were read back through the bridge, 79 were unchanged). It also replays
the recorded conversation against `tests/fake_ltspice_bridge.py`, the fake
bridge the rest of the suite uses.
When LTspice is found to rewrite a sheet in a new way on opening it, add an
input here; do not write the rule by hand.

LTspice loses part of three of the inputs when it opens them (`LOSES` in the
recorder): of different labels on one point it keeps the last, it drops the
port line of a label that shares its point with another, and it leaves out a
part whose symbol it cannot find. The comparison names what the window lacks of
these and counts none of it as a difference (`_leaves_out` in
`lib/ltspice_window.py`). `lost_of` in `tests/_ltspice_window.py` gives the
label lines each recorded copy lacks, which the replies are held to.

LTspice 26.1.1 leaves out a wire straight between two pins of one part, and a
wire of no length, when it opens a file, and keeps both in a sheet it is handed
through the bridge. The recording has both cases. A window without such a wire
may therefore have never held it, or the user may have deleted it there.
`OpenWindows` remembers which of these wires and labels it has seen in a sheet's pane,
until the pane closes or a second sheet of the same file name is open beside
it. The fake window has a pane of its own for each opening of a sheet, so
`test_edit_open_window.py` covers both.
`LEFT_OUT` in `tests/_ltspice_window.py` lists every such wire of the recorded
sheets, and a test deletes each as the reply says.

The manifest also lists the reference documents LTspice installs for an
assistant to read, by file name and front matter key, the fields
`lib/simulator_docs.py` reads to serve them through
`inspect(kind="simulator_docs")`; the documents belong to the vendor and are
not recorded. The opt-in tier checks that the documents read from the install
match the list LTspice's own server reports.

The recording also covers:

- **Which traces a pane draws** (`plot-settings-on-open`). The recorder writes
  plot settings beside a results file, opens the results, and reads back the
  plot settings the pane saves. The pane draws the named traces. If the
  results are opened again while the pane is open, the pane keeps its old
  traces. It draws the new ones only after it is closed and reopened, which is
  why `plot_waveform(in_ltspice=true)` closes and reopens a pane. The opt-in
  tier uses the same method to check the traces that the reply names.
- **A sheet closed from outside** (`sheet-closed-from-outside`), which the
  server does to make LTspice look for a sheet's results again. An unchanged
  sheet closes without a prompt, its plot closes with it, and once reopened it
  finds results added beside it in the meantime. For a sheet the bridge has
  written to, LTspice asks whether to save, even when the sheet matches the
  file. The recording keeps the box's text and records that the window accepts
  no input while the box is open, that the bridge still responds, that Cancel
  leaves the sheet open unchanged, and that No closes it without writing the
  file.
- **A sheet LTspice shows only part of** (`sheet-saved-from-outside`,
  `handed-sheet-with-a-symbol-not-loaded`). For each input in `LOSES` the
  recorder saves the sheet from its window, unchanged and after the bridge
  changed it, and closes and reopens it. A save drops the lost labels from the
  file without asking. Where a part was lost and nothing changed, LTspice asks
  before it drops the part, and its frame still accepts input while the box is
  open. The recorder then hands sheets with labels on one
  point, and sheets with a part whose symbol LTspice has not loaded, to a
  window. The labels are kept, and the part ends LTspice, also where its symbol
  file was put beside the sheet after the sheet was opened. Each question gets
  an LTspice of its own, and the recorder does not start while an LTspice it
  did not start is running.
- **Whether a plot is tied to its sheet** (`plot-tied-to-sheet`), so that
  clicking a net plots it. The recorder posts a grid of clicks over the sheet's
  view and reads the plot's traces before and after. The clicks change a plot
  opened by the sheet's Visible Traces command but not a plot that the bridge
  opens by the path of the results file or of the sheet. A run made in the
  window also ties its plot to the sheet; this was seen in a window capture
  and is not recorded.
- **The sheet menu's Visible Traces item.** LTspice disables it for a sheet
  with no associated results; the server uses this to decide which sheet to
  reopen before sending the command.
- **The Visible Traces command**, which `plot_waveform(in_ltspice=true)` sends
  for a run of a sheet (`lib/ltspice_frame.py`). The recorder queries the
  frame (LTspice's main window, which holds a pane for each open document)
  directly and records that panes are titled with their files' names; that
  the command does not open results put beside a sheet that was already
  open; that it opens, without a prompt, results that were beside the
  sheet when it was opened; and that with those results open it shows a
  dialog, whose title is recorded. A results pane keeps the data it read when
  its file is replaced. It closes without a prompt when told to, and saves no
  plot settings, with or without a trace added by hand. Reopening it from the
  sheet shows the file's current content. The manifest records the command
  id the build's sheet menu assigns to the label. `tests/test_ltspice_frame.py`
  checks `FakeFrame`, the frame the handler tests use, against these facts.
  Two window captures also showed, without a recording, that the command
  reads the file's current content when no pane of the results is open.
- **Which copy a run in the window simulates.** The recorder runs the sheet
  with one resistor value in the window and another in the file, and records
  which value the netlist beside the sheet has, and that the sheet file was not
  written.
- **Undo after a replaced copy.** Replacing the window's copy adds one step to
  its undo history. The recorder posted Ctrl+Z to the sheet's view on the
  hidden desktop, with the Control key set down in that window's key state
  (`AttachThreadInput`, then `SetKeyboardState`), and read the window's copy
  back through the bridge. After two sheets were pushed in turn, one Ctrl+Z
  restored the first, a second restored the sheet as opened, and Ctrl+Shift+Z
  restored the first again; the file was never written.
- **LTspice started with no window open** (`ltspice_windows.start_in_view`),
  which the server does when a caller asks to show something in LTspice. The
  recorder starts LTspice the same way, with no document, and records that the
  bridge finds a window with no document open and none in front; `FakeStart`,
  the start the handler tests use, is checked against that. No test starts
  LTspice on the visible desktop. The opt-in tier starts it on a separate
  desktop, and the in-view start is tested only for the command line and flags
  it passes to Windows.
- **The file an ended LTspice leaves behind** (`bridge-lists-an-ended-ltspice`).
  A running LTspice keeps a file that tells the bridge where to reach it, and
  an LTspice that is ended keeps it there. The recorder ends the LTspice it
  started with no document and records that the file is left and that the
  bridge does not list it. It then starts a program of its own and puts that
  program's process id in the file, as Windows does when it hands the freed id
  to another process. The bridge then lists the ended LTspice as a window and
  refuses to attach to it.
- **An LTspice running a deck in batch mode** (`bridge-never-lists-a-batch-run`).
  The recorder runs a deck as the server runs every simulation (`-Run -b`) and
  asks the bridge for its instances every 0.25 s until the run ends. The
  bridge did not list it on any of those asks, and once the run had ended no
  file for the bridge was left. The recording does not show whether such a
  file exists while the run lasts, since it was looked for only after the run
  ended, nor how long the run took, beyond its lasting for more than one ask.
  So `OpenWindows` asks the bridge only while an LTspice that is not running
  a deck in batch mode runs, and attaches only to a listed window whose
  process is such an LTspice. The server's own exports (`-netlist`) carry no
  `-b`, and whether the bridge lists one is not recorded, so they are counted
  as LTspice that can be a window.

- **How a bridge exits** (`bridge-leaving`). The recorder closes a bridge's
  input and measures how long it takes to exit: about 1 s with a window open.
  While it exits, the recorder starts another bridge on the same window. The
  second bridge reads the edit the first one made, and its own edit is taken.
  A change that another bridge made in the window meanwhile, in place of a
  person's, is read as well. The recorder also ends a bridge by force, and
  ends the program that started one, and records that the window keeps its
  sheet and the bridge is gone. It prints the times and does not record them.
  So the server answers without waiting for the exit
  (`ltspice_bridge.Leaving`), and waits for it when it shuts down. The fake
  bridge exits at once unless the test's world gives it a port under
  `lingers`; then it waits there until the test lets it go (the
  `leaving_bridges` fixture), so a test can make the next call while a bridge
  is still running.

Two behaviours are not recorded. LTspice 26.1.1 stops responding permanently
when it is given a document that contains a NUL character. The client refuses
to send such text (`replace_design_text`), and the test checks that it is
never sent. And the bridge was seen to spend about 2 s trying the port of an
ended LTspice whose process id another program has, each time it starts and
on an attach to it; no code depends on how long that takes.

The bridge recording also contains LTspice's own reading of results files. The
recorder passes every results file in the main recordings' `raw` group, from
both builds, to LTspice's reader and keeps each reply under `reader/`.
`tests/test_ltspice_reader_agreement.py` checks that the server's decoder
agrees with these replies on every sample to the last bit, splits a stepped run
at the same points, and finds the same parameter values per step. It runs on
any machine, without LTspice. When a results file in the main recordings is
added or re-recorded, run the bridge recorder again on Windows with LTspice
26.1 or later; until then one test fails and names the script.

The replies for `raw/fra` and its `fra_1` results file, for both builds'
`raw/step_ac_one_freq`, `raw/compress_*`, `raw/subckt_names_*` and
`raw/save_subckt_names*`, and for XVII's `raw/op_save_device`, were made under
Wine 11, by the recorder's own reading code with the same pinned executables,
and no field in the bridge manifest records this. When the replies for four
files already recorded on Windows (`ac`, `step_tran`, XVII's `tran`, and the
refused `op`) were made the same way, they were byte-identical to the
committed ones.

The two readers agree on every file's content. They present six kinds of file
differently, and the tests pin LTspice's reading of each:

- XVII stores some time points of a compressed transient with the sign set.
  LTspice 26's reader returns them negative; the server returns the time with
  the sign cleared.
- A transient saved from a later start time (`.tran 0 2m 1m`) starts at zero in
  LTspice's reader; the server adds the header's `Offset`.
- LTspice's reader refuses a file of one point (an operating point, a transfer
  function, a noise analysis at one frequency); the server reads it.
- LTspice's reader refuses a file that holds only its axis, a run whose
  `.save` named nothing it stored, since it reads signals by name; the server
  reads its axis.
- LTspice's reader reads a stepped operating point (over a parameter or over
  temperature), a stepped transfer function, and a stepped AC or noise
  analysis at one frequency, as one sweep with the stepped parameter as its
  axis; the server keeps one point per step. These files store one point a
  step with the stepped parameter first and no frequency.
- LTspice's reader reads a run stopped part way up to its header's point count,
  which can lag the samples; the server's decoder refuses a file whose header
  and samples disagree, and the server instead reports how far the run got by
  counting the complete points in the file (`PartialRawProgress` in
  `lib/raw_parser.py`).

Both readers refuse the `.op.raw` of a stepped run as LTspice 26 writes it: one
point, with nothing that says which step's it is. XVII's opens with the step's
parameter and reads as that one step.

Other bridges may be running on the machine, each with its own hidden LTspice
that starts and exits as windows open and close (an assistant session with
LTspice's own MCP server registered runs one). A recording includes only the
LTspice the recorder started.

The recorder starts the bridge as the server does, with `--ltspice-path`
naming a file that does not exist, so the bridge cannot start an LTspice of
its own during a recording. In the opt-in tier, `TestSheetOpenInAWindow` lets
the bridge start LTspice and checks that the LTspice it starts has its windows
on the server's desktop and none on the test's desktop, and that it exits when
the session closes.

### The opt-in tier

With `LTSPICE_MCP_RUN_LTSPICE_INTEGRATION=1`,
`test_ltspice_recorder.py::test_an_installed_build_still_behaves_as_recorded`
re-records each installed build, one group of cases at a time, and compares the
result with the committed files. A build with a newer major version than any
recorded one is compared with the newest recording of its generation (LTspice
XVII, or LTspice 24 and later, which keep their settings and library in other
places), so a release that changes behaviour fails this test, which names the
build. A build that is not installed is skipped with that reason instead of
failing. Text files are compared as bytes; raw files by header and by samples
to one part in a million (a solver's last bits depend on the processor); a run
stopped part way by its header only.

When it fails, read the difference before re-recording, because either LTspice
changed and the server's model may need to change, or the recorder missed
something that varies. Add a varying path, date or duration to the scrubber
(`Scrubber` in `tests/ltspice_recorder.py`). A file that differs for another
person on the same build comes from one of their settings; add its key to
`BEHAVIOUR_KEYS` (the waveform grid was one, *Plot settings* above).

### A new LTspice release

Each manifest names the executable it was recorded with, by digest, size and
version, and a recording changes only when it is made again. The opt-in tier
compares an installed build with the main recordings, but no test compares it
with the bridge recording. So when a new LTspice is released, install it on a
Windows machine and record both again:

```bash
uv run python scripts/record_ltspice_fixtures.py --check
uv run python scripts/record_ltspice_fixtures.py
uv run python scripts/record_ltspice_bridge.py
```

Read what `--check` prints before recording, as for a failure in the opt-in
tier. Run the bridge recorder last, because it passes the main recordings'
results files to LTspice's reader. Both recorders start LTspice on a separate
desktop, so neither takes the keyboard focus. A release with the same major
version, such as 26.2, replaces the files under `ltspice26/`; a new major
version adds a directory beside it. `git diff` then shows what the release
changed, and each change is a finding (*Tests that read the recordings*
above). Last, run the suite and the opt-in tier, whose
`TestSheetOpenInAWindow` drives the new build's own window and bridge.

### How LTspice draws text

Where LTspice draws a sheet's text is not in any file it writes, so the
evidence is its own drawing. `tests/fixtures/ltspice_screenshots/` holds
sheets that place text every way LTspice justifies it (each token at each of
the eight placements, a symbol's own text positions (its `WINDOW` lines),
comments and directives of one and several lines, net labels, and every text
size), and LTspice 26's and XVII's drawing of each (`ltspice26/`,
`ltspice17/`). Each sheet marks the point every text is placed by with a small
cross, and draws two larger crosses beyond its content. `res.asy` beside them
stands in for LTspice's resistor, with its pins and `WINDOW` lines; the sheets
are left out of the records below, since they are not circuits.

`test_ltspice_screenshots.py` reads each picture back. The two outer crosses
give the scale from sheet units to pixels, and any colour other than those of
the sheet, the wires and the symbols is text. It checks that the layout the
server's schematic renderer draws from (`lib/schematic_scene.py`) puts each
text on the same sides of its point as LTspice drew it, and as long and as
thick to a pixel or two. Both builds draw every case alike, in Tahoma Bold
requested by its line height, which scales with the size index by LTspice's
multiples (0.625x to 7x); the renderer uses Tahoma Bold's widths.

To capture again, open each sheet in each build with the window at
1600x1200, fit the drawing to the window (View > Zoom to Fit), and save only
the drawing area as PNG without scaling, because the reader needs the exact
colours. The fit leaves the outer crosses inside the picture. A sheet added
here needs both builds' pictures, and a case whose texts are closer than an
em apart cannot be read back. The `draw/part_text` recording (*Drawn sheets*
above) holds a symbol's own text at the eight placements to within 2 units,
with no capture by hand.

## Re-recording the suite's records

Several tests check the code against a committed JSON record of its answers on
every sheet in the suite, or of the tools' argument names. A difference is either a regression or an intended
change; for an intended change, re-record the file in the same commit, so
`git diff` shows what changed. Each record uses only the suite's own symbols,
so it is the same on every machine. To re-record one, run its test module with
its variable set to `1`, for example:

```bash
LTSPICE_MCP_RECORD_SHEET_FINDINGS=1 uv run pytest tests/test_sheet_findings_snapshot.py
```

|variable|test module|record|
|-|-|-|
|`LTSPICE_MCP_RECORD_SHEET_FINDINGS`|`tests/test_sheet_findings_snapshot.py`|`tests/fixtures/sheet_findings.json`: the findings `edit_schematic` and `verify_circuit` each report for every `.asc` under `tests/`|
|`LTSPICE_MCP_RECORD_ROUTE_PLANNER`|`tests/test_route_planner_record.py`|`tests/fixtures/route_planner_record.json`: the `wire_pins` route planner's results for a fixed set of proposals on every sheet|
|`LTSPICE_MCP_RECORD_LABELS_AND_MOVES`|`tests/test_label_and_move_record.py`|`tests/fixtures/label_and_move_record.json`: the `add_net_label` and `move_component` results for a fixed set of proposals on every sheet|
|`LTSPICE_MCP_RECORD_INSPECT_SHEETS`|`tests/test_inspect_sheet_record.py`|`tests/fixtures/inspect_sheet_record.json`: the `inspect(kind="net")` and `inspect(kind="components")` replies for every sheet|
|`LTSPICE_MCP_RECORD_PAGE_READERS`|`tests/test_page_readers_unchanged.py`|`tests/fixtures/page_readers_record.json`: the first reply and every page read from it with the page call of `verify_circuit`, `analyze_results`, `jobs(action="list")` and `jobs(action="runs")`, and a `run_experiments` receipt cut over its run rows|
|`LTSPICE_MCP_RECORD_FITTING_REPLIES`|`tests/test_replies_that_fit_are_unchanged.py`|`tests/fixtures/fitting_replies_record.json`: the replies that fit their target of `verify_circuit`, `analyze_results`, `jobs`, `run_experiments` and `inspect`|
|`LTSPICE_MCP_RECORD_BUILD_BENCHMARK`|`tests/test_build_benchmark.py`|`tests/fixtures/build_benchmark_record.json` and the built sheets (below)|
|`LTSPICE_MCP_RECORD_TOOL_ARGUMENTS`|`tests/test_argument_names_are_kept.py`|`tests/fixtures/tool_arguments.json`: every place a caller writes an argument name in each tool (`circuits[].path`, `ops[].dx`), and each place a tool retired a name with the one that replaced it. A place that stops taking its name, even one the tool still takes elsewhere, must be in the tool's `RENAMED_ARGUMENTS` entry, which refers a call sending the old name there, and named in the changelog; recording refuses one that is not|
|`LTSPICE_MCP_RECORD_OUTPUT_SCHEMAS`|`tests/test_output_schemas_are_kept.py`|`tests/fixtures/output_schemas.json`: every declared output schema (`@registry.tool` and `@declare_output_schema`), by handler, with only its `description` and `title` keywords left out, so a loosened schema shows as a diff|

`tests/fixtures/sheet_edit_record.json` holds, for every `edit_schematic` call
the suite makes, the committed sheet (read as records), the reply, and the
tests that made the call. `tests/sheet_edit_record.py`, a plugin loaded by
`tests/conftest.py`, compares each call with it and fails the test whose call
gets a different answer; its docstring describes how a call is keyed. A call
is keyed on the arguments it gives, so an input field added with a default
changes no key. A run of the whole suite fails, naming the entry and its
tests, when no call matches an entry although a test that made it passed, or
although none of its tests exists any more. It fails too, naming the test,
when a call of an unmarked test has no entry. A run of part of the suite
(`-k`, a file, a stop after a failure) only reports such entries and calls.
A file a test writes beside its sheet is keyed by its text, read as the
server reads a deck, so a file written in the platform's codec and line
breaks keys the same on every platform. To re-record it,
run the whole suite with
`LTSPICE_MCP_RECORD_SHEET_EDITS=1` with no LTspice library installed or
visible. A recording of part of the suite writes nothing, and so does a run
that finds a symbol in an LTspice library, because CI has no library and
would make different keys. Mark a test whose `edit_schematic` replies differ
on Windows and Linux with `@pytest.mark.edit_reply_per_platform(reason)`. Its
calls are then compared only with a recording made on the same platform
(`windows`, `wsl` or `posix`). A recording rewrites the entries of its own
platform and those of no platform, and keeps another platform's entries byte
for byte, removing one only when none of the tests it names is collected any
more. A marked call with no entry for this platform fails nothing; the run's
summary names its test, so a recording on that platform can add it. Mark a
test whose edits on one sheet race with `@pytest.mark.edit_reply_race`: each
of its calls is keyed by the sheet as it was at the test's first call on it,
and its entry lists every answer the recording saw, any one of which matches,
so marked tests that make the same edits in a fixed order give the recording
each outcome of the race.

Beside the record, every committed call (not a dry run, a refusal, a blank
build or a new sheet) is checked by its lines (`tests/sheet_edit_lines.py`):
the sheet's text before and after, each decoded with its own codec, may differ
only in the records the call reports (`reported`, whose docstring states which
records an op and its `results` entry name), and the codec, line ending and
byte order mark must stay the sheet's. A change outside them is named by one of
a closed list of kinds (`KINDS`), each saying what the editor does to the bytes.
`tests/fixtures/sheet_edit_lines.json` holds, under the record's key, each call
that shows such a change, with its kinds. A call with no entry must change only
its records, and a call may show fewer kinds than its entry but no other. A run
of the whole suite fails on an entry that holds a kind its call no longer
shows, judged as a stale record entry is; a kind no entry and no recorded sheet
holds fails `tests/test_sheet_edit_lines.py` until it leaves `KINDS`; and a
change no kind names fails the call's test, with the line that shows it, and is
never pinned. A line of a
record the reply does not report that the commit loses is content lost, which
no kind may cover: `CONTENT_LOST` in `tests/sheet_edit_lines.py` lists each call
of the suite that loses content today, with its test, the lines lost and what
should happen, and may only shrink. A loss it does not list fails the call's
test, and an entry whose call no longer loses exactly its lines fails until it
is removed; the run's summary lists these calls under their own heading. The
same `LTSPICE_MCP_RECORD_SHEET_EDITS=1` recording rewrites the file, keeping
another platform's entries and leaving out a change no kind names.
`tests/test_sheet_edit_lines.py` also writes each recorded sheet under
`tests/fixtures/ltspice_recorded/` back through `edit_schematic` with the
smallest edit that names one of its records, and pins for each whether it comes back
byte for byte, changed (with its kinds) or refused (with the code); the
changed and refused counts may only fall.

### The schematic build benchmark

`tests/test_build_benchmark.py` draws eleven reference netlists
(`tests/fixtures/build_benchmark/`) through `edit_schematic` with the scripted
builds in `tests/_benchmark_builds.py`, and `tests/_build_benchmark.py` scores
each build on equivalence with the netlist, on cost (calls, ops, refusals,
coordinates written, reply size) and on the drawing (each sheet rule's
findings, crossings, bends, wire length, pins reached only by a label). The
test checks the scores and the built sheets against the record.

`LTSPICE_MCP_RECORD_BUILD_BENCHMARK=1` writes the record and the sheets. The
sheets are stored under `tests/fixtures/ltspice_recorded/inputs/benchmark/` as
inputs of the LTspice recordings, so a changed sheet needs its export
re-recorded (`--only 'benchmark/*'`, *Recording again* above), and the four
records above that read every sheet under `tests/` gain or change entries for
it. To evaluate a new op, add a build that uses it to draw an existing
benchmark circuit, and compare its cost with the other builds in the record.

To print the record, or to score a sheet built outside the benchmark with the
same functions:

```bash
uv run python scripts/build_benchmark.py table
uv run python scripts/build_benchmark.py score SHEET.asc NETLIST.cir
```

## Timing small runs

The suite times nothing, so a slower run path shows only when it is measured.
`scripts/benchmark_small_runs.py` times, through the Python API, starting an
`Api` session, a 5-case `.op` sweep on ngspice, reading ten recorded raws and one
`edit_schematic` batch compared with a reference, and compares each with a
baseline taken on the same machine. A run that needs a simulator this machine
lacks is reported as skipped. It reports a slowdown and always exits 0:

```bash
uv run python scripts/benchmark_small_runs.py --record   # store the baseline
uv run python scripts/benchmark_small_runs.py            # compare with it
```

The baseline (`.benchmark_small_runs.json`) belongs to its machine and is not
committed.

## Conventions

- **Behavior-named test files.** Name a test file for the behavior it covers,
  never for a test campaign, date or version. Put a regression found in a test
  campaign in the existing module for its behavior, and note its origin in a
  docstring or comment instead of the filename.
- **Plain-language findings.** Shipped code, docstrings, commit messages and
  this doc describe a bug by its behavior in plain technical terms, with no
  internal severity codes, codenames or pass numbers.
- **Tables** use minimal separators (`|-|-|`); no box-drawing characters.
- **Installed simulators.** A test gives the same result whichever simulators
  the machine has. spicelib looks for them when it is imported, and
  `_no_installed_simulator` in `tests/conftest.py` hides the LTspice, QSPICE
  and Xyce it found from every test. A test that needs a build gives itself
  one: `launcher` in `tests/_ltspice_recorded.py` stands in for a recorded
  LTspice. A test that runs the installed program or reads its library carries
  the mark `installed_simulators`, and `tests/test_no_installed_simulator.py`
  fails for a test that looks for an installed build without it. ngspice is not
  hidden, because the tests that run it use the one on PATH and skip without
  it. A test whose runs are replaced with `fake_simulator` gets a stand-in
  ngspice.
- **A test that fails only on Windows** usually waits on a side effect or a
  fixed time instead of the value it reads; `tests/test_test_hygiene.py`
  checks part of that rule. To reproduce one on Linux, run it with
  `--jitter-seed=random`, which delays thread hand-offs and process starts and
  fires timers early, as Windows does (`tests/schedule_jitter.py`), and prints
  the seed it drew; the same seed usually fails again. No CI job or gate runs
  it.
- **Reading a job's stored record.** A tool call returns while writes of its
  job's record are still queued, and Windows refuses a read that meets one.
  Read the record with `await stored_record(state, job_id)`
  (`tests/conftest.py`), which awaits the session's work first;
  `tests/test_test_hygiene.py` fails any other read of the file that it does
  not list with a reason.
