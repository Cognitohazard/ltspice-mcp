---
name: tools
description: >
  Calling the tools directly: which call does what, a sweep in one call,
  notes per tool, progress and recovery on a job, RAW plots and log facts,
  the reference lookup, recipes the schema lists by name only, and the
  response budget.
---

# Using the tools

## Which call does what

Write the deck to a file and run it; recipes in `analyze` return the
numbers in the same response:
`run_experiments(circuits=[{"path": "<deck>.cir"}], analyze={"recipes": [{"key": "meas", "metric": "measurements"}]})`.
Follow a receipt with `jobs`, and measure a finished job with `analyze_results`.

| To … | Call |
|-|-|
| run a deck — once, swept, or perturbed | `run_experiments(circuits=[{"path": …}], variations=[…])` |
| follow, cancel, resume, or page a job's runs | `jobs(action="status"\|"wait"\|"cancel"\|"runs", job_id=…)`, `jobs(action="resume", job_id=…, resume_request_id=…)`, `jobs(action="list")` |
| measure a finished job | `analyze_results(sources=[{"job_id": …}], recipes=[…])` |
| read `.meas` results | recipe `{"metric": "measurements"}` |
| page RAW plots, trace descriptors, or printed log facts | `inspect(queries=[{"kind": "results", "path": …, "view": …}])` |
| a scalar, a trace, a chart | recipes `value`, `waveform`, `plot` |
| show a run in the user's own LTspice, when they ask to see it there | `plot_waveform(job_id=…, signals=[…], in_ltspice=true)` |
| let the user plot nets by clicking the sheet in LTspice | `plot_waveform(job_id=<job_id>, in_ltspice=true)` on a job that ran the sheet (guide section 'schematics') |
| put a run beside its sheet or netlist as its own results | `jobs(action="place_beside_sheet", job_id=…, case_id=…)` (guide section 'schematics') |
| device operating points (gm/gds/vth) | recipe `{"metric": "operating_point", "device": "M1"}` |
| AC corner, gain, slope, crossing, stability | recipes `bode_filter`, `bode_point`, `bode_slope`, `bode_crossing`, `stability`, `ac_structure` |
| transient stats, edges, timing, THD | recipes `signal_stats`, `edges`, `timing`, `periodic`, `transient_response`, `thd` |
| amplitude and phase at one frequency | recipe `tone` (guide section 'signals') |
| symbol geometry, a net, a component list, a model | `inspect(queries=[{"kind": "symbol", "name": ...}])`, `inspect(queries=[{"kind": "net", "path": ..., "at": ...}])`, `inspect(queries=[{"kind": "components", "path": ...}])`, `inspect(queries=[{"kind": "model", "mode": "search", "query": ...}])` |
| nested devices, scoped ports, effective parameters | `inspect(queries=[{"kind": "hierarchy", "path": ..., "simulator": ...}])` |
| find the recipe, op or check for a job, and its fields | `inspect(queries=[{"kind": "reference", "query": "phase margin"}])` |
| what the user has open in LTspice, and which sheet is in front | `inspect(queries=[{"kind": "open_in_ltspice"}])` |
| measure a run the user made in LTspice | `inspect(queries=[{"kind": "open_in_ltspice"}])` names the sheet in front; LTspice wrote `<sheet>.raw`: `analyze_results(sources=[{"path": "<sheet>.raw"}], recipes=[{"key": "meas", "metric": "measurements"}])` |
| keep or drop the user's unsaved LTspice changes, once they choose | `edit_schematic(path=<path>, expected_sha256=<sha256>, ops=[], open_window="save")` or `"discard"` (guide section 'schematics') |
| LTspice's own reference: shortcuts, menus, the waveform viewer, `.MEAS` | `inspect(queries=[{"kind": "simulator_docs"}])`, then again with `"name"` set to one of them |
| create or mutate an `.asc` | `edit_schematic(path=…, ops=[…])` |
| check a sheet against its netlist, or render it | `verify_circuit(path=<path>)` |
| open a sheet in the user's own LTspice, when they ask to see it there | `verify_circuit(path=…, in_ltspice=true)` |

## Watching a long run, and stopping it

A case has no time limit unless `execution.run_timeout_s` (or the server's
`[simulation] run_timeout`) sets one. While a job runs, each `jobs(action="status", job_id=<job_id>)` or
`jobs(action="wait", job_id=<job_id>)` receipt contains a `run_progress` observation for each running
case. It reports the points written and the last time or frequency reached,
which you can compare with the deck's own stop value. A case that has
finished is read at once, while its siblings still run; a read of one still
running is refused with `run_not_finished`, and `analyze_results` lists it in
`coverage.missing_cases` and counts it in `coverage.runs_running`, so a
statistic over the runs read is not the job's result until that count is
gone. A simulator writes in
buffered blocks, so compare readings a few minutes apart. If `points` has not
changed, the case is not advancing, and `jobs(action="cancel", job_id=...)` stops it. A
stopped case's raw is deleted unless the run set
`execution.keep_partial_raw: true`. With that set, its results stay readable
up to the point where the run stopped, and every read reports a `partial_raw`
observation.

A run that failed part way can leave the points it reached. Its failure says
how many and up to where, and names the call that reads them by the file's
path; no read by the job takes them.

A raw or log you read by its path is read even when the run that wrote it did
not end: the read then says `run_not_ended` (no `Total elapsed time` line in
the LTspice log, or a job case whose run was stopped or still runs),
`run_stopped_on_failure` (the simulator ended an analysis on the quoted line), or
`run_end_unknown` with the reason it cannot be told. A file of a job's case
that its job did not count as produced, whose run's end its files do not
settle, says `case_not_produced`. Each of these but `run_end_unknown` states
the last axis value the file holds, where the raw was read.

LTspice finishes a DC sweep with no point for a value it could not solve.
`sweep_values_missing` names those values when the read knows the deck (read by
`job_id`, or at the job's own path); for a copied file it gives how many. Every
other point of the sweep is a solved one.

A raw of a run that did not end is read up to the points its header declares; bytes held after them
are left unread, and `results_tail_not_read` gives how many, on every read, a
window or a choice of signals included. An LTspice raw that declares no point
and holds records (a stopped AC sweep) is refused with `raw_count_not_written`;
the refusal names the `analyze_results` call that says how its run ended. A text raw of
any simulator that declares no point and holds values is refused the same way,
and so is an ngspice raw whose first plot declares none and which holds points.
Read by path with no `dialect`, a binary raw that declares no point and holds
bytes is refused until `dialect` names its writer.

## Finding a recipe, op or check and its fields

`inspect(queries=[{"kind": "reference"}])` finds a recipe, schematic op, variation kind,
check or job action from plain words (`query="phase margin"`) and returns its
fields, types, defaults and units; with no `query` it lists them all. Use it
instead of guessing a name. Always use it when your tool schema has no
argument descriptions, as with the server's default
`[tools] listing = "compact"`, which leaves them out.

## Recovering a job

Submit with `execution={"simulator": "ngspice", "recoverable": true}` and save
the receipt's `control_token`, even if the job finishes immediately. Recovery
saves the job's validated inputs and the simulator's startup settings, so a
resumed case runs with the same inputs. It currently supports ngspice on Linux
and native Windows. On native Windows it also supports one LTspice
executable, the LTspice 26.0.2 build whose startup behavior was checked,
matched by the SHA-256 hash of its file. Any other LTspice executable, a later
version included, is refused (`recovery_startup_unsupported`).

### What a recoverable request refuses

A recoverable request is refused before submission, with an error code that
names the reason, when a deck reads an include in place at run time
(`allow_live_includes`, `recovery_live_dependency`), has a source that reads a
data file the server does not stage, such as an `sfile=` or `pwlfile=`, or
one named by an absolute path, which is read in place
(`recovery_external_reader`, `recovery_live_dependency`; a relative LTspice
`wavefile=` or PWL `file=` and an ngspice `filesource` `file=` are staged and
saved with the deck), has a `.control` block
(`recovery_control_unsupported`), loads an external module with `.load`,
`.osdi` and the like or has an `A` device (`recovery_external_module`), or
calls one of the random functions `rand`, `random`, `gauss`, `agauss`, `unif`,
`aunif`, `flat`, `sgauss`, `limit`, `mc`, `poisson`, `white`, `flicker`,
`trnoise` or `trrandom` (`recovery_random_unsupported`). A function the server
does not know is refused the same way. Every
card of every included library is checked, and a vendor library often fails a
check. One refusal names the constructs it found, up to twelve, each with its
file, line and card; fixing those and submitting again lists the rest. When a
case failed before the server could save its inputs, the refusal is
`recovery_input_unavailable`: submit the same request without `recoverable`
(and `simulator_seed`) to see each case's own cause. That runs the other cases
and uses the `request_id`: give the repaired recoverable request a new one. On
ngspice, `simulator_seed`, or a deck that fixes its own seed with
`.options seed=<positive integer>` (a `random` entry with `simulator_draws`
writes one), allows `agauss`, `gauss`, `aunif`, `unif` and `limit` (guide
section 'ngspice').

### Recovery on LTspice

For LTspice, use `execution={"simulator":"ltspice","recoverable":true}`.
Each case starts LTspice with its own copy of an LTspice settings file, so the
original is not changed. The file is `simulator.ltspice_ini` (environment
`LTSPICE_MCP_LTSPICE_INI`) when that is set, and `%APPDATA%/LTspice.ini`
otherwise. It must already hold the answers LTspice saves from its startup
prompts, which are an `[Options]` `UUID`, a `CaptureAnalytics` choice and a
`LastWebUpdateQuery` time no more than 15 days old. The server checks them at
submission, at resume and before each case starts. A missing value returns
`recovery_startup_unsupported`, and an older time `recovery_startup_stale`.
Resolve startup prompts in LTspice first, because the server does not answer
dialogs or write these values.

### Resuming: the lineage, retried cases and reused results

A resume creates a child job. The original job and its children form a
lineage, and its head is the newest of them, which a resume reply returns as
`head_job_id`. Only the head can be resumed; an older job returns
`recovery_stale_parent`. Once the head is terminal, recover it with
`jobs(action="resume", job_id=..., resume_request_id="retry-1", control_token=...)`.
Cases that failed with code `server_restarted` (the owning process exited, or
shut down while they ran) or `job_deadline` are retried by default; add
`retry_failed=true` for other failed cases or `retry_cancelled=true` for
explicit cancellation.
`case_ids` limits the retry to those of the eligible cases, and naming an
unknown or `produced` case returns `recovery_case_selection`. `wait_s`
defaults to zero and is held to the cap of `execution.wait_s`. The child
copies the parent's `produced` cases with their original `.raw` and `.log`
files instead of running them again. `completeness.reused` counts them, each
run's `attempt.execution_job_id` names the job that ran it, and
`attempt.reused` is true for a copied case.

The child has a new job id and token. Repeating the same resume request returns
that same child, and a repeat with a different selection or different retry
flags returns `idempotency_conflict`. If no case is eligible, the resume is a
no-op (`resumed=false`) and returns no child token. To retry only the analysis,
call `analyze_results`. Of the `jobs` replies, only `resume` returns a
`control_token`. To give the child an owner process of its own, so it outlives
the process that resumed it, see guide section 'python'.

## A sweep in one call

Put the scalar in the deck as a `.meas`, sweep with an `assign` variation, and
attach the recipe that reads it back:

```spice
.param ILOAD=1m
.meas tran vout_dc AVG V(out) FROM 4m TO 5m
```

```json
{"request_id": "ldo-load-1", "circuits": [{"path": "ldo.cir"}],
 "variations": [{"kind": "assign", "assign": {"ILOAD": ["1m", "10m", "100m"]}}],
 "analyze": {"recipes": [{"key": "v", "metric": "measurements", "names": ["vout_dc"]}],
             "group_by": ["ILOAD"]}}
```

The simulator computes the scalar and the `measurements` recipe reads it back
from the log, parsed and with SI units. Each case's row contains it as
`value.measured.vout_dc`. A null there is named by why:
`value.failed_measurements` if LTspice printed the `.meas` failed, and
`value.unreadable` if it printed something other than a finite number, which
its reason quotes (`infdB`). A stepped run's row gives each name's
statistics in `value.stats`: `failure_count` counts only the steps LTspice
printed failed, and `no_number` counts each other step with no number under
its reason, so a `not_established` count there makes `failure_count` a lower
bound. On ngspice, measure the trace with a
recipe instead (guide section 'ngspice'). An `assign` target must exist in the
deck. If the deck restricts what it saves, `.save` every signal a `.meas` uses;
lint blocks a mismatch. A case that produced nothing is counted in
`completeness`, and `outcome` is `"partial"`.

A case whose deck has `.step` is one run with several steps: its run row's
`steps` gives how many and which parameters step (`{count, parameters}`), and
says why where its raw and log did not establish them.

### A sweep's cases in one chart

`plot_waveform` with `runs` beside `job_id`, as an `analyze_results` source
takes it (`"all"`, `[0, 2]`, `{case_ids: [...]}`), draws those cases in one
chart. Each trace is labelled by the assignments that differ among the cases
and by its step, each trace summary names its `case_id`, and
`cases_not_drawn` names each case it left out and why. Cases of different
analyses go in separate calls, and `in_ltspice` takes one case.

### Before and after in one chart

`plot_waveform` with `sources=[{"job_id": <before>, "label": "before"},
{"job_id": <after>, "label": "after"}]` draws both runs in one chart: each
case keeps its colour in both, the first is drawn dashed and faded under the
second, and the legend pairs them by what they assign. Name the reference
first, and give each a short `label`; the chart never draws a job id.
`points_unpaired` names each point that has no partner, and `marks` reads
both. Two sources at most: for more, draw two at a time, or read the numbers
in one `analyze_results` call with the same `sources`.

## Notes per tool

- `run_experiments`: a reused `request_id` returns `idempotency_conflict` when
  the arguments differ, a deck has changed since the job ran, or the simulator
  is now a different build; submit under a new id to run again. For changed
  arguments, the refusal names the job created under that id, which `jobs`
  reads by its `job_id`. A `skipped` case means lint blocked its deck. Fix the
  deck, or drop that one rule with `suppress` (the `rule_id` of any reply's
  finding; an unknown id is refused) rather than setting `lint: "warn"`.
  `circuit_checks` lists the run's own checks; they never block, and
  `suppress` drops them too.
- `jobs`: `{"action": "status", "request_id": "ldo-load-1"}` finds a job whose
  id you lost. A `wait` that returns `timed_out` ended only the wait; the job
  is still running. A receipt's `status` describes the job (`completed`,
  `completed_with_failures`, `failed`, ...): `cancelled` when a caller
  cancelled it, `interrupted` when the process running it stopped (a crash, a
  server shutdown or a closed `Api`) before its runs finished. Each run row's
  `status` describes its case (`produced` when it ran; `failed`, `cancelled`
  or `skipped` when it did not). A row's `diagnostics` is what the simulator
  said about that run, one entry per `code` and `channel` with the first line as written: a
  `produced` run can still carry `unknown_model_parameter`, whose numbers come
  from a model missing that parameter. Lines the server does not recognise
  are counted under `unclassified`; read the row's `log` for the rest.
  `diagnostics_coverage` says when the reading was not the run's own
  simulator and build.
- `analyze_results`: the default reply contains `results`, `coverage`,
  `observations` and `failures`; ask for more under `include` (`fields`,
  `per_run`, `outliers`, `signals_available`). Each failure row is one reason.
  A reason that affected several runs has `count` and `wheres` (the first 10
  places). `group_by` is a top-level argument, never inside a recipe. Results
  of the `operating_point` recipe are in `device_op_points`, keyed by the
  simulator's literal names (`@m1[gm]`); a device inside a subcircuit is
  found by its path (`"device": "x1.m1"`, guide section 'operating-points').
  For a staircase signal (DAC steps, line reflections), read each level with a
  `value` recipe on its plateau, or take the whole table with a `waveform`
  recipe at `"format": "csv"`; the inline waveform's bucket statistics blur
  the levels. An inline waveform's value holds the axis once, as `x`, and one
  `y` per signal in `series`. Runs with no number for a reduced or spec'd
  field (a failed `.meas`) are counted in `no_value_count`, and a spec stays
  `indeterminate` while there are any, unless you set `allow_incomplete`.
- `inspect` reads decks, schematics, libraries and result facts:
  `{"queries": [{"kind": "components", "path": "ldo.cir", "detail": "full"}]}`.
- `edit_schematic` edits one `.asc` in a transaction. Changing a sheet that
  exists requires `expected_sha256`, the `sha256` that `inspect` or a dry run
  reports; if the file has changed since, the edit returns `revision_conflict`
  and writes nothing.
- `verify_circuit` checks a schematic against a netlist with
  `{"path": "amp.asc", "compare": {"reference": "golden.net"}}`.
- Charts: `plot_waveform` draws an interactive chart (`attach_plot` adds a PNG
  you can look at); the `plot` recipe writes a static chart file.

### Whether a run starts a circuit

`verify_circuit(path=<path>, checks=["preflight"])` says whether a run with no
`execution` starts the circuit, before you run it: it stages the includes,
libraries and data files and lints the deck as that run does, and reports each
error that would stop it at the file you wrote.

### Grouping by a .step axis

A `group_by` name that is a `.step` axis reads every step of each source that
steps it, one group per value, unless `step` names one; the
`steps_read_for_group_by` observation says so. A name that a source the recipe
reads does not hold fails that recipe with `group_by_unknown`, which lists what
each source holds: give the recipe only the sources that hold it (`sources`).

### Charts

Give `title` only to name what the chart shows; never put a job or case id in
it. To show margins or a step response on the chart, pass the recipe in
`marks`: `{"key": "pm", "metric": "stability", "signal": "V(loop)"}` marks each
crossover, phase margin and gain margin, and a `transient_response` recipe the
dip, band and settling time. The values are those `analyze_results` returns, in the reply's
`marks`; `marks_not_drawn` names what had no value to draw. Leave `palette` at
`auto` unless the user asks for colours.

### A load step or another disturbance

A load step, a line step or any other disturbance is one `transient_response`
call. "How deep is the dip, and when is the output within 1 % of its final
value": `{"key": "dip", "metric": "transient_response", "signal": "V(out)",
"mode": "disturbance", "input": "I(Iload)", "band_pct": 1, "band_of":
"final_value"}` gives `deviation` (V) and `settling_time` (s after the event);
when the dip stays within that band, it gives no times and says
`deviation_inside_band`, so narrow the band with `band` (V). `input` names the
trace of the source that steps (the load current, or a sense source in series
with it on ngspice); the server takes the event from its first edge in the
window, the time it has moved 1 % of the edge's swing beyond the input's
ripple, and ends the reading where its next edge starts (`next_event_time`).
An edge counts when its swing is at least half the largest edge's, so ripple
is not one. `event_time` gives the event's time instead. The level before is
read from before the event, so leave the window's start before it, or leave
out the window. `recovery_time` is the return to within the band of that
level, which a regulator with load regulation may never make. A band in
percent is per run; pass `band` in volts to compare runs. `quality` names a
time left out and why (include `fields: ["value"]` to see it in each row);
`level_before_not_settled` says the signal was still moving before the event,
and `no_deviation` that it did not move after it. In `step` mode, `input` or
`event_time` counts the settling time from the event instead of from the
window start.

## Reading RAW plots and logs

A RAW artifact can contain several plots. `plot_index` selects one by its
zero-based position in the file; omit it to read the first plot. It is
separate from the case (`case_id` or `run_index`) and from `step`, which
selects a step inside the plot. When supplied, it must be a nonnegative
integer. Page through the file's plots with
`inspect(queries=[{"kind": "results", "path": "run.raw", "view": "plots"}])`.
Use `view:"signals"` to list the selected plot's traces with their declared
type and unit. In a plot with a sampled axis, the first quantity is that axis
(time, frequency or the swept value). `view:"table"` reads a plot without
one, such as an `.op` or `.tf` result, and returns `no_table` for a plot that
has one. Its rows are every value of every quantity, the first included;
complex values are `{real, imag}`, and each row's `unit` is the one
`view:"signals"` lists for its quantity. A read by job takes `job_id` plus
`run_index` or `case_id` instead of `path`.

Each `analyze_results` source, `plot_waveform` and `run_experiments.analyze`
take the same `plot_index` and `dialect`. `dialect` is null or `ltspice`,
`ngspice`, `qspice`, `xyce`, and names the simulator that wrote the RAW. Leave
it null unless a read fails because the file's header does not name its
simulator; a `dialect` that contradicts the job's simulator or the header is
refused. Step parameters are read at the same time as the RAW, from the RAW
itself or the `.log` beside it, and are not read again later. Guide section
'python' covers Python arrays and tables.

### Reading a log without a RAW

To read a log that has no RAW, use the `measurements` recipe:

```json
{"sources": [{"path": "result.log", "label": "imported"}],
 "recipes": [{"metric": "measurements", "key": "meas"}]}
```

The recipe reads every measurement in the log in one pass. Without `step`,
`all_steps` or a `group_by` that names a `.step` axis, a source's one row gives
each measurement's statistics over every step and names no plot or step. With
`all_steps`, or such a `group_by`, the recipe returns one row
per step, and with `step` the row of the step that has the value, each
with that step's `step_values`. Row n of a stepped `.meas` table belongs to
the step on the log's n-th `.step` line, and a log whose `.step` lines do not
number its rows (LTspice writes none for a stepped `.op`) is refused. In a
request that also has RAW recipes, a missing or malformed RAW fails only those
recipes, and the `measurements` recipe still returns its values. A `path` names
the file it reads, here, in `inspect`'s log views and in `api.measurements`: a
`.log` or `.fail` is read alone, without looking for a RAW beside it, and any
other file is read as a RAW with the `.log` of its run, so name the RAW to read
both from imported files. A log kept under another suffix needs a copy that ends
in `.log`.

For pages of log values as printed, use
`inspect(queries=[{"kind": "results", "path": "result.log", "view": "measurements"}])`
for each measurement's values with its `range_from` and `range_to` (a
`FROM`/`TO` window) or its `at` point, or `view:"native_tables"` for the value
blocks printed in the log, as `name = value` entries and `Index frequency`
table rows. Omit `plot_index` on log views. Each native row includes its
block's first and last line numbers (`line_start`, `line_end`), the reason
the block ended (`closed_by`) and its printed title; complex values are given
as `real` and `imag`, a unit the log does not print is left out, and rows are not
assigned to a plot or step. A log that reads without error does not show that
the simulation finished. A read by `job_id` works once all the job's runs have
finished, and only on a case that is `produced` or kept a partial raw
(`execution.keep_partial_raw`).

### When a page cursor or a first read stops working

A page cursor reads its stored answer until the answer expires
(`result_set_ttl_hours`, 24 hours by default); after that, send the request
again. A page reads no source again: when the RAW, its `.log` or the
simulator's console log (`.exe.log`) changed since, the page says so in
`source_changed`, and a new read gives the current answer.

`analyze_results` reads every source before it evaluates any recipe. If that
first read runs out of time, the call returns `analysis_deadline` with no
`result_set_id` or cursor; retry the original request with fewer sources or a
larger configured analysis time budget. A retry reads the sources again,
because the timeout is not recorded against them. After the first read, every
recipe is evaluated in the call, each with that time budget of its own; one
that runs out of it fails alone, with `analysis_deadline`.

## Recipes the schema lists by name only

Three recipes appear in the tool schema by name only, so their arguments are
listed here. Every other recipe field (`key`, `sources`, `reduce`, `field`,
`spec`) applies to them unchanged. As with any multi-field recipe, `spec` on
`periodic` or `return_loss` needs `field`, and a `reduce` without `field`
reduces every field.

- `periodic` — `{"metric": "periodic", "signal": …}` plus an optional
  `window` `{start, end}`; returns `period`, `frequency`, `duty_cycle`
  (reducible) from a settled repetitive `.tran` signal.
- `noise_integral` — `{"metric": "noise_integral"}` with optional `signal`,
  `from_hz`, `to_hz`; returns the integrated RMS noise of a `.noise` run over
  that band.
- `return_loss` — `{"metric": "return_loss", "signal": "V(in)/I(Rs)"}` with
  optional `z0` (default 50); returns `return_loss_db`, `vswr`,
  `reflection_coefficient` vs frequency (reducible) from an `.AC` impedance
  trace.

## The response budget

`run_experiments`, `jobs`, `analyze_results` and `inspect` take a `budget` in
estimated tokens (compact characters / 4, minimum 500). It is the reply's
target. If you omit it, the server's default (`[analysis] default_budget`,
4000 tokens) is the target. With the config value set to `0` and no `budget`
there is no target: a reply is sent whole, except that a reply about a job
holds at most 50 run rows, an `analyze_results` reply at most a `per_run`
page's `limit` (50 by default) and 100 entries of each other list it can cut,
and an `inspect` entry at most a results view's `limit` (100 at most), 500
coordinates of a sheet net and 100 entries of each other list.
The Python API returns every row.

`run_experiments` and `jobs` cut a reply over its target by run rows, whole
rows from the end, keeping at least one. The reply's `cut` names what it left
out (`"/runs/items": {total, returned, next}`), and its hint gives the page
call, `inspect(queries=[{"kind": "page", "cursor": <the cut entry's next>}])`,
which reads the rest from the job's record. A page read later shows the
job as it stands then, with its `status` and `progress`. `jobs(action="list")`
is cut by circuit groups the same way, and the page call reads on.
A row is sent whole or not at all. A field every row of the job holds with
one value (`simulator_version`, `diagnostics`, `failed_measurements` and the
other measurement fields) is stated once, under `runs.every_row`, and left out
of each row; read a row with `runs.every_row` beside it. The Python API's
automatic mode, `jobs(action="runs", job_id=<job_id>)` and the page call send whole rows.
For the rows left out, `runs_not_shown` names, except a kind
`runs.every_row` states, per kind (`diagnostics.<code>`, `failed_measurements`,
`measurements_not_established`, `measurements_not_printed`, a coverage that
says something was not read, `status.failed`), how many runs carry it, and up
to 3 of those runs, each with a cursor that reads its row. It stays within a
few hundred tokens, and the rows are sized against what it leaves. `failures`, `observations`,
`warnings`, `completeness`, `progress`, the rows sent and `runs_not_shown` are
never cut: a target too small for them still returns them in full, with one
`budget_not_met` observation saying the reply is over its target.

### A cut analysis

`analyze_results` evaluates every recipe you ask for in one call and cuts a
reply over its target by its lists: each recipe's rows (`values` or
`per_run.items`), `groups`, `spec.fail_cases` and `outliers`,
`coverage.missing_cases`, `signals_available` and `source_hashes`, whole
entries from the end, at least one kept. `source_hashes` gives up entries
first, before any row of the answer. `reduced` and the counts of `spec`
are never cut, and nothing you asked to include is dropped. `cut` names each
list with its `next`; the page call reads the rest, sliced from the stored
answer: nothing is evaluated again, so a page shows the rows as computed even
if a source changed since. A page says `source_changed` when a source given by
`path` changed since, with the call that gives the current answer, and
`source_not_checked` when that could not be checked (the file is gone, its
metadata could not be read, or the answer was stored without stamps). A page holds only its list (`page_of`); read
each other list from the first reply's `cut`. A cursor lasts as long as the stored answer
(`result_set_ttl_hours`, 24 hours by default); after that, send the request
again. `rows_not_shown` names, per recipe, the rows left out that carry a fact
(`failed_measurements`, `unreadable`, `diagnostics.<code>`, ...), up to 3 of
them with a cursor that starts at each. A receipt's attached analysis is cut
the same way, beside the run rows, and read on with the page call.

### A cut inspect answer

`inspect` answers each query whole and cuts the batch over its target
together, whole entries from the end of each list. Each cut entry carries
`cut`, `stored_answer` and a `data.hint` that gives, for each list cut, what
it sent and the page call that reads the rest, then the argument that
asks for less (`prefix`, `detail="list"`, `filter`, `name`, ...).
`entries_not_shown` names the problems in the rows left out (a missing
symbol, a repeated parameter, a failed measurement), each with a cursor to its
row. A page is sliced from the stored answer; it says `source_changed`
when the file or open window it read changed since, and `source_not_checked`
when that could not be checked. A guide section or a symbol at every rotation
is never cut: ask for one `heading` or one `rotation`.

An inline `waveform` too long for the reply is drawn again at fewer points
first, each bucket keeping its minimum and maximum, never below 32 points:
its `cut` entry at `.../value/x` gives the points the answer holds and those
sent, with no cursor, and the recipe's `warnings` say so and name the
`budget` at which the reply sends every point; `"format": "csv"` writes every
sample to a file.

### Notes sent once per session

A note that describes the job or your request (each observation of a job, a
`circuit_checks.not_checked` entry, a failure's `hint`, the request's `lint`
and `source`, the route to the `measurements` recipe) is sent in full once per
session. After that it comes back as its code with `said_before` (on a
failure, `hint_said_before`) in place of its text, and the hint names
`jobs(action="status", job_id=<job_id>)`, which always sends every note in full, as
does repeating a `run_experiments` call with the same `request_id`.
A lint or sheet rule's advice, the same for every finding of the rule, is
said in the hint as `<rule id>: <advice>`, once per session in the same way;
`inspect(queries=[{"kind": "reference", "query": "<rule id>"}])` gives it
again.
