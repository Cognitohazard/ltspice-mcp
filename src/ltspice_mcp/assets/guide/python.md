---
name: python
description: >
  Working in Python, through run_code or your own script: where `api` comes
  from, the six operations as methods, running and waiting on jobs, raw
  traces and log facts, the analysis primitives, errors, detached and resumed
  jobs, and more than one build of a simulator.
---

# Working in Python

`api` provides the six tool operations as methods. They run the same code
as the tools and read and write the same job records and result files. The
core has an example that reads a sweep back in one loop.

## Where `api` comes from

**`run_code`** (when the server serves it) runs a snippet in a warm worker, a
process the server starts once and keeps for the session, with `api` already
open on the server's working directory. The snippet also has
`np`, `load_raw`, `measurements`, `reference`, `window_and_clean`,
`compute_signal_stats` and `time_weighted_quantiles` in scope. `np` is
NumPy 2, which removed or deprecates some NumPy 1 names: write `np.trapezoid` (or
`compute_signal_stats`) for `np.trapz`, `np.ptp(a)` for `a.ptp()` and
`np.isin` for `np.in1d`. `print()` output and the repr of a trailing expression are returned, so print the result
you need, such as the crossing or the worst corner, rather than the whole
table. A name a snippet sets stays for the next snippet until the worker is
reset or replaced; the reply then lists the names lost (`names_lost`), so
keep what must outlive that on disk, in a file or in a job you can find again
by its `request_id`. When a module of yours changes on disk, all your
modules are read again before the next snippet (`modules_reread`), so their
module-level state starts again and their import time counts against
`timeout_s`. A name bound to a module, or to a callable a module holds (a
function, a class, a decorated function, a `functools.partial`), then holds
what the new module holds at the same place, and is unbound and listed in
`names_unbound` when the new module holds nothing there. Any other object
made earlier, such as a constant taken with `from m import X` or a function
a factory made, keeps its old value, so make it or import it again. A name
whose module no longer imports is unbound, and `modules_not_reread` gives
the error. A
snippet is bounded by `timeout_s` (60 s by default, held to the cap the
`run_code` tool states), and one runs at a time. Every blocking wait in it
(`run_experiments` with `wait=True`, `api.wait`, `api.jobs(action="wait")`)
ends just before `timeout_s` and raises `ApiInterrupted` naming its job. The
job keeps running, so read it with `api.wait(job_id)` in a later snippet, or
submit a long run with `wait=False` from the start. A resume's `wait_s` is cut
to the time left instead, and the receipt says so in `warnings`. A refusal of
an `api` call answers with its `code` in `error`, its recovery step as the
reply's `hint`, and the traceback's frames outside the package. A snippet that holds more memory
than `[tools] run_code_memory_mb` (default half the machine's) is stopped
with its worker and answers a `MemoryLimit` error, so work on one step's
traces or a window of samples at a time. The snippet
runs with the server process's own file and process authority. A sandbox
(`[security] allowed_paths`) applies only to the paths passed to `api` calls
and does not restrict the snippet's own code.

**Your own Python:**

```python
from ltspice_mcp.api import Api

with Api(working_dir=".") as api:
    print(api.reference())
```

Create one `Api` per process, and not inside a process that serves the MCP
server.
Relative paths resolve against `working_dir`, or against the first allowed
directory when `allowed_paths` leaves `working_dir` out. Closing it, or exiting the
process, stops the jobs it submitted without `detach=True`, which then read
`interrupted`.

## The six operations

`api.run_experiments`, `api.jobs`, `api.analyze_results`, `api.inspect`,
`api.edit_schematic` and `api.verify_circuit` take the tool's arguments as
keywords, nested ones as plain dicts and lists, and return the reply as a dict.

`api.reference()` lists them. `api.reference("analyze_results")` prints one
operation's whole argument tree, with every field's type, default and allowed
values, a worked example, and under `result` the top-level fields of each
form of its reply; `help(api.analyze_results)` prints the same.
Read it before guessing an argument. From a shell,
`python -m ltspice_mcp.api reference analyze_results` prints it without
starting a session.

## Running and waiting

- `run_experiments` waits until the job is terminal and returns the whole
  receipt, with `outcome` (`"complete"`, `"partial"` or `"failed"`),
  `completeness` (declared, produced, failed, cancelled, skipped, reused), one
  row per case under `runs["items"]` (`case_id`, `assignments` when a
  variation set something, and the case's `status`), `failures` and
  `observations` when there are any, and the `analysis` block when you
  attached `analyze`. A result leaves out a field that says nothing, as a
  reply does, and reading a left-out field gives its empty value (`[]`, `{}`,
  `False` or `None`), so `row["assignments"]` is `{}` for an unswept run; `in`
  still tells whether the reply carried it, and a misspelt key or a left-out
  field the tool always keeps raises `KeyError`. A `jobs` result answers
  only its own action's fields; another action's field raises `KeyError`
  naming the fields it has. A row's status describes its case. A case that ran is
  `"produced"` while the job is `"completed"`, so select rows on `"produced"`.
- `wait=False` returns the receipt at once; `api.wait(job_id, wait_s=None)`
  blocks until the job is terminal, or at most `wait_s` seconds. Running out
  returns the current snapshot with `timed_out: true`; the job keeps running.
- Ctrl-C during a wait raises `ApiInterrupted` with the receipt and job id;
  the job keeps running.
- A job belongs to the `Api` that submitted it and stops when that `Api`
  closes or its process exits. In `run_code` that process is the worker, so a
  worker restart interrupts the jobs it owned. `api.run_experiments(wait=False, detach=True)`
  hands the job to an owner process of its own, so it outlives yours;
  `api.wait(job_id)` or `jobs(action="wait", job_id=<job_id>)` reads it from anywhere.
- To open a sheet's run in LTspice, pass
  `execution={"results_beside_sheet": True}`: the results are copied beside
  the `.asc`, or a netlist, under its name as the runs finish, instead of copying them with
  the shell. For a case of a sweep, `api.jobs(action="place_beside_sheet",
  job_id=..., case_id=...)` copies that one. Guide section 'schematics' has
  the details.

### Recovering a job from Python

For recovery, submit with `execution={"simulator": "ngspice", "recoverable": True}`
and keep the original receipt's `control_token`. Once the job is terminal, use
`api.jobs(action="resume", job_id=parent_id, resume_request_id="retry-1",
control_token=parent_token)`. Save the child's token too, including when it
finishes immediately. Guide section 'tools' describes selection, retry flags,
reused successes and no-op receipts, and recovery on LTspice, which needs
native Windows, one checked LTspice build and its `ltspice_ini` setting.
Guide section 'ngspice' covers `simulator_seed` and a deck's own
`.options seed`, either of which makes a deck's random functions repeatable on
ngspice.

`api.jobs(detach=True, action="resume", job_id=..., resume_request_id=...)` gives the child its own supervising
process. Detach applies only to resume and cannot be combined with
`raw_page=True`. As with any resume, pass the parent's `control_token` unless
this `Api` submitted or resumed the parent; a new `Api` opened after `close()`
needs it too. The token is checked before the
owner process starts. The resume's `wait_s` is honored, defaults to zero and
is held to `limits.dwell.run_experiments_wait_max_s` in
`inspect(queries=[{"kind": "capabilities"}])`. For a full wait, call `api.wait` on the child
receipt's job id.

## Reading results

```python
# job_id from the receipt, case_id from one of its run rows
r = api.load_raw(job_id=job_id, case_id=case_id)  # or api.load_raw("run.raw")
r.source  # the .raw file read
r.signals  # trace names
r.steps  # one entry per .step iteration
t = r.axis(step=0)  # time or frequency
v = r.trace("V(out)", step=0)  # numpy array, complex on an .AC run
vop = r.value("V(out)", step=0)  # one number, from an operating point (.op)
meas = api.measurements(job_id=job_id, case_id=case_id)  # parsed .meas values
ops = api.device_op_points(job_id=job_id, case_id=case_id)  # ops["m1"]["gm"], .op log, 3 digits
d = r.compare(api.load_raw("archived.raw"))  # d["signals"]["V(out)"]["max_abs"], per signal
```

Arrays are copies, so you can modify them. Trace math across steps and its
statistics are in guide section 'signals'. `api.analyze_results(...)` returns
every row of every recipe; pass `include={"per_run": True}` for the per-run
rows. Variation values are SPICE literals (`"5p"`), and `parse_spice_value`
parses one.

### Comparing two runs

`r.compare(other, signals=None, step=0, other_step=None)` measures how far
another run's traces are from these. For each signal it reports the largest
difference, that difference as a share of this run's peak, and where it
occurs, and it lists the signals that only one run has. Signals are paired by
name, ignoring case, and by their path inside subcircuits, so an LTspice 26
run can be compared with an XVII run. Steps are paired by their parameters,
each value matched as a `step` selector matches it; when the other run has no
step with this one's, the refusal lists the steps it has.
The other run is read at this run's points over the span both cover,
interpolated where its axis differs (as in a compressed LTspice raw, guide
section 'ltspice'). You choose the tolerance.

### Reading part of a large file

A file too large to read whole (one read keeps 512 MiB of numbers) can still
be read for the signals you need: `api.load_raw(..., signals=["V(out)",
"I(R1)"])` keeps only those traces, the axis and any step parameters. A node
pair `V(a,b)` keeps both nodes. Its `observations` say which signals were
chosen. A run with too many points for one read is read a stretch of the
axis at a time: `api.load_raw(..., window=("1m", "2m"))` keeps the points from
1 ms to 2 ms of each step, with or without `signals`. Decoding holds at most
1 GiB of numbers, whatever a read keeps: LTspice stores a run a point at a
time, which is decoded whole, and a file in its Fast Access layout is decoded
for the traces kept, each along its whole axis. For a larger file, convert it
with `LTspice -FastAccess <file>.raw` and choose signals.

### Choosing a plot, and plots with no axis

`api.load_raw(..., plot_index=1, dialect=None)` selects a plot by its
zero-based position in the file, separately from the case (or run) and the
step. `plot_index` defaults to zero and takes a nonnegative integer. `dialect`
is `None` or `ltspice`, `ngspice`, `qspice`, `xyce`, and names the simulator
that wrote the file; leave it `None` unless a read fails because the file's
header does not name its simulator. A `dialect` that contradicts the job's
simulator or the header is refused. `r.plots` returns the file's plots as a
list of plain dicts, and `r.descriptor` and `r.plot_index` describe the
selected one. The descriptor contains the analysis type, axis and physical
units. In a plot with a sampled axis, the first quantity is that axis (time,
frequency or the swept value). `r.table(step=0)` reads a plot without one,
such as an `.op` or `.tf` result. It returns every value of every quantity,
the first included, with complex values as real and imaginary components.
`r.axis()` raises on such a plot, and `r.table()` on a plot that has an axis.
Step parameters (`r.steps`) are read at the same time as the traces, from the
RAW itself or the `.log` beside it. LTspice writes a step parameter's name in
lower case, so a name is found whatever its case: `r.steps[0]["RD"]` reads
`rd`, as `step={axis:'RD', ...}` and `group_by` do.

### Reading a log without a RAW file

For a log without a RAW file:

```python
meas = api.measurements("result.log")  # path XOR job_id
facts = api.inspect(
    queries=[
        {
            "kind": "results",
            "path": "result.log",
            "view": "native_tables",
        }
    ]
)
measured = api.analyze_results(
    sources=[{"path": "result.log", "label": "imported"}],
    recipes=[{"metric": "measurements", "key": "meas"}],
)
```

The `measurements` inspect view returns each measurement's values with its
`range_from` and `range_to` (a `FROM`/`TO` window) or its `at` point, and
`native_tables` returns the value blocks printed in the log, as `name = value`
entries and `Index frequency` table rows. Both return plain dicts and lists
for your code to arrange or export. A unit the log does not print is `None`,
and rows are not assigned to a plot or step. Omit `plot_index` on log views.
The `measurements` recipe reads the whole log. It gives statistics over every
step, or with `step` or `all_steps` each step's row with its `step_values`
(guide section 'tools'). A `path` that ends in `.log` or `.fail` is read alone,
without looking for a RAW beside it, and any other is a RAW read with its run's
`.log`, in a source, in these views and in `api.measurements`. In a request that also has RAW recipes, a malformed
RAW fails only those recipes. Guide section 'tools' covers what a page says when a file changed
since its answer was computed, and a timeout while `analyze_results` first reads its sources.

### Keeping one run's numbers in a file

To keep one run's numbers for later, write them to a file you choose, in a
layout you decide. Each read takes one line:

```python
import json
import numpy as np

op = api.load_raw(job_id=op_job, case_id=case_id)  # an .op run
ac = api.load_raw(job_id=ac_job, case_id=case_id)  # an .ac run
h = ac.trace("V(out)")  # complex; JSON takes it as magnitude and phase
row = {
    "case_id": case_id,
    "op": {name: op.value(name) for name in ("V(out)", "I(R1)")},
    "devices": api.device_op_points(job_id=op_job, case_id=case_id),
    "ac": {
        "f": ac.axis().tolist(),
        "db": (20 * np.log10(np.abs(h))).tolist(),
        "deg": np.degrees(np.unwrap(np.angle(h))).tolist(),
    },
}
with open("results.jsonl", "a", encoding="utf-8") as out:
    out.write(json.dumps(row) + "\n")
```

A stepped run stores one value per step. Read each with `step=k`, and keep the
step's parameters, `op.steps[k]`, beside it. A stepped `.ac` at one frequency
is stored the same way, one point per step with no frequency axis, so
`value(name, step=k)` reads it too.

## Analysis primitives

Import these from `ltspice_mcp.api`. They take arrays and return dicts.

- Transient: `window_and_clean`, `compute_signal_stats`,
  `time_weighted_quantiles`, `analyze_edge`, `analyze_pulse_response`,
  `analyze_disturbance_response`, `analyze_timing_between`,
  `analyze_periodic`, `analyze_thd`, `analyze_tone`,
  `compute_measurement_stats`. Over the table `api.measurements()` returns,
  give it `{name: result_numbers(entry)}` and `reasons={name:
  no_number_reasons(table, name)}`, as the `measurements` recipe does; a
  null given no reason is counted as `reason_not_given`, not as a failure.
  `analyze_pulse_response` and `analyze_disturbance_response` take
  `event_time` (s) and a band (`band` in signal units, or `band_pct` of
  `band_of`) and count their times from the event; the recipe finds the event
  from its `input` first (guide section 'tools').
- AC: `prepare_ac_arrays`, `gain_at_frequencies`, `detect_crossings`,
  `find_crossings_any_quantity`, `compute_filter_metrics`,
  `compute_stability_metrics`, `compute_roll_off`, `compute_resonances`,
  `compute_return_loss`, `integrate_noise`, `classify_filter`,
  `analyze_ac_structure`, `unwrap_phase_safe`, `log_interp`,
  `log_interp_complex`.

## Errors

- A refused call raises `ApiCallError`, the call the tool would answer with
  `isError`. `str(exc)` is the message, `.code` the reason, `.hint` the step
  that fixes it (None when the message says it; it also prints under the
  traceback) and `.payload` the full reply the tool would send. `.job_id`,
  `.control_token` and `.commit_state` (whether a submission was recorded)
  hold what you need to find or retry the job. The server's own error, such
  as a refused path, is its `__cause__`.
- `ApiValidationError` (an `ApiCallError` and a `ValueError`): the arguments
  did not validate; `.code` is `invalid_arguments`.
- `ApiInternalError` (an `ApiCallError`): a fault of the server, code
  `internal_error`; the fault is its `__cause__`.
- A per-item failure, or an `outcome` of `"partial"` or `"failed"` without an
  `error`, does not raise. It is returned in the data, so read `failures`,
  `observations` and `warnings`.
- A read of a result object (`RawResult.trace`, `value`, `compare`, ...)
  refuses with `ApiCallError` too, with the code a tool gives for the same
  read.
- `ApiSessionError` (with `ApiClosedError`): a second `Api` in one process, a
  call after `close()`, or a call from a forked child.

## Controls that exist only on the wire

`budget` and `execution.wait_s` are dropped, with a warning in the result, and
a paging argument (a `page` query's `cursor`, `view_cursors`) raises
`ApiValidationError`. With `raw_page=True`, a call accepts them and returns
exactly one page, as the tool would.

## More than one build of a simulator

Name each further executable, in `[simulator.executables]` of the config
(`xvii = "C:/Program Files/LTC/LTspiceXVII/XVIIx64.exe"`) or as
`Api(working_dir=".", simulator_executables={"xvii": "C:/.../XVIIx64.exe"})`,
and select it per run with `execution={"simulator": "ltspice:xvii"}`. The plain
family name still runs the default build. `inspect(queries=[{"kind": "capabilities"}])` lists
the named builds under `named_executables`. Each job records the executable
that ran it, and its replies name the simulator as `simulator`, the selector
to pass back to run the same build. `[simulator] default` takes a family, not
a named build; `[simulator] path` sets which build the family's name runs.

A run that names no build, or only a family, carries the observation
`build_differs_from_last_job` when the last job in this working directory's
store on one of its circuits ran another build, naming both. It does not see a
baseline run on another file of the circuit (a sheet's exported deck, a copy),
in another working directory or outside this server, nor a sheet export by
`edit_schematic` or `verify_circuit`, nor a change of build behind one
selector when the earlier job's record holds no executable identity.
