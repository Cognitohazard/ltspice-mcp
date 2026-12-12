# SPICE simulation guide

This is the guide's core. The index at its end lists the topic sections and
task playbooks. Before you start a task, read the section whose line in the
index matches it.

Read one with `inspect(queries=[{"kind": "guide", "section": "<name>"}])`, or
`api.guide("<name>")` in Python. A pointer elsewhere such as
"guide section 'signals'" names one of them, and "heading '<text>'" one part,
which `"heading"` (`api.guide(name, heading=...)`) returns alone; an unknown
heading is refused, listing the section's headings.

## How to work

- Write `.cir`, `.net` and `.sp` decks with your own file tools, or with
  `run_code` when you have none. Change an `.asc` schematic only through
  `edit_schematic`, which checks geometry and writes a whole batch of ops at
  once, or nothing if one fails. Iterate on a netlist; build the `.asc` last.
- Simulate instead of reasoning it out, because runs are cheap and a sweep's
  cases run in parallel.
- Use `run_experiments` for LTspice, for sweeps, corners and Monte Carlo, and
  for jobs that outlive a call. You may also make a quick one-off ngspice run
  yourself and read its raw with `analyze_results` (a `path` source) or
  `api.load_raw(path)`.
- `verify_circuit` checks syntax and what a run reports in `circuit_checks`.
- On LTspice, put each scalar you need in the deck as a `.meas` and read it
  back with the `measurements` recipe. On ngspice, read the trace with a
  recipe instead (see the rules below). Use the other recipes for what `.meas`
  cannot express.
- Pass a `request_id` to `run_experiments`. A repeat call with the same id and
  arguments returns the original receipt instead of running again, and `jobs`
  finds the job by that id.
- A completed run can still hold a degenerate result, such as a coerced value
  or a skipped `.meas`. Read `observations`, `warnings`, `failures` and
  `completeness` before trusting a number.
- A reply leaves out every field that says nothing: an empty list or object,
  a null, a false flag. A missing field means checked, with nothing to report,
  so read one with a default (`row.get("assignments", {})`,
  `reply.get("cut", {})`). What did not run or could not be read is always
  stated.

## Python or tools

Both run the same code on the same job records, so either one can read a
job the other started, by its `job_id`. Among the tools, `run_experiments`
runs decks, sweeps and corners; `jobs` follows, waits on and cancels them;
`analyze_results` measures finished runs; `inspect` reads circuits, symbols,
libraries and this guide; `edit_schematic` edits `.asc` sheets;
`verify_circuit` checks and compares circuits; `plot_waveform` draws a chart;
`run_code` runs Python.

| | Python (`run_code`, or `ltspice_mcp.api`) | Tools |
|-|-|-|
| Cost | loops, decisions and trace math in one call; far fewer tokens over many steps | one step per call |
| Results | complete (every row, numpy arrays, no cursors) | replies cut to a target; the page call reads on |
| Authority | `run_code` has the server's own file and process authority | a path outside `[security] allowed_paths` is refused when that is set |
| Long jobs | owned by the worker, and stopped by a worker restart unless submitted with `detach=True` | owned by the server |
| Limits | 60 s per snippet by default (`timeout_s`, held to its cap), one snippet at a time | per-tool caps |
| Charts | HTML chart files from the `plot` recipe | `plot_waveform`: interactive, or an inline PNG |
| Failures | exceptions with tracebacks | error replies with a recovery hint |

Use Python for anything past a single call. Use a tool for one call whose
reply you will read as it is, for a chart you want to see, and for a job that
must outlive the `run_code` worker.

## Ask a recipe before numpy

A recipe of `analyze_results` (`api.analyze_results` in Python) answers these
over every run at once, with checks behind each number. Compute over the
samples yourself only what no recipe answers.

- Amplitude and phase at one frequency: `tone`, or `.four` in the deck, read
  with `summary` (guide section 'signals'). `tone` also reads a ratio
  (`V(out)/V(in)`) and each case at its own frequency (`frequency_param`).
- Settling after a step, or a load step's dip: `transient_response`.
- The `.meas` values of each run, failed ones named: `measurements`.
- A loop's gain and phase margin: `stability`.
- Which run collapsed its time step, and where: `time_steps` (guide section
  'signals').

`api.reference("analyze_results")` lists every recipe.

`plot_waveform` shows its chart in the chat where the client can, and
otherwise opens it on this machine's desktop. When the person is not at this
machine, on a phone for example, send them the file it returns as `path`.

## The API on one page

`run_code` opens `api` for you. In your own Python, run
`from ltspice_mcp.api import Api, compute_signal_stats, window_and_clean`
and `api = Api(working_dir=".")`.

```python
print(api.reference("run_experiments"))  # every argument, with an example
receipt = api.run_experiments(  # waits until the job is terminal
    request_id="ldo-load-1",
    circuits=[{"path": "ldo.cir"}],
    variations=[{"kind": "assign", "assign": {"ILOAD": ["1m", "10m", "100m"]}}],
)
stats = api.analyze_results(  # one recipe over every case
    sources=[{"job_id": receipt["job_id"]}],
    recipes=[
        {"key": "vout", "metric": "signal_stats", "signal": "V(out)", "window": {"start": "4m"}}
    ],  # from 4 ms to the end
)
for row in stats["results"]["vout"]["values"]:  # one row per case
    print(row.get("assignments", {}), row["value"]["mean"])
row = receipt["runs"]["items"][0]  # the samples, for what no recipe answers
r = api.load_raw(job_id=receipt["job_id"], case_id=row["case_id"])
t, v = r.axis(step=0), r.trace("V(out)", step=0)
t_w, v_w, _ = window_and_clean(t, v, 4e-3, None)
print(compute_signal_stats(t_w, v_w)["mean"])  # weighted by time
```

- The methods take the tools' arguments as keywords and return complete
  results.
- `wait=False` returns the receipt at once and `api.wait(job_id)` blocks;
  adding `detach=True` lets the job outlive this process.
- Take statistics of a transient trace with `compute_signal_stats` and
  `time_weighted_quantiles`, which weight by time; `np.mean` does not (guide
  section 'signals').
- `ApiValidationError` means bad arguments and `ApiCallError` a failed call.
  A per-item failure does not raise; it is returned in the data.

Guide section 'python' covers the rest of the API.

## Rules that cause silent errors

- `M` is milli, not mega: `1M` is 0.001. Write `MEG` for 1e6. A suffix letter
  SPICE does not know is ignored without an error.
- Write micro as `u`. LTspice 24 writes µ in UTF-8 and reads it back; LTspice
  XVII misreads that µ and drops the scale, so `23µ` runs as 23.
- A deck with `.step` writes all its steps to one raw; `analyze_results`
  reads the first step unless you name `step`, `all_steps` or a step axis in
  `group_by`; with none, `measurements` gives statistics over every step.
- ngspice has no `.step`, so sweep with `run_experiments` variations. Once a
  deck has a `.save` line, ngspice keeps only what `.save` names. Under this
  server, ngspice skips a top-level `.meas`, so the deck runs but the value is
  missing from the result. Read the trace with a recipe instead.
- Inline comments are `;` (or a `$` standing alone) in LTspice and `$` in
  ngspice. Each ends at the end of its line.
- Ground is `0`; `00` is a different node.
