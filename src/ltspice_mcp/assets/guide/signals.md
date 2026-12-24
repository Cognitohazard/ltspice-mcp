---
name: signals
description: >
  Naming a trace in a recipe, `V(a,b)` and ratios, trace math in Python with
  time-weighted statistics, the amplitude and phase of one frequency (the
  `tone` recipe, a ratio and a frequency per case, and LTspice's `.four`), and
  reading a deck with `.step`.
---

# Signals, trace math, and `.step`

A recipe's `signal`, `signals` or `expr` names one trace as the raw file stores
it (`V(out)`, `I(R1)`, `@m1[gm]`), matched without regard to case. Two
spellings name a quantity that the simulator did not write as a trace:

- `V(a,b)` is `V(a) - V(b)`, both read from the same run, step and axis
  (complex on an AC run); `V(a,0)` and `V(a,gnd)` are `V(a)`. The raw file must
  contain both node voltages, and ngspice saves only the signals that `.save`
  lists. A `.noise` run stores spectral densities, which cannot be subtracted,
  so name the pair in the directive (`.noise V(a,b) ...`) and read `V(onoise)`.
- On the AC recipes (`bode_*`, `stability`, `ac_structure`, `resonance`,
  `return_loss`) and on `tone`, `A/B` divides two responses, `1/A` is the
  reciprocal of one, and a leading `-` negates the whole expression (`-A/B`,
  `-1/A`). For example, `V(out)/V(inp,inn)` is an open-loop gain. No other
  operator is read, so write any other combination in Python.
- `plot_waveform` and the `plot` recipe draw the same forms on an AC or FRA
  result, and `-A` on any other result with an axis except `.noise`, so a
  chart and a recipe read one expression the same way. A name the raw stores
  whole (`v(a/b)`, `-x`) reads that trace, not a form.

`value` reads the sample nearest `at` on the run's axis, without
interpolation, and needs `at` whenever that axis has more than one sample. A
stepped `.ac` or `.noise` at one frequency stores one point per step and no
frequency, and a stepped `.op` or `.tf` stores one point per step and no axis,
so leave `at` out and pick the step. The stepped values are in each row's
`step_values`, not among the signals. For a stepped `.ac` read from its job,
`value` gives the frequency the deck names (`.ac list 100k`) as `actual_x`,
with `actual_x_source: "deck"`, because the raw does not hold it.

## Trace math in Python

Any other trace math, such as a sum, a product or a function of a trace, is
done with numpy on the traces in Python (guide section 'python'):

```python
r = api.load_raw(job_id=job_id, case_id=case_id)  # or api.load_raw("run.raw")
k = 0  # one step at a time
t = r.axis(step=k)
p_load = r.trace("V(out)", step=k) * r.trace("I(Rload)", step=k)
t_w, p_w, _ = window_and_clean(t, p_load, 1e-3, None)  # from 1 ms to the end
stats = compute_signal_stats(t_w, p_w)  # stats["mean"] is the average power
```

Each step of a `.step` run has its own axis, which all of that step's traces
share, so never combine traces across steps.

Take statistics of a derived trace with `compute_signal_stats` and
`time_weighted_quantiles` instead of `np.mean`, `np.std` or `np.percentile`
over the samples. LTspice varies its timestep and clusters samples around every
edge, so a plain sample average or percentile over-weights the edges.
`compute_signal_stats` weights mean, RMS and standard deviation by time, the
way the `signal_stats` recipe does (its `min`, `max` and `pk_pk` are the sample
extremes). `time_weighted_quantiles(t, y, [0.01, 0.5, 0.99])["values"]` gives
one time-weighted quantile per level, in the order given. `window_and_clean`
cuts the window and drops non-finite samples first. All three are importable
from `ltspice_mcp.api` and in `run_code`'s scope.

## Quantiles in the `signal_stats` recipe

The `signal_stats` recipe reports `min`, `max` and `peak_to_peak` as the
sample extremes, so a narrow spike or an edge's overshoot stays in them. For a
spread that leaves out the few edges of a switching train, which no single
window can skip, name quantile levels. `"quantiles": [0.01, 0.99]` adds `q01`,
`q99` and `quantile_peak_to_peak` (highest level minus lowest), and `field` can
name any of these keys for a `reduce` or a `spec` to read. A key is the level
as a percentage with `_` for the decimal point, so 0.999 is `q99_9`. `q99` is
the smallest value the signal spends 99% of the window at or below.

## One frequency: amplitude and phase

The `tone` recipe reads the amplitude and phase of a transient signal at one
frequency you give:

```json
{"key": "out_1k", "metric": "tone", "signal": "V(out)", "frequency_hz": "1k",
 "window": {"start": "5m"}}
```

It cuts the window to the whole periods that fit from its start (`t_start`,
`t_end` and `n_cycles` report which), weights the samples by time, and returns
`amplitude` (peak, in the signal's unit), `phase_deg`, `dc`, and the
coefficients `sin_component` and `cos_component`. The recipe models the signal
as `dc + amplitude*sin(2*pi*f*t + phase_deg)`, where `t` is the simulation time
from zero, so the phase does not change with the window. The gain from `V(in)`
to `V(out)` at that frequency is therefore the ratio of their amplitudes, and
the phase shift is the difference of their phases. Start the window once the
start-up transient has settled. The recipe warns when the sampling step is too
wide for straight lines between samples to follow a sinusoid; a smaller `.tran`
maximum timestep removes the warning. In Python, `analyze_tone(t, y, f)` does
the same on arrays cut by `window_and_clean`. Prefer either to a `.meas`
correlation integral or to numpy over the samples, which weights LTspice's
clustered samples by count.

A ratio, `"signal": "V(out)/V(in)"`, is the phasor of `V(out)` divided by that
of `V(in)`, both read over the same whole periods: `amplitude` is the gain,
`phase_deg` the phase shift, and `sin_component` and `cos_component` the
quotient's real and imaginary parts; a ratio has no `dc`. A denominator with no
component at the frequency is refused as singular.

### A frequency per case of a sweep

When each case of a sweep injects its own frequency, name the parameter that
sets it instead of one frequency: `"frequency_param": "FINJ"` reads each run at
its value of `FINJ`, the step's value in a stepped deck or else the case's
assignment, and each row's `frequency_hz` says which. A run that has neither is
refused. Margins from those per-case points combine runs, so compute them in
Python:

```python
import numpy as np
from ltspice_mcp.api import compute_stability_metrics

loop = api.analyze_results(
    sources=[{"job_id": job_id}],
    recipes=[
        {
            "key": "t",
            "metric": "tone",
            "signal": "V(a)/V(b)",
            "frequency_param": "FINJ",
            "window": {"start": "2m"},
        }
    ],
)
rows = sorted(loop["results"]["t"]["values"], key=lambda row: row["value"]["frequency_hz"])
f = np.array([row["value"]["frequency_hz"] for row in rows])
h = np.array(
    [complex(row["value"]["sin_component"], row["value"]["cos_component"]) for row in rows]
)
margins = compute_stability_metrics(f, h)  # h as the loop gain your injection measures
```

### What `stability` says

The recipe takes its signal as the loop gain. It gives a phase margin at each
0 dB crossing and a gain margin wherever the phase passes 180 degrees, on any
turn, all between `sweep_start_hz` and `sweep_stop_hz`. The gain crosses 0 dB
when it goes from one side of it to at least 0.3 dB on the other; at the start
of the sweep any side beyond rounding counts, and a start on 0 dB is no
crossing. `unity_gain_hz` is the crossover of the worst phase margin, and
`phase_margins` lists every crossover. The `stability` field states the signs
of those margins:

- `margin_not_positive`: at least one gain or phase margin found is zero or
  negative.
- `no_unity_crossing`: the gain does not cross 0 dB in the sweep by that rule,
  and no gain margin found is zero or negative.
- `margins_positive`: the gain crosses 0 dB, and every margin found is positive.

None of them says that the closed loop is or is not stable, which margins
alone do not decide. A loop that is conditionally stable by design has a
negative worst gain margin, and `gain_margins` lists each margin with its
frequency and direction. A `stability` entry in `marks` of `plot_waveform` draws
each one as a bar between 0 dB and the gain at its crossing, above the line when
the margin is negative. A criterion of your own over the listed margins, such as
the smallest one above the crossover frequency for such a loop, is a few lines
over `gain_margins` and `unity_gain_freq` with the Python API or `run_code`.

### LTspice's `.four` table

LTspice's `.four <freq> [Nharmonics] [Nperiods] <trace>` prints a Fourier
table to the log, and the `summary` recipe reads it as `fourier`, with each
harmonic's `magnitude` and `phase`. The default row only names it, in
`blocks_left_out`; `include={"fields": ["value.fourier"]}` returns it. The number after the frequency is the
harmonic count, and the period count follows it. `.four 1k V(out)` gives nine
harmonics over one period, and `.four 1k 5 V(in)` gives five harmonics over one
period. According to LTspice XVII's help, the window is the last period before
the stop time, the last `Nperiods` periods, or the whole run for `-1`, so you
cannot choose where it starts. Each build prints the phase in its own
convention. For a `SINE(0 1 1k)` source, LTspice XVII prints the fundamental at
0 degrees and LTspice 26 at 90, and no constant offset converts one build's
phases to the other's. Read phase with `tone`. ngspice skips `.four` when it
writes a raw file, which is how the server runs it, and the run's warnings
report the skip.

## How a transient stepped: `time_steps`

The `time_steps` recipe reads a transient's time axis, not a signal, and gives
one row per run (and per step with `all_steps`): `points`, `min_step` and
`min_step_at` (where it starts), `max_step`, `median_step`, and with
`"threshold_s": "1n"` the count `steps_below` and `first_below_at` and
`last_below_at`. Two stored points at one time are counted as `zero_steps`,
never as a step of zero. The file holds the points the simulator stored, not
every step its solver tried: ngspice stores no step it rejected. `stored` says
which points those are: `accepted` (every accepted point: ngspice without
`.options interp`, LTspice XVII with compression off), `reduced` (LTspice XVII
compresses a transient by default and keeps fewer, so its `min_step` is an
upper limit on the solver's smallest step and can lie far above it, as in the
recorded runs; `.options plotwinsize=0` turns that off), `print_step` (ngspice under `.options interp`) or
`not_checked` (LTspice 26, which logs no count of accepted steps, any other
simulator, or a run saved from a `.tran` start time). Every answer but
`accepted` comes with a `time_steps_coverage` observation saying what that
leaves out.

## A log beside a results file

A `.raw` read by path takes its measurements, step values, conditions and
build from the `.log` of its name. The server reads it only when both files
name one run: the raw's title and the log's `Circuit:` line (LTspice 26 writes
the deck's path, LTspice XVII and ngspice the deck's first line). When they
differ, the reply says so in a `log_of_another_run` observation and takes
nothing from that log; re-run the deck, or pass the raw with its own log, to
get them back. A pair the server could not check gives
`log_pairing_not_checked` with the reason. The check misses three cases: two
LTspice XVII decks with the same first line agree, titles that differ only in
characters outside printable ASCII agree, and the same deck run again with
other step values agrees. A log of an LTspice run refused before it solved
anything is of another run even when the names agree, since such a run writes
no results file. `[analysis] check_log_pairing = false` turns it off, and a
reply that reads a log beside its results then says it was not checked.

## Reading a deck with `.step`

A `.step` directive puts several sweeps inside one `.raw`, and by default
`analyze_results` reads the first of them. Two call-level arguments change
this, and both apply to every recipe in the call. `step`
(`{"axis": "temp", "value": 27}`) reads the one iteration whose axis value you
name, written as a number or in SPICE notation (`"2k"`), and `all_steps: true`
evaluates every recipe at every iteration. The two are mutually exclusive.
`run_experiments`' attached `analyze` block takes the same two, so an attached
measurement and a standalone one read the same steps. A number selects only a
step with that value, to the six significant digits the log prints a step
value with, so `"2k"` and `2000` both select a step of 2000, and the deck's
2154.4346900318838 selects the step the log prints as 2154.43.
`plot_waveform`'s `step` reads it the same way. A value no step has, such as
`"6.8k"` on a run stepping 1k, 2k and 4k, is refused with the values the run
has.
