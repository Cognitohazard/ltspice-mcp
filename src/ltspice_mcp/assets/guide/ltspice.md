---
name: ltspice
description: >
  Writing a deck for LTspice: parameters, `.step` sweeps, PWL extras,
  behavioral sources, Monte Carlo with `mc()`, convergence, options,
  subcircuits, and quirks such as the micro sign.
---

# LTspice-Specific

This section covers decks. For the LTspice program itself (a keyboard
shortcut, a menu, the waveform viewer, the `.asc` file format), LTspice 26.1
and later installs its own reference, which `inspect(queries=[{"kind": "simulator_docs"}])`
lists and reads. Prefer it to memory for anything about using the LTspice
window.

## Parameters and Expressions

```spice
.param Rval=10k
.param fc={1/(2*pi*R1*C1)}
.func myfn(x) {x*2}
```

- Component values referencing params must use braces: `R1 in out {Rval}`
- `.param` using other params must use braces: `.param x={y*2}`
- `.func` body uses braces: `.func myfn(x) {x*2}`
- In a B source, do not wrap the expression itself in braces, but do brace
  the parameters inside it, as in `B1 out 0 V=V(in)*{Rval}`

## Parameter sweeps (`.step`)

```spice
.step param RL 1k 10k 1k          ; start, stop, increment
.step param RL list 1k 2.2k 4.7k  ; explicit values
.step param STM list 3904 2222    ; model stepping, with Q1 ... {STM}
```

A stepped run stores every step in one raw; guide section 'signals' covers
reading one step or all of them. With `run_experiments`, a variation sweeps
without editing the deck (guide section 'variations').

## PWL extras

- Relative time: `PWL(0 1 +1 2 +1 3)` — the times become 0, 1, 2.
- Repetition: `REPEAT FOR n (...) ENDREPEAT` or
  `REPEAT FOREVER (...) ENDREPEAT`.
- Scaling: `VALUE_SCALE_FACTOR=x`, `TIME_SCALE_FACTOR=x`.
- Trigger: `TRIGGER <expression>` — the output holds its first value while the
  expression is false.

## Behavioral Sources (B sources)

Four types:

```spice
B1 out 0 V=<expression>                      ; voltage source
B2 out 0 I=<expression> [Rpar=x] [Cpar=x]    ; current source
B3 out 0 R=<expression>                       ; resistor (undocumented)
B4 out 0 P=<expression> [VprXover=x]          ; power sink (undocumented)
```

**Conditional:** use `IF(cond, true, false)`; the ternary `?:` is ngspice
syntax. B source expressions must be one line in a schematic; a netlist can
continue them with `+`.

**Operator precedence:**
1. `~`, `!` (boolean NOT)
2. `**` (exponentiation) — `^` is XOR except in Laplace expressions
3. `*`, `/`
4. `+`, `-`
5. `==`, `>=`, `<=`, `>`, `<` (comparisons → boolean)
6. `^` (XOR), `|` (OR), `&` (AND)

Boolean: >0.5 is True, ≤0.5 is False.

**Math functions:**
- Trig: `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `atan2(y,x)`, `hypot(y,x)`.
  In a B source an angle is in radians. Inside a `.meas` it is in degrees with
  the default settings of LTspice 26 and XVII. There `atan2(1,1)` is 45 and
  `cos(pi)` is 0.998497, the cosine of 3.14 degrees, so
  `INTEG V(out)*cos(2*pi*f*time)` integrates against a waveform 57 times
  slower than intended. `ph()` in a `.meas` gives degrees too. The `.meas`
  unit is a per-user setting, "Use radian measure in waveform expressions", so
  the deck cannot set it. Compute the trig in a B source and measure its
  node (`B1 x 0 V=V(out)*cos(2*pi*f*time)`, then `.meas tran r INTEG V(x)`),
  or work out an angle from measured values after the run. `run_experiments`
  refuses a `.meas` that calls a trig function (lint `meas-trig-degrees`) and
  `verify_circuit` reports it (`meas_trig_degrees`).
- Hyperbolic: `sinh`, `cosh`, `tanh`, `asinh`, `acosh`, `atanh`
- Exp/log: `exp`, `ln`, `log` (base e), `log10`
- Power: `sqrt`, `pow(x,y)`, `pwr(x,y)` (sign-preserving), `pwrs(x,y)`, `square`
- Rounding: `round`, `int`, `floor`, `ceil`
- Limits: `min`, `max`, `limit(x,lo,hi)`, `uplim(x,pos,z)`, `dnlim(x,neg,z)`
- Logic: `buf`, `inv`
- Lookup: `table(x,x1,y1,x2,y2,...)` — monotonic x required

**Time-domain functions:**
- `ddt(x)` — time derivative
- `idt(x[,ic[,assert]])` — integral; assert≠0 resets
- `sdt(x)` — alternate integral
- `delay(x,y)` — delay by y seconds
- `uramp(x)` — ramp: x if x>0, else 0
- `u(x)`, `stp(x)` — unit step (undocumented)

**Random:** `rand(x)` (sharp), `random(x)` (smooth), `white(x)` (noise ±0.5)

**Special variables:** `time`, `pi`, `boltz` (1.38e-23), `planck`
(6.63e-34), `echarge` (1.60e-19), `kelvin` (-273.15), `Gmin` (1e-12)

**Laplace filter:**
```spice
B1 out 0 V=V(in) Laplace=1/(1+s/{2*pi*fc})
```
In Laplace expressions, `^` means exponentiation (not XOR). The response must
roll off at high frequencies.

**Important behavior:**
- `^` is XOR in normal expressions and exponentiation only in Laplace. Use
  `**` for power.
- A behavioral resistor `R=<expr>` must never reach zero; it fails to
  converge.
- Avoid the `NoJacob` flag, because LTspice's own help says it greatly
  increases the risk of convergence problems.

## Monte Carlo

LTspice has no built-in `.mc` directive — use `.step` + `mc()`:

```spice
.step param run 1 100 1
R1 in out {mc(10k, 0.1)}         ; uniform dist, 10k +/-10%
```

`mc(nominal, tolerance)` — uniform between `nom*(1-tol)` and `nom*(1+tol)`.

`run_experiments` draws the same values without editing the deck, with a
`random` variation that can include per-instance mismatch (guide section
'variations').

## Convergence

```spice
.options gmin=1e-10               ; min conductance on diode/transistor junctions
.options abstol=1e-10             ; absolute current tolerance (default 1e-12)
.options reltol=0.003             ; relative tolerance (never exceed 0.003)
.options cshunt=1e-15             ; capacitance from every node to ground
.options method=gear              ; alternate integration method
```

**Circuit design tips:**
- p/n junctions should have some series resistance and parallel capacitance.
- Avoid strict ideal voltage sources — add realistic parasitics.
- Be suspicious of a circuit that needs `cshunt`; it may indicate unrealistic
  models.

**Bistable/multi-root circuits (bandgaps, current mirrors, latches):** the DC
solver converges to one root, which may not be the intended one. A bandgap can
settle at the degenerate 0 V state and a mirror at a spurious high-current
root, with no convergence warning. `.nodeset` alone often fails to steer it,
because it is only an initial guess and is released before the final solve.
Instead, put a startup circuit in the deck, as in real silicon; ramp the
supply in a `.tran` with `V1 ... PWL(0 0 1m VDD)` and read the settled state;
or sweep the supply upward with `.dc`, so each solution seeds the next. Verify
which root you got (e.g. the `operating_point` recipe on a known-current
branch) instead of trusting `status: completed`.

**Hidden defaults (LTspice-specific):**
- `Gfarad` — at the operating point, LTspice 26 and XVII put 1e-12 S per
  farad across every capacitor: 1 pS across 1 F, 1 S across 1 TF (recorded
  from 1 µF to 1 TF). An AC analysis has none: the capacitor's admittance is
  jωC alone. A transient starts with it and loses it within 20 ps (recorded
  across a constant 1 V, 1 µF to 1 TF), except that XVII kept the 1 S across
  1 TF to the end of the 1 ms run. `.options Gfarad=0` removes it.
  LTspice 26 warns in the log for the recorded 1 MF and 1 TF capacitors, not
  for 1 kF or less; XVII warns for none.
- `DampInductors` — in an AC analysis neither build puts a conductance across
  an inductor, with or without `.options DampInductors=0`: from 1 H to 1 TH
  it is its inductance in series with the default 1 mΩ. The LTspice help says
  losses are added to inductors for a transient. On both builds, 1 H to 1 TH
  across a 1 kHz source carried the current of the inductance alone, to 1 part
  in 10,000, with or without the option; other circuits are not recorded.
- `Gfloat` — shunt conductance on floating nodes (1e-12).
- An inductor coupling factor K may be exactly `1.0` (the docs suggest starting
  there to remove leakage ringing); use a value just under 1 only if `uic` on
  `.tran` has trouble at K=±1.

## .options Flags (LTspice-specific)

| Flag | Effect |
|-|-|
| `List` | Dump flattened netlist to error log |
| `DampInductors=0\|1` | Inductor damping; no effect in an AC analysis or in the recorded transient |
| `Thev_Induc=0\|1` | Toggle 1mOhm series inductor resistance |
| `Gfarad=<value>` | Conductance per farad across every capacitor at the operating point and the start of a transient (1e-12) |
| `Gfloat=<value>` | Floating-node shunt conductance |
| `TopologyCheck=2` | Beta circuit matrix optimizations |
| `baudrate=<rate>` | Enable eye diagram plotting |
| `plotwinsize=0` | Store every computed point of a transient (no waveform compression) |

LTspice XVII compresses a transient's waveform by default. It stored a 1 mV
RC charge over 5 ms in 13 points, even with a 50 us maximum step. Its own
`.meas` results read points that raw does not hold: they came within 0.25% of
the uncompressed run's, while a trapezoid over the 13 stored points was 0.41%
below its `AVG` and interpolation at 1 ms 1.15% below its `FIND`. In that
recording, XVII's `.meas` was the closer value. LTspice 26
stored every point of the same run with compression on, though its raw's flags
also say compression was on. When a recipe or a read takes samples from a
compressed XVII transient, the reply says so in `observations`
(`compressed_transient`). On either build, `coarse_compressed_waveform` says
when the widest gap between stored points spans more than 5% of the
transient's duration and is wider than the maximum step a job's deck gives
`.tran`. Add `.options plotwinsize=0` before measuring a small or slow signal.

## Subcircuits

```spice
.subckt myfilter in out params: R=10k C=100n
R1 in out {R}
C1 out 0 {C}
.ends myfilter
```

- `.include <path>` — include file contents verbatim.
- `.lib <path>` — same as .include in LTspice, and the rest of the line is
  the path, quoted or not: `.lib my models/amp.lib` reads `my models/amp.lib`.
  LTspice has no library sections, so `.lib file section` makes it look for a
  file named `file section`, and `run_experiments` refuses that deck (lint
  `lib-section-ltspice`). It refuses too a `.lib` of a file that declares
  sections (`.lib tt` ... `.endl tt`): LTspice reads the file's own `.lib tt`
  as a file named `tt`, finds none and runs nothing. Include a file that
  holds only the section's cards.
- A bare name (`.lib UniversalOpAmp2.lib`) is looked for where the build
  that runs is recorded reading it: beside the file holding the card, the
  Library Search Path folders, `lib/sub` and (except LTspice XVII on
  `.include`) `lib/cmp`. A name in two places whose order is not recorded,
  one the build reads from its library ahead of your file, or one found only
  where the build is not recorded reading it, is refused with the files
  named: name the one you mean by its full path. A name with a folder is
  never looked for in the library.
- Model aliasing: `.model 3904 ako: 2N3904` — inherit and override parameters.


## Other LTspice Quirks

### Encodings: the micro sign and 8-bit decks

- **Micro sign**: LTspice writes the `u` suffix as µ in saved files and
  exported netlists. LTspice 24 writes it in UTF-8 and reads it back; LTspice
  XVII reads the file as cp1252 and drops the scale, so `23µ` runs as 23.
  `run_experiments` stages decks with `u`; write `u` in any deck you run
  elsewhere. `verify_circuit` reports µ suffixes (`value_suffix_micro_sign`)
  in a netlist as one observation per file. It reports a warning per value
  instead only when the file is not cp1252 and an LTspice XVII would read it,
  because the session's LTspice is XVII or the netlist shows XVII exported
  it. In an `.asc`'s exported netlist, where both builds write µ however the
  sheet spells it, only that warning is reported. A suffix that shows the
  file was decoded in the wrong encoding (`value_suffix_mojibake`, such as
  `Âµ`) is an error; any other symbol (`value_suffix_nonascii`, such as `10Ω`)
  is a warning, read as the bare number. These checks run on a netlist and on
  an `.asc`'s exported netlist.
- **8-bit decks**: LTspice reads a deck that is not UTF-8 as Latin-1. Byte
  0x85 (an ellipsis in a Western editor) ends the line on LTspice 24 and
  later, and a node named with a byte from 0x80 to 0x9F is refused by LTspice
  26 and saved under a control character by XVII. The linter warns of both
  (`byte-85-ltspice`, `node-control-byte-ltspice`); save decks as UTF-8.

### `.meas` names, values and analyses

- **`.meas` names**: `e`, `k`, `pi` and `q` are constants of the expression
  evaluator and cannot name a measurement. LTspice 26 refuses the whole deck and
  XVII skips that measurement. `run_experiments` refuses them before the run
  (`meas-name-ltspice`), as do `verify_circuit`'s `syntax` check and
  `edit_schematic`'s directives (`meas_reserved_name`). `time`, `temp` and
  `boltz` are accepted.
- **`.meas` syntax**: LTspice 26 refused a `.meas` with a parenthesis left
  open and ran nothing; XVII ran that deck without the measurement.
  `run_experiments` refuses such a `.meas` before the run
  (`meas-unclosed-paren-ltspice`), `verify_circuit`'s `syntax` check reports
  it as a `directive_syntax` error, and `edit_schematic` will not write it.
- **Values**: digits after a scale letter or `R` are the fraction (`1k5` is
  1500, `4R7` is 4.7, `2M2` is 2.2m), and any other letters after the number
  are ignored (`2Hz` is 2, `9V1` is 9). `M` is milli wherever it stands, so
  `1MHz` is a millihertz. `8%` is an error on LTspice 24 and later.
- **One analysis per deck**: two of `.tran`, `.ac`, `.dc` and `.noise` stop
  LTspice before it runs (`.op` may appear with one), and `vdb()`, `phase()`
  and `group_delay()` are not `.meas` functions. `run_experiments` refuses
  both decks (`analysis-count-ltspice`, `meas-function-ltspice`).
- **A failed step on XVII**: in a stepped measurement table XVII prints `0`
  where LTspice 24 and later print `failed`, which replies name in
  `failed_measurements`. XVII prints a crossing at 0 s as `0` too, so a `0`
  in its table is not taken as the result: the step's value is null and
  replies name it under `not_established`. A log read by path whose files
  name no build may be XVII's and is read the same way.

### Frequency response analysis (`.fra`)

- **Frequency response analysis** (`.fra` with an analyzer `@N`): the run
  writes its transient raw and, beside it, `<run>.fra_N.raw`, which holds
  complex values over frequency in the same form as an AC result (its
  analysis is `fra`). The run's row gives its path as `other_raws.fra_1`,
  beside `other_raws.op`, the transient's operating point. `other_raw: "fra_1"`
  reads it by job and case in `analyze_results` (on a job source),
  `run_experiments`' attached `analyze` block, `plot_waveform`,
  `inspect(queries=[{"kind": "results", "job_id": ...}])` and `api.load_raw`; its path reads it too. A
  stepped FRA run's results file holds each step's sweep in turn, and the
  server reads it one step at a time, as it reads a stepped `.ac`.
  `gain_N` is the voltage at the analyzer's first node over the voltage at
  its second, so swapping the two nodes turns it into its reciprocal. Placed
  as `@1 a b` with `a` the output that drives the loop and `b` the rest of
  the loop, `gain_1` is the negative of the loop gain the `stability` recipe
  takes: read `stability` on `-gain_1`, which gives the crossover and phase
  margin LTspice prints at the end of the log, and draw it with
  `plot_waveform(signals=["-gain_1"], marks=[{"key": "st", "metric":
  "stability", "signal": "-gain_1"}])`. Facing the other way
  (`@1 b a`), the loop gain is `-1/gain_1`, and LTspice prints the crossover
  and phase margin as `inf`. `stability` on these results compares its
  margin with the printed one: an observation `fra_margin_differs` gives both
  and names the form whose margin agrees, and `fra_margin_not_checked` says
  why there was none to compare: the log prints none, or no finite one, or prints it in
  a form the server does not read, which it quotes. Read that observation before
  trusting the margin. LTspice XVII 17.0 has no FRA and refuses the analyzer.

### `startup`, text of several lines, A-devices and multipliers

- **`startup`** on `.tran` (`.tran 0 5m 0 10u startup`) ramps the sources up
  from zero. ngspice has no equivalent keyword.
- **Text of more than one line**: a sheet holds a line break in a TEXT as
  `\n` and a backslash as `\\`; a `\n` inside a path such as `C:\new` is a
  line break too. On export, both builds split a directive at each line break
  into cards of its own, and write a comment as one netlist comment, its line
  breaks as `\n` and its backslashes doubled. `edit_schematic` takes a text
  as it is to read, a line break as a line break, and writes its backslashes
  doubled, so a path in a directive stays whole.
- **A-devices** (mixed-signal primitives such as `SRflop`, `Counter`, `OTA`)
  are LTspice's own, netlisted with prefix `A`. An A-device's description and
  the parameters it takes are attributes of its symbol, which
  `inspect(queries=[{"kind": "symbol", "name": ...}])` lists.
- A pin of an A-device with nothing on it is exported as node 0, exactly as a
  pin on ground, so the two simulate alike. What node 0 does depends on the
  terminal. On LTspice's own AND gate, with input 1 at 1 V and input 2 on node
  0, the output stays high (V(y) = 0.999 V into 1k), so that input does not
  pull the output low; and the eighth terminal on node 0 carries the output
  current to ground.
- **`*!LTspice: <directive>`** is read as a directive, not a comment, despite
  the `*`.
- **Area multipliers**: an undocumented `m=<value>` works on R, Q and J as well
  as the documented devices.
- Capacitor multiplier: `x<number>` instead of `m=<number>` (e.g. `x2`).
