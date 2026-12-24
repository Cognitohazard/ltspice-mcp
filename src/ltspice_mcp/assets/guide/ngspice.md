---
name: ngspice
description: >
  Writing a deck for ngspice: how it differs from LTspice, parameters,
  behavioral sources, subcircuits, `.save`, `.control`, Monte Carlo and
  seeded recovery, options, XSPICE, and the LTspice-vs-ngspice table.
---

# ngspice-Specific

Guide section 'fundamentals' applies to ngspice, with these differences:

- A MOSFET line needs 4 nodes (`M1 d g s b`); ngspice never connects the bulk
  for you. (An LTspice netlist needs them too, except for a VDMOS; LTspice's
  3-pin `nmos`/`pmos` schematic symbols tie bulk to source when they export.)
- No `startup` keyword on `.tran`. (In standard builds, `.option ramptime` is
  only a convergence aid for DC source stepping and gives no transient
  soft-start; a supply ramp needs an `XSPICE_EXP` build. Ramp a source by hand
  with a PWL/PULSE rise instead.)
- No native `.step`. Run parametric sweeps as `run_experiments` `variations`
  (one netlist per value). ngspice-42, ngspice-45 and ngspice-47 stop on a `.step` line
  ("unimplemented dot command '.step'"), so the run of a deck that contains
  one fails with no results; other builds are not checked. The lint warns
  (`step-ngspice`).
- `gnd` is auto-converted to ground (node `0`) by default; disable with
  `set no_auto_gnd` if you need `gnd` to be a distinct net.
- Extra `.meas` types: `MIN_AT`/`MAX_AT` return where the minimum or maximum
  falls (the time or frequency) instead of its value; `DERIV` is the derivative
  at a point or where a condition is met; `param='expr'` evaluates an
  expression over `.param` values and earlier `.meas` results; `par('expr')` is
  an inline expression on output variables. `.meas ... FIND` takes `V(out)` (no
  `mag()` wrapper). Inside `.control`, `param` and `par` are not available, so
  compute with `let`. The interactive `meas` command also takes an `SP`
  analysis, for measurements on a spectrum.
- ngspice run in batch mode with a raw output (`-b -r`, as the server runs it)
  does not evaluate a top-level `.meas`. `run_experiments` warns (lint
  `meas-ngspice-batch`) and runs the deck; the measurement is absent from the
  result, and a read of the run reports each requested `.meas` as unmet with
  reason `skipped_in_batch_mode` (ngspice's notice `No .measure possible in
  batch mode` is in the run's `diagnostics` as `measurement_skipped_batch`).
  Read the trace with a
  recipe instead (`waveform`, `value`, `operating_point`), or
  measure inside a `.control ... run ... .endc` block with the dot-less
  interactive `meas` command (`meas tran vmax MAX V(out)`), whose result prints
  to the run's log. A dotted `.meas` inside `.control` is not a command and
  computes nothing.
- `.backanno` is LTspice-only. ngspice rejects it ("unimplemented dot command
  '.backanno'") and aborts the run. Probe currents with
  `.options savecurrents` or `.probe` instead.

## Parameters and Expressions

```spice
.param Rval=10k
.param fc={1/(2*pi*Rval*Cval)}
.param combined='Rval + 10'
.func myfn(x) {x*2}
```

- Expressions work in braces `{expr}` or in single quotes `'expr'`.
- Expressions without delimiters work only when they contain no spaces.
  `.param c=a+123` works, but `.param c = a + 123` fails silently (it assigns
  the first token).
- Self-referential params such as `.param x = {x+3}` fail silently.
- Parameter names must start with a letter and may contain `! # $ % [ ] _`.
  They cannot be the reserved words `time`, `temper`, `hertz`, `not`, `and`,
  `or`, `div`, `mod`, `sqr`, `sqrt`, `sin`, `cos`, `exp`, `ln`, `log`, `log10`,
  `arctan`, `abs`, `pwr` or `defined`.
- String-valued params are supported, with limited concatenation.
- `.func` cannot be recursive, because it expands textually and a
  self-reference expands without bound.

ngspice has three expression parsers, with slightly different functions and
precedence:
1. **Front-end** (`.param`, brace expressions) — evaluated at netlist expansion.
2. **B source / behavioral** — evaluated during simulation (no braces).
3. **`.control` block** — operates on its own vectors/variables.

Braces `{...}` are "compile-time"; bare expressions in B sources are "run-time".

**Operator precedence (.param expressions):**

| Op | Prec | Description |
|-|-|-|
| `!` | 1 | unary NOT |
| `**`, `^` | 2 | power |
| `*` | 3 | multiply |
| `/`, `%`, `\` | 3 | divide, modulo, integer divide |
| `+`, `-` | 4 | add, subtract |
| `==`, `!=`/`<>` | 5 | equality |
| `<=`, `>=`, `<`, `>` | 5 | comparison |
| `&&` | 6 | boolean AND |
| `\|\|` | 7 | boolean OR |
| `c ? x : y` | 8 | ternary |

**`^` behavior depends on compatibility mode:**
- Default (`hs` compat): `x^y` = `pow(fabs(x), y)` for x>0; rounds y for x<0;
  0 for x=0.
- LTspice compat (`lt`): `x^y` = `pow(x, y)` if y is close to an integer; else
  0 for x<0.

**Built-in functions (.param):**
- Trig: `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `arctan`
- Hyperbolic: `sinh`, `cosh`, `tanh`, `asinh`, `acosh`, `atanh`
- Exp/log: `exp`, `ln`, `log` (base e), `log10`
- Power: `sqrt`, `pow(x,y)`, `pwr(x,y)` (= `pow(fabs(x),y)`)
- Rounding: `nint` (nearest, half to even), `int` (toward 0), `floor`, `ceil`
- Selection: `min`, `max`, `sgn`
- Conditional: `ternary_fcn(x,y,z)` (= `x ? y : z`)
- Statistical: `gauss`, `agauss`, `unif`, `aunif`, `limit` (see Monte Carlo)
- Special: `var(name)` (interpreter variable), `vec(name)` (vector value)

## Behavioral Sources (B sources)

```spice
B1 out 0 V=<expression>
B2 out 0 I=<expression> [tc1=x] [tc2=x] [temp=x]
```

**Conditional:** ternary `cond ? true : false`; `IF()` is LTspice syntax.
Put a space before `?` so the parser does not confuse it with other tokens.
Nested ternaries need explicit parentheses.

**Functions (B source context):** `cos`, `sin`, `tan`, `acos`, `asin`, `atan`,
`cosh`, `sinh`, `acosh`, `asinh`, `atanh`, `exp`, `ln`, `log`, `log10`, `abs`,
`sqrt`, `u` (unit step), `u2` (ramp 0-1), `uramp`, `floor`, `ceil`, `min`,
`max`, `pow`, `**`, `pwr`, `^`, `i(device)`.

**Special variables:** `time` (transient), `temper` (circuit temp in C), `hertz`
(AC frequency). `time` is zero during AC; `hertz` is zero during transient.

**Piecewise linear in B source:**
```spice
Bdio 1 0 I = pwl(v(A), 0,0, 33,10m, 100,33m, 200,50m)
```
x values must increase monotonically; non-monotonic values stop execution. The
independent variable can be `time` or an expression.

**Important behavior:**
- `exp()` is internally capped at argument=14 and is linear beyond that.
- `log`/`ln`/`sqrt` of negatives use `fabs()` automatically and give no error.
- Division by zero or `log(0)` causes an error.
- `par('expression')` works in `.plot`/`.print` output lines too.
- Non-linear R, L and C can be built from B sources; the ngspice manual gives
  the subcircuit templates.

## Subcircuits

```spice
.subckt myfilter in out rval=100k cval=100nF
R1 in p1 {2*rval}
C1 p1 0 {cval}
.ends myfilter

X1 input output myfilter rval=1k cval=1n
```

- Parameters on the `.subckt` line do not need a `params:` keyword; write
  `name=value` after the nodes.
- `.lib` loading depends on ngspice's compatibility mode, and no single `.lib`
  form works in every mode, so to include a whole file unconditionally use
  `.include <file>`, which resolves in every mode for a file with no
  `.lib <section>` lines of its own (on a file with sections, native and `hsa`
  stop and `kiltpsa` drops the file, and `run_experiments` refuses the deck).
  If you use `.lib`:
  - **ngspice-native modes** (`hsa`, plain default): `.lib <file> <section>`
    loads only that `.lib section … .endl` block, not the cards outside every
    section; a bare `.lib <file>` with no section stops ngspice
    ("unimplemented dot command '.lib'"), and `run_experiments` refuses it
    (lint `lib-without-section-ngspice`).
  - **This server's default `kiltpsa`** (a mixed LTspice/PSPICE-compatibility
    mode) inverts this. A bare `.lib <file>` loads an unsectioned file whole;
    on a file that declares sections it reads none of the file's cards, and
    depending on the build the run either stops or goes on without them (lint
    `lib-sections-dropped-ngspice`). A
    sectioned `.lib <file> <section>` (the PDK corner idiom) is split by the
    `lt`/`ps` flags into two plain includes that drop the section.
    `run_experiments` refuses such a deck (lint `lib-section-ngspice`); run
    elsewhere, it fails with "could not find include file". Set
    `[simulator] ngbehavior = "hsa"` in `ltspice-mcp.toml` (or
    `LTSPICE_MCP_NGBEHAVIOR=hsa`) and restart to parse the section. A
    `.spiceinit` cannot set the mode: the server runs ngspice with `-n`.
  Unlike `.include`, `.lib` skips global-scope circuit elements.
- A relative name on a card in an included file is read from that file's folder
  or the deck's, whichever holds it. With one in each, ngspice
  builds disagree on which they read, so `run_experiments` refuses the name
  (`include_unstaged`), unless the two are equal and name no file relatively:
  name the file by its full path.
- ngspice-42 reads the path of `.lib <file> <section>` up to its first space, in
  quotes or not (ngspice-47 reads it whole). The run then fails with
  `ngspice_lib_path_space`: keep spaces out of the server's working folder and
  of every folder and file name on the library's path. `.include` has no such limit.
- `.param` inside a subcircuit is local (it masks globals). Subcircuits nest
  up to 10 levels.
- Subcircuit and model names are global, so they must be unique across the
  netlist.

## .save Directive

```spice
.save V(out) I(Vin)               $ save only these signals
.save @m1[id] @m1[gm]             $ save device operating-point params
.save all @m2[vdsat]              $ save defaults plus extras
```

- Without `.save`, every node voltage and source current is saved (large
  files).
- Adding even one `.save` line drops all defaults, so only the listed signals
  are saved.
- Resistor current is the internal vector `@r1[i]` (saved by `.save @r1[i]` or
  `.options savecurrents`). The `i(r1)` function does not resolve that vector,
  because `i()`/`I()` resolve only `name#branch` vectors (voltage sources, and
  the sense source that a separate `.probe I(R1)` directive inserts). In a
  recipe, name the trace `@r1[i]`, as the raw file stores it.
- Saved device operating-point parameters (`@m1[gm]`, `@m1[id]`, …) are read
  back by name, at one bias or across a `.dc` sweep (guide section
  'operating-points').

## .control / .endc Blocks

ngspice has a built-in scripting language for post-simulation analysis:

```spice
.control
run                               $ execute the simulation
let vmax = maximum(V(out))        $ create a vector
set filename = "results.csv"      $ create a string variable
write $filename V(out) I(Vin)     $ save to a rawfile
wrdata output.txt V(out)          $ save as CSV-like text
.endc
```

**Scripts without `write`/`wrdata`.** A `.control` block takes over ngspice's
default raw output: a script that only `run`s the deck's analyses still gets
one, but a script that ends with `quit`, or issues an analysis as a command
(`tran`, `op`), produces no rawfile even though the run completes cleanly
(ngspice-42). When the deck has exactly one
`.control` block and no `write`/`wrdata` of its own, `run_experiments` adds a
`write <the run's raw path>` before `.endc` and reports this in the receipt's
`observations`. Your own `write` (or `wrdata`) anywhere in the deck turns this
off. You need one of your own for each result you want kept whenever the
script runs several analyses or writes per iteration in a Monte Carlo loop,
because `write` captures only the current plot.

**Startup commands.** The server runs ngspice with `-n`, so no `.spiceinit`
is read. Put what one would hold in the deck: options on an `.options` line,
and a model library in a `.control` block as `pre_osdi <file>` or
`pre_codemodel <file>`, which run before ngspice reads the circuit. Leave
out a `seed` option: `simulator_draws` and `execution.simulator_seed` set the
seed, and refuse a deck that sets its own. The
compatibility mode is `[simulator] ngbehavior` alone; a run that ngspice read
in another (a `set ngbehavior` in the installation's `spinit`) fails with
`ngspice_mode_mismatch`.

**Variables vs vectors:**
- `set` creates string/shell variables: `set myvar = "hello"` — access `$myvar`.
- `let` creates numeric vectors: `let x = 2*pi` — access `$&x` to get a number.
- Mixing up `set` and `let` fails silently.
- `$&param` dereferences a circuit `.param` into a control variable.

**Control structures:** `while`/`end`, `repeat`/`end`, `foreach`/`end`,
`if`/`else`/`end`, `dowhile`, `break [n]`, `continue [n]`, `label`, `goto`.
`foreach` values are space-separated (no commas); `foreach var $myvariable`
expands a variable into the list.

**Key commands:** `run`, `plot`, `print`, `let`, `set`, `write`, `wrdata`,
`alter`, `altermod`, `echo`, `meas`, `linearize`, `fft`, `define`, `source`.

## Monte Carlo

ngspice has **no `.mc` directive**. Use one of these two idioms instead.

**(1) Per-device statistical functions (primary, simplest).** Put `agauss`/
`gauss`/`unif`/`aunif`/`limit` directly in a `.param` or a device/B-source
value, in `'…'` or `{…}`. `gauss(nom, rvar, sigma)` and `unif(nom, rvar)` take
a relative variation, `agauss(nom, avar, sigma)` and `aunif(nom, avar)` an
absolute one. In native or `hsa` mode, `limit(nom, avar)` gives `nom+avar` or
`nom-avar`; this server's default `kiltpsa` instead provides a three-argument
clamping `limit`. Configure the mode for the syntax the deck uses. Each device
card draws a fresh value at parse time:

```spice
R1 a b 'agauss(10k, 500, 3)'      $ 10k, ±500 absolute, /3 sigma
C1 c 0 '{unif(1n, 0.1)}'          $ 1n, ±10% relative, uniform
```

These functions are built into the numparam frontend (no build flag) and are
not available in the nutmeg/`.control` interpreter. For a distribution, re-run
the deck N times (set `.options seed=<value>`); a `run_experiments` random
`variations` entry with `simulator_draws: true` automates the N runs, giving
each its own seed, and the aggregation (guide section 'variations').

**(2) `.control` loop with `alter`** — vary within one ngspice invocation.
Inside `.control`, only `sgauss(0)` (Gaussian, mean 0, σ 1) and `sunif(0)`
(uniform [-1,1]) are built in, so scale them yourself (`agauss`/`gauss` are not
nutmeg functions here unless you `define` them first):

```spice
.control
let run = 1
dowhile run <= 100
  alter c1 = 1n * (1 + 0.1*sunif(0))
  alter r1 = 10k * (1 + 0.05*sgauss(0))
  tran 1u 1m
  $ ... store/process results ...
  let run = run + 1
end
.endc
```

Set the seed with `.options seed=<value>` or `seed=random`.

## Seeded recovery

To make the values that `agauss`, `gauss`, `aunif`, `unif` and `limit` draw
when ngspice parses the deck repeatable through the server, submit with
`execution={"simulator": "ngspice", "recoverable": true, "simulator_seed": 17}`.
The seed takes only integers `1..2147483646`; every case and retry starts from
that same seed. For each case, the server starts ngspice on a short control
script that runs `setseed <seed>` and then loads the deck, so the seed is set
after ngspice's startup and immediately before the deck is parsed. Recovery
runs ngspice without the user's `.spiceinit` and with an empty system `spinit`,
so a seed set in a startup file has no effect. Recovery supports Linux and
native Windows. It does not change the user's startup files, and it runs in the
compatibility mode set by `[simulator] ngbehavior`.

A seeded deck must contain exactly one `.op`, `.ac`, `.dc` or `.tran`. A deck
with `.noise`, `.step` or more than one analysis is refused at submission,
before any job is recorded (`recovery_seed_analysis_unsupported`), because the
seeded run writes only one plot (ngspice's current plot) to the `.raw` file and
these decks produce more than one. With or without a seed, a recoverable deck
is refused if it contains a `.control` block (`recovery_control_unsupported`),
a function that is neither a recognized built-in nor defined by `.func`
(`recovery_expression_unsupported`), or a `.load`, `.hdl`, `.verilog`, `.osdi`
or `.pre_osdi` directive or an XSPICE `A` device (`recovery_external_module`).
Any other random function, such as `trnoise`, `trrandom` or `sgauss`, is
refused (`recovery_random_unsupported`), and without a seed the five functions
above are refused too, unless the deck fixes the seed itself with
`.options seed=<positive integer>` at its top level, as a `random` entry with
`simulator_draws` writes into each case. ngspice reads a deck's own seed
option after the driver's `setseed`, so it would override `simulator_seed`; a
seeded deck that sets one is refused (`recovery_seed_unsupported`). `limit`
takes the form that the configured compatibility mode defines (see Monte Carlo
above).

This seed is separate from the `seed` of a `random` variation and from the
`seed` of a `pdk_native` variation (guide section 'sky130'). It does not turn on
the PDK's statistical models, and a request that combines it with a
`pdk_native` variation is refused (`recovery_seed_unsupported`). For resume
calls and saved tokens, see guide section 'tools'.

## .options Flags

**General:**

| Flag | Effect |
|-|-|
| `SEED=val\|random` | Random number seed |
| `TEMP=x` | Operating temperature (default 27C) |
| `TNOM=x` | Nominal temperature (default 27C) |
| `SAVECURRENTS` | Auto-save all device terminal currents |
| `KLU` | KLU matrix solver (faster for large MOS circuits) |
| `INTERP` | Interpolate output to a fixed TSTEP grid |

**Convergence:** `RELTOL` (0.001), `ABSTOL` (1e-12), `VNTOL` (1e-6), `GMIN`
(1e-12), `ITL1` (100, DC iterations), `ITL4` (10, transient iterations),
`METHOD` (`trap` or `gear`), `MAXORD` (2; Gear max 2-6), `TRTOL` (7),
`XMU` (0.5; reduce slightly to suppress ringing).

**Matrix conditioning:**
```spice
.options rshunt=1e12              $ resistor from every node to ground
.options rseries=1e-4            $ series resistor on every inductor
.options cshunt=1e-13            $ capacitor from every node to ground
```
Use `rshunt` for "no DC path to ground" errors, `rseries` when inductors across
voltage sources fail OP, `cshunt` for oscillation/noise. `AUTOSTOP` halts the
transient once all `.meas` conditions are satisfied.

## XSPICE

XSPICE adds mixed-signal simulation with code models. A-devices (the `A`
prefix) are the XSPICE code-model primitives. XSPICE is enabled in stock
ngspice builds; only the experimental `XSPICE_EXP` extras (such as the
capacitor and inductor code models and transient supply ramping) need a custom
build.

```spice
A1 [in] [out] lut1
.model lut1 d_lut(rise_delay=1n fall_delay=2n input_load=0.5p
+ table_values="0110")
```

Digital device types: `d_and`, `d_or`, `d_nand`, `d_nor`, `d_xor`,
`d_inverter`, `d_buffer`, `d_flop`, `d_latch`, `d_lut`, etc. Digital nodes use
`[name]` bracket syntax for buses.

## Key Differences: LTspice vs ngspice

| Aspect | LTspice | ngspice |
|-|-|-|
| Inline comment | `;`, or a `$` standing alone | `$` |
| B-source conditional | `IF(c,a,b)` | ternary `c ? a : b` |
| `^` operator | XOR (power is `**`) | power |
| MOSFET bulk | 4th node in a netlist (VDMOS: 3); the 3-pin schematic symbols tie it to source | always a 4th node |
| `GND` node | alias for `0` | auto-converted to `0` (disable: `set no_auto_gnd`) |
| `.tran startup` | supported | not supported (no transient soft-start) |
| Parameter sweep | `.step` | `run_experiments` `variations` (no `.step`) |
| Monte Carlo | `.step` + `mc()` | `agauss`/`gauss`/`unif` on device values (primary); or `.control` `alter` loop |
| Post-processing | — | `.control` scripting (`let`/`plot`/`write`/`fft`) |
| Default saving | saves all | `.save` (one line drops defaults; `.save all` keeps) |
| `.raw` format | mixed precision | all doubles |
| Unicode mu | replaces `u` with µ | preserves `u` |
