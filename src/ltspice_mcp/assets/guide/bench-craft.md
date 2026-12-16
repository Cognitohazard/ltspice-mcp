---
name: bench-craft
kind: task
description: >
  Measuring an amplifier's open-loop gain, bandwidth, phase margin, supply
  current or step response: establish the operating point, close a DC servo
  for open-loop AC, check the result, render benches from one parameter
  dictionary, and get measurements out of ngspice.
---

# Measurement bench craft

Author the bench from one parameter dictionary, establish the operating point,
then measure.

## The operating point comes first

An amplifier with 60-100 dB of DC gain multiplies any input offset by
1,000-100,000. Driving both inputs from ideal DC sources at the same potential
does not put the output at mid-rail, because the amplifier's own input-referred
offset (even tens of microvolts) drives the output to a supply rail. The gain,
bandwidth and phase you then measure are those of a saturated transistor stack,
and they do not describe the amplifier in its linear region. The symptoms are
DC gain tens of dB lower than expected, an `.op` output voltage within ~100 mV
of either rail, and device operating regions in triode or cutoff where
saturation was intended.

Always check `V(out)` in the `.op` result before trusting an AC sweep. If it is
not near the intended quiescent level, the measurement is invalid.

## DC servo for open-loop AC analysis

The standard bench closes the loop at DC only. The inductor carries the DC
feedback, and the capacitor holds `inn` at AC ground:

```spice
* loop closed at DC through a large inductor; AC drive on inp
LFB  out  inn  1T        ; 1 TH: a short at DC, 6.3 GOhm at 1 mHz
CFB  inn  0    1         ; 1 F: open at DC, 160 Ohm at 1 mHz
VIP  inp  0    DC {CM} AC 1
* LFB, from below: at FSTART its reactance must stay far above the output
*   resistance of out, which it loads. From above: 1 TH is the largest
*   recorded; up to it LTspice adds no conductance across an inductor in AC.
* CFB, from above: LTspice puts 1e-12 S per farad across every capacitor at
*   the operating point (1 pS here, 1 S at 1 TF); keep that far below the
*   conductance of the node the servo closes on. From below: the servo
*   corner, 1/(2*pi*sqrt(LC)), 0.16 uHz here, must stay far below FSTART.
* sweep from FSTART = 1 mHz or above; there V(out)/V(inp,inn) is the
* open-loop gain
```

At DC the feedback forces the output to the level that zeroes the input
differential, so the amplifier settles at its own correct operating point.
Above the corner the loop is open, and `V(out)/V(inp,inn)` is the true
open-loop transfer function. The denominator is the measured input
differential, so the capacitor's impedance does not enter the result. The load
of `LFB` on `out` does: 6.3 GΩ at 1 mHz, rising with frequency.

These values need no `.options` line on LTspice 26, LTspice XVII or ngspice,
where the bench was run; on QSPICE and Xyce it has not been run. Do not make
`CFB` larger. On LTspice 26 and XVII alike, a 1 TF capacitor carries 1 S at the
operating point (`Gfarad`, guide section 'ltspice'), so at DC it shorts the
feedback node to ground and moves the amplifier off its operating point.
Around an amplifier of 60 dB, a bench with a 1 TF `CFB` read -101.7 dB at
1 mHz on both builds.

## Reading and checking the result

- Gain: magnitude at the lowest swept frequency; sweep from well below the
  dominant pole.
- Unity crossing: use the first 0 dB crossing; verify there is only one, or
  evaluate phase at every crossing, because a later crossing can have an
  unstable mode that a reading of only the first crossing misses.
- Phase: unwrap before computing margin; wrapped (modulo-360) phase can show
  a margin that is not there.
- Supply current: measure the supply source current at the `.op` point instead
  of summing device currents.
- Compare measured DC gain with `gm*ro` expectations. A shortfall of roughly
  25 dB usually means an error in the bench rather than in the amplifier.
- Re-run one point at twice the sweep density. If gain or phase margin
  changes, the difference is an artifact of the sweep density or
  interpolation.

## Render benches from one parameter dictionary

Keep DUT pin order and run conditions in the dictionary instead of copying
them through dozens of decks. A useful dictionary has `DUT_INCLUDE`,
`DUT_INSTANCE`, `VDD`, `VCM`, `CL`, `TEMP`, and analysis limits such as
`FSTART` (1 mHz or above with the servo), `FSTOP`, or `TSTOP`. Fill the
`@NAME@` placeholders below in your own code, preserve SPICE `{PARAM}` braces,
and reject output that still contains an `@NAME@`. Keep the title first and
`.end` last. Choose include paths (absolute or deck-relative) explicitly.

### Operating-point and supply-current archetype

Use the same servo as the AC bench so `.op` proves the exact bias that the AC
run will linearize. Read `V(out)`, device regions, and `I(VDD)`; the sign of a
source current follows the source orientation.

```spice
* generated operating-point bench
.include @DUT_INCLUDE@
.param VDDV=@VDD@ VCMV=@VCM@ CLV=@CL@
.temp @TEMP@
VDD  vdd 0 {VDDV}
VIP  inp 0 DC {VCMV}
@DUT_INSTANCE@
CL   out 0 {CLV}
LFB  out inn 1T
CFB  inn 0 1
.op
* LTspice: nothing to add; the server asks LTspice 26 for the device table
* ngspice: .save V(out) I(VDD) @m1[gm] @m1[gds] @m1[id]
.end
```

### Open-loop AC archetype

Keep the DUT instance, load, temperature, and servo identical to the `.op`
deck. Single-ended `AC 1` makes `V(out)/V(inp,inn)` the unambiguous loop gain;
use the differential denominator even when it is numerically one. The same
expression is a `stability` signal and a `plot_waveform` signal, so the chart
draws the gain the margin was read from.

```spice
* generated open-loop AC bench
.include @DUT_INCLUDE@
.param VDDV=@VDD@ VCMV=@VCM@ CLV=@CL@
.temp @TEMP@
VDD  vdd 0 {VDDV}
VIP  inp 0 DC {VCMV} AC 1
@DUT_INSTANCE@
CL   out 0 {CLV}
LFB  out inn 1T
CFB  inn 0 1
.ac dec @POINTS_PER_DECADE@ @FSTART@ @FSTOP@
.save V(out) V(inp) V(inn) I(VDD)
.end
```

For balanced drive, each line below replaces the line of the same name in the
open-loop AC bench, and `VIM` is added; the inductor stays the only DC
feedback path:

```spice
* balanced drive for the open-loop AC bench
VIP  inp 0 DC {VCMV} AC 0.5 0
VIM  ndrive 0 DC 0 AC 0.5 180
CFB  inn ndrive 1
```

Compute gain and phase from `V(out)/V(inp,inn)` (the `signal` of `stability`
or a `bode_*` recipe, as written) and apply the checks under "Reading and
checking the result".

### Closed-loop transient and load-step archetype

Use ordinary resistive feedback for a closed-loop transient bench; the DC-only
servo is for open-loop characterization. Parameterize both the command
step and the load step so one renderer covers settling and load regulation.

```spice
* generated closed-loop transient bench
.include @DUT_INCLUDE@
.param VDDV=@VDD@ VLO=@VIN_LO@ VHI=@VIN_HI@ CLV=@CL@
.temp @TEMP@
VDD   vdd 0 {VDDV}
VIN   inp 0 PULSE({VLO} {VHI} @TDELAY@ @TRISE@ @TFALL@ @TON@ @PERIOD@)
@DUT_INSTANCE@
RFB   out inn @RFB@
RG    inn 0 @RG@
CL    out 0 {CLV}
ILOAD out 0 PULSE(@ILOAD_LO@ @ILOAD_HI@ @TDELAY@ @TRISE@ @TFALL@ @TON@ @PERIOD@)
.tran 0 @TSTOP@ 0 @MAXSTEP@
.save V(inp) V(out) I(VDD) I(ILOAD)
.end
```

Before extracting slew or settling, make sure the step does not drive the
amplifier into overload.

## ngspice batch-output practice

On ngspice a top-level `.meas` is skipped and its value is absent from the
result (guide section 'ngspice'). Prefer saved traces and `analyze_results`
recipes; where a measurement has to run inside ngspice, use the dot-less
interactive `meas` command in a `.control` block:

```spice
.control
run
meas ac gain_10 find vdb(out) at=10
meas ac unity when vdb(out)=0 cross=1
.endc
```

If you use `wrdata`, its columns repeat the scale vector for every dumped
vector, so dumping `V(out)` and `I(VDD)` yields `scale, V(out), scale, I(VDD)`
instead of one shared scale followed by both values. Parse repeated
scale/value groups. `wrdata` writes only the text table, and a `wrdata` in the
deck stops `run_experiments` from adding its own `write`, so add an explicit
`write` too if `analyze_results` needs a rawfile.
