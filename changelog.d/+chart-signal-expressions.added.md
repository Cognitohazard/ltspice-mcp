`plot_waveform` and the `plot` recipe of `analyze_results` now draw the signal
forms the AC recipes read: `-A`, `A/B` and `1/A` of traces or node pairs on an
AC or FRA result, computed from each step's complex values, and `-A` on any
other result with a sampled axis except `.noise`. A chart of `-gain_1` on a
frequency response analysis shows the loop gain whose margin LTspice prints,
with a `stability` mark on it. A form goes to a panel of its operands' units,
and a refusal names what reads it instead: `tone` and Python for a ratio of a
transient result, the densities themselves for a `.noise` result, the chart
without `in_ltspice`, and a mark on the operand for a recipe that reads one
trace. A name a raw stores whole, such as ngspice's `v(a/b)` or a trace named
`-x`, now reads that trace on every recipe and chart instead of being read as
a form.
