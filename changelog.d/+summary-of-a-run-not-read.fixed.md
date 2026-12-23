`analyze_results` with the `summary` recipe no longer says
`results_hold_no_point: true`, with `outcome: complete`, for a job's run whose
results file it did not read: a run that failed part way, whose simulator was
killed, or that met its time limit. Such a run is a `raw_not_produced` row of
`coverage.missing_cases`, as in every other recipe. The field is given only
for a results file that was read and holds no point, so the summary of a log
read by its own path does not have it either.
The reply still says how such a run ended, as its record and log tell it. A
text results file that declares no point and holds values, as an ngspice run
that did not end leaves one, is said as `results_not_read` and refused with
`raw_count_not_written`, not said to hold no point.
The call that refusal names says that the run did not end.
