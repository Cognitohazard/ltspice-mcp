`inspect`'s `measurements` and `native_tables` views, `api.measurements` and
`api.device_op_points` now take a results file's path (`result.raw`) and read
the log of its run, as `analyze_results` does. They read the results file itself
as a log before, and refused it with "Invalid captured log encoding". A results
file with no log is refused with the name of the log looked for, and one whose
log is another run's with why it is; `native_tables` no longer answers either
with an empty table. These refusals of a file read by its path no longer point
to a job.
`analyze_results` now reads a `.fail`, the log of an LTspice run that exited
with a failure, by its `path`; it took that file for a results file before and
refused it.
