Refusals now name a way on that works for the request they refuse:

- A result file read by path whose header does not name the simulator that
  wrote it is refused on every route that reads it (`analyze_results`,
  `inspect`, `plot_waveform`) with the `dialect` argument and a read that
  names it, instead of a job-status call the caller had no job for. Its parser
  code is `dialect_not_named`; the reply code stays `result_unreadable`.
- A `jobs(action="resume")` that runs nothing names the call that runs the
  cases it left out by default (`retry_failed=true`, `retry_cancelled=true`,
  or both), or says that nothing can be run again. It no longer points to
  `analyze_results`.
- A resume of a job that was not submitted as recoverable states the job as
  it was read (its status, type, counts and runs) instead of `unknown` and
  zeros, and names the submission that makes a job resumable: its request
  again with a new `request_id` and `execution.recoverable` set.
- An unknown argument close to an argument of another meaning is offered only
  with what each offered argument means: `execution.timeout_s` is answered
  with `run_timeout_s` and `wait_s`, each with what it bounds. A plain
  misspelling, or a name with a `_` dropped or added, is still offered alone.
