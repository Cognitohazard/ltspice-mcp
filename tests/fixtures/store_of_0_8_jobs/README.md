# A working folder as 0.8.0 left it: four jobs, one of them recoverable and interrupted

The circuits and `.ltspice-mcp/` as the code of the `v0.8.0` tag wrote them,
in `/tmp/store-of-0.8`, through its MCP server over stdio with ngspice 42 on
Linux. One server session sent, each with `execution.simulator = "ngspice"`
and `wait_s = 60`:

- `request_id="old-completed"`: `divider.cir` swept over `R1` = 1k, 2k, with
  an attached `value` analysis of `V(out)`. Completed.
- `request_id="old-failed"`: `broken.cir`, whose diode names no model. Its one
  case did not run; the job is `completed_with_failures`.
- `request_id="old-recoverable-done"`: `divider.cir` with
  `execution.recoverable = true`. Completed.

A second session sent `request_id="old-interrupted"`, `slow.cir` with
`recoverable = true` and `wait_s = 0`, and ended at once. The server stopped
before the case was launched, so the recovery journal still holds the job's
prepared candidate.

It is kept as written: a reader of a later release reads, replays and
resumes a job of an earlier one without changing its format.
`tests/test_stores_of_earlier_releases.py` reads it, moving the absolute
paths and the ngspice build its records name to the test's own folder and
host without changing a key.
