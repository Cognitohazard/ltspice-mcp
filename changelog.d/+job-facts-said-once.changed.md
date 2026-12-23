A wait, a run receipt and a resume now send each observation of a job, each
row of what its circuit checks did not read (`circuit_checks.not_checked`)
and each failure's recovery hint by its code once the session was sent them
in full: an observation as `{code, kind, said_before}`, a `not_checked` row as
`{circuit, check, reason, said_before}`, and a failure with
`hint_said_before` in place of its `hint`. Two observations of one code in a
reply are both sent whole. `jobs(action="status")`, a replay of
`run_experiments` and the Python API send them in full.
