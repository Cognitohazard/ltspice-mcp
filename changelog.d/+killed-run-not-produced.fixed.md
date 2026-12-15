A case whose run was killed with the process running its job (a crash, a
killed server or script, a shutdown) no longer counts as produced because the
run's raw and log are on disk: both simulators write a raw's header and a log
as a run starts. A case now counts as produced after its process stopped only
when the server recorded that its run ended, and the files it recorded are
unchanged. Any other such case fails with `server_restarted`; its evidence
says why (`run_end`) and names the raw the run left (`raw_left`), and the
reply says how to run it again: submit the circuits again with a new
`request_id`, or, for a recoverable job, resume it.
