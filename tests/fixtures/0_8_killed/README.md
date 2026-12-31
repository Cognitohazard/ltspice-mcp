# A job 0.8.0 left after its process was killed mid-run, before and after a 0.8.0 read

This folder is the circuit and `.ltspice-mcp/` as the code of the `v0.8.0` tag
wrote them, in `/tmp/store-of-0.8-killed`, with ngspice 42 on Linux. A Python
process ran `Api(...).run_experiments(request_id="old-killed",
circuits=[{"path": "long.cir"}], execution={"simulator": "ngspice", "wait_s": 0})`
on `long.cir` (the deck of `tests/fixtures/ngspice_runs/tran_killed.cir`), and
the process and its ngspice were killed once the case's raw held 20 kB. The
job is not recoverable; its one case is `running` with the partial raw and log
of the killed run on disk.

`../0_8_rescued/` is the same folder after a second 0.8.0 process read the job
once with `jobs(action="status")`: 0.8.0 found the raw's header valid and
stored the case as produced, with the observation `unpersisted_runs_recovered`.

Both are kept as written. `tests/test_stored_killed_run.py` reads them, moving
the absolute paths they name to the test's own folder without changing a key.
