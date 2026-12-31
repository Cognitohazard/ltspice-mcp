# A recoverable job interrupted before launch, as a development build before 0.9.0 wrote it

The circuit and `.ltspice-mcp/` as the code of commit `54ea04b` wrote them, in
`/tmp/store-of-a-dev-build`, through its MCP server over stdio with ngspice 42
on Linux: one `run_experiments` call, `slow.cir` with
`execution = {"simulator": "ngspice", "recoverable": true, "wait_s": 0}` and
`request_id="dev-interrupted"`, after which the session ended. The server
stopped before the case was launched, so the recovery journal holds the job's
prepared candidate, which carries `"deck_names_xvii": null`.

It is kept as written: a reader of a later release resumes a job of an
earlier one without changing its format. `tests/test_stores_of_earlier_releases.py`
reads it.
