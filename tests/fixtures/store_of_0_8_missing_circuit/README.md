# A store written before 0.9.0: a job whose circuit file was missing

`.ltspice-mcp/` as the 0.8 code wrote it after one `run_experiments` call,
`circuits=[{"path": "nothere.cir", "id": "gone"}]` with
`request_id="recorded-missing-circuit"`, on a fake simulator. The file named no
circuit that was there, so the job's one case failed, and the code of that
failure was then `source_not_found`.

It is kept as written: a reader of a later release reads a job of an earlier
one without changing its format, and a code stored in it stays as recorded.
`tests/test_stored_missing_circuit_code.py` reads it.
