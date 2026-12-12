The Python API raises one exception class for a refused call, `ApiCallError`, with the code, hint and message a tool call gives for the same refusal:
- An operation that meets one of the server's own errors (`PathSecurityError`, `JobNotFoundError`, `ResultError`, ...) raises `ApiCallError` with that error as its `__cause__`, where it raised the server's error itself.
- Any other exception inside an operation raises `ApiInternalError`, code `internal_error`, with the tool call's message and the fault as its `__cause__`, where the fault propagated as it was.
- `ApiValidationError` and `ApiInternalError` are subclasses of `ApiCallError`; `ApiValidationError` is still a `ValueError`, and carries code `invalid_arguments` and the reference lookup as its hint.
- `ApiCallError.code` is always set, and the new `hint` (the recovery step, also a note on the exception) and `suggestions` attributes are the tool call's; a refused path no longer gets its own note.
- A failed `edit_schematic` transaction (`op_failed`, `revision_conflict`, `expected_sha256_required`) raises `ApiCallError`, where it was returned.
- A read of a `RawResult` (`trace`, `value`, `axis`, `steps`, `step_count`, `table`, `compare`) and `measurements` refuse with `ApiCallError`, where they raised `ResultError`.
- What a read of an 8-bit file or of a job record another process holds says is part of the message, where it was a note.
- A circuit file that is not there is `circuit_not_found` wherever a call names one to read: the code `source_not_found` of a `run_experiments` case is renamed, and `inspect` and `verify_circuit` no longer report it as `internal_error`, `read_error` or a reference read as empty. A job recorded before this release still replays `source_not_found`.
