A path you give to `inspect`'s `measurements` and `native_tables` views, to
`api.measurements` or to `api.device_op_points` is a log only when it ends in
`.log` or `.fail`, in any letter case, as in `analyze_results`. Any other path
is a results file, read with the log of its run. A log you keep under another
name, such as `run.out`, was read before and is now refused: give a copy that
ends in `.log`.
