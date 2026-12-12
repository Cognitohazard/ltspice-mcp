`run_code` keeps the names a snippet sets for the next snippet, until the
worker is reset or replaced; the first reply after that lists the names lost
(`worker_restarted.names_lost`), and a later `NameError` on one of them says
why it is gone. A module of yours that changed on disk is read again before
the next snippet (`modules_reread`), and the names bound to it, its functions
and its classes point to the new code; one that no longer imports is listed
in `modules_not_reread` with its error. On Windows, a snippet that reaches
its `timeout_s`, or whose call is cancelled, is interrupted first and the
worker is killed only if the snippet does not stop within 5 s, as on Linux
and macOS.
