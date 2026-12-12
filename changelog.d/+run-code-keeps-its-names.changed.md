`run_code` keeps the names a snippet sets for the next snippet, until the
worker is reset or replaced; the first reply after that lists the names lost
(`worker_restarted.names_lost`), and a later `NameError` on one of them says
why it is gone. When a module of yours changes on disk, all your modules are
read again before the next snippet (`modules_reread`), and the names bound to
them, their functions and their classes point to the new code; a name whose
module no longer imports, or no longer defines it, is unbound, and
`modules_not_reread` gives the error. On Windows, a snippet that reaches
its `timeout_s`, or whose call is cancelled, is interrupted first and the
worker is killed only if the snippet does not stop within 5 s, as on Linux
and macOS.
