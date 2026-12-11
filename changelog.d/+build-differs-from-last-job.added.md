A `run_experiments` request that names no build, or only a simulator family,
now carries a `build_differs_from_last_job` observation when the last job on
one of its circuits ran another build of the simulator. It names both builds,
their executables and what the earlier job's runs reported, and, where the
session offers it, the `execution.simulator` value that runs the earlier
build. Builds are told apart by their executables, so two builds that report
the same version are not taken for one. The note is said in full once and by
its code on later waits; `jobs(action="status")` and the Python API give it in
full.
