A results file of an ngspice run that failed, read by its path, says
`run_stopped_on_failure` and quotes the line of ngspice's log that ended the
analysis. Before, a transient that ngspice 44 or later ended on a failure read
as a finished run, because those versions write the point count of such a run
too, and other failed runs said only that they had not ended. Without the log
of its run, a transient of those versions now says `run_end_unknown`, whether
it finished or failed.
