A results file of an ngspice run that failed, read by its path, says
`run_stopped_on_failure` and quotes the line of ngspice's log that ended the
analysis. Before, a transient that ngspice 44 or later ended on a failure read
as a finished run, because those versions write the point count of such a run
too, and other failed runs said only that they had not ended. Without the log
of its run, a transient of those versions now says `run_end_unknown`, whether
it finished or failed. Where a `.control` script runs the deck again, so that
the log holds a failed run and a finished one, the results are those of the run
that logged as many points; where that does not tell them apart, the read says
`run_end_unknown`. A read by job says the same, also where the script ended with
`quit 0` and the job counts the case as produced. A results file whose first plot declares no point, and which
holds points all the same, is no longer summarised as one that holds none.
