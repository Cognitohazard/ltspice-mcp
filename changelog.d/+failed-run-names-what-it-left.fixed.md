A case whose simulator failed part way says what the run left. Before, its
failure began "no output generated" although the results file held the points
the run had reached. It now gives the file, how many points it holds and the
last axis value, and the call that reads them by the file's path; where no
read takes the points (ngspice did not write their count) it names the call
that reads the log. A run that finished before the simulator exited with a
failure (`quit 1` in a `.control` script) is said to have written its results,
not to have been cut short. The failure's evidence holds the same facts as `raw_left`
and `raw_left_holds`, and a stopped case of a recoverable job, which keeps its
results file, names it too. Reading such a case by its job says that it did not
count as produced, instead of that it wrote no results.
