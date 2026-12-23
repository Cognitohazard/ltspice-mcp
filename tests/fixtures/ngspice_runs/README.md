# ngspice runs

`tran_killed.{cir,raw,log}`: ngspice 42 on Linux ran the deck of the LTspice case `raw/tran_killed` (`inputs/cases.toml`), with `.tran 1u 100 0 1u` since ngspice refuses a zero step, as `ngspice -n -D ngbehavior=kiltpsa -b -o tran_killed.log -r tran_killed.raw tran_killed.cir`, and was killed (SIGKILL) once the raw held 20 kB: the raw's header says `No. Points: 0` over the records it holds, and the log stops after the initial transient solution.

## Runs that fail part way

`42/` holds what ngspice 42 on Linux (the Ubuntu package) wrote, and `47/` what ngspice 47 did, built from the official source archive on Linux (`./configure --disable-debug --without-x --with-readline=no`). Each file is `<deck>.<form>.raw` or `.log`, of the deck beside this README, run as `ngspice -n -D ngbehavior=kiltpsa -b -o <deck>.<form>.log -r <deck>.<form>.raw <deck>.cir`; `ascii` was run with `SPICE_ASCIIRAWFILE=1`. Every deck exits with status 1 but `whole`, `retry`, `failedlater` and those that end with `quit 0`.

| Deck | What it does | What the two versions left |
|-|-|-|
| `tranfail.cir` | a transient whose time step collapses at 1 ms of 2 ms | 1037 points; 42 declares 0, 47 declares 1037 |
| `dcfail.cir` | a DC sweep with no operating point at 0.6, its 7th value | 6 points; both declare 0 |
| `optran.cir` | an operating point, then the transient of `tranfail` | a plot of 1 point, then 1037; 42 declares 1 and 0, 47 declares 1 and 1037 |
| `tranopfail.cir` | a transient with no operating point | a header that declares 0, and nothing after it |
| `dcthentran.cir` | the sweep of `dcfail`, then a transient with no operating point | the sweep's plot, which declares 0 and holds 6 points, then an empty transient plot |
| `whole.cir` | a transient that finishes | 2008 points, declared |
| `retry.cir` | a `.control` script: the transient of `tranfail`, then the same deck with the cause removed | 2008 points, declared, of a run without the cause; the log names the failure of the first run |
| `failedlater.cir` | the deck run whole, then again so that it fails, and the first results written | 2008 points, declared; the log names the failure of the later run |
| `quit1.cir` | a transient that finishes, then `quit 1` | 2008 points, declared |
| `opthenfail.cir` | `op`, then the transient that fails, written, then `quit 0` | 1037 points, declared |
| `lastfails.cir` | the deck run three times: it fails at 1 ms, finishes, and fails at 0.5 ms; the last results written, then `quit 0` | 538 points, declared |
| `failthenac.cir` | the transient that fails, then a sweep of 10 frequencies; the transient written, then `quit 0` | 1037 points, declared |
| `failthenaslong.cir` | the same with a sweep of 1037 frequencies | 1037 points, declared |
| `bothfail.cir` | the deck run twice: it fails at 1 ms, then at 0.5 ms; the last results written, then `quit 0` | 538 points, declared |
| `opthenempty.cir` | `op`, then the deck's transient, which fails before its first solution | no point; the header stops after `Variables:` |

A log opens each run with `Doing analysis at TEMP`, writes `No. of Data Rows` as each plot ends, and names a failure once, after the run's analyses. 47 writes that count for the failed transient too, right before the failure; 42 does not.

A `Command:` line in the header names the version from 44 on; 42 writes none.
