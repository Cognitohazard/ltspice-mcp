# ngspice runs

`tran_killed.{cir,raw,log}`: ngspice 42 on Linux ran the deck of the LTspice case `raw/tran_killed` (`inputs/cases.toml`), with `.tran 1u 100 0 1u` since ngspice refuses a zero step, as `ngspice -n -D ngbehavior=kiltpsa -b -o tran_killed.log -r tran_killed.raw tran_killed.cir`, and was killed (SIGKILL) once the raw held 20 kB: the raw's header says `No. Points: 0` over the records it holds, and the log stops after the initial transient solution.
