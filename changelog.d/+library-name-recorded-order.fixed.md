A bare name on an LTspice `.lib` or `.include` card is now looked for where
the build that runs is recorded reading it, LTspice 26 and LTspice XVII each
by card head: beside the card, in the Library Search Path folders and in the
build's `lib/cmp` and `lib/sub`. Staging, the lint, `inspect` and
`verify_circuit` read the same file. A name the build would read from its own
library ahead of a file of yours, from two places whose order is not
recorded, or from a place it is not recorded reading, is refused with the
files named.
