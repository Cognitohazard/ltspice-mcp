A bare name on an LTspice `.lib` or `.include` card is now looked for where
the build that runs looks for it, in its recorded order: beside the card,
beside the deck, in the Library Search Path folders and in the build's
`lib/cmp` and `lib/sub`, as each of LTspice 26 and LTspice XVII does. Staging,
the lint, `inspect`, `verify_circuit` and the Python API read the same file.
A name the build would read from its own library ahead of a file of yours, or
from two places whose order is not recorded, is refused with both files named.
