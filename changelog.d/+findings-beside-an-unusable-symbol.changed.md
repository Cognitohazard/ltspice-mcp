The `unresolved_symbol` finding of `verify_circuit` is now one per symbol,
not one per part: its parts are in `evidence.refs` (was
`evidence.instances`), with `evidence.searched` or `evidence.problem`. On a
sheet with a part whose symbol cannot be used, `dangling_wire_end`,
`dangling_label`, `floating_pin`, `a_device_open_pins` and
`unjoined_crossing` each give one finding with every place in
`evidence.coords`, a `count`, the parts in `unknown_pins`, and pins named
`part.pin`. A run's `symbol_not_found` row no longer has a `remedy` field:
the reply's hint says the remedy.
