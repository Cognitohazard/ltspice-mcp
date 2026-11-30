A run's diagnostics now read more of what LTspice XVII writes in its log: each
`Unrecognized parameter ... -- ignored` line after a `.model` error, a stray
`.ends` and a voltage source with no value (`Missing value, assumed 0V @ DC`)
are named as a condition instead of left unclassified, and a stepped
measurement row whose value is not finite (`(-1.#INFdB,0°)`) is read as
measurement output. A form feed inside a card no longer splits the card into
two log lines.
