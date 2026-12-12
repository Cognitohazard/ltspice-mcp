An `inspect` entry is one of two forms by `ok`, and the Python API answers
only the fields of an entry's own form. Reading `data` of a failed query's
entry now raises `KeyError` naming the form (`ok=False`) and its fields,
where it read as an empty answer (`entry["data"]["components"]` was `[]`, as
if the circuit had no components), and `entry.get("data")` gives `None`.
Reading `error` of an answered entry raises the same way. A failed entry's
`error` and an answered entry's `data` read as before. The tool's replies are
unchanged.
