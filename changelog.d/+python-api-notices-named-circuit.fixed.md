A script through the Python API now lists and loads a circuit it names, as a
tool call does: a call whose `path` or `netlist` names a circuit file puts it
in the recent-circuits index, so `jobs(action="list")` lists it, and loads the
jobs the store holds for it, so a session started after a restart answers for
them. A tool call refused for its arguments no longer notes the circuit it
names.
