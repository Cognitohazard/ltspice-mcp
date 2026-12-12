A sheet that places a part whose symbol the server cannot use (no `.asy`
file of its name is found, or the file found does not read) now gets one
finding per symbol, naming every part that places it, where each is, and
the folders searched or what is wrong with the file. Before, the replies
said it in several differing ways, sometimes as "not found" for a file that
was found, and `edit_schematic` failed with an unexpected error on a symbol
file it could not read. On such a sheet, `verify_circuit` and a run's
circuit checks now gather the wire ends, labels and pins that may be on the
unknown pins into one finding per rule, which keeps every place and names
the parts whose pins are not known, instead of reporting each as loose: a
sheet with many such ends was cut, and its labels were said to be missing
from the netlist when they may not be. `edit_schematic` names every such
symbol when it refuses a sheet, and `inspect(kind="components")` lists them
under `unresolved_symbols`.
