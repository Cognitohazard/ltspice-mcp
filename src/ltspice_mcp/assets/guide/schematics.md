---
name: schematics
description: >
  Building or editing an LTspice `.asc` schematic: the workflow, symbol pin
  offsets, MOSFET orientation, and layout practice.
---

# LTspice `.asc` Schematics

## Building and editing a sheet

Settle the design as a netlist first, then build the sheet, which is for
presentation and review. Edit `.asc` files only through `edit_schematic` (or
LTspice's GUI), because it routes wires orthogonally and checks pin collisions
and junctions. `edit_schematic(path=..., base="blank", ops=[...])` starts a new sheet;
every mutation below is an entry in its `ops` list. The ops are applied
together, and the first one that fails aborts the batch with nothing written,
so batch a whole build into one call. Place components with the
`add_component` op. The response's `touched` view lists their placed pins and
nets, and `warnings` reports any overlap. A pin on a net that no label names
has no `net`; with a `compare`, it has `net_export`, the name LTspice's
export gives it (`N001`). `inspect(queries=[{"kind": "symbol", "name": ...}])` previews the same geometry
before you place anything (pass `rotation` when you know the placement, to get
that one instead of all eight), and lists every attribute the symbol has
(`Prefix`, `SpiceModel`, `Value`, `SpiceLine`, `ModelFile`). These attributes
hold the model name and parameters that an instance is netlisted with.
Change a directive or comment with `replace_directive`, which keeps its place
on the sheet; a `regex:` instruction saves typing the old text. To change one
value, such as one `.param` in a block of several, give `find` (the words as
the text reads them, found once) and `text` (the words that replace them);
`instruction`, or `x` and `y`, narrow where `find` is looked for. The
result's `undo` is the op that puts the old words back.

### Finding the sheet the user has open

When the user says "this circuit" and names no file, find out what they have
open with `inspect(queries=[{"kind": "open_in_ltspice"}])`. It lists the sheets and netlists
open in LTspice and marks the one in front `active`. Work on that path as on
any other. A sheet with `differs_from_file: true` has changes in the window
that are not in the file, so a run would simulate something other than what
they see. Tell them, and ask whether to keep those changes; `edit_schematic`
saves or drops them with `open_window` (guide section 'schematics',
heading 'Edits and unsaved changes in an open LTspice window').
`only_in_window` and `only_in_file`
list the `.asc` lines where the two differ, as LTspice writes them, so a wire
can be divided or turned otherwise than in the file; a part whose value changed
appears in both, once with each value. They hold 25 entries a side; past that,
`difference_omitted` counts the rest, and the same query with that `path` and
`pid` pages through every entry. Use them to tell the user what is unsaved,
and do not treat them as the circuit to work on.
`not_in_window` lists `.asc` lines of the file that the window lacks, all or
part of each, because LTspice 26.1.1 leaves them out when it opens a sheet: all
but the last label on a point, a part whose symbol it does not find, and some
wires. It is not a change of the user's and does not stop an edit, but a save
from the window removes those lines from the file, so tell the user. A wire
listed there may instead be one the user deleted in the window; the reply's
`hint` or `note` says how to delete it from the file too.

### Showing a sheet in the user's LTspice

When they ask to see a sheet you built or changed, `verify_circuit(path=<path>,
in_ltspice=true)` opens it in their LTspice window, in front. If the reply's
`ltspice` block has `differs_from_file: true`, the window already had the
sheet open and shows an older copy than the one you checked, so tell them and
settle it with `open_window` (guide section 'schematics',
heading 'Edits and unsaved changes in an open LTspice window') once they choose.
With no LTspice window open, `in_ltspice` starts LTspice (`started: true` in
the block), and LTspice comes to the front of their screen. Pass it only when
they asked to see something there, never to check your own work. If the block
reports that none was started, starting is turned off
(`[schematic] start_ltspice`), so ask them to open LTspice.

### Plotting a run by clicking the sheet in LTspice

When they want to plot nets by clicking the sheet in LTspice, show them a run
of the sheet with `plot_waveform(job_id=..., signals=[...], in_ltspice=true)`
on a job that ran an `.asc`. The run's results are written beside the sheet
under its name, replacing the results and log there, and opened from the
sheet, which makes LTspice tie the plot to the sheet. The reply's `ltspice`
block then names the `sheet` and has `tied: true`, and a click on a net in the
sheet plots it. The copy is the one `jobs(action="place_beside_sheet", job_id=<job_id>)` makes,
and the block's `not_checked` and `left_in_place` say what it did not check
and which of the sheet's result files from another run it left beside it. A
sheet changed since the run is not given its results: the run opens on its
own instead, and the block's `not_placed` says why and what to do (run the
sheet again). Results already beside a sheet under its name, as a run in LTspice
leaves them, open the same way when you pass them as `path`. LTspice reads
a plot only when it opens it, so a plot of these results that is already open
is closed and reopened, and the block reports `reopened: true`. Traces the
user added to that plot by hand are lost, so tell them if they had been
working in it. LTspice also looks for a sheet's results
only when it opens the sheet, so a sheet it opened before it had results is
closed and reopened too (`sheet_reopened: true`), which clears its undo
history in LTspice. This is done only when the sheet in LTspice matches the
file. If it has changes that are not in the file, the sheet stays open and the
plot opens separately, with `tied: false` and `differs_from_file: true` in the
block. Ask the user whether to keep those changes, then call
`edit_schematic(path=<path>, expected_sha256=<expected_sha256>, ops=[], open_window="save")`,
or with `"discard"` (guide section 'schematics',
heading 'Edits and unsaved changes in an open LTspice window'). After
`"discard"`, showing the run again ties
the plot to the sheet. After `"save"`, the sheet holds their changes, so a new
run of it opens tied to it. A netlist's run has no sheet to
tie to and opens as a separate plot; it is also closed and reopened if it was
already open.

### Putting a run's results beside the sheet

A run's results stay in the job's folder, which LTspice never looks in, so a
sheet's run leaves nothing beside the sheet; its receipt says so
(`results_not_beside_sheet`). When the user wants a run as the sheet's own
results, to open it in LTspice themselves, `jobs(action="place_beside_sheet",
job_id=..., case_id=...)` copies that case's results beside the sheet under
its name, replacing any there, without opening anything. It does the same for
a netlist, beside which LTspice also writes a netlist's results; the
reply's `not_checked` says when LTspice's window opens results put there, so
tell the user. It refuses a case whose
circuit has changed since the run, since the results would not match it; a
netlist with a sheet of its name beside it (`results_belong_to_sheet`),
since LTspice shows that file as the sheet's run: run the sheet, or copy the
netlist under another name; and a case of a job whose runs have not all
finished (`job_not_terminal`; `jobs(action="wait", job_id=..., wait_for="runs")` first),
although a finished case can be read before then.
When the user wants that before the run starts, pass
`execution={"results_beside_sheet": true}` to `run_experiments` instead: each
sheet's results are copied beside it as the runs finish, and the receipt's
`results_placed_beside_sheet` or `results_not_placed` says what happened. It
takes LTspice runs of sheets and netlists with one case per results file
(`foo.asc` and `foo.net` share `foo.raw`), so for a sweep, copy the chosen
case afterwards with the action.
A case with variations shows values the sheet does not; the reply's
`assignments` lists them, so tell the user. A plot with no sampled axis (a
stepped `.op`, say) has no chart, and `plot_waveform(..., in_ltspice=true)`
still puts it beside the sheet and opens it there, with no traces named.

### LTspice's own MCP server

LTspice ships its own MCP server, which a session may have beside this one
(its tools include `set_design_content` and `start_simulation`). It acts on
the copy in the LTspice window instead of the file. Make edits with
`edit_schematic`. A sheet changed through LTspice's server changes only in the
window, and `edit_schematic` then refuses that sheet until the window's copy is
saved or dropped with `open_window` (guide section 'schematics',
heading 'Edits and unsaved changes in an open LTspice window').
A run started through LTspice's server simulates the window's copy and leaves
no job, so run with `run_experiments`. When one of its tools reports that it
could not start or attach an LTspice instance, no LTspice window is open. Do
not try its `start_headless`; show the user what they asked for with
`in_ltspice`, which opens one.

### Edits and unsaved changes in an open LTspice window

LTspice does not read an open file again, so when the user has a sheet open in
LTspice (Windows, LTspice 26.1 or later), the server shows each commit to it
in that window as one step of its undo history. A commit's reply lists the
window under `open_in_ltspice`, and `shown: true` means the user already sees
the edit.
If the window does not take the edit, the server closes the sheet there and
opens it again from the file, which clears its undo history in LTspice; the
entry then says `reopened: true`. `shown: false` means that failed too, so the
window still shows the old sheet and a save from it would overwrite yours.
Ask the user, then drop that copy with `open_window="discard"` (below), quoting
the reply's `sha256`, which opens the file there. An edit that fails with `open_window_differs` wrote nothing, because the
window's copy differs from the file. Ask the user whether to keep the changes in
their window, then call `edit_schematic` with `ops=[]`, the same
`expected_sha256` and their choice in `open_window`. With `"save"`, LTspice saves
the sheet as Ctrl+S would, and the reply gives the file's new `sha256`; what
the file had and the window did not show is then gone from the file and listed
under `removed_from_file`. With
`"discard"`, the server closes the sheet there without saving and opens it
again from the file, so their changes are gone and the file is unchanged. Read
the sheet again before you resubmit. Pass `open_window` only with the user's
answer, because `"save"` writes their unsaved work into the file and
`"discard"` throws it away. When the sheet is open in more than one LTspice
window and each holds a different copy, the refusal lists them by process. Ask
the user which copy to keep and pass that process as `window_pid` with
`"save"`. The other windows are then handed the saved sheet, so their copies
are gone, and `"discard"` drops every copy. Every `open_window` call quotes the
file's `sha256` as `expected_sha256` and is refused without it: after a refused
edit the one that edit sent, after a commit the reply's, and otherwise the
`sha256` that `inspect(queries=[{"kind": "open_in_ltspice", "path": ...}])` with the sheet as `path` gives.

Open LTspice windows are looked for only in programs named `LTspice.exe` and in
the LTspice executables the server runs (`[simulator] path`,
`[simulator.executables]`, a detected install) that have `ltspice-mcp-bridge.exe`
beside them. A window of an LTspice 26.1 that runs under another name is not
seen, and an edit is not checked against it, until that program is configured
with a bridge beside it.

### Component attributes and bus notation

- Component attributes: Value, Value2, SpiceLine, SpiceLine2. A part's own
  `Prefix` replaces its symbol's element letter on export, on both builds, so
  `Prefix X` with the subcircuit's name in `Value` makes a resistor or MOSFET
  symbol a subcircuit call (`X§R2 ... mysub`) without a new symbol file.
- Bus notation: `Data[0:7]` creates 8 nets. The bus is cosmetic, because the
  netlister flattens it to individual nets.

### Common symbol pin offsets (at R0)

| Symbol | Pins (name: x,y) | Size (WxH) |
|-|-|-|
| nmos | D:(48,0) G:(0,80) S:(48,96) | 48x96 |
| pmos | D:(48,0) G:(0,80) S:(48,96) | 48x96 |
| voltage | +:(0,16) -:(0,96) | 64x80 |
| current | +:(0,0) -:(0,80) | 64x80 |
| res | A:(16,16) B:(16,96) | 32x80 |
| cap | A:(16,0) B:(16,64) | 32x64 |

Rotations transform pin (x,y) as: R90→(-y,x), R180→(-x,-y), R270→(y,-x), M0→(-x,y), M90→(y,x), M180→(x,-y), M270→(-y,-x). Use `inspect(queries=[{"kind": "symbol", "name": ...}])` for exact positions.

A pin is addressed as `REF.PIN` (`M1.D`) by its name. When no pin has that name
and it is all digits, it is the pin's 1-based SpiceOrder, the terminal number a
netlist uses, so `X1.2` reaches the second pin of a block whose pins are
lettered. Names are matched first because some symbols name their pins `1`/`2`
in an order that need not be their SpiceOrder. `inspect(queries=[{"kind": "symbol", "name": ...}])` lists
each pin's `name` and `order`.

**3- vs 4-terminal devices**: The basic `nmos`/`pmos` and `npn`/`pnp` symbols
are 3-terminal, and the export writes four nodes for them, with a MOSFET's
bulk at its source and a BJT's substrate at `0`. When you need the
body/substrate on its own net (e.g. a non-source bulk bias), use the
4-terminal variants (`nmos4`/`pmos4`, `npn4`/`pnp4`), which expose
bulk/substrate as a 4th pin.
In a reference netlist for the `compare` check, write such a MOSFET with four
nodes, `M1 d g s s NMOS_MOD`, because LTspice does not read a three-node card
with a level-1 model as having its bulk at the source. A three-node
`Q1 c b e QN` card has its substrate at `0` and compares equal.

### MOSFET orientation conventions

| Rotation | Gate side | D/S vertical | Typical use |
|-|-|-|-|
| R0 | Left | D top, S bottom | NMOS (drain up) |
| M0 | Right | D top, S bottom | NMOS mirrored (symmetric diff pair) |
| M180 | Left | D bottom, S top | PMOS (source to VDD at top) |
| R180 | Right | D bottom, S top | PMOS mirrored (gate faces right) |

**Choose orientation based on where the gate connects:**
- Gate wire must not cross through the component's own body. Pick the rotation
  that puts the gate on the side facing the signal source.
- Example: if M3's gate connects to M5 on the right → use M0 (gate right), not
  R0 (gate left).
- For diff pairs: M1 at R0 (gate left, toward Vinp), M2 at M0 (gate right,
  toward Vinn).
- For PMOS current mirrors: M4a at R180 (gate right, toward center), M4b at
  M180 (gate left, toward center) — gates face each other.
- Use `inspect(queries=[{"kind": "symbol", "name": ..., "rotation": ...}])` with the intended rotation and
  read its pins to verify pin directions before placing.

### Schematic layout best practices

**Delegate the build when you can.** Placement and wiring is detailed,
mechanical work, and an agent doing design and layout in one pass tends to tag
pins with net labels instead of routing wires. If your environment supports
subagents, give one the final netlist and guide section 'schematics' as its
whole brief. It builds with `edit_schematic`, never by writing the `.asc`
itself, and verifies before it returns. `verify_circuit` with the `export` and
`compare` checks must match the source netlist, and `inspect(queries=[{"kind": "net", "path": ..., "at": ...}])` must
show no multi-label shorts. Review the result with `inspect(queries=[{"kind": "components", "path": ...}])`.

#### Component placement

- **Tier alignment**: Matched/mirrored transistors (diff pairs, current
  mirrors, bias mirrors) must share the same y-coordinate. Plan horizontal
  tiers: VDD rail → PMOS loads → diff pair → tail/bias → VSS.
- **Drain/source alignment on each branch**: Within a vertical branch (e.g.,
  PMOS load stacked above NMOS input), position components so the drain pin of
  the upper device is on the same x-column as the drain pin of the lower
  device. This eliminates horizontal jogs between stacked transistors.
- **Pin-to-rail alignment**: Place voltage/current sources so their pins are
  directly on the rail they connect to, with no wire through the source body.
  For a VDD source, position it so the `+` pin y-coordinate equals the VDD rail
  y-coordinate. Use `inspect(queries=[{"kind": "symbol", "name": ...}])` to compute the exact placement
  origin from the desired pin position (e.g., for voltage `+` at y=128, place
  origin at y=128-16=112).
- **Keep at least 128 units of vertical space between the pin levels** of
  adjacent tiers (e.g., between PMOS drain y and NMOS drain y), so a
  horizontal bus and its labels fit between one tier's bounding boxes and the
  next. With a MOSFET bbox height of 96, plan tier origins ~192 units apart.
- **Bias circuit alignment**: Bias devices (e.g., M5/Ibias) should share the
  y-level of their functional counterpart (e.g., M3 tail current source).
- **Plan the full layout before placing**: Decide VDD rail y, tier
  y-coordinates, and bus y-coordinates first. Verify that buses fit between
  bounding boxes of adjacent tiers. Use `inspect(queries=[{"kind": "symbol", "name": ...}])` to check bbox
  extents at the intended rotation.

#### Wiring

- **All wires must be orthogonal** — strictly horizontal or vertical. Never
  route diagonal wires. Use waypoints in the `wire_pins` op for L-shaped or
  multi-segment routes.
- **Horizontal buses must route outside all component bounding boxes.** Use
  `inspect(queries=[{"kind": "symbol", "name": ...}])` to check bbox extents. For PMOS M180 with bbox top
  at y=160, a gate bus at y=176 is inside the bbox — route at y=144 (between
  VDD rail and bbox top) instead. Plan bus y-coordinates before placing
  components.
- **Vertical wires must not pass through component bodies to reach a bus.**
  When connecting a drain to a horizontal bus, jog the wire sideways outside
  the bbox first, then run it vertically to the bus.
- **Tap an existing wire with a T-junction**: give the `wire_pins` op a
  coordinate endpoint on the wire, `to_pin: {"x": 240, "y": 196}`. LTspice
  joins a wire end, pin or label anywhere along a wire, so the wire stays whole
  and a `remove_wire` op on the new segment undoes it. The op's entry in the
  response's `results` names the wire it joined under `junctions`. Two wires
  that only cross are not joined. A waypoint that touches another net's wiring
  is refused rather than silently merging it; `inspect(queries=[{"kind": "net", "path": ..., "at": ...}])` at a point
  on a wire traces that wire (`snapped_to_wire`).
- **Heed the `wire_pins` op's errors and junctions**: it refuses diagonal
  wires, pin collisions, and wire junction overlaps. Where the route joins its
  own net on the way, its `results` entry lists the point under `junctions`.
  The sheet findings (guide section 'schematics', heading 'Reading the
  wiring profile and the sheet findings') report a
  crossed wire or a route through a part.
- **Keep wires short; nothing reports wire length.** In LTspice's own example
  schematics 50% of wire segments are 32 units or shorter, 90% are 192 or
  shorter, and about 3% exceed 400. A long wire is not an error, but if it
  only runs a signal across the sheet, a net label at each end is easier
  to read.

#### Reading the wiring profile and the sheet findings

- **Read the `wiring` profile `edit_schematic` returns.** It reports
  `pins_wired` and `pins_label_only` out of `pins_total`. A high
  `pins_label_only` with `wire_segments` near zero means you tagged pins with
  net-labels instead of drawing wires. Such a sheet connects only through its
  label names, which the profile does not check. A pin with a short wire to
  a label counts as wired, so a net joined only through labels on stubs does
  not show here either. Draw wires with the `wire_pins` op for local nets,
  a supply included: wire it to the parts it feeds when they are near.
  Reserve net-labels for ground and for nets that would otherwise cross the
  sheet. Also heed the sheet findings in `warnings`. They are the
  findings `verify_circuit` reports for the same sheet (a floating pin, a
  loose wire end, parts that overlap, a wire through a part, a label or text
  inside one, a part's name, value or other attribute text drawn across a
  wire, another part or other text, a wire LTspice leaves out of the netlist), returned by the edit
  that caused them. A part's text moves with the part and no op moves the text
  alone, so move the part (`move` with `drag: true`, guide section
  'schematics', heading 'Moving what
  is drawn') or the item its
  text crosses.
- **On an existing sheet, the reply lists only your edit's findings.**
  `warnings` lists only the findings your ops made or changed, and
  `wiring.label_only_pins` only the pins of parts they rewired or named, and
  pins whose net's names they changed. A pin's `net` lists every label
  spelling on its net (`OUT/out`), since LTspice reads them as one. A
  part that is moved or given a new value keeps the findings it had. Older
  findings are only counted, in `preexisting`. A batch that only sets values
  or attributes lists no pins at all, since it leaves every pin joined as it
  was. Before calling a sheet done, list the older findings with
  `return_views: ["preexisting"]` (on an op-less read,
  `ops: []`, that is the whole sheet) or run `verify_circuit`.

#### Moving what is drawn

The `move` op shifts parts, wires, labels and
texts by one offset (`dx`, `dy`), chosen by name or by a `region`. With
`drag: true`, other wires' ends and the labels and grounds on a moved pin move
with it, so they stay attached. To move one part with the labels and grounds
on its pins, name it in `references` with `drag: true`; there is no need to
remove and add it again. A label at the far end of a wire from the pin is not
on the pin, so it stays, and the wire stretches to it. A wire dragged off its
axis turns diagonal, and the sheet findings report it (`diagonal_wire`). A
dragged move that would cut off anything that stays (a part, a label left on
a stretched wire) is refused with what stays and how to take it along. A
region takes a part only when its whole box is inside, so a region that holds
a pin of a part but not the part is refused that way; widen the region or
name the part.
`move_component` places one part at a position or turns it, and moves the
part alone: the wires and labels at its old pins stay where they were.
To change a part's symbol (a gate for a buffer, `nmos4` for `nmos`), use
`replace_component` instead of removing and adding it: the part keeps its
name, place and value, its pins pair with the new symbol's by name (or as
`pins` pairs them), and a pin that moved is wired back to its net. The result
names the old pins whose wiring was left with nothing (`left_at`) and the new
pins left unconnected (`unpaired_pins`).

#### Removing what is drawn

Only `remove_component` cleans up after itself, and only with
`cleanup_wires: true`; `remove_wire` and `remove_net_label` take exactly what
they name. `remove_wire` takes whole wires, with one exception: given the ends of a
`dropped_wire` finding, it cuts that stretch out of a longer wire and lists
what is left under `cut_wires`. The cleanup starts at the part's pins that no other part's pin is
on and follows the wiring out from there: it takes a wire with an end on such
a point unless taking it would split a net between pins and labels, then
carries on from the wire's far end when nothing else is there. A label or
ground flag left on a taken point or wire goes too when it sits on no pin and
no wire. Nothing it does not reach from the part's pins is touched. So a stub
from the pin to P and on to Q, with nothing at P or Q, goes whole, both wires;
a wire from the pin to R2.1 with a ground flag on the pin stays, with the flag,
because it still grounds R2.1. No other op cleans up: `move_component`,
`replace_component` and `move` leave the wiring a part leaves behind where it
is (`replace_component` names those pins in `left_at`). The
op's entry in `results` lists each wire it took (`removed_wires`), each label
(`removed_labels`), and each wire with an end on a pin that it kept, with the
pins and labels that wire still joins (`kept_wires`). A later `remove_wire` or
`remove_net_label` in the same call whose target the cleanup already took
succeeds and says so (`already_removed_by`, the index of that op); one that
finds nothing to remove is refused and names what is there instead. To undo
the removal, add the part again, redraw `removed_wires` with `wire_pins` and
put back `removed_labels` with `add_net_label`.

#### Ground and net labels

- **Ground**: give each grounded pin its own ground (`0`) label with an
  `add_net_label` op on that pin (`net="0", pin="M3.S"`); no wire is needed,
  and no ground flag is shared or reached by a long wire. A `GND` label in any
  letter case is ground too. Once several ground labels exist, `net:0` is
  ambiguous; address one by its point, `to_pin: {"x": 400, "y": 340}`.
- **A label or ground flag at a crossing joins the two wires.** Place it on
  the one wire you mean. `add_net_label` refuses it when both wires are on
  named nets; otherwise it is placed and the sheet reports the join
  (`joined_at_crossing`).
- **Named nets (VDD, outp, etc.)**: Repeating the same label at distant pins
  ties them together, because the netlist merges same-name labels into one
  net. That merge is intended and is not a short, and no routing is needed.
  Names that differ only in case (`OUT`, `out`) are one name. Wire nearby pins
  with the `wire_pins` op. Once several labels have the same name, `net:NAME`
  is ambiguous; end the route on the one you mean by its point instead.
- **A wire ending in a label**: put the label on the free point first, then
  route to that point with the `wire_pins` op. A coordinate endpoint must be
  on a pin, a wire or a label; one on nothing is refused.
- **Label any net you reference by name in a directive.** The `wire_pins` op
  wires pins but assigns no name — at export an unlabeled net becomes `N001`,
  `N002`, …. So a `.meas V(vref)`, a `.param` expression using `V(x)`, or a
  behavioral `B`-source referencing `V(name)` silently breaks unless that exact
  net has an `add_net_label`. A net you never name needs no label.

#### Sources

- **Voltage source polarity**: `+` pin is at the top (smaller y), `-` at
  bottom. For VDD sources, `+` connects to the supply rail, `-` to ground.
- **Current source direction**: Current flows from `+` (top) to `-` (bottom)
  externally. Place with `+` on the higher-voltage rail.

#### Models

- **Model names must not collide with type keywords**: Use `NMOS_3V3` not
  `NMOS` for `.model` names when the symbol Value is also a MOSFET type.
- **Diode default-model collision**: The `diode` symbol defaults its Value to
  `D`, which LTspice resolves to a built-in ideal diode. Adding your own
  `.model D D(...)` collides with that built-in — give the model a unique name
  (`.model MYDIODE D(...)`) and set the symbol's Value to `MYDIODE`, rather
  than reusing `D`.

### Waveform panes for the person the sheet is for

The `set_plot_panes` op writes the `.plt` beside the sheet, which LTspice's
waveform window reads when the sheet is run there. For example,
`{"op": "set_plot_panes", "analysis": "tran", "panes": [{"traces": ["V(out)"]},
{"traces": ["V(in)", "I(R1)"]}]}` opens `V(out)` in a pane above `V(in)` and
`I(R1)`. Panes are listed top to bottom. A trace is an expression as typed into
LTspice's Add Traces dialog, written without spaces (`V(in)-V(out)`). LTspice
reads a trace in the file only up to its first space, so the op refuses a
trace that contains one.
`analysis` is `tran`, `ac`, `dc` (a DC sweep) or `noise`. The run sets each
axis range to fit its data; `x_scale` and `y_scale` set a pane's log or dB
scales and default to LTspice's own (linear for `tran` and `dc`, log frequency
and dB magnitude for `ac`, log frequency for `noise`). The op replaces that
analysis's panes, leaves the file's other analyses alone and does not change
the sheet. New panes keep the waveform grid the replaced ones all had; a pane
in a new file has none, even for a person whose LTspice draws one on panes it
makes. Its `results` entry names the file and lists the `replaced_panes`; pass
them back as `panes` to restore them. `panes: []` removes that analysis's
panes.

`plot_waveform(in_ltspice=true)` writes these panes itself for the traces it
plots, unless the `.plt` there was saved from LTspice. That file belongs to
the user and is left unchanged. The reply's `ltspice` block then lists the
panes the window draws instead under `saved_panes`, in the form this op takes.
When the user wants different or more panes, set them with this op; to keep
the user's panes as well, pass `saved_panes` with your own panes added. The
axis ranges they saved with them are not kept.
