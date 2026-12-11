`verify_circuit` and `edit_schematic` now check a net label's text where
LTspice draws it. A label in the middle of an upright wire was laid flat across
the wire, to its right, and one at a corner of wires to its left and above to
the right of its point; both builds draw the first turned along the wire on its
left and the second centred below its point, so the text-overlap findings there
named overlaps LTspice does not draw and missed ones it does. Where no
recording shows where LTspice draws a label or a ground (a corner of wires to
its right and above, three or four wires meeting, a diagonal wire, or a ground
where two or more wires meet), the overlap rules no longer compare it, and the
layout check's `observations` name each such flag and its place; an edit that
places one says so too. A flag named GND, which LTspice draws as a ground with
no text, no longer has a text compared.
