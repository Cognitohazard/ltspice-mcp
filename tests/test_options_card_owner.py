"""Whether a card is an options card is decided in one place: the lexer's
``OPTIONS_HEADS`` for both LTspice builds, and ``ngspice_driver.is_option_card``
for ngspice's wider prefix rule. A reader that spells the heads again drifts
from them, as three readers once did by leaving ``.opt`` out."""

from __future__ import annotations

import ast

from tests._source_scan import modules

#: The modules that may spell an options head: the two places that decide it.
_OWNERS = frozenset({"lib/spice_lex.py", "lib/ngspice_driver.py"})
_HEADS = frozenset({".opt", ".option", ".options"})


def test_only_the_deciders_spell_an_options_head():
    found = [
        f"{name}:{node.lineno}"
        for name, tree in modules().items()
        if name not in _OWNERS
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and node.value.casefold() in _HEADS
    ]
    assert not found, (
        "ask spice_lex.is_options_card (or ngspice_driver.is_option_card for a run "
        f"on ngspice) instead of spelling an options head: {found}"
    )
