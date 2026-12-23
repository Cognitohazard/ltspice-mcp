A refusal of a name that names nothing now offers every known name that is as
close, not only the first: `inspect(queries=[{"kind": "symbolz"}])` is offered
`symbol` or `symbols`, and a rotation `N90` is offered `R90` or `M90`. A wrong
value of a fixed list (`lint`, `checks`, `rotation`, `dialect`,
`distribution`, `mode`, `x_scale` and the others) is now refused with the
close values as well as the list, and a misspelled field inside an
`analyze_results` recipe, a recipe attached to `run_experiments`, or an
`inspect` query is refused with the field it was close to. A name that differs
from a known one only by letter case or separators (`allSteps`, `ALL-STEPS`)
is now offered that name. Every refusal keeps its code.
