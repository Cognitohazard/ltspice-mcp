`inspect` now sends each query's complete answer when the reply fits its
target, and otherwise cuts its lists by size, whole entries from the end of
each, as `analyze_results` and `jobs` do: the server's default target (4000
estimated tokens) can send fewer rows than the fixed page of 100 did, and a
`budget` keeps `detail="full"` and cuts rows instead of dropping detail. A cut
entry carries `cut` (each list's `total`, `returned` and `next` cursor),
`stored_answer`, `entries_not_shown` and a `data.hint` with the call that
reads the rest; `page`, `next_cursor` and the counters in `data` are kept,
filled from the cut, and following `next_cursor` still reads the first cut
list to its end. A page holds its list and the entry's text, number and flag
fields only (`page_of`): no warnings, repeated references, observations or
other lists, which the first reply gave. On a sheet net, pins and
coordinates each have their own cursor in `cut`: `next_cursor` reads the
pins, and the hint gives the coordinates' cursor. A cursor given by an earlier
release is refused as `invalid_cursor`. A results view of more than 100,000
rows fails as `view_too_large`, naming the count and how to read less, both
through MCP and through the Python API, where the view was returned whole. A
page whose sheet, deck, library or open window changed since is served from
the stored answer with `source_changed` (or `source_not_checked` when it
could not be checked), where it was refused. The Python API computes each
query once and no longer raises the error saying a query changed while its
pages were collected.
