A recoverable job that 0.8.0 left interrupted can be resumed again, and
`run_experiments` sent again with its `request_id` replays it. Before, both
were refused with `recovery_journal_invalid`: a job record read back gained a
`deck_names_xvii` key the earlier release never wrote, so the recovery
journal no longer recognised its own candidate. A record is now written back
with the keys it was read with.
