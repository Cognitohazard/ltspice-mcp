A `measurements` recipe that finds no value in a log now says
`log_pairing_not_checked` where that log could not be checked to be its results
file's run's, as `inspect`'s log views do. With `[analysis] check_log_pairing =
false`, a read of a job's results that takes something from the log now says it
too, once per reply; only a read by path said it before.
