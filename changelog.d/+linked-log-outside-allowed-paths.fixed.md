With `[security] allowed_paths` set, a read of a results file or a log no longer
answers differently by whether a file outside those paths exists. A link beside
the file named, to a log or a results file outside, showed it. A log read alone
no longer takes its build from a results file beside it that is a link.
