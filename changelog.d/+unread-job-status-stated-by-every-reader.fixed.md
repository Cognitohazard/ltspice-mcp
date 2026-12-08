When the record of a job another server process runs cannot be read at the
moment, `analyze_results`, `inspect(kind="results")`, `plot_waveform` and the
Python API's reads (`load_raw`, `measurements`, `device_op_points` and every
operation) now say so, as `jobs` already did: the reply carries a
`job_record_unreadable` observation naming the job and stating that its
status, and the cases read by it, are the last ones read. A refusal that
follows from that status, such as a case refused as still running, ends with
the same words. Before, these readers answered from the status last read
without a word.
