Every delivery of a job whose circuit file was read as 8-bit (Windows-1252)
text now states that reading, not only its first receipt: `jobs(action="status")`,
`jobs(action="wait")`, a replay by `request_id` and a resumed attempt carry the
`read_as_windows_1252` observation, recorded when the job was submitted. A
job recorded before this change states nothing of it.
