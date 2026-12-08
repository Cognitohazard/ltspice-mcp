A job whose record exists but cannot be read at that moment (another server
process or a virus scanner holds it open, or the record is cut short) is no
longer reported as "Job not found" or left out of `jobs(action="list")`. A
call that names the job fails with `job_record_unreadable`, which names the
job and the reason and says whether to ask again; a list names such jobs in
`unreadable_jobs`; a status of a job another process runs says when it is the
last one read rather than current; and a replay of its `request_id` no longer
submits the job again.
