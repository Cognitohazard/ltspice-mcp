A job stored by an earlier release, whose process stopped while a case ran,
may have counted that case as produced from the files the stopped run left,
which can hold a run cut short. Read now, such a case counts as failed with
`server_restarted`, the observation `recovered_runs_withdrawn` names it, and
the record is updated once. To get its results, submit the circuits again
with a new `request_id`.
