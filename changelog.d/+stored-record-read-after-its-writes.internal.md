A test that reads a job's stored record from disk now first awaits the session's work on that job, because Windows refuses a read that meets a write of the file.
