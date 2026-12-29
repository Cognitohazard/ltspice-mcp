The tool list no longer holds an integer that a client written in JavaScript
changes when it passes the list on. The published upper bound of a `pdk_native`
variation's `seed` was such an integer, and a strict model gateway then refused
every request made with the server connected. The seed is now at most
9007199254740991, and a larger one is refused, also when a request that used
one is sent again. A stored job with a larger seed is still read and resumed by
its `job_id`.
