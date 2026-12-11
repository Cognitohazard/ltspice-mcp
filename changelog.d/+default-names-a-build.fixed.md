A `[simulator] default` that names a build (`ltspice:xvii`) is no longer
reported as a simulator that is not installed. `default` takes a simulator
family: such a setting now leaves the default on that build's own family
(before, a build of ngspice fell back to LTspice when both were found), a
`[simulator] path` set beside it is applied to that family instead of being
ignored, and the startup note says how to make a build the one every request runs: set
`[simulator] path` to its executable.
