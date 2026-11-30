The suite checks the shared parser tree after each test once all of the test's fixtures are torn down, so a test's patches no longer apply to the check, whatever order a plugin's fixtures set up in.
