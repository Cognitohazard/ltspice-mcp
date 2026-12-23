The device operating-point table of an LTspice XVII log is read only to its
end. Before, a table whose last group held five devices took the log's
`Date:` line as a parameter of each of them, so `device_op_points` and the
`operating_point` recipe failed the whole table; a later line with the shape
of a row could add a parameter at other device counts.
