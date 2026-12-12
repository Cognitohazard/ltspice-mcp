A cut `analyze_results` reply of a waveform over many runs now shows as many
runs as fit with each series at 32 points, then draws them at the most points
that fit. Before, rows the reply left out were counted against it, so it could
show fewer runs than fit, and how many depended on the length of the path where
the server stores answers, which differs between Windows and Linux. A reply
holding several answers, such as a job receipt with its attached analysis, no
longer gives one answer fewer rows for the stored copy of another answer that
is sent whole.
