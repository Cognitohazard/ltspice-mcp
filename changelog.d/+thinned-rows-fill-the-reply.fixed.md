A cut `analyze_results` reply of a waveform over many runs now shows as many
runs as fit with each series at 32 points, then draws them at the most points
that fit. Before, rows the reply left out were counted against it, so it could
show fewer runs than fit, and how many depended on the length of the path where
the server stores answers, which differs between Windows and Linux.
