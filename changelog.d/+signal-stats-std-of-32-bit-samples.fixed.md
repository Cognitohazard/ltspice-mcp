The `std` of `signal_stats`, and of `compute_signal_stats` in Python, was wrong
for a small ripple on a large level when the result stores its samples in 32
bits, as LTspice stores a transient trace. A 1 mV sine on 12 V read 1.87 mV
instead of 0.707 mV, 2.6 times too large, and on 400 V 27 times.
Read an earlier `std` of such a signal again. The threshold crossings of
`edges`, `timing` and `periodic` lost digits on such a signal for the same
reason (the transition time of a 1 mV sine on 400 V, between levels 0.4 mV
apart, read 8 % short), as did a node pair such as `V(a,b)` with a ripple on
one side, and `noise_integral` at densities below about 1e-19. These are now
computed in 64 bits. An attached analysis that a job stored before this change
is not shown; its receipt says to run `analyze_results` over the job.
