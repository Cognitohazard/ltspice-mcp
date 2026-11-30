A random component rule in `run_experiments` that named a mutual-inductance
card, or a pattern such as `*` that matched one, drew a tolerance around its
coupling value, which could leave the range LTspice accepts. Such a rule is now
refused with `random_nominal_unavailable`; vary a `.param` the coupling reads
instead.
