The guide's DC servo for an open-loop AC measurement (section `bench-craft`)
now gives the loop gain on LTspice. Its 1 TF capacitor carried 1 S to ground
at the operating point on LTspice 26 and XVII, which moved the amplifier off
its operating point: around an amplifier of 60 dB the bench read -101.7 dB.
The capacitor is now 1 F (1 pS at the operating point), the bench needs no
`.options` line on LTspice 26, LTspice XVII or ngspice, and its comments say
what limits each value.
The balanced drive is a listing of its own. The `Gfarad` and `DampInductors`
lines of section `ltspice` now say what both builds were recorded doing: the
capacitor conductance is there at the operating point and not in an AC
analysis, and an inductor carries no conductance in an AC analysis, with or
without `.options DampInductors=0`. A transient is not recorded.
