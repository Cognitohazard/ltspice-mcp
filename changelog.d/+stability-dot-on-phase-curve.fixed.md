A `stability` mark on a chart now puts its phase dot and margin bar on the
phase curve drawn. Before, they were always drawn from -180°, so on a loop
gain whose drawn phase sits a turn away (a stored FRA `gain_N`, whose phase
starts near +180°) the dot was 360° off its curve.
