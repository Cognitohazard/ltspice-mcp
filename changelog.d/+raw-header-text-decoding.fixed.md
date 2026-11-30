A results file whose header holds text that is not UTF-8, such as the title
ngspice copies from a deck saved in Windows-1252, is now read on every route
(`run_experiments`, `analyze_results`, `inspect`, `plot_waveform` and the
Python API) instead of being refused as an encoding error. The header is read
by the same rule as the deck it came from: UTF-8 where it is valid, otherwise
Windows-1252. A trace or variable name that needed the 8-bit reading is named
in an `eight_bit_names` observation. A header that holds binary data or
exceeds the parser's limits is still refused, and a header behind a UTF-8
byte-order mark that is not UTF-8 is refused with a message naming the fix.
