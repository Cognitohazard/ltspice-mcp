`transient_response` now reads a disturbance from the level the signal held
before the event, and counts its times from the event. Before, with no window,
the disturbance reading moved the window start onto a sample of the input's
edge and took the mean of the window's first tenth of samples as its baseline.
On an adaptive record those samples lie inside the dip, so a 20 mV dip could
read as under 1 mV, with no usable warning. The event is now `event_time`, or
the time the `input` trace's first edge in the window has moved 1 % of its
swing beyond the input's ripple; the window is no longer moved, and the
reading ends where the input's next edge starts (`next_event_time`). `input`
is accepted in step mode, where it counts `settling_time` from the event, and
`disturbance` mode takes `input` or `event_time`. New recipe fields `band`,
`band_pct` and `band_of` set the band; the default is 2 % of the deviation (of
the step in step mode).

Renamed and removed fields:

- Disturbance rows: `baseline` is now `level_before`; `max_droop` is now
  `undershoot` and `max_overshoot` is now `overshoot`, both measured from the
  event on; `settle_band` is now `band` and `settle_band_pct` is now
  `band_pct`; `baseline_source` is removed. New: `event_time`, `event_from`,
  `final_value`, `deviation` (the larger of `undershoot` and `overshoot`, so a
  rise counts), `deviation_time`, `settling_time`, `band_of`.
  `recovery_time` counts from the event, and the quality codes
  `no_excursion_beyond_band` and `recovery_band_undefined_baseline_zero` are
  replaced by `deviation_inside_band`, `not_in_band_at_end`, `no_deviation`
  and `level_before_not_settled`.
- Step rows: `steady_state_value` is now `final_value` and
  `settling_tolerance_pct` is now `band_pct`. New: `event_time`, `event_from`,
  `band`, `band_of`.
- `field` in a reduction or a spec names the row key itself (`undershoot`,
  `overshoot`, `final_value`, `level_before`); `field: "deviation"` reads the
  row's `deviation`.
- Python primitives: `analyze_pulse_response` takes `event_time`, `band`,
  `band_pct` and `band_of` (`settling_tolerance_pct` is now `band_pct`);
  `analyze_disturbance_response` takes `event_time`, `band`, `band_pct` and
  `band_of` (`baseline`, `settle_band` and `settle_band_pct` are removed).
