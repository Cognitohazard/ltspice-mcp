"""How ``transient_response`` reads a step or a disturbance after an event.

The question these tests pin: after an event in a transient record, how far
did the signal depart from the level it held before the event, and how long
after the event did it come to rest? Every expected value is worked out by
hand from the piecewise-linear records below, never from a run of the code.

The records have the shape of a regulator's load step: the output sits at
``L0``, dips by ``DIP`` while the load current ramps up over 1 us from 100 us,
and comes to rest ``SHIFT`` below where it started (load regulation). The
load current ramps in equal steps, so no one sample-to-sample change of it
marks the edge, and the samples are dense in the edge and sparse elsewhere,
as an adaptive time step leaves them.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ltspice_mcp.state import SessionState
from tests.conftest import (
    LIVENESS_S,
    SyncApi,
    dispatched,
    ngspice_binary_raw,
    replaying_simulator,
)

US = 1e-6
L0 = 1.809
DIP = 0.0207
SHIFT = 0.017
L1 = L0 - SHIFT
#: The load current ramps from 1 mA to 100 mA over [100 us, 101 us]; it has
#: moved 1 % of that swing 10 ns after the ramp starts.
EVENT = 100.01 * US
#: The default band: 2 % of the deviation.
BAND = 0.02 * DIP
#: The output's rise from the bottom of the dip (101 us) to L1 (103 us).
RISE_SLOPE = (DIP - SHIFT) / (2 * US)
#: It leaves L1 - BAND for the last time BAND / RISE_SLOPE before 103 us.
SETTLING = 103 * US - BAND / RISE_SLOPE - EVENT


def _ticks(dense: bool, end_us: int = 300) -> np.ndarray:
    """Sample times on a 10 ns grid. ``dense``: 1 us apart except 10 ns apart
    over [100 us, 110 us], the edge; otherwise 10 ns apart throughout."""
    if not dense:
        return np.arange(0, end_us * 100 + 1) * 1e-8
    ticks = np.concatenate(
        [
            np.arange(0, 10000, 100),
            np.arange(10000, 11000),
            np.arange(11000, end_us * 100 + 1, 100),
        ]
    )
    return ticks * 1e-8


def _load_step(dense: bool = True, shift: float = SHIFT) -> dict[str, np.ndarray]:
    t = _ticks(dense)
    return {
        "time": t,
        "v(out)": np.interp(t, [0, 100 * US, 101 * US, 103 * US], [L0, L0, L0 - DIP, L0 - shift]),
        "i(vsense)": np.interp(t, [0, 100 * US, 101 * US], [1e-3, 1e-3, 0.1]),
    }


def _write_raw(path: Path, traces: dict[str, np.ndarray]) -> Path:
    names = list(traces)
    rows = list(zip(*(traces[name].tolist() for name in names), strict=True))
    body = ngspice_binary_raw(rows, names, declared=len(rows))
    # ngspice names itself in the header, as the parser reads a writer.
    path.write_bytes(body.replace(b"Plotname:", b"Command: ngspice-42\nPlotname:", 1))
    path.with_suffix(".log").write_text("ok", encoding="utf-8")
    return path


def _disturbance(**extra: Any) -> dict[str, Any]:
    return {
        "key": "d",
        "metric": "transient_response",
        "signal": "V(out)",
        "mode": "disturbance",
    } | extra


async def _analyze(state: SessionState, *paths: Path, recipe: dict[str, Any]) -> dict[str, Any]:
    return await dispatched(
        state,
        "analyze_results",
        sources=[{"path": str(path), "label": f"r{index}"} for index, path in enumerate(paths)],
        recipes=[recipe],
        include={"fields": ["value"]},
    )


def _row(data: dict[str, Any], key: str = "d") -> dict[str, Any]:
    assert "failures" not in data, data["failures"]
    (row,) = data["results"][key]["values"]
    return row["value"]


def _failure(data: dict[str, Any]) -> str:
    (failure,) = data["failures"]
    return failure["message"]


def _assert_load_step_reading(row: dict[str, Any]) -> None:
    """The reading of :func:`_load_step`'s dense record, by hand."""
    assert row["event_time"] == pytest.approx(EVENT, abs=1e-12)
    assert row["event_from"] == "input"
    # Before the event the output is flat at L0, but for the 10 ns between the
    # start of the ramp and the event, where it has fallen DIP/100: 0.2 mV over
    # 10 ns of the 10 us the level is averaged over.
    assert row["level_before"] == pytest.approx(L0, abs=1e-6)
    assert row["final_value"] == pytest.approx(L1, abs=1e-9)
    assert row["deviation"] == pytest.approx(DIP, abs=1e-6)
    assert row["undershoot"] == pytest.approx(DIP, abs=1e-6)
    assert row["overshoot"] == 0.0
    assert row["deviation_time"] == pytest.approx(101 * US, abs=1e-12)
    assert row["band"] == pytest.approx(BAND, rel=1e-4)
    assert row["band_pct"] == 2
    assert row["band_of"] == "deviation"
    assert row["settling_time"] == pytest.approx(SETTLING, rel=1e-3)
    # The output comes to rest SHIFT below the level before, far outside the
    # band around it: it never recovers to it.
    assert row["recovery_time"] is None
    assert "not_in_band_at_end" in row["quality"]


# ---------------------------------------------------------------------------
# The regression: one record, every route that answers the question
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("window", [None, {"start": "50u"}], ids=["no_window", "from_50u"])
async def test_a_load_step_is_read_from_the_level_before_the_event(
    state_no_sim: SessionState, work_dir: Path, window: dict[str, Any] | None
):
    """With no window, the server opened the window at the input's largest
    sample-to-sample change, which on an evenly ramped input is any sample of
    the ramp, and averaged the first tenth of the window's samples, the dense
    ones of the dip, as the level before: a 20.7 mV dip read as well under
    1 mV. The window is no longer moved, and the level before comes from
    the time before the event."""
    raw = _write_raw(work_dir / "load_step.raw", _load_step())
    recipe = _disturbance(input="I(VSENSE)") | ({"window": window} if window else {})
    _assert_load_step_reading(_row(await _analyze(state_no_sim, raw, recipe=recipe)))


@pytest.mark.asyncio
async def test_a_load_step_reads_alike_through_a_job_and_the_python_api(
    state_with_sim: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    raw = _write_raw(work_dir / "recorded.raw", _load_step())
    replaying_simulator(monkeypatch, raw, raw.with_suffix(".log"))
    deck = work_dir / "ldo.cir"
    deck.write_text("* ldo\nV1 out 0 1.8\n.tran 300u\n.end\n", encoding="utf-8")
    recipe = _disturbance(input="I(VSENSE)")
    receipt = await dispatched(
        state_with_sim,
        "run_experiments",
        request_id="load-step",
        circuits=[{"path": str(deck), "id": "ldo"}],
        analyze={"recipes": [recipe], "include": {"fields": ["value"]}},
        execution={"wait_s": LIVENESS_S},
        lint="off",
    )
    assert receipt["status"] == "completed", receipt
    _assert_load_step_reading(_row(receipt["analysis"]["result"]))

    api = SyncApi(state_with_sim)
    data = await asyncio.to_thread(
        lambda: api.analyze_results(
            sources=[{"path": str(raw), "label": "r"}],
            recipes=[recipe],
            include={"fields": ["value"]},
        )
    )
    _assert_load_step_reading(_row(data))


# ---------------------------------------------------------------------------
# Step mode: the times count from the event the row names
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_step_with_its_input_counts_its_settling_from_the_event(
    state_no_sim: SessionState, work_dir: Path
):
    raw = _write_raw(work_dir / "uniform.raw", _load_step(dense=False))
    step = {"key": "d", "metric": "transient_response", "signal": "V(out)", "mode": "step"}
    row = _row(
        await _analyze(
            state_no_sim, raw, recipe=step | {"input": "I(VSENSE)", "window": {"start": "50u"}}
        )
    )
    assert row["event_time"] == pytest.approx(EVENT, abs=1e-12)
    assert row["event_from"] == "input"
    assert row["initial_value"] == pytest.approx(L0, abs=1e-6)
    assert row["final_value"] == pytest.approx(L1, abs=1e-9)
    # 2 % of the 17 mV step; left for the last time on the rise to L1.
    band = 0.02 * SHIFT
    assert row["band"] == pytest.approx(band, rel=1e-4)
    assert row["band_of"] == "step"
    assert row["band_pct"] == 2
    assert row["settling_time"] == pytest.approx(103 * US - band / RISE_SLOPE - EVENT, rel=1e-3)


@pytest.mark.asyncio
async def test_a_step_with_no_event_counts_from_the_window_start_and_says_so(
    state_no_sim: SessionState, work_dir: Path
):
    """No input and no event_time: the levels and the time are those the step
    reading always gave, and the row names the window start they count from."""
    raw = _write_raw(work_dir / "uniform.raw", _load_step(dense=False))
    step = {"key": "d", "metric": "transient_response", "signal": "V(out)", "mode": "step"}
    row = _row(await _analyze(state_no_sim, raw, recipe=step | {"window": {"start": "50u"}}))
    assert row["event_time"] == pytest.approx(50 * US, abs=1e-12)
    assert row["event_from"] == "window_start"
    band = 0.02 * SHIFT
    assert row["settling_time"] == pytest.approx(103 * US - band / RISE_SLOPE - 50 * US, rel=1e-4)


# ---------------------------------------------------------------------------
# Bands
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("band_args", "band", "band_of"),
    [
        ({"band": 0.03}, 0.03, None),
        # 1.2 % of the final level, 21.5 mV: wider than the 20.7 mV dip.
        ({"band_pct": 1.2, "band_of": "final_value"}, 0.012 * L1, "final_value"),
    ],
    ids=["absolute", "percent_of_final_value"],
)
async def test_a_dip_inside_the_band_has_no_times(
    state_no_sim: SessionState,
    work_dir: Path,
    band_args: dict[str, Any],
    band: float,
    band_of: str | None,
):
    """After the event the output stays within 20.7 mV of the level before and
    within 17 mV of the final level, so it leaves neither band."""
    raw = _write_raw(work_dir / "load_step.raw", _load_step())
    row = _row(
        await _analyze(state_no_sim, raw, recipe=_disturbance(input="I(VSENSE)", **band_args))
    )
    assert row["deviation"] == pytest.approx(DIP, abs=1e-6)
    assert row["band"] == pytest.approx(band, rel=1e-6)
    assert row.get("band_of") == band_of
    assert row["settling_time"] is None and row["recovery_time"] is None
    assert "deviation_inside_band" in row["quality"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("band_args", "message"),
    [
        ({"band": 0.01, "band_of": "final_value"}, "`band_of` applies to `band_pct` only"),
        ({"band": 0.01, "band_pct": 1}, "give `band` or `band_pct`, not both"),
        ({"band_of": "step"}, "band_of 'step' applies to mode 'step'"),
    ],
)
async def test_a_band_that_cannot_be_read_is_refused_with_the_fix(
    state_no_sim: SessionState, work_dir: Path, band_args: dict[str, Any], message: str
):
    raw = _write_raw(work_dir / "load_step.raw", _load_step())
    data = await _analyze(state_no_sim, raw, recipe=_disturbance(input="I(VSENSE)", **band_args))
    assert message in _failure(data)


# ---------------------------------------------------------------------------
# Finding the event
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_constant_input_is_refused_by_name(state_no_sim: SessionState, work_dir: Path):
    traces = _load_step()
    traces["i(vsense)"] = np.full_like(traces["time"], 1e-3)
    raw = _write_raw(work_dir / "flat_input.raw", traces)
    message = _failure(await _analyze(state_no_sim, raw, recipe=_disturbance(input="I(VSENSE)")))
    assert "is constant over the window" in message
    assert "pass event_time" in message


@pytest.mark.asyncio
async def test_a_window_that_starts_inside_the_edge_is_refused(
    state_no_sim: SessionState, work_dir: Path
):
    raw = _write_raw(work_dir / "load_step.raw", _load_step())
    data = await _analyze(
        state_no_sim, raw, recipe=_disturbance(input="I(VSENSE)", window={"start": "100.5u"})
    )
    assert "at or after the event" in _failure(data)
    assert "start the window (or the saved record) before" in _failure(data)


@pytest.mark.asyncio
@pytest.mark.parametrize("start", ["100.3u", "100.5u"])
async def test_a_window_inside_a_finely_sampled_edge_is_refused(
    state_no_sim: SessionState, work_dir: Path, start: str
):
    """The edge is sampled every 1 ns, so no one step before the window moves
    the input far: the edge is read from the record before the window, and its
    event (100.01 us) lies before the window's start."""
    t = np.concatenate(
        [np.arange(99) * US, 99 * US + np.arange(3000) * 1e-9, 102 * US + np.arange(199) * US]
    )
    traces = {
        "time": t,
        "v(out)": np.interp(t, [0, 100 * US, 101 * US, 103 * US], [L0, L0, L0 - DIP, L1]),
        "i(vsense)": np.interp(t, [0, 100 * US, 101 * US], [1e-3, 1e-3, 0.1]),
    }
    raw = _write_raw(work_dir / "fine_edge.raw", traces)
    data = await _analyze(
        state_no_sim, raw, recipe=_disturbance(input="I(VSENSE)", window={"start": start})
    )
    assert "at or after the event at 0.00010001 s" in _failure(data)


@pytest.mark.asyncio
async def test_ringing_after_the_edge_does_not_delay_its_event(
    state_no_sim: SessionState, work_dir: Path
):
    """The load current rings after its ramp, 20 % of the step at 1 MHz,
    decaying over 2 us. Ringing after the edge is not ripple before it."""
    traces = _load_step(dense=False)
    t = traces["time"]
    after = np.clip(t - 101 * US, 0, None)
    ring = 0.2 * 0.099 * np.exp(-after / (2 * US)) * np.sin(2 * np.pi * 1e6 * after)
    traces["i(vsense)"] = traces["i(vsense)"] + ring
    raw = _write_raw(work_dir / "ringing.raw", traces)
    row = _row(await _analyze(state_no_sim, raw, recipe=_disturbance(input="I(VSENSE)")))
    # The edge runs on to the first peak of the ringing, so its swing is
    # between 99 mA and 99 mA plus 20 % of it: 1 % of that is reached between
    # 10 ns and 12 ns into the 99 mA/us ramp.
    assert 100.01 * US - 1e-12 <= row["event_time"] <= 100.012 * US + 1e-12


@pytest.mark.asyncio
@pytest.mark.parametrize("start", ["200u", "250u"])
async def test_a_window_after_an_edge_that_settles_slowly_reads_the_next_edge(
    state_no_sim: SessionState, work_dir: Path, start: str
):
    """The load current settles exponentially (tau 20 us) after each edge, so
    its first edge is still creeping when the window opens. What that edge
    moves inside the window is a tail, not an edge: the reading is the second
    edge's, 1 % of its exponential swing after 300 us, tau ln(1/0.99) on."""
    traces = _load_pulse()
    t = traces["time"]
    tau = 20 * US
    rise = 1e-3 + 0.099 * (1 - np.exp(-np.clip(t - 100 * US, 0, None) / tau))
    at_fall = 1e-3 + 0.099 * (1 - np.exp(-200 * US / tau))
    fall = 1e-3 + (at_fall - 1e-3) * np.exp(-np.clip(t - 300 * US, 0, None) / tau)
    traces["i(vsense)"] = np.where(t <= 300 * US, rise, fall)
    raw = _write_raw(work_dir / "settling_input.raw", traces)
    row = _row(
        await _analyze(
            state_no_sim, raw, recipe=_disturbance(input="I(VSENSE)", window={"start": start})
        )
    )
    assert row["event_time"] == pytest.approx(300 * US + tau * np.log(1 / 0.99), abs=1e-11)
    assert row["event_from"] == "input"


@pytest.mark.asyncio
async def test_an_edge_that_follows_another_directly_is_not_its_ripple(
    state_no_sim: SessionState, work_dir: Path
):
    """A triangular load pulse: up from 2 mA to 100 mA over 1 us, straight back
    down to 0.5 mA over the next. The next event is the fall's own 1 % point."""
    traces = _load_step(dense=False)
    t = traces["time"]
    traces["i(vsense)"] = np.interp(
        t, [k * US for k in (0, 100, 101, 102)], [2e-3, 2e-3, 0.1, 0.5e-3]
    )
    raw = _write_raw(work_dir / "triangle.raw", traces)
    data = await _analyze(state_no_sim, raw, recipe=_disturbance(input="I(VSENSE)"))
    (row,) = data["results"]["d"]["values"]
    assert row["value"]["next_event_time"] == pytest.approx(101.01 * US, abs=1e-12)


def _load_step_from_the_first_sample() -> dict[str, np.ndarray]:
    """:func:`_load_step` moved 100 us earlier, so the load ramps up from the
    record's first sample, as a source with no delay does."""
    t = _ticks(dense=False, end_us=20)
    return {
        "time": t,
        "v(out)": np.interp(t, [0, 1 * US, 3 * US], [L0, L0 - DIP, L1]),
        "i(vsense)": np.interp(t, [0, 1 * US], [1e-3, 0.1]),
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("record", "window", "event"),
    [
        pytest.param(_load_step_from_the_first_sample, None, 0.01 * US, id="edge-at-record-start"),
        pytest.param(_load_step, {"start": "99.5u"}, EVENT, id="window-starts-at-the-edge"),
    ],
)
async def test_an_edge_that_starts_with_the_window_is_read_after_its_first_sample(
    state_no_sim: SessionState, work_dir: Path, record: Any, window: Any, event: float
):
    raw = _write_raw(work_dir / "edge.raw", record())
    data = await _analyze(
        state_no_sim, raw, recipe=_disturbance(input="I(VSENSE)", window=window)
    )
    row = _row(data)
    # The input is at rest before the window's first sample (or there is none),
    # so its edge starts there and its event is 10 ns later.
    assert row["event_time"] == pytest.approx(event, abs=1e-12)
    # The level before is the mean over the last tenth of those 10 ns, where the
    # output has fallen DIP * 0.0095 on average.
    assert row["level_before"] == pytest.approx(L0 - DIP * 0.0095, abs=1e-9)
    assert row["deviation"] == pytest.approx(DIP * (1 - 0.0095), abs=1e-9)
    assert row["final_value"] == pytest.approx(L1, abs=1e-9)


def _load_pulse() -> dict[str, np.ndarray]:
    """The load steps up at 100 us and back down at 300 us. The output dips at
    the first edge and rests at L1; at the second it overshoots by 25 mV, then
    returns to L0."""
    t = _ticks(dense=False, end_us=500)
    knots = [0, 100, 101, 103, 300, 301, 303]
    return {
        "time": t,
        "v(out)": np.interp(
            t, [k * US for k in knots], [L0, L0, L0 - DIP, L1, L1, L1 + 0.025, L0]
        ),
        "i(vsense)": np.interp(
            t, [k * US for k in (0, 100, 101, 300, 301)], [1e-3, 1e-3, 0.1, 0.1, 1e-3]
        ),
    }


@pytest.mark.asyncio
async def test_a_load_pulse_is_read_up_to_its_second_edge(
    state_no_sim: SessionState, work_dir: Path
):
    raw = _write_raw(work_dir / "pulse.raw", _load_pulse())
    row = _row(await _analyze(state_no_sim, raw, recipe=_disturbance(input="I(VSENSE)")))
    assert row["event_time"] == pytest.approx(EVENT, abs=1e-12)
    assert row["undershoot"] == pytest.approx(DIP, abs=1e-6)
    # The peak after 300 us belongs to the second edge, which is not read.
    assert row["overshoot"] == 0.0
    assert row["final_value"] == pytest.approx(L1, abs=1e-9)
    # The second ramp starts at 300 us and has moved 1 % of its swing 10 ns on.
    assert row["next_event_time"] == pytest.approx(300.01 * US, abs=1e-12)
    (warning,) = [w for w in row["warnings"] if "next event" in w]
    assert "0.00030001" in warning and "event_time" in warning


@pytest.mark.asyncio
async def test_the_event_time_a_warning_advises_reads_that_event(
    state_no_sim: SessionState, work_dir: Path
):
    raw = _write_raw(work_dir / "pulse.raw", _load_pulse())
    first = _row(await _analyze(state_no_sim, raw, recipe=_disturbance(input="I(VSENSE)")))
    (warning,) = [w for w in first["warnings"] if "next event" in w]
    advised = warning.split("event_time=")[1].split(" ")[0]
    second = _row(
        await _analyze(
            state_no_sim, raw, recipe=_disturbance(input="I(VSENSE)", event_time=advised)
        )
    )
    # The time as printed is the event itself, not one rounded before its edge.
    assert second["event_time"] == pytest.approx(first["next_event_time"], rel=1e-12)
    assert "next_event_time" not in second
    # The level before now takes in the 10 ns of the second ramp up to its
    # event, where the output has risen 0.125 mV on average, over 30.001 us.
    assert second["overshoot"] == pytest.approx(0.025 - 1.25e-4 * 0.01 / 30.001, abs=1e-10)


@pytest.mark.asyncio
async def test_an_advised_event_time_keeps_the_digits_that_place_it(
    state_no_sim: SessionState, work_dir: Path
):
    """A long record whose second edge starts at 1234.5644 s and ramps over
    1 ms: its event, 10 us on, needs eight digits. Rounded to six (1234.56 s)
    it would fall before the edge, which would then be the next event again."""
    t = np.unique(
        np.concatenate(
            [
                np.arange(0.0, 2000.0, 1.0),
                np.linspace(99.999, 100.003, 401),
                np.linspace(1234.564, 1234.567, 301),
            ]
        )
    )
    knots = [0, 100, 100.001, 1234.5644, 1234.5654]
    traces = {
        "time": t,
        "v(out)": np.interp(t, knots, [L0, L0, L1, L1, L0]),
        "i(vsense)": np.interp(t, knots, [1e-3, 1e-3, 0.1, 0.1, 1e-3]),
    }
    raw = _write_raw(work_dir / "long.raw", traces)
    first = _row(await _analyze(state_no_sim, raw, recipe=_disturbance(input="I(VSENSE)")))
    (warning,) = [w for w in first["warnings"] if "next event" in w]
    advised = warning.split("event_time=")[1].split(" ")[0]
    second = _row(
        await _analyze(
            state_no_sim, raw, recipe=_disturbance(input="I(VSENSE)", event_time=advised)
        )
    )
    # 1 % of the 1 ms ramp is 10 us after its start.
    assert second["event_time"] == pytest.approx(1234.56441, abs=1e-9)
    assert "next_event_time" not in second


@pytest.mark.asyncio
async def test_an_event_time_before_the_window_is_refused_as_outside_it(
    state_no_sim: SessionState, work_dir: Path
):
    """The window starts on the input's second edge, so cutting the reading at
    the next edge after the event would leave no sample: the event is refused
    for lying outside the window first."""
    raw = _write_raw(work_dir / "pulse.raw", _load_pulse())
    data = await _analyze(
        state_no_sim,
        raw,
        recipe=_disturbance(input="I(VSENSE)", event_time="50u", window={"start": "299.999u"}),
    )
    message = _failure(data)
    assert "outside the window" in message
    assert "pass a time after its start and before its end" in message


@pytest.mark.asyncio
async def test_an_event_time_reads_the_edge_it_names(state_no_sim: SessionState, work_dir: Path):
    raw = _write_raw(work_dir / "pulse.raw", _load_pulse())
    row = _row(
        await _analyze(
            state_no_sim, raw, recipe=_disturbance(input="I(VSENSE)", event_time="300u")
        )
    )
    assert row["event_time"] == pytest.approx(300 * US, abs=1e-12)
    assert row["event_from"] == "event_time"
    assert row["level_before"] == pytest.approx(L1, abs=1e-9)
    assert row["overshoot"] == pytest.approx(0.025, abs=1e-9)
    # A rise counts as the deviation as a dip does.
    assert row["deviation"] == pytest.approx(0.025, abs=1e-9)
    assert row["final_value"] == pytest.approx(L0, abs=1e-9)
    assert "next_event_time" not in row


@pytest.mark.asyncio
async def test_ripple_on_the_input_is_not_an_event(state_no_sim: SessionState, work_dir: Path):
    """Ripple of 5 % of the step: its monotonic runs swing 10 % of the step at
    most, under half of the step's, so the step is the one event."""
    traces = _load_step(dense=False)
    t = traces["time"]
    traces["i(vsense)"] = traces["i(vsense)"] + 0.05 * 0.099 * np.sin(2 * np.pi * 50e3 * t)
    raw = _write_raw(work_dir / "ripple.raw", traces)
    row = _row(await _analyze(state_no_sim, raw, recipe=_disturbance(input="I(VSENSE)")))
    # The step's edge starts at the ripple trough before the ramp. Its event is
    # where it has moved 1 % of its swing beyond the ripple's peak-to-peak
    # (9.9 mA): the ripple adds between 0 and 9.9 mA to the ramp by then, so the
    # ramp (99 mA/us) has moved between 1 % of the swing and 9.9 mA more.
    ripple = 2 * 0.05 * 0.099
    assert EVENT - 1e-12 <= row["event_time"] <= 100 * US + (ripple + 0.01 * 0.11) / 0.099 * US
    assert "next_event_time" not in row
    assert not any("next event" in w for w in row.get("warnings", []))
    # The output is that of the clean step, so its settling counts from the
    # event: SETTLING less the event's lateness, at most 0.11 us.
    assert SETTLING - 0.111 * US <= row["settling_time"] <= SETTLING + 1e-12


def _triangle(t: np.ndarray) -> np.ndarray:
    """Ripple at 50 kHz of 1 peak to peak, rising over 70 % of each period."""
    phase = (t * 50e3) % 1
    return np.where(phase < 0.7, phase / 0.7, (1 - phase) / 0.3) - 0.5


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("shape", "start"),
    [("lopsided", None), ("lopsided", "16u"), ("lopsided", "55u"), ("sine", "98u")],
)
async def test_ripple_on_an_adaptive_record_times_the_edge(
    state_no_sim: SessionState, work_dir: Path, shape: str, start: str | None
):
    """Ripple of 10 % of the step on samples 1 us apart outside the edge, either
    with falls shorter than its rises or a sine: its runs stay ripple wherever
    the window starts, and a window that opens on a ripple rise just before the
    edge is read, not refused."""
    t = np.concatenate(
        [np.arange(100) * US, 100 * US + np.arange(1000) * 1e-8, 110 * US + np.arange(190) * US]
    )
    ripple = 0.1 * 0.099
    traces = {
        "time": t,
        "v(out)": np.interp(t, [0, 100 * US, 101 * US, 103 * US], [L0, L0, L0 - DIP, L1]),
        "i(vsense)": np.interp(t, [0, 100 * US, 101 * US], [1e-3, 1e-3, 0.1])
        + ripple * (_triangle(t) if shape == "lopsided" else 0.5 * np.sin(2 * np.pi * 50e3 * t)),
    }
    raw = _write_raw(work_dir / "lopsided.raw", traces)
    window = None if start is None else {"start": start}
    row = _row(
        await _analyze(state_no_sim, raw, recipe=_disturbance(input="I(VSENSE)", window=window))
    )
    # As in the sine case: the ramp (99 mA/us) has moved at least 1 % of the
    # swing, and at most the ripple's peak to peak plus 1 % of a swing of up to
    # 99 mA plus that peak to peak.
    latest = 100 * US + (ripple + 0.01 * (0.099 + ripple)) / 0.099 * US
    assert EVENT - 1e-12 <= row["event_time"] <= latest
    assert "next_event_time" not in row


@pytest.mark.asyncio
async def test_a_smaller_second_step_neither_counts_as_an_event_nor_as_ripple(
    state_no_sim: SessionState, work_dir: Path
):
    """A second step of 40 mA, under half the first's 99 mA, is not an event,
    and it does not move the first step's event either."""
    traces = _load_step(dense=False)
    t = traces["time"]
    traces["i(vsense)"] = np.interp(
        t, [k * US for k in (0, 100, 101, 200, 201)], [1e-3, 1e-3, 0.1, 0.1, 0.14]
    )
    raw = _write_raw(work_dir / "smaller_step.raw", traces)
    row = _row(await _analyze(state_no_sim, raw, recipe=_disturbance(input="I(VSENSE)")))
    assert row["event_time"] == pytest.approx(EVENT, abs=1e-12)
    assert "next_event_time" not in row


@pytest.mark.asyncio
@pytest.mark.parametrize("glitch", [0.0, -1e-4], ids=["flat-sample", "small-reversal"])
async def test_a_pause_inside_an_edge_does_not_split_it(
    state_no_sim: SessionState, work_dir: Path, glitch: float
):
    """One sample in the middle of the load ramp repeats the one before it, or
    falls 0.1 mA below it, as a duplicate time point or a numerical glitch
    leaves it: the ramp is still one edge, and the reading is the clean one."""
    traces = _load_step()
    current = traces["i(vsense)"]
    (mid,) = np.flatnonzero(np.isclose(traces["time"], 100.5 * US, rtol=0, atol=1e-12))
    current[mid] = current[mid - 1] + glitch
    raw = _write_raw(work_dir / "glitch.raw", traces)
    row = _row(await _analyze(state_no_sim, raw, recipe=_disturbance(input="I(VSENSE)")))
    _assert_load_step_reading(row)
    assert "next_event_time" not in row


@pytest.mark.asyncio
async def test_of_two_steps_of_one_sign_the_first_is_read(
    state_no_sim: SessionState, work_dir: Path
):
    traces = _load_step(dense=False)
    t = traces["time"]
    traces["i(vsense)"] = np.interp(
        t, [k * US for k in (0, 100, 101, 200, 201)], [1e-3, 1e-3, 0.05, 0.05, 0.1]
    )
    raw = _write_raw(work_dir / "two_steps.raw", traces)
    row = _row(await _analyze(state_no_sim, raw, recipe=_disturbance(input="I(VSENSE)")))
    assert row["event_time"] == pytest.approx(EVENT, abs=1e-12)
    assert row["next_event_time"] == pytest.approx(200.01 * US, abs=1e-12)


# ---------------------------------------------------------------------------
# Reductions over runs
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_reduction_reads_each_runs_own_reading(state_no_sim: SessionState, work_dir: Path):
    """Two runs: one comes to rest 17 mV low and never recovers to its level
    before, the other returns to it. Each row has its own event and band; the
    run with no recovery time is counted, not dropped; a field named as the
    row names it reads the number the row shows."""
    shifted = _write_raw(work_dir / "shifted.raw", _load_step())
    returning = _write_raw(work_dir / "returning.raw", _load_step(shift=0.0))
    recovery = _disturbance(input="I(VSENSE)", reduce=["max"], field="recovery_time")
    data = await _analyze(state_no_sim, shifted, returning, recipe=recovery)
    (reduced,) = data["results"]["d"]["reduced"]
    # Back to L0 at 103 us on a rise of DIP per 2 us; inside the band
    # BAND / (DIP / 2 us) earlier.
    assert reduced["value"] == pytest.approx(103 * US - BAND / (DIP / (2 * US)) - EVENT, rel=1e-3)
    assert reduced["no_value_count"] == 1

    for field in ("deviation", "undershoot", "level_before"):
        data = await _analyze(
            state_no_sim,
            shifted,
            recipe=_disturbance(input="I(VSENSE)", reduce=["max"], field=field),
        )
        (reduced,) = data["results"]["d"]["reduced"]
        row = await _analyze(state_no_sim, shifted, recipe=_disturbance(input="I(VSENSE)"))
        assert reduced["value"] == _row(row)[field]

