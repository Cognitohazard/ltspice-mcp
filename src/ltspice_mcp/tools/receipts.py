"""The experiment receipt: its shape, its schema, and how it is rendered.

``run_experiments`` and ``jobs`` return the same envelope — job identity, source
provenance, completeness accounting, run rows, failures, observations, and the
attached analysis — so the shape lives here rather than in either tool.

The order of operations matters and is the reason ``ReceiptSnapshot`` exists.
The coordinator mutates jobs only on the event loop, so ``snapshot_receipt``
copies every job-derived fact synchronously; the renderers below then render
and project that detached value, and the presenter cuts the answer to its
target off the loop, without ever observing a later job transition.
"""

from __future__ import annotations

import copy
import functools
import json
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Literal, get_args

from ltspice_mcp.errors import PathSecurityError
from ltspice_mcp.lib import not_shown, said_once, services
from ltspice_mcp.lib.asc_document import is_asc
from ltspice_mcp.lib.capabilities import CAPABILITIES_CALL
from ltspice_mcp.lib.circuit_checks import rows_of
from ltspice_mcp.lib.continuation import PAGE_CALL, Unfilled, inspect_call, mcp_call
from ltspice_mcp.lib.cursor_codec import canonical_json
from ltspice_mcp.lib.experiment_runner import live_run_progress
from ltspice_mcp.lib.experiment_types import (
    ACTIVE_CASE_STATUSES,
    OWNER_STOPPED,
    TERMINAL_CASE_STATUSES,
    Completeness,
    ExperimentCase,
    ExperimentCaseStatus,
    ExperimentJob,
    ExperimentStatus,
    ManifestEntry,
    SourceRecord,
    sample_index,
)
from ltspice_mcp.lib.job_simulator import NOTE_CODES, JobSimulator, job_simulator
from ltspice_mcp.lib.job_types import NON_TERMINAL_LIVE_STATUSES, TERMINAL_STATUSES
from ltspice_mcp.lib.log_conditions import reply_fields
from ltspice_mcp.lib.log_parser import diagnostic_collapse_key
from ltspice_mcp.lib.log_types import given_no_value
from ltspice_mcp.lib.native_records import NativeCaseRecord
from ltspice_mcp.lib.pagination import page_of
from ltspice_mcp.lib.pointers import remedies, say
from ltspice_mcp.lib.points import STEPS_SCHEMA, steps_shown
from ltspice_mcp.lib.presenter import (
    Answer,
    ListCut,
    Record,
    record_cursor,
    say_where_the_rest_is,
)
from ltspice_mcp.lib.projection import (
    absent_path_warnings,
    keep_plan,
    project_row,
    resolve_field_paths,
)
from ltspice_mcp.lib.raw_parser import other_raw_path
from ltspice_mcp.lib.reply_cuts import CUT, ITEMS, NEVER, rows
from ltspice_mcp.lib.reply_fields import says_nothing
from ltspice_mcp.lib.response_budget import estimate_tokens
from ltspice_mcp.lib.result_observations import measurements_failed_in_every_run
from ltspice_mcp.lib.run_end import RAW_LEFT_KEY
from ltspice_mcp.lib.sheet_results import places_results, sheets_reported
from ltspice_mcp.lib.simulator_build import SimulatorExecutable
from ltspice_mcp.state import SessionState
from ltspice_mcp.tools import analyze
from ltspice_mcp.tools._base import (
    CUT_SCHEMA,
    DIAGNOSTICS_COVERAGE_SCHEMA,
    ENVELOPE_ERROR_SCHEMA,
    FINDING_LIST_CUT,
    FINDING_SCHEMA,
    OUTCOME_SCHEMA,
    RUN_DIAGNOSTICS_SCHEMA,
    CallOutcome,
    JobAnswerParts,
    failures_schema,
    outcome_of,
    page_schema,
)

#: The most circuit groups one ``jobs(action="list")`` reply sends.
JOBS_PAGE_LIMIT = 50

_MANIFEST_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "path": {"type": "string"},
        "sha256": {"type": "string"},
        "staged": {"type": "boolean"},
        "live": {"type": "boolean"},
        "staged_path": {"type": ["string", "null"]},
        "reason": {"type": ["string", "null"]},
        "section": {"type": ["string", "null"]},
    },
    "required": [
        "path",
        "sha256",
        "staged",
        "live",
        "staged_path",
        "reason",
        "section",
    ],
}

#: How a standing note already sent in full this session is sent again: by its
#: code, with this count in place of its text (``lib/said_once.py``).
SAID_BEFORE_SCHEMA: dict[str, Any] = {
    "type": "integer",
    "minimum": 1,
    "description": (
        "Present in place of the note's text when this session was already sent it "
        "in full: how many replies carried it before. jobs(action='status', job_id=...) sends "
        "every note in full."
    ),
}


def said_before_or_whole(whole: dict[str, Any], *names: str) -> dict[str, Any]:
    """An entry that is either ``whole``, with no ``said_before``, or a
    standing note already sent in full: ``names`` (its identity) and
    ``said_before``, and nothing else. Two branches, so a whole entry still
    has to carry every field ``whole`` requires."""
    short = {
        "type": "object",
        "properties": {
            **{name: whole["properties"][name] for name in names},
            "said_before": SAID_BEFORE_SCHEMA,
        },
        "required": [*names, "said_before"],
        "additionalProperties": False,
    }
    return {"anyOf": [{**whole, "not": {"required": ["said_before"]}}, short]}


OBSERVATION_SCHEMA: dict[str, Any] = said_before_or_whole(
    {
        "type": "object",
        "properties": {
            "code": {"type": "string"},
            "kind": {"type": "string"},
            "detail": {"type": "string"},
            "evidence": {},
        },
        "required": ["code", "kind", "detail"],
    },
    "code",
    "kind",
)

#: A receipt failure names the case that failed, not a stage (see Envelope).
CASE_FAILURE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "case_id": {"type": "string"},
        "case_ids": {"type": "array", "items": {"type": "string"}, CUT: NEVER},
        "count": {"type": "integer"},
        "code": {"type": "string"},
        "message": {"type": "string"},
        "evidence": {"type": "object"},
        "hint": {"type": "string"},
        "hint_said_before": SAID_BEFORE_SCHEMA,
    },
    "required": ["case_id", "code", "message"],
    # The hint, or how many replies carried it before: never both.
    "not": {"required": ["hint", "hint_said_before"]},
}

# Recovery guidance per classified failure code, worded for the six tools this
# profile exposes. These are the surviving arms of three exception hints that
# were keyed by exception classes nothing ever raised, so no caller saw them;
# the case-level failure code is the signal that actually reaches a caller.
# They live beside the receipt that carries them because the failure channel
# exists only here — another profile growing one would need its own wording,
# not a share of this table.
_FAILURE_CODE_HINTS: dict[str, str] = {
    "convergence_failed": (
        "Add a .OPTIONS directive to the deck (e.g. .OPTIONS reltol=0.003 or "
        ".OPTIONS method=gear), or check component values for very large/small ratios."
    ),
    "singular_matrix": (
        "This usually means a floating node or short circuit. Use inspect with a "
        "net query to trace connectivity, or read the netlist directly."
    ),
    "missing_model": (
        f"{inspect_call('model', mode='search', query=Unfilled('model name'))} "
        "fuzzy-matches it against the simulator's own libraries, or add a "
        ".lib/.include for it to the deck."
    ),
    "missing_include": (
        "The simulator could not open a file that a card names. The message gives "
        "the name it looked for. Correct that name on the card, or name the file by "
        "its full path."
    ),
    "ngspice_lib_path_space": (
        "This ngspice reads the path of '.lib <file> <section>' up to its first space, "
        "in quotes or not (seen on ngspice-42; ngspice-47 reads it). `evidence.library_path` "
        "is the path it was given: the server's copy, which is under its working folder and "
        "keeps the names of the library's own folders and file, or the library itself when "
        "it is read in place. Where the working folder has the space, start the "
        "server in a folder whose path has no space; where another folder on that path or "
        "the file has it, rename that one. Or use ngspice-47."
    ),
    "ngspice_lib_section": (
        "ngspice is running in an LTspice/PSPICE-compatibility mode, which reads "
        "a sectioned '.lib <file> <section>' as two plain includes and drops the "
        "section — so the corner select came back as a missing file. Set "
        '[simulator] ngbehavior = "hsa" in ltspice-mcp.toml (or '
        "LTSPICE_MCP_NGBEHAVIOR=hsa) and restart the server. The server runs "
        "ngspice without any .spiceinit, so a 'set ngbehavior' there has no effect."
    ),
    "ngspice_mode_mismatch": (
        "ngspice read the deck in other compatibility modes than the ones the server "
        "passed and read the deck in; evidence names both. The server already skips any "
        ".spiceinit, so look for a 'set ngbehavior' in the installation's spinit (found "
        "through SPICE_SCRIPTS or ngspice's own scripts folder). Remove it, or set "
        "[simulator] ngbehavior to the same mode and restart the server."
    ),
    "run_timeout": (
        "The simulator ran past the per-case run timeout and was stopped. evidence "
        "names the bound and whether it was the request's or the server default; "
        "the partial_progress observation says how far the run got. If it needs "
        "longer, resubmit with a larger execution.run_timeout_s (a server default comes "
        f"from [simulation] run_timeout, limits.run_timeout_s in {CAPABILITIES_CALL}). "
        "If it should have been quick, read evidence.log_excerpt for a collapsing timestep."
    ),
    "job_deadline": (
        "The job's execution.job_deadline_s elapsed before this case finished; "
        "results already produced are kept. Resubmit the unfinished cases with a "
        "larger job_deadline_s, or split them across jobs."
    ),
    "kill_unconfirmed": (
        "The simulator was told to stop but did not report exit within the kill "
        "grace period, so it may still be running, and its concurrency slot stays "
        "reserved until it exits (the job then gains a late_simulator_exit "
        "observation). If it never does, end the simulator process whose command "
        "line carries this job_id, or restart the server."
    ),
}

_ARTIFACT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "path": {"type": "string"},
        "content_type": {"type": "string"},
        "sha256": {"type": "string"},
        "bytes": {"type": "integer"},
    },
    "required": ["path", "content_type", "sha256", "bytes"],
}

#: Why a run row's measurement fields were not read (``measurements_coverage``).
MEASUREMENTS_COVERAGE = ("not_read", "log_unread", "simulator_unsupported")

#: A list of steps of one measurement: the run's step count bounds it.
_STEPS_SCHEMA: dict[str, Any] = {"type": "array", "items": {"type": "integer"}, CUT: NEVER}

RUN_RECORD_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "case_id": {
            "type": "string",
            "description": (
                "<circuit id>-case-<number>, the number counting the circuit's cases "
                "from 0, four digits or more (guide section 'variations')."
            ),
        },
        "run_index": {
            "type": "integer",
            "description": "The case's place among the whole job's cases, from 0.",
        },
        "circuit": {"type": "string"},
        "assignments": {
            "type": "object",
            "description": "The value each variation target takes in this case.",
        },
        "native_statistics": {"type": "object"},
        "status": {
            "type": "string",
            "enum": list(get_args(ExperimentCaseStatus)),
            "description": (
                "The case's own status, not the job's: produced once the simulator wrote "
                "its output; failed, cancelled or skipped when it ended without it; "
                "queued, submitted or running before."
            ),
        },
        "raw": {"type": ["string", "null"]},
        "log": {"type": ["string", "null"]},
        "other_raws": {"type": "object", "additionalProperties": {"type": "string"}},
        "simulator_version": {"type": ["string", "null"]},
        "diagnostics": RUN_DIAGNOSTICS_SCHEMA,
        "diagnostics_coverage": DIAGNOSTICS_COVERAGE_SCHEMA,
        "failed_measurements": {
            "type": "array",
            "items": {"type": "string"},
            # One name per .meas the run printed failed: the deck bounds it,
            # and leaving one out would read as taken.
            CUT: NEVER,
            "description": (
                "The .meas LTspice printed as failed in this run, by name in the log's "
                "order. The measurements recipe reads the values."
            ),
        },
        "failed_measurement_steps": {
            "type": "object",
            "additionalProperties": _STEPS_SCHEMA,
            "description": (
                "For a failed_measurements name that failed at some steps of a stepped "
                "run only: those steps, from 0. A name not here failed at every step."
            ),
        },
        "measurements_not_established": {
            "type": "object",
            "additionalProperties": _STEPS_SCHEMA,
            "description": (
                "Steps, from 0, at which a .meas's printed value is not established "
                "as its result (LTspice XVII prints 0 for a step whose measurement "
                "failed); the measurements recipe reads them as null."
            ),
        },
        "measurements_not_printed": {
            "type": "array",
            "items": {"type": "string"},
            # One name per .meas the deck requests: the deck bounds it.
            CUT: NEVER,
            "description": (
                "The .meas the deck requests that the run's log printed nothing for, "
                "not even a failure."
            ),
        },
        "measurements_coverage": {
            "type": "string",
            "enum": list(MEASUREMENTS_COVERAGE),
            "description": (
                "Present when the row's failed_measurements were not read: "
                "'not_read', a run recorded before the server kept them; "
                "'log_unread', the log's measurements could not be read; "
                "'simulator_unsupported', a simulator whose measure output the server "
                "does not read."
            ),
        },
        "steps": STEPS_SCHEMA,
        "attempt": {
            "type": "object",
            "properties": {
                "execution_job_id": {"type": "string"},
                "attempt_index": {"type": "integer", "minimum": 0},
                "run_token": {"type": "string"},
                "reused": {"type": "boolean"},
            },
            "required": ["execution_job_id", "attempt_index", "run_token", "reused"],
            "additionalProperties": False,
        },
    },
    # run_fields may project away any key, so the shared row fragment
    # deliberately requires none of them.
}

#: How a list of run rows is cut: whole rows, each named by its case and run,
#: which ``run_fields`` may project out of the reply.
RUN_ROWS_CUT: dict[str, Any] = rows("case_id", "run_index", projected_by="run_fields")

#: A lint finding as a receipt's entry holds it: its file is the entry's
#: ``file`` when every finding of the entry is in one.
_LINT_FINDING_SCHEMA: dict[str, Any] = {
    **FINDING_SCHEMA,
    "properties": {
        **FINDING_SCHEMA["properties"],
        "at": {
            key: value
            for key, value in FINDING_SCHEMA["properties"]["at"].items()
            if key != "required"
        },
    },
}

#: The run-row fields a reply about a job states once, under
#: ``runs.every_row``, when every row of the job holds one value of it.
EVERY_ROW_FIELDS: tuple[str, ...] = (
    "simulator_version",
    "diagnostics",
    "diagnostics_coverage",
    "failed_measurements",
    "failed_measurement_steps",
    "measurements_not_established",
    "measurements_not_printed",
    "measurements_coverage",
)

RUNS_PAGE_SCHEMA: dict[str, Any] = page_schema(
    {
        "type": "array",
        "items": RUN_RECORD_SCHEMA,
        CUT: RUN_ROWS_CUT,
        "description": "A field stated under every_row is left out of each row.",
    },
    with_cursor=False,
    every_row={
        "type": "object",
        "properties": {name: RUN_RECORD_SCHEMA["properties"][name] for name in EVERY_ROW_FIELDS},
        "additionalProperties": False,
        "description": (
            "The fields every run row of the job holds with this one value, each left "
            "out of the rows (unlike evidence.every_row of an analyze_results "
            "observation, a flag, these are the values)."
        ),
    },
    hint={
        "type": "string",
        "description": (
            "Present when the rows were cut and no cursor reads the rest (a "
            "receipt with no job): where the rest is."
        ),
    },
)

#: Every top-level key a run row can carry, read off its schema: the roots a
#: ``run_fields`` path may start at.
RUN_ROW_KEYS: tuple[str, ...] = tuple(RUN_RECORD_SCHEMA["properties"])


def resolve_run_fields(paths: list[str]) -> list[str]:
    """``run_fields`` as the run-row projection reads them, on
    ``run_experiments`` and ``jobs(runs)`` alike: rooted at a run row's own
    keys, each read once. ``ValueError`` for a path no run row can carry."""
    return list(dict.fromkeys(resolve_field_paths(paths, RUN_ROW_KEYS, argument="run_fields")))


#: A receipt's own ``status``, which is the job's: a separate vocabulary from
#: its run rows' case statuses.
JOB_STATUS_SCHEMA: dict[str, Any] = {
    "type": "string",
    "description": (
        f"The job's status: one of {', '.join(get_args(ExperimentStatus))}; unknown in "
        "an error reply that read no job. A run row's status is its case's own: a case "
        "that ran is produced."
    ),
}

_COMPLETENESS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "declared": {"type": "integer"},
        "expanded": {"type": "integer"},
        "submitted": {"type": "integer"},
        "produced": {"type": "integer"},
        "failed": {"type": "integer"},
        "cancelled": {"type": "integer"},
        "skipped": {"type": "integer"},
        "reused": {"type": "integer"},
    },
    "required": [
        "declared",
        "expanded",
        "submitted",
        "produced",
        "failed",
        "cancelled",
        "skipped",
        "reused",
    ],
}

# The derived view of ``completeness``, and only that: the raw counters
# live in ``completeness`` and are not restated here.
_PROGRESS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "expanded": {"type": "integer"},
        "terminal": {"type": "integer"},
        "remaining": {"type": "integer"},
    },
    "required": ["expanded", "terminal", "remaining"],
}

#: Marks a reply field that belongs to how the job's answer was delivered (a
#: wait's ``timed_out``, a run's ``replayed``, the jobs ``action``), not to the
#: answer: two deliveries of one finished job differ in these and in nothing else.
DELIVERY = "x-delivery"

#: Every job this server runs is an experiment. The key stays on the wire
#: because a client reads it to tell a receipt from the error envelope.
JOB_TYPE_SCHEMA: dict[str, Any] = {"type": "string"}

LINEAGE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "root_job_id": {"type": "string"},
        "parent_job_id": {"type": ["string", "null"]},
        "attempt_index": {"type": "integer", "minimum": 0},
    },
    "required": ["root_job_id", "parent_job_id", "attempt_index"],
    "additionalProperties": False,
}


#: How many kinds of fact ``runs_not_shown`` names a run for, over all kinds:
#: the first run of each of the first kinds, each run naming at most
#: :data:`NOT_SHOWN_KINDS_PER_RUN` of them. Every kind keeps its count.
NOT_SHOWN_NAMED = not_shown.NAMED

#: How many kinds one named run is named for.
NOT_SHOWN_KINDS_PER_RUN = not_shown.KINDS_PER_ENTRY

#: The schema of ``runs_not_shown``: never cut and never shortened.
RUNS_NOT_SHOWN_SCHEMA: dict[str, Any] = {
    "type": "object",
    "description": (
        "Present when run rows were left out and some of the runs after the rows "
        "sent carry a fact about their outcome. counts: per kind "
        "('diagnostics.<code>', 'failed_measurements', 'measurements_not_established', "
        "'measurements_not_printed', 'measurements_coverage.<value>', "
        "'diagnostics_coverage.<value>', 'status.<status>'), how many of those runs "
        f"carry it. runs: the first run of each of the first {NOT_SHOWN_NAMED} kinds "
        "that not every run of the job carries, with the cursor that reads its row "
        "when the job has a record. Bounded by itself, whatever the number of kinds "
        "and runs (receipts.NOT_SHOWN_BOUND_TOKENS)."
    ),
    "properties": {
        "counts": {"type": "object", "additionalProperties": {"type": "integer", "minimum": 1}},
        "runs": {
            "type": "array",
            CUT: NEVER,
            "items": {
                "type": "object",
                "properties": {
                    "case_id": {"type": "string"},
                    "run_index": {"type": "integer"},
                    "kinds": {"type": "array", "items": {"type": "string"}, CUT: NEVER},
                    "cursor": {"type": "string"},
                },
                "required": ["case_id", "run_index", "kinds"],
            },
        },
    },
    "required": ["counts"],
}


#: A job's simulator, as the selector ``execution.simulator`` takes
#: (``lib/job_simulator.py``). Every reply that names a job carries it.
JOB_SIMULATOR_SCHEMA: dict[str, Any] = {
    "type": ["string", "null"],
    "description": (
        "The simulator the job ran with, as the selector execution.simulator takes: "
        "a family ('ltspice'), or a family and the name of a configured executable "
        "('ltspice:xvii'). Passed back in this session, it runs the same executable. "
        "Null only for a record that names no simulator this server knows."
    ),
}

#: What the session answering says of a job's selector: the build's name was
#: not recorded, or the session has no simulator under it.
JOB_SIMULATOR_NOTES_SCHEMA: dict[str, Any] = {
    "type": "array",
    # At most one entry per code.
    CUT: NEVER,
    "items": {
        "type": "object",
        "properties": {
            "code": {"enum": list(NOTE_CODES)},
            "detail": {"type": "string"},
            "executable": {
                "type": "string",
                "description": "The executable the record says the job ran.",
            },
        },
        "required": ["code", "detail"],
    },
}


#: What a run's mechanical checks found of the circuits it submits
#: (``lib/circuit_checks.py``): one list of findings, each naming its
#: circuit, so the presenter can cut it as it cuts the run rows, and the
#: parts no check could read.
CIRCUIT_CHECKS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "description": (
        "The electrical and structural sheet rules of each sheet (open pins, loose "
        "wire ends, ...) and the dangling nodes and floating nets of each deck, checked "
        "at submission; the drawing rules and the syntax check are verify_circuit's, "
        "not run here. findings: each names its circuit; cases names the "
        "cases a finding holds in when a variation changes what is connected. "
        "not_checked: what a check could not read, with the way to make it run. "
        "not_shown: present when findings were left out of this reply, how many of "
        "each rule."
    ),
    "properties": {
        "findings": {
            "type": "array",
            "items": {
                **FINDING_SCHEMA,
                "properties": {
                    **FINDING_SCHEMA["properties"],
                    "circuit": {"type": "string"},
                    "evidence": {
                        "type": "object",
                        "properties": {
                            "cases": {"type": "array", "items": {"type": "string"}, CUT: NEVER}
                        },
                    },
                },
                "required": ["circuit", *FINDING_SCHEMA["required"]],
            },
            CUT: FINDING_LIST_CUT,
        },
        "not_checked": {
            "type": "array",
            # One row per circuit and reason, and per cause of a
            # subcircuit_not_read (three at most): the request bounds it.
            CUT: NEVER,
            "items": said_before_or_whole(
                {
                    "type": "object",
                    "properties": {
                        "circuit": {"type": "string"},
                        "check": {"type": "string"},
                        "reason": {
                            "type": "string",
                            "enum": [
                                "symbol_not_found",
                                "sheet_unreadable",
                                "block_sheets_not_checked",
                                "export_failed",
                                "staging_failed",
                                "read_as_ltspice",
                                "subcircuit_not_read",
                                "check_failed",
                                "not_recorded",
                            ],
                        },
                        "detail": {"type": "string"},
                        "remedy": {
                            "type": "string",
                            "description": (
                                "Only on a symbol_not_found row of a job recorded by an earlier "
                                "version, sent as stored; the hint says the remedy now."
                            ),
                        },
                        "parts": {"type": "array", "items": {"type": "string"}, CUT: NEVER},
                        "symbols": {
                            "type": "array",
                            CUT: NEVER,
                            "items": {
                                "type": "object",
                                "properties": {
                                    "symbol": {"type": "string"},
                                    "parts": {
                                        "type": "array",
                                        "items": {"type": "string"},
                                        CUT: NEVER,
                                    },
                                    "problem": {
                                        "type": "string",
                                        "description": (
                                            "What is wrong with the symbol file found; absent "
                                            "when no file of the name was found."
                                        ),
                                    },
                                },
                                "required": ["symbol", "parts"],
                            },
                        },
                        "subcircuits": {"type": "array", "items": {"type": "string"}, CUT: NEVER},
                    },
                    "required": ["circuit", "check", "reason", "detail"],
                },
                "circuit",
                "check",
                "reason",
            ),
        },
        "not_shown": {
            "type": "object",
            "properties": {
                "counts": {
                    "type": "object",
                    "additionalProperties": {"type": "integer", "minimum": 1},
                }
            },
            "required": ["counts"],
        },
    },
}


RUN_EXPERIMENTS_OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "job_id": {"type": ["string", "null"]},
        "request_id": {"type": "string"},
        "control_token": {"type": "string"},
        "lineage": LINEAGE_SCHEMA,
        # A fact about THIS call, not about the job: true when the request_id
        # and canonical payload matched an existing durable experiment, so its
        # receipt came back and no cases were submitted. The replay leaves the
        # job's record as it was.
        "replayed": {"type": "boolean", DELIVERY: True},
        "status": JOB_STATUS_SCHEMA,
        "job_type": JOB_TYPE_SCHEMA,
        "simulator": JOB_SIMULATOR_SCHEMA,
        "simulator_notes": JOB_SIMULATOR_NOTES_SCHEMA,
        "dialect": {"type": ["string", "null"]},
        "analysis_status": {"type": "string"},
        "outcome": OUTCOME_SCHEMA,
        "circuit_checks": CIRCUIT_CHECKS_SCHEMA,
        "source": {
            "type": "array",
            # One entry per circuit the request names: the request bounds it.
            CUT: NEVER,
            "items": said_before_or_whole(
                {
                    "type": "object",
                    "properties": {
                        "circuit": {"type": "string"},
                        "path": {"type": "string"},
                        "sha256": {"type": "string"},
                        "staged_deck": {"type": "string"},
                        "manifest": {"type": "array", "items": _MANIFEST_SCHEMA, CUT: ITEMS},
                        "linter_version": {"type": "string"},
                        "dialect": {"type": ["string", "null"]},
                        "staged_files": {"type": "integer"},
                    },
                    # Only the fields every receipt carries are required. The
                    # digests, staging paths and full manifest are provenance:
                    # they are emitted when 'provenance' is set, and otherwise
                    # omitted, because they are a third of a receipt's bytes
                    # and name files the caller does not open.
                    "required": ["circuit", "path", "dialect"],
                },
                "circuit",
            ),
        },
        # The program the job's cases launched, as identified at submission.
        # Provenance: emitted under 'provenance' only.
        "simulator_executable": {
            "type": ["object", "null"],
            "properties": {
                "path": {"type": "string"},
                "sha256": {"type": ["string", "null"]},
                "bytes": {"type": ["integer", "null"]},
                "modified": {"type": ["string", "null"]},
            },
            "required": ["path", "sha256", "bytes", "modified"],
        },
        "completeness": _COMPLETENESS_SCHEMA,
        "progress": _PROGRESS_SCHEMA,
        "lint": {
            "type": "array",
            # One entry per circuit the request names: the request bounds it.
            CUT: NEVER,
            "items": said_before_or_whole(
                {
                    "type": "object",
                    "properties": {
                        "circuit": {"type": "string"},
                        "file": {
                            "type": "string",
                            "description": "The file every finding of the entry is in.",
                        },
                        "findings": {
                            "type": "array",
                            "items": _LINT_FINDING_SCHEMA,
                            CUT: FINDING_LIST_CUT,
                            # Lint lists only the circuits with findings; the
                            # reply rule would otherwise let a whole entry
                            # leave them out.
                            "minItems": 1,
                        },
                    },
                    "required": ["circuit", "findings"],
                },
                "circuit",
            ),
        },
        "runs": RUNS_PAGE_SCHEMA,
        "analysis": {
            "type": "object",
            "properties": {
                "status": {"type": "string"},
                "request": {"type": ["object", "null"]},
                # An answer of analyze_results, declared by that tool's own
                # schema, so the presenter cuts it as that tool's answer.
                "result": {**analyze.OUTPUT_SCHEMA, "type": ["object", "null"]},
                "error": {"type": ["string", "null"]},
                "observations": {
                    "type": "array",
                    "items": OBSERVATION_SCHEMA,
                    CUT: NEVER,
                },
            },
            # "request" is the caller's own input replayed back — emitted
            # under provenance only, so it cannot be required.
            "required": [
                "status",
                "result",
                "error",
                "observations",
            ],
        },
        "failures": failures_schema(CASE_FAILURE_SCHEMA),
        "observations": {"type": "array", "items": OBSERVATION_SCHEMA, CUT: NEVER},
        "warnings": {"type": "array", "items": {"type": "string"}, CUT: NEVER},
        # What the job recorded beside its runs: the job bounds it.
        "artifacts": {"type": "array", "items": _ARTIFACT_SCHEMA, CUT: NEVER},
        "hint": {"type": "string"},
        "error": ENVELOPE_ERROR_SCHEMA,
        "cut": CUT_SCHEMA,
        "runs_not_shown": RUNS_NOT_SHOWN_SCHEMA,
    },
    "required": [
        "job_id",
        "request_id",
        "replayed",
        "status",
        "outcome",
        "source",
        "completeness",
        "progress",
        "lint",
        "runs",
        "failures",
        "observations",
        "warnings",
        "artifacts",
    ],
}

#: Where a receipt's run rows are, as the presenter names a list; a
#: ``jobs(action="runs")`` answer holds its rows at the same place.
RUN_ROWS = "/runs/items"

#: The name each list a ``jobs`` reply carries sits under, by action: what
#: the list holds, as a receipt's run rows sit under ``runs``.
JOBS_LIST_NAMES: dict[str, str] = {"list": "circuits", "cancel": "kills", "runs": "runs"}

#: The kind of record run rows are read back from: the job's own record,
#: which holds every row, so a cut of them stores nothing.
JOB_RUNS = "job_runs"

#: Where a receipt's circuit-check findings are, as the presenter names a list.
CHECK_ROWS = "/circuit_checks/findings"

#: Where a receipt says how many findings of each rule a cut left out.
CHECKS_NOT_SHOWN = "/circuit_checks/not_shown"

#: The kind of record circuit-check findings are held in: the job's own
#: record, which holds every finding, so a cut of them stores nothing; the
#: page call reads on from it (``jobs``' record reader).
JOB_CHECKS = "job_checks"


def checks_record(job_id: str) -> Record:
    """The record of a job's circuit-check findings."""
    return Record(JOB_CHECKS, job_id)


def run_rows_record(job_id: str, run_fields: Sequence[str] | None = None) -> Record:
    """The record a job's run rows are read back from, with the fields each
    row keeps (``run_fields``, None for every field), which its cursors carry
    so a page read from a cursor alone keeps the rows the caller saw."""
    return Record(
        JOB_RUNS, job_id, None if run_fields is None else tuple(run_fields), projected=True
    )


# The attached analysis is an answer of analyze_results: the receipt presents
# it beside its own under one target (presenter.present_many), cut by that
# tool's schema and stored, when cut, as that tool's answer, so its cursors
# are read by the page call as pages of an analyze_results reply.


def _attached_result(data: Mapping[str, Any]) -> dict[str, Any] | None:
    """The attached analysis's rendered result, when the receipt carries one."""
    analysis_block = data.get("analysis")
    result = analysis_block.get("result") if isinstance(analysis_block, dict) else None
    return result if isinstance(result, dict) else None


#: Where a receipt's attached analysis sits, as the presenter names an answer.
ATTACHED_ANALYSIS = "/analysis/result"


#: The statuses of a run that ended without its output, which a run row says
#: and a reply that leaves the row out names.
_ENDED_WITHOUT_OUTPUT = ("failed", "cancelled", "skipped")


def row_facts(row: Mapping[str, Any]) -> list[str]:
    """The facts about a run's outcome its row carries, by kind: each
    diagnostic's code, each measurement field that names a ``.meas`` that gave
    no value, what of its log was not read, and a status that ended without
    output. What a reply that leaves the row out names (``runs_not_shown``)."""
    kinds = [f"diagnostics.{entry['code']}" for entry in row.get("diagnostics") or ()]
    if row.get("diagnostics_coverage"):
        kinds.append(f"diagnostics_coverage.{row['diagnostics_coverage']}")
    kinds.extend(
        field
        for field in (
            "failed_measurements",
            "measurements_not_established",
            "measurements_not_printed",
        )
        if row.get(field)
    )
    if row.get("measurements_coverage"):
        kinds.append(f"measurements_coverage.{row['measurements_coverage']}")
    if row.get("status") in _ENDED_WITHOUT_OUTPUT:
        kinds.append(f"status.{row['status']}")
    # How many steps a run's results hold was not established when it ended.
    # A record that holds none (not_recorded) is the record's, not the run's.
    steps = row.get("steps") or {}
    if "count" not in steps and "not_established" in steps:
        kinds.append("steps_not_established")
    return list(dict.fromkeys(kinds))


def facts_on_every_row(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The fields of :data:`EVERY_ROW_FIELDS` that every one of ``rows``, a job's whole table as its
    reply holds it, carries with one value, each with that value: equal as
    canonical JSON, never as a place, so two spellings of one path stay
    apart. A field a row leaves out, or holds empty, is on no fact of every
    row. Nothing for fewer than two rows."""
    if len(rows) < 2:
        return {}
    found: dict[str, Any] = {}
    for name in EVERY_ROW_FIELDS:
        value = rows[0].get(name)
        if says_nothing(value):
            continue
        held = canonical_json(value)
        if all(
            not says_nothing(row.get(name)) and canonical_json(row.get(name)) == held
            for row in rows[1:]
        ):
            found[name] = value
    return found


def _state_once(data: dict[str, Any], facts: Mapping[str, Any]) -> None:
    """State once what a reply about a job would repeat: ``facts``
    (:func:`facts_on_every_row` of its rows) under ``runs.every_row``, each
    left out of every row, and, in each whole ``lint`` entry whose findings
    all name one file, that file as the entry's ``file``."""
    runs = data.get("runs")
    if facts and isinstance(runs, dict):
        stated: dict[str, Any] = {}
        for name, value in runs.items():
            if name == "items":
                value = [
                    {key: held for key, held in row.items() if key not in facts} for row in value
                ]
            stated[name] = value
            if name == "items":
                stated["every_row"] = dict(facts)
        data["runs"] = stated
    lint = data.get("lint")
    if isinstance(lint, list):
        data["lint"] = [_file_once(entry) for entry in lint]


def _file_once(entry: Any) -> Any:
    """A lint entry with the file every finding names said once, as its
    ``file``; as it is when its findings name two files or none, or it was
    sent by its circuit alone (``said_before``)."""
    findings = entry.get("findings") if isinstance(entry, dict) else None
    if not findings:
        return entry
    files = {
        at.get("file") if isinstance(at := finding.get("at"), dict) else None
        for finding in findings
    }
    if len(files) != 1 or not isinstance(file := next(iter(files)), str):
        return entry
    stated: dict[str, Any] = {}
    for name, value in entry.items():
        if name == "findings":
            stated["file"] = file
            value = [
                {
                    **finding,
                    "at": {key: held for key, held in finding["at"].items() if key != "file"},
                }
                for finding in value
            ]
        stated[name] = value
    return stated


def _run_identity(index: int, row: Mapping[str, Any]) -> dict[str, Any]:
    """What names a run in ``runs_not_shown``: its case and run index."""
    return {"case_id": str(row.get("case_id")), "run_index": int(row.get("run_index", index))}


@dataclass(frozen=True)
class RowFacts:
    """The facts on a job's whole table, and the kinds every run carries:
    what ``runs_not_shown`` is made from, whatever page a reply holds."""

    facts: not_shown.Facts

    @classmethod
    def of(cls, rows: Sequence[Mapping[str, Any]]) -> RowFacts:
        return cls(not_shown.Facts.of(rows, row_facts, _run_identity))

    def not_shown(
        self,
        start: int,
        record: Record | None,
        *,
        statuses: bool = True,
        stated: Collection[str] = (),
    ) -> dict[str, Any]:
        """``runs_not_shown`` for the rows from ``start`` on (:func:`runs_not_shown`)."""
        return runs_not_shown(self, start, record, statuses=statuses, stated=stated)

    def reserve(
        self,
        start: int,
        record: Record | None,
        *,
        statuses: bool = True,
        stated: Collection[str] = (),
    ) -> int:
        """A first estimate of what ``runs_not_shown`` takes in a reply that
        holds rows from ``start - 1`` on: its size when one row is kept, with
        the margin of a longer name, never above :data:`NOT_SHOWN_BOUND_TOKENS`.
        A larger count can take more (the runs left out then name more
        kinds apart), so the presenter measures the whole reply at the count
        it picks and takes rows off while it is over (``presenter._fit``)."""
        note = self.not_shown(start, record, statuses=statuses, stated=stated)
        if not note:
            return 0
        return min(
            estimate_tokens({"runs_not_shown": note}) + not_shown.RESERVE_MARGIN,
            NOT_SHOWN_BOUND_TOKENS,
        )


#: The one group of ``runs_not_shown``: a job's run rows.
_RUNS_GROUP = "runs"


def runs_not_shown(
    table: RowFacts,
    start: int,
    record: Record | None,
    *,
    statuses: bool = True,
    stated: Collection[str] = (),
) -> dict[str, Any]:
    """What the runs from ``start`` on carry, by ``lib/not_shown.py``, bounded
    by :data:`NOT_SHOWN_BOUND_TOKENS`: every kind's count, and the first run of
    each of the first :data:`NOT_SHOWN_NAMED` kinds that not every run carries,
    with a record cursor that starts at its row. Rows keep their order, so a
    cursor names a row by its index. ``statuses`` False leaves out the kinds
    a reply's failures already name (a receipt with no job). ``stated`` are
    the kinds the reply states of every row (``runs.every_row``), which every
    row left out carries, so none is counted."""
    part = not_shown.not_shown(
        {
            _RUNS_GROUP: not_shown.LeftOut(
                table.facts,
                start,
                (lambda index: record_cursor(record, index)) if record is not None else _no_cursor,
            )
        },
        bound=NOT_SHOWN_BOUND_TOKENS,
        field="runs_not_shown",
        entries="runs",
        keep=lambda kind: kind not in stated and (statuses or not kind.startswith("status.")),
    )
    return part.get(_RUNS_GROUP, {})


def _no_cursor(_index: int) -> None:
    return None


def _kind_vocabulary() -> list[str]:
    """Every kind :func:`row_facts` can give a run row: a log's, and what a
    run's measurements and status state."""
    return [
        *not_shown.log_kinds(),
        "failed_measurements",
        "measurements_not_established",
        "measurements_not_printed",
        *(f"measurements_coverage.{value}" for value in MEASUREMENTS_COVERAGE),
        *(f"status.{status}" for status in _ENDED_WITHOUT_OUTPUT),
    ]


def _say_where_the_runs_are(
    run_fields: list[str] | None, rows: Callable[[], Sequence[Mapping[str, Any]]]
) -> Callable[
    [str | None, Mapping[str, Any]],
    tuple[
        Callable[[dict[str, Any], Mapping[str, ListCut], Any, str | None], None], dict[str, int]
    ],
]:
    """The words a receipt adds when its run rows are cut: its ``runs`` page
    fields set from the cut, what the rows left out carry (``runs_not_shown``)
    and the way to read the rest, first in its hint; and the bound
    ``runs_not_shown`` reserves of the target. ``rows`` gives the job's whole
    table before any ``run_fields`` projection, read once, off the loop where
    the presentation runs."""
    table: list[RowFacts] = []

    def for_job(
        job_id: str | None, _answer: Mapping[str, Any]
    ) -> tuple[
        Callable[[dict[str, Any], Mapping[str, ListCut], Any, str | None], None], dict[str, int]
    ]:
        if not table:
            table.append(RowFacts.of(rows()))
        facts = table[0]
        record = run_rows_record(job_id, run_fields) if job_id is not None else None
        # A receipt with no job names every failed case in its failures.
        statuses = job_id is not None
        # What the reply states of every row, every row left out carries.
        runs_block = _answer.get("runs")
        every_row = runs_block.get("every_row") if isinstance(runs_block, Mapping) else None
        stated = frozenset(row_facts(every_row)) if isinstance(every_row, Mapping) else frozenset()

        def annotate(
            reply: dict[str, Any], cut: Mapping[str, ListCut], stored: Any, _paged: str | None
        ) -> None:
            entry = cut.get(RUN_ROWS)
            if entry is None:
                return
            runs = reply["runs"]
            runs["returned"] = entry.returned
            if entry.next is None:
                return
            said: list[str] = []
            if job_id is None:
                # Rows with no job are stored, and no page reader reads a
                # stored receipt: the stored file is the way to them.
                rest = _the_rest_of_the_rows(entry, job_id, stored)
                say_where_the_rest_is(reply, RUN_ROWS, entry, rest)
            else:
                said.append(_the_rest_of_the_rows(entry, job_id, stored))
            left_out = facts.not_shown(
                entry.offset + entry.returned, record, statuses=statuses, stated=stated
            )
            if left_out:
                reply["runs_not_shown"] = left_out
            hint = reply.get("hint")
            if isinstance(hint, str) and hint:
                said.append(hint)
            if said:
                reply["hint"] = " ".join(said)

        checks = _say_which_findings_are_left_out(_answer, kept=job_id is not None)

        def annotate_both(
            reply: dict[str, Any], cut: Mapping[str, ListCut], stored: Any, paged: str | None
        ) -> None:
            annotate(reply, cut, stored, paged)
            checks.annotate(reply, cut)

        reserve = facts.reserve(1, record, statuses=statuses, stated=stated)
        apart = {"runs_not_shown": reserve} if reserve else {}
        if checks.reserve:
            apart[CHECKS_NOT_SHOWN] = checks.reserve
        return annotate_both, apart

    return for_job


@dataclass(frozen=True)
class _FindingsLeftOut:
    """The words a receipt adds when its circuit-check findings are cut:
    how many of each rule were left out, and where every one is read."""

    findings: Sequence[Mapping[str, Any]]
    #: Whether the findings are kept in a job's record, which the page call
    #: reads on from; a receipt that names no job has none.
    kept: bool = True

    @property
    def reserve(self) -> int:
        """What a cut of the findings adds at most: every rule's count in
        ``circuit_checks.not_shown``, and the sentence of the hint."""
        if len(self.findings) < 2:
            return 0
        total = len(self.findings)
        return estimate_tokens(
            {"not_shown": {"counts": self._counts(self.findings)}, "hint": self._said(total, total)}
        )

    def _said(self, left_out: int, total: int) -> str:
        if not self.kept:
            return (
                f"{left_out} of {total} circuit-check findings not shown; "
                "verify_circuit reports all."
            )
        return f"{left_out} of {total} circuit-check findings not shown; read on with {PAGE_CALL}."

    @staticmethod
    def _counts(findings: Sequence[Mapping[str, Any]]) -> dict[str, int]:
        return dict(Counter(str(one["rule_id"]) for one in findings))

    def annotate(self, reply: dict[str, Any], cut: Mapping[str, ListCut]) -> None:
        entry = cut.get(CHECK_ROWS)
        if entry is None:
            return
        shown = entry.offset + entry.returned
        left_out = entry.total - shown
        if left_out <= 0:
            return
        reply["circuit_checks"]["not_shown"] = {
            "counts": self._counts(self.findings[shown:])
        }
        if not self.kept:
            # No record holds them, and no call reads a stored receipt: the
            # cut entry says where they are.
            say_where_the_rest_is(reply, CHECK_ROWS, entry, self._said(left_out, entry.total))
            return
        hint = reply.get("hint")
        if isinstance(hint, str) and PAGE_CALL in hint:
            # The run rows' sentence names the page call: a hint names it once.
            said = (
                f"{left_out} of {entry.total} circuit-check findings not shown; read them "
                f"from cut['{CHECK_ROWS}'].next with the call that reads the run rows."
            )
        else:
            said = self._said(left_out, entry.total)
        reply["hint"] = f"{said} {hint}" if isinstance(hint, str) and hint else said


def _say_which_findings_are_left_out(
    answer: Mapping[str, Any], *, kept: bool = True
) -> _FindingsLeftOut:
    checks = answer.get("circuit_checks")
    findings = checks.get("findings") if isinstance(checks, Mapping) else None
    return _FindingsLeftOut(findings if isinstance(findings, list) else [], kept)


def _the_rest_of_the_rows(entry: ListCut, job_id: str | None, stored: Any = None) -> str:
    """The one sentence a reply cut short of a job's run rows says of the
    rest, on a receipt and a runs page alike. An answer that names no job has
    no record: its rest is in the stored answer."""
    left = f"{entry.total - entry.offset - entry.returned} of {entry.total} run rows are not in this reply"
    if job_id is None:
        where = f" in {stored.path}" if stored is not None else ""
        return f"{left}; the complete receipt is{where} under 'answer'."
    return f"{left}; read them from the job's record with {PAGE_CALL}."


@dataclass
class _PageCallNamed:
    """Whether the receipt's hint names the page call, as its annotation last
    left it: one cell the receipt's annotation sets and the attached
    analysis's reads, so one reply names the call once.

    The presenter calls the annotations of a reply's answers outermost first
    (``presenter._present_lists``), on every reply its fit builds, so the
    receipt's, at the reply's root, has set the cell for the reply the
    analysis's annotates. ``tests/test_run_row_facts_stated_once.py`` pins
    that order."""

    named: bool = False


def _telling_the_analysis(
    annotate: Callable[
        [str | None, Mapping[str, Any]],
        tuple[Callable[[dict[str, Any], Mapping[str, ListCut], Any, str | None], None], Any],
    ],
    page_call: _PageCallNamed,
) -> Callable[
    [str | None, Mapping[str, Any]],
    tuple[Callable[[dict[str, Any], Mapping[str, ListCut], Any, str | None], None], Any],
]:
    """The receipt's ``annotate``, which also sets ``page_call``."""

    def for_job(job_id: str | None, answer: Mapping[str, Any]) -> tuple[Any, Any]:
        words, apart = annotate(job_id, answer)

        def told(
            reply: dict[str, Any], cut: Mapping[str, ListCut], stored: Any, paged: str | None
        ) -> None:
            words(reply, cut, stored, paged)
            hint = reply.get("hint")
            page_call.named = isinstance(hint, str) and PAGE_CALL in hint

        return told, apart

    return for_job


def _attached_answer(
    snapshot: ReceiptSnapshot | None,
    fields: list[str] | None,
    page_call: _PageCallNamed | None = None,
) -> Callable[[dict[str, Any], int | None, bool, Sequence[Any]], Answer | None]:
    """The attached analysis of a receipt as the second answer under its
    target: an answer of ``analyze_results`` at :data:`ATTACHED_ANALYSIS`,
    with that tool's caps, words and snapshot (``analyze.analysis_answer``),
    rendered in the row view ``fields`` the delivery asked for.

    Presented (not ``whole``), it sends an observation equal to one of the
    receipt's (``built``, before any is sent by its code) by ``in_receipt``,
    and its hint leaves out the page call when the receipt's names it
    (``page_call``); its stored copy is the analysis as built."""

    def attached(
        data: dict[str, Any], target: int | None, whole: bool, built: Sequence[Any]
    ) -> Answer | None:
        result = _attached_result(data)
        if result is None or snapshot is None or snapshot.analysis_result is None:
            return None
        complete = dict(result)
        if not whole:
            result["observations"] = _in_receipt(result.get("observations"), built)
        answer = analyze.analysis_answer(
            result,
            analyze.attached_snapshot(snapshot.analysis_result, fields),
            root=ATTACHED_ANALYSIS,
            target=target,
            whole=whole,
        )
        if whole:
            return answer
        return replace(
            answer,
            annotate=_without_the_page_call(answer.annotate, page_call),
            complete=complete,
        )

    return attached


def _in_receipt(observations: Any, built: Sequence[Any]) -> Any:
    """``observations`` with each equal to one of the receipt's (by code and
    digest) sent by its code and ``in_receipt``."""
    if not isinstance(observations, list):
        return observations
    held = {said_once.digest(item) for item in built if isinstance(item, dict)}
    return [
        {"code": item["code"], "kind": item.get("kind", ""), "in_receipt": True}
        if isinstance(item, dict) and said_once.digest(item) in held
        else item
        for item in observations
    ]


def _without_the_page_call(annotate: Any, page_call: _PageCallNamed | None) -> Any:
    """The analysis's ``annotate``, leaving its page sentence out of its hint
    when the receipt's hint names the page call."""
    if annotate is None or page_call is None:
        return annotate

    def quiet(
        reply: dict[str, Any], cut: Mapping[str, ListCut], stored: Any, paged: str | None
    ) -> None:
        annotate(reply, cut, stored, paged)
        hint = reply.get("hint")
        if not page_call.named or not isinstance(hint, str):
            return
        rest = hint.replace(analyze.READ_ON_SENTENCE, "", 1).strip()
        if rest:
            reply["hint"] = rest
        else:
            reply.pop("hint", None)

    return quiet


def receipt_parts(
    run_fields: list[str] | None = None,
    snapshot: ReceiptSnapshot | None = None,
    rows: Sequence[Mapping[str, Any]] | None = None,
    *,
    analysis_fields: list[str] | None = None,
) -> JobAnswerParts:
    """What the reply layer needs to deliver a job's answer
    (``tools/_base.present_job_answer``): where its run rows are and the
    record they are read back from, the words a cut of them adds, the
    attached analysis as a second answer, and the measurements routes, which
    are standing notes. ``snapshot``, or ``rows`` for a receipt built without one,
    is the whole table before any ``run_fields`` projection: the facts on
    every row are read from it whatever ``run_fields`` keeps."""

    def whole() -> Sequence[Mapping[str, Any]]:
        # The rows as the job holds them, before any projection or native
        # evidence is rendered: every fact a row carries is on them.
        if snapshot is not None:
            return list(snapshot.runs_by_key.values())
        return rows or ()

    page_call = _PageCallNamed()
    return JobAnswerParts(
        rows=RUN_ROWS,
        record=lambda job_id: run_rows_record(job_id, run_fields),
        annotate=_telling_the_analysis(_say_where_the_runs_are(run_fields, whole), page_call),
        attached=_attached_answer(snapshot, analysis_fields, page_call),
        series=analyze.SERIES,
        other_records=lambda job_id: {CHECK_ROWS: checks_record(job_id)},
        every_row=_facts_of_the_rows,
        state=_state_once,
    )


def _facts_of_the_rows(data: Mapping[str, Any]) -> dict[str, Any]:
    """:func:`facts_on_every_row` of the run rows ``data``, a job's complete
    answer, holds: the job's whole table (``project_receipt_runs``)."""
    runs = data.get("runs")
    rows = runs.get("items") if isinstance(runs, Mapping) else None
    return facts_on_every_row(rows) if isinstance(rows, list) else {}


#: How many assign points an ``identical_samples`` observation names; the
#: rest are counted.
_SAMPLE_POINT_CAP = 10

#: Where a draw is recorded in a case's assignments, for a case recorded
#: before it kept its assign values apart (``ExperimentCase.assigned``).
_DRAWN_PREFIXES = ("random:", "_random_")
_DRAWN_INSTANCE_FIELDS = frozenset(
    {("mismatch", None), ("parameter", "delvto"), ("parameter", "mulu0")}
)


def _assign_point(case: ExperimentCase) -> dict[str, Any]:
    """The ``assign`` values ``case`` ran at: what it recorded, or, for a case
    recorded before it kept them, its assignments without the draws. A draw
    this misses keeps each sample at its own point, so it is compared with
    none rather than with another point's samples."""
    if case.assigned:
        return case.assigned
    point = {}
    for key, value in case.assignments.items():
        if key.startswith(_DRAWN_PREFIXES):
            continue
        if key.startswith("instance:"):
            try:
                *_path, attribute, parameter = json.loads(key[len("instance:") :])
            except (ValueError, TypeError):
                continue
            if attribute == "model_parameter" or (attribute, parameter) in _DRAWN_INSTANCE_FIELDS:
                continue
        point[key] = value
    return point


def _sample_observations(cases: Sequence[ExperimentCase]) -> list[dict[str, Any]]:
    """Where a job's samples all computed the same numbers.

    Each produced sample's raw carries a digest of what it computed
    (``raw_parser.result_digest``). Samples are compared one ``assign`` point
    at a time: at a point the draws cannot move (a supply of 0 V) every
    sample computes the same numbers while other points differ. A point is
    reported only where every sample compared there computed one result:
    two results among many still say some draw changed what was saved.
    "All samples" means every sample of every point ran and each point
    computed one result. A produced sample with no digest, at a point with
    another produced sample, is counted as not compared.
    """
    points: dict[tuple[str, str], tuple[dict[str, Any], list[ExperimentCase]]] = {}
    for case in cases:
        if sample_index(case) is None:
            continue
        point = _assign_point(case)
        key = (case.circuit, json.dumps(point, sort_keys=True, default=str))
        points.setdefault(key, (point, []))[1].append(case)
    running = any(case.status in ("queued", *ACTIVE_CASE_STATUSES) for case in cases)
    alike: dict[str, list[dict[str, Any]]] = {}
    compared_points: dict[str, int] = {}
    whole: dict[str, bool] = {}
    unread = 0
    # In the order the cases ran, so a capped list names the first points.
    for (circuit, _), (point, members) in points.items():
        produced = [case for case in members if case.status == "produced"]
        digests = [case.result_digest for case in produced if case.result_digest is not None]
        if len(produced) > 1:
            unread += len(produced) - len(digests)
        one_result = len(digests) > 1 and len(set(digests)) == 1
        whole[circuit] = whole.get(circuit, True) and one_result and len(digests) == len(members)
        if len(digests) > 1:
            compared_points[circuit] = compared_points.get(circuit, 0) + 1
        if one_result:
            alike.setdefault(circuit, []).append(
                {
                    "circuit": circuit,
                    **({"assigned": point} if point else {}),
                    "samples": len(digests),
                }
            )
    observations: list[dict[str, Any]] = []
    if alike:
        # Each circuit is one of three kinds, and the detail says which.
        every = [c for c in alike if whole[c]]
        everywhere = [
            c for c, found in alike.items() if len(found) == compared_points[c] and not whole[c]
        ]
        partly = [c for c, found in alike.items() if len(found) < compared_points[c]]
        groups: list[dict[str, Any]] = []
        named = 0
        listed = 0
        for circuit, found in alike.items():
            if circuit not in partly and len(found) > 1:
                groups.append({"circuit": circuit, "points": len(found)})
                continue
            for row in found:
                named += 1
                if listed < _SAMPLE_POINT_CAP:
                    groups.append(row)
                    listed += 1
        evidence: dict[str, Any] = {"groups": groups}
        if named > listed:
            evidence["points_truncated"] = named
        so_far = " so far" if running else ""
        sentences = []
        if every:
            sentences.append(
                f"All samples of {', '.join(every)} computed the same results{so_far}."
            )
        if everywhere:
            sentences.append(
                f"Every sample of {', '.join(everywhere)} that was compared computed the "
                f"same results{so_far}, though not every sample was compared."
            )
        if partly:
            sentences.append(
                f"Samples of {', '.join(partly)} computed the same results{so_far} at the "
                "assign points listed for them and differ at the others."
            )
        sentences.append(
            "Where samples computed the same results, their draws changed nothing the "
            "simulator saved"
            + (
                ": check that the rules reach a part the deck saves, or that the PDK's "
                "statistical models are switched on."
                if every or everywhere
                else "."
            )
        )
        observations.append(
            {
                "code": "identical_samples",
                "kind": "sampling",
                "detail": " ".join(sentences),
                "evidence": evidence,
            }
        )
    if unread:
        plural = unread != 1
        observations.append(
            {
                "code": "samples_not_compared",
                "kind": "sampling",
                "detail": (
                    f"{unread} produced sample{'s carry' if plural else ' carries'} no digest "
                    f"of what {'they' if plural else 'it'} computed (a job recorded before "
                    "samples were compared, a sample whose results were recovered after the "
                    "process running it stopped, or a raw the reader cannot walk to its end "
                    "within the limits it reads with), so "
                    f"whether {'they differ' if plural else 'it differs'} from the other "
                    "samples at the same assign point was not checked."
                ),
                "evidence": {"count": unread},
            }
        )
    return observations


def _measurement_observations(cases: Sequence[ExperimentCase]) -> list[dict[str, Any]]:
    """Each circuit's ``.meas`` that gave no value in any run whose
    measurements were read (``result_observations.measurements_failed_in_every_run``),
    from what each case kept when its run ended (``log_types.given_no_value``)."""
    by_circuit: dict[str, list[dict[str, Any]]] = {}
    for case in cases:
        for facts in _read_facts((case,)):
            by_circuit.setdefault(case.circuit, []).append(facts)
    observations: list[dict[str, Any]] = []
    for circuit, read in by_circuit.items():
        failed = [given_no_value(facts) for facts in read]
        requested = next((facts["requested"] for facts in read if "requested" in facts), None)
        found = measurements_failed_in_every_run(
            failed,
            requested,
            printed=_printed(read) is True,
            circuit=circuit if len(by_circuit) > 1 else None,
        )
        if found is not None:
            observations.append(dict(found))
    return observations


def _results_in_the_job_folder(job_id: str, sheets: list[str]) -> dict[str, Any]:
    """Say that a sheet's run left its results in the job folder, not beside
    the sheet, where LTspice's own window opens a sheet's results."""
    named = ", ".join(sheets)
    return {
        "code": "results_not_beside_sheet",
        "kind": "provenance",
        "detail": (
            f"The results of {named} are in the job folder; nothing was written beside "
            "the sheet. LTspice's window opens a sheet's results from beside it, under "
            f'its name, so it does not show these. jobs(action="place_beside_sheet", '
            f'job_id="{job_id}", case_id=...) copies a case\'s there.'
        ),
        "evidence": {"sheets": sheets},
    }


def progress_from_completeness(completeness: Completeness) -> dict[str, int]:
    """Project durable accounting into the shared progress fact.

    The three DERIVED numbers only. ``completeness`` keeps all raw counters,
    unchanged and always, so each counter is one key away and neither this
    block nor the hint restates them.
    """
    return {
        "expanded": completeness.expanded,
        "terminal": completeness.terminal,
        "remaining": completeness.expanded - completeness.terminal,
    }


def finalize_receipt(data: dict[str, Any]) -> dict[str, Any]:
    """Normalize completeness and attach its ``progress`` projection."""
    raw = data["completeness"]
    completeness = raw if isinstance(raw, Completeness) else Completeness(**raw)
    data["completeness"] = asdict(completeness)
    data["progress"] = progress_from_completeness(completeness)
    return data


@dataclass(frozen=True)
class ReceiptSnapshot:
    """One loop-atomic copy of every job-derived receipt fact.

    The coordinator mutates jobs only on the event loop.  Constructing this
    value is deliberately synchronous, and every mutable leaf is detached from
    the job before control can return to the loop.  Presentation can therefore
    render, project and cut it off the loop without observing a later job
    transition.
    """

    job_id: str
    request_id: str | None
    status: str
    dialect: str | None
    control_token: str | None
    sources: tuple[SourceRecord | dict[str, Any], ...]
    lint: tuple[dict[str, Any], ...]
    circuit_checks: dict[str, list[dict[str, Any]]]
    """What the run's checks found of each circuit, in request order
    (:func:`circuit_checks_of`): ``findings`` and ``not_checked``."""
    runs_by_key: dict[tuple[str, int], dict[str, Any]]
    native_by_key: dict[tuple[str, int], NativeCaseRecord]
    completeness: Completeness
    failures: tuple[dict[str, Any], ...]
    observations: tuple[dict[str, Any], ...]
    artifacts: tuple[dict[str, Any], ...]
    analysis_status: str
    analysis_result: dict[str, Any] | None
    analysis_error: str | None
    analysis_observations: tuple[dict[str, Any], ...]
    analysis_request: dict[str, Any] | None
    simulator_executable: SimulatorExecutable | None = None
    simulator: JobSimulator = field(default_factory=lambda: JobSimulator(None))
    """The job's simulator as its replies name it (``job_simulator``)."""
    lineage: dict[str, Any] | None = None
    simulator_class: str | None = None
    """The class name of the job's simulator as its record keeps it, which
    says whether this server runs a recoverable job of it."""
    measures: bool = False
    """Whether a finished job's deck requests a ``.meas``, as the runner kept
    it on its cases (:func:`_requests_measures`)."""
    measurements_read: bool | None = None
    """Whether the ``measurements`` recipe reads the log of at least one run
    of a finished job (:func:`_printed`); None where no case's record says,
    a record written before the server kept it, or the job has not ended."""
    path_denied_hint: str | None = None
    """The session's sandbox guidance, which a ``path_denied`` failure row
    carries as its hint. Not a job fact: the remedy is the sandbox setting as
    it reads now, so it comes from the session rather than the record."""

    @property
    def outcome(self) -> CallOutcome:
        """Receipt outcome derived only from copied status and completeness."""
        return _terminal_outcome(self)

    _projected: dict[tuple[str, ...] | None, tuple[dict[str, Any], tuple[str, ...]]] = field(
        default_factory=dict, compare=False, repr=False
    )
    """Each ``run_fields`` projection of the run rows, rendered once: a reply
    builds its answer once per presentation it tries, and no presentation
    changes the rows."""

    def projected_runs(
        self, run_fields: list[str] | None
    ) -> tuple[dict[str, Any], tuple[str, ...]]:
        """Every run row projected by ``run_fields``, as one page, with the
        warnings the projection gave; rendered once per projection. The page
        is shared: copy it before changing it."""
        key = None if run_fields is None else tuple(run_fields)
        if key not in self._projected:
            said: list[str] = []
            rows = list(self.runs_by_key.values())
            page = page_of(rows, total=len(rows))
            page["items"] = _project_run_rows(
                [dict(row) for row in page["items"]],
                run_fields,
                native_by_key=self.native_by_key,
                warnings=said,
            )
            self._projected[key] = (page, tuple(said))
        return self._projected[key]

    @functools.cached_property
    def rendered_failures(self) -> tuple[dict[str, Any], ...]:
        """The failure rows, collapsed once: every rendering of the receipt
        reads the same rows."""
        return tuple(_render_failures(self.failures, self.path_denied_hint))


def render_receipt_snapshot(
    snapshot: ReceiptSnapshot,
    *,
    control_token: str | None = None,
    provenance: bool = False,
    run_fields: list[str] | None = None,
    analysis_fields: list[str] | None = None,
    analysis_served: Collection[str] | None = None,
) -> dict[str, Any]:
    """A job's complete answer at the moment of ``snapshot``, with every run
    row, as every delivery of it sends it: the run receipt, a wait, a status.
    It knows nothing of a wait; what a delivery adds (``timed_out``,
    ``replayed``, ``action``) is the delivery's to add.

    The snapshot's leaves are already detached from the job, and rendering
    never writes through them — the only row edits build or own their dicts —
    so the envelope shares them rather than copying them per render.
    """
    run_warnings: list[str] = []
    runs = project_receipt_runs(snapshot, run_fields, warnings=run_warnings)
    data: dict[str, Any] = {
        "job_id": snapshot.job_id,
        "request_id": snapshot.request_id,
        "job_type": "experiment",
        "status": snapshot.status,
        "analysis_status": snapshot.analysis_status,
        **snapshot.simulator.fields(),
        "dialect": snapshot.dialect,
        "outcome": snapshot.outcome,
        "circuit_checks": copy.deepcopy(snapshot.circuit_checks),
        "source": [
            _source_payload(source, provenance=provenance)
            if isinstance(source, SourceRecord)
            else dict(source)
            for source in snapshot.sources
        ],
        "completeness": snapshot.completeness,
        "lint": list(snapshot.lint),
        "runs": runs,
        "failures": list(snapshot.rendered_failures),
        "observations": list(snapshot.observations),
        "warnings": run_warnings,
        "artifacts": list(snapshot.artifacts),
        "hint": (
            f"Experiment {snapshot.job_id} is still running; "
            f"{mcp_call('jobs', {'action': 'wait', 'job_id': snapshot.job_id})} "
            "continues waiting."
            if snapshot.status not in TERMINAL_STATUSES
            else _terminal_hint(snapshot)
        ),
    }
    emitted_control_token = control_token if control_token is not None else snapshot.control_token
    if emitted_control_token is not None and (
        snapshot.lineage is not None or snapshot.status not in TERMINAL_STATUSES
    ):
        data["control_token"] = emitted_control_token
    data["hint"] = _with_findings_said(data["hint"], snapshot, data.get("control_token"))
    if snapshot.lineage is not None:
        data["lineage"] = dict(snapshot.lineage)
    if snapshot.analysis_status != "not_requested":
        rendered_result: dict[str, Any] | None = None
        analysis_error = snapshot.analysis_error
        not_rendered: dict[str, Any] | None = None
        if snapshot.analysis_result is not None:
            try:
                rendered_result = analyze.render_attached_analysis(
                    snapshot.analysis_result, fields=analysis_fields, served=analysis_served
                )
            except analyze.AttachedAnalysisNotRendered as exc:
                # An analysis an earlier release stored, told by its version:
                # only this part is replaced, by the note naming the call that
                # reads it, and the receipt and its run rows still answer.
                analysis_error = str(exc)
                not_rendered = {
                    "code": analyze.NOT_RENDERED_CODE,
                    "kind": "coverage",
                    "detail": str(exc),
                }
        analysis_observations = list(snapshot.analysis_observations)
        if not_rendered is not None:
            analysis_observations.append(not_rendered)
        data["analysis"] = {
            "status": snapshot.analysis_status,
            "result": rendered_result,
            "error": analysis_error,
            "observations": analysis_observations,
        }
        if provenance:
            # The caller's own attached-analysis input, replayed back —
            # proof of what ran, not something to re-read every turn.
            data["analysis"]["request"] = copy.deepcopy(snapshot.analysis_request)
    if provenance:
        executable = snapshot.simulator_executable
        data["simulator_executable"] = executable.to_record() if executable else None
    return data


_FAILURE_CASE_ID_CAP = 10
"""How many case ids a collapsed failure row names before deferring to ``count``."""


def _failure_message_key(row: Mapping[str, Any]) -> str:
    """``row``'s message as rows are folded by it: :func:`diagnostic_collapse_key`,
    without the run token its results file and log are named by, which is the
    one thing two cases that failed alike never share."""
    message = str(row.get("message", ""))
    raw = (row.get("evidence") or {}).get(RAW_LEFT_KEY)
    if isinstance(raw, str) and (token := Path(raw).stem):
        message = message.replace(token, "<run>")
    return diagnostic_collapse_key(message)


def _render_failures(
    rows: tuple[dict[str, Any], ...] | list[dict[str, Any]],
    path_denied_hint: str | None = None,
) -> list[dict[str, Any]]:
    """Collapse repeated failures into one counted row and attach recovery hints.

    A case failure carries a ~20-line log excerpt in its message, and a sweep
    or Monte Carlo that fails for one reason fails that way in every case — a
    hundred cases is a hundred copies of the same kilobyte in a list the
    presenter never cuts. Rows sharing a ``(code, message)`` key
    therefore become one row naming its cases, exactly as the log reader
    already collapses a repeated diagnostic within one log.

    The key runs through :func:`diagnostic_collapse_key` because the excerpt
    ends in the case's own numeric state, so cases that failed for one reason
    are byte-identical only when they are also numerically identical — which in
    a Monte Carlo they never are. The emitted row is one member verbatim, so
    the results file and the log it names are its own ``case_id``'s.

    Which member is decided by case id, not by which case happened to finish
    first: cases run in parallel, so completion order varies between runs, and
    a receipt whose excerpt and named cases change when nothing else did is not
    one two runs can be compared with.

    No fact is dropped: ``count`` is the true number of cases, so a capped
    ``case_ids`` list reports its own shortfall rather than rounding it away.

    A case the stopped process left (``OWNER_STOPPED``) folds only with cases
    whose evidence is equal too: its evidence says why its run does not count
    and names the raw it left, which no other case shares. The cases that
    never launched carry none, and fold into one counted row.
    """
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for row in rows:
        code = str(row.get("code", ""))
        evidence = (
            json.dumps(row.get("evidence"), sort_keys=True, default=str)
            if code == OWNER_STOPPED
            else ""
        )
        key = (code, _failure_message_key(row), evidence)
        grouped.setdefault(key, []).append(row)

    collapsed: list[dict[str, Any]] = []
    for (code, _message, _evidence), members in grouped.items():
        group = sorted(members, key=lambda item: str(item.get("case_id", "")))
        rendered = dict(group[0])
        if len(group) > 1:
            rendered["case_ids"] = [
                str(item.get("case_id", "")) for item in group[:_FAILURE_CASE_ID_CAP]
            ]
            rendered["count"] = len(group)
        hint = (
            path_denied_hint if code == PathSecurityError.code else _FAILURE_CODE_HINTS.get(code)
        )
        if hint is not None:
            rendered["hint"] = hint
        collapsed.append(rendered)
    return collapsed


def _source_payload(source: SourceRecord, *, provenance: bool) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "circuit": source.circuit,
        "path": str(source.path),
        "dialect": source.dialect,
    }
    if provenance:
        payload["sha256"] = source.sha256
        payload["staged_deck"] = str(source.staged_deck)
        payload["manifest"] = [_manifest_payload(entry) for entry in source.manifest]
        payload["linter_version"] = source.linter_version
        return payload
    # Keep the entries that say something the caller must act on; dropping those
    # with the bulk would turn a disclosure into a silent omission. The predicate
    # is "not an ordinary staged reference" rather than a list of known-bad
    # states, so it fails CLOSED — the store rebuilds `staged` with a False
    # default, and an entry that is neither staged, live, nor explained is
    # exactly the anomaly that must not be hidden.
    notable = [
        entry for entry in source.manifest if entry.live or entry.reason or not entry.staged
    ]
    if notable:
        payload["manifest"] = [_manifest_payload(entry) for entry in notable]
    payload["staged_files"] = len(source.manifest)
    return payload


def _manifest_payload(entry: ManifestEntry) -> dict[str, Any]:
    return {
        "path": str(entry.path),
        "sha256": entry.sha256,
        "staged": entry.staged,
        "live": entry.live,
        "staged_path": str(entry.staged_path) if entry.staged_path else None,
        "reason": entry.reason,
        "section": entry.section,
    }


def run_row_diagnostics(case: ExperimentCase) -> dict[str, Any]:
    """What the simulator said about ``case``'s run, as its row carries it:
    ``diagnostics`` and, when that is not the reading of the run's own simulator
    and build, ``diagnostics_coverage``. A case that never launched, or whose run
    has not ended, says nothing; one that ended before the server classified
    logs says its log was not classified."""
    if not _ran(case):
        return {}
    found = case.log_diagnostics
    if found is None:
        return {"diagnostics_coverage": "not_classified"}
    return reply_fields(found)


#: A case's measurement facts (``ExperimentCase.measurement_facts``) by the
#: run-row field each is sent as.
_MEASUREMENT_ROW_FIELDS = {
    "failed": "failed_measurements",
    "failed_steps": "failed_measurement_steps",
    "not_established": "measurements_not_established",
    "not_printed": "measurements_not_printed",
    "coverage": "measurements_coverage",
}


def run_row_measurements(case: ExperimentCase) -> dict[str, Any]:
    """What ``case``'s run did not give of its measurements, as its row
    carries it. A case that never launched, or whose run has not ended, says
    nothing; one that ended before the server kept its measurements says they
    were not read, so its silence never reads as "none failed"."""
    if not _ran(case):
        return {}
    facts = case.measurement_facts
    if facts is None:
        return {"measurements_coverage": "not_read"}
    return {
        _MEASUREMENT_ROW_FIELDS[key]: value
        for key, value in facts.items()
        if key in _MEASUREMENT_ROW_FIELDS
    }


def _ran(case: ExperimentCase) -> bool:
    """Whether ``case``'s simulator was launched and its run has ended."""
    return (
        case.submitted_at is not None
        and case.status in TERMINAL_CASE_STATUSES
        and case.failure_code != "submission_failed"
    )


def _run_item(case: ExperimentCase) -> dict[str, Any]:
    row: dict[str, Any] = {
        "case_id": case.case_id,
        "run_index": case.run_index,
        "circuit": case.circuit,
        "assignments": case.assignments,
        "status": case.status,
        "raw": str(case.raw_file) if case.raw_file else None,
        "log": str(case.log_file) if case.log_file else None,
        "other_raws": (
            {kind: str(other_raw_path(case.raw_file, kind)) for kind in case.other_raws}
            if case.raw_file
            else {}
        ),
        "simulator_version": case.simulator_version,
        **run_row_diagnostics(case),
        **run_row_measurements(case),
        **steps_shown(case),
    }
    if case.recovery is not None:
        attempt = case.recovery.attempt
        row["attempt"] = {
            "execution_job_id": attempt.execution_job_id,
            "attempt_index": attempt.attempt_index,
            "run_token": attempt.run_token,
            "reused": attempt.reused,
        }
    return row


def _project_run_rows(
    rows: list[dict[str, Any]],
    run_fields: list[str] | None,
    *,
    native_by_key: dict[tuple[str, int], NativeCaseRecord],
    warnings: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Render native evidence and project only the rows this page carries.

    With no ``run_fields`` every row keeps every key, whatever its status, so a
    key read off a row is never missing because the run produced. A path no
    row on the page reaches is said in ``warnings``, naming the keys there."""
    plan = keep_plan(run_fields) if run_fields else None
    if plan is None or "native_statistics" in plan:
        for row in rows:
            native = native_by_key.get((row["case_id"], row["run_index"]))
            if native is not None:
                row["native_statistics"] = native.public(
                    detailed=plan is not None,
                    projection=plan.get("native_statistics") if plan is not None else None,
                )
    if plan is not None:
        if warnings is not None and run_fields:
            warnings.extend(
                absent_path_warnings(
                    rows, run_fields, argument="run_fields", rows_name="run row on this page"
                )
            )
        return [project_row(row, plan) for row in rows]
    return rows


def runs_page(
    cases: list[ExperimentCase],
    run_fields: list[str] | None = None,
    *,
    warnings: list[str] | None = None,
) -> dict[str, Any]:
    """Every run row of ``cases``, projected by ``run_fields``, as one page.

    A ``run_fields`` path no row reaches is said in ``warnings``, as
    :func:`project_receipt_runs` says it for a receipt read from a job.
    """
    selected = cases
    native_by_key = {}
    for case in selected:
        if case.native_statistics is not None:
            case.native_statistics.validate()
            native_by_key[(case.case_id, case.run_index)] = case.native_statistics
    rows = _project_run_rows(
        [_run_item(case) for case in selected],
        run_fields,
        native_by_key=native_by_key,
        warnings=warnings,
    )
    return page_of(rows, total=len(cases))


def project_receipt_runs(
    snapshot: ReceiptSnapshot,
    run_fields: list[str] | None,
    *,
    warnings: list[str] | None = None,
) -> dict[str, Any]:
    """Every run row of the snapshot, projected by one invocation's
    ``run_fields``, as one page: the job's whole table, which the presenter
    cuts as rows (:data:`RUN_ROWS`). Without ``run_fields`` every row is whole.
    """
    page, said = snapshot.projected_runs(run_fields)
    if warnings is not None:
        warnings.extend(said)
    return {**page, "items": list(page["items"])}


def _terminal_outcome(snapshot: ReceiptSnapshot) -> CallOutcome:
    """An experiment receipt's outcome, read off its own status and counters.

    The one outcome every job receipt reports, whichever action renders it:
    ``run_experiments``, ``jobs`` status and wait through
    ``ReceiptSnapshot.outcome``, and ``jobs`` runs.

    ``delivered=False``: an experiment that failed produced nothing to read, so
    a failure here IS the call's outcome rather than one item among many. A
    cancelled experiment is partial whatever the counters say — a cancel
    landing after every run but before the analysis leaves them fully
    reconciled, and one landing before expansion leaves them all at zero. An
    interrupted one is read off its counters: the cases whose runs wrote their
    results before the process running the job stopped count as produced, and
    are read by job.
    """
    return outcome_of(
        snapshot.status == "failed",
        partial=snapshot.status == "cancelled" or snapshot.completeness.fell_short,
        in_progress=snapshot.status not in TERMINAL_STATUSES,
        delivered=False,
    )


def _terminal_hint(snapshot: ReceiptSnapshot) -> str:
    """Every recovery route this receipt has, not the first one that matched.

    A process that stops mid-run sets BOTH conditions: the abandoned cases become
    failures AND the attached analysis is marked failed. Under an exclusive
    ladder the failures branch won and the caller was never told that the runs
    that DID produce data are still analyzable by job_id — so the obvious move
    was to re-run an experiment whose results were sitting on disk. Run rows a
    reply cut are one more route, which the presenter's annotation puts first.
    """
    routes: list[str] = list(_recovery_routes(snapshot))
    if not routes:
        routes.append(f"Experiment {snapshot.job_id} is {snapshot.status}.")
    return " ".join(routes)


def _recovery_routes(snapshot: ReceiptSnapshot) -> list[str]:
    """The routes a terminal receipt's failures leave, whatever its run page."""
    routes: list[str] = []
    if snapshot.analysis_status in {"failed", "cancelled"}:
        routes.append(
            f"The attached analysis {snapshot.analysis_status}; read analysis.error and "
            f"re-run it with analyze_results over job_id {snapshot.job_id} — the runs "
            "that produced data need no re-run."
        )
    if snapshot.failures:
        routes.append(say("failures_route", lint=bool(snapshot.lint)))
    if any(row.get("code") == OWNER_STOPPED for row in snapshot.failures):
        routes.append(
            say(
                "server_restarted",
                job_id=snapshot.job_id,
                recoverable=snapshot.lineage is not None,
                simulator=snapshot.simulator_class,
            )
        )
    read = snapshot.measurements_read
    if any(
        key in row
        for row in snapshot.runs_by_key.values()
        for key in (
            "failed_measurements",
            "measurements_not_established",
            "measurements_not_printed",
        )
    ):
        # The recipe answers only where a run's log printed a measurement
        # (log_types.measurements_printed); where none did, the simulator's
        # message on each row is the way on. A record written before the
        # server kept the fact does not say, so neither is said.
        if read is not None:
            routes.append(
                say("measurements_route", job_id=snapshot.job_id)
                if read
                else say("measurements_not_printed", job_id=snapshot.job_id)
            )
    elif (
        read
        and snapshot.measures
        and not _attaches_measurements(snapshot.analysis_request)
        # A simulator whose measure output the server does not read: the
        # recipe could not read the values either.
        and not any(
            row.get("measurements_coverage") == "simulator_unsupported"
            for row in snapshot.runs_by_key.values()
        )
    ):
        routes.append(say("measurements_cards_route", job_id=snapshot.job_id))
    return routes


def _attaches_measurements(request: Mapping[str, Any] | None) -> bool:
    """Whether the request already attached the ``measurements`` recipe."""
    recipes = (request or {}).get("recipes") or ()
    return any(isinstance(r, Mapping) and r.get("metric") == "measurements" for r in recipes)


def snapshot_receipt(
    job: ExperimentJob,
    state: SessionState | None,
    *,
    control_token: str | None = None,
    lint_by_circuit: dict[str, list[dict[str, Any]]] | None = None,
    live_progress: Mapping[str, dict[str, Any]] | None = None,
) -> ReceiptSnapshot:
    """Copy a job's complete receipt state without suspending the event loop.

    The first job read through the last mutable copy occur in this synchronous
    call.  Outcome and guidance are intentionally absent from that live-read
    interval; renderers derive them only from the returned detached value.
    Native record holders are copied, sharing only their frozen nested facts;
    their evidence is rendered once per projection of the whole table
    (``ReceiptSnapshot.projected_runs``), off the loop.

    ``live_progress`` is ``live_run_progress``'s read, taken off the loop just
    before this call (``snapshot_receipt_live`` pairs the two). An entry joins
    the observations only for a case still running here, so a case that
    finished in between is not reported running.

    The sandbox guidance is built only when a failure row needs it, so a
    receipt with no refused path never reads the config file.
    """
    lint_map: dict[str, list[dict[str, Any]]]
    if lint_by_circuit is None:
        lint_map = {}
        for case in job.cases:
            lint_map.setdefault(case.circuit, [])
        for source in job.sources:
            lint_map[source.circuit] = source.lint_findings
    else:
        lint_map = lint_by_circuit

    observations = copy.deepcopy(job.observations)
    seen_observations = {(item.get("code"), item.get("detail")) for item in observations}
    runs_by_key: dict[tuple[str, int], dict[str, Any]] = {}
    native_by_key: dict[tuple[str, int], NativeCaseRecord] = {}
    for case in job.cases:
        run_key = (case.case_id, case.run_index)
        runs_by_key[run_key] = copy.deepcopy(_run_item(case))
        if case.native_statistics is not None:
            case.native_statistics.validate()
            native_by_key[run_key] = copy.copy(case.native_statistics)
        for observation in case.observations:
            copied = copy.deepcopy(observation)
            key = (copied.get("code"), copied.get("detail"))
            if key not in seen_observations:
                observations.append(copied)
                seen_observations.add(key)
        if live_progress and case.status in ACTIVE_CASE_STATUSES:
            live = live_progress.get(case.case_id)
            if live is not None:
                observations.append(copy.deepcopy(live))
    # A sheet the job's own placement reported on has its own observation.
    reported = sheets_reported(job.observations)
    sheets = sorted(
        {
            case.circuit_path.name
            for case in job.cases
            if case.status == "produced"
            and is_asc(case.circuit_path)
            and str(case.circuit_path) not in reported
        }
    )
    if sheets and places_results(job.simulator):
        observations.append(_results_in_the_job_folder(job.job_id, sheets))
    observations.extend(_sample_observations(job.cases))
    observations.extend(_measurement_observations(job.cases))

    analysis = job.analysis
    return ReceiptSnapshot(
        job_id=job.job_id,
        request_id=job.request_id,
        status=job.status,
        dialect=services.dialect_for_job(job, state) if state is not None else None,
        control_token=control_token,
        sources=tuple(copy.deepcopy(job.sources)),
        lint=tuple(
            copy.deepcopy(
                [
                    {"circuit": circuit, "findings": findings}
                    for circuit, findings in lint_map.items()
                    if findings
                ]
            )
        ),
        circuit_checks=circuit_checks_of(job),
        runs_by_key=runs_by_key,
        native_by_key=native_by_key,
        completeness=copy.deepcopy(job.completeness),
        failures=tuple(copy.deepcopy(job.failures)),
        observations=tuple(observations),
        artifacts=tuple(copy.deepcopy(job.artifacts)),
        analysis_status=analysis.status,
        analysis_result=copy.deepcopy(analysis.result),
        analysis_error=analysis.error,
        analysis_observations=tuple(copy.deepcopy(analysis.observations)),
        analysis_request=copy.deepcopy(analysis.request),
        simulator_executable=job.simulator_executable,
        simulator=job_simulator(job, state),
        simulator_class=job.simulator or None,
        measures=_requests_measures(job),
        measurements_read=_measurements_read(job),
        lineage=(
            {
                "root_job_id": job.recovery.root_job_id,
                "parent_job_id": job.recovery.parent_job_id,
                "attempt_index": job.recovery.attempt_index,
            }
            if job.recovery is not None
            else None
        ),
        path_denied_hint=(
            state.sandbox_guidance()
            if state is not None
            and any(row.get("code") == PathSecurityError.code for row in job.failures)
            else None
        ),
    )


def circuit_checks_of(job: ExperimentJob) -> dict[str, list[dict[str, Any]]]:
    """Every finding and ``not_checked`` row of the job's circuits, each
    naming its circuit, in the order the request names the circuits: what
    each source record stores, or the job for a circuit that failed before it
    was staged (``circuit_checks.rows_of``). A run stores one or the other
    for every circuit it checks, so a circuit with neither is of a record
    written before runs checked their circuits, and is said to be."""
    stored: dict[str, Mapping[str, Any] | None] = {
        source.circuit: source.checks for source in job.sources
    }
    stored.update(job.unstaged_checks)
    order = list(dict.fromkeys(case.circuit for case in job.cases))
    order.extend(circuit for circuit in stored if circuit not in order)
    findings: list[dict[str, Any]] = []
    not_checked: list[dict[str, Any]] = []
    for circuit in order:
        found, rows = rows_of(circuit, stored.get(circuit))
        findings.extend(found)
        not_checked.extend(rows)
    return copy.deepcopy({"findings": findings, "not_checked": not_checked})


async def snapshot_receipt_live(
    job: ExperimentJob,
    state: SessionState | None,
    *,
    control_token: str | None = None,
    lint_by_circuit: dict[str, list[dict[str, Any]]] | None = None,
) -> ReceiptSnapshot:
    """``snapshot_receipt`` with each running case's progress, read first.

    The read suspends (it is file I/O, off the loop); the snapshot after it
    does not. Every receipt that reports on a job in flight is taken here.
    """
    live_progress = await live_run_progress(job)
    return snapshot_receipt(
        job,
        state,
        control_token=control_token,
        lint_by_circuit=lint_by_circuit,
        live_progress=live_progress,
    )


def _requests_measures(job: ExperimentJob) -> bool:
    """Whether a finished job's deck requests a ``.meas``: what the runner
    kept on a produced case when its run ended (``measurement_facts``'
    ``requested``, from ``result_observations.deck_observation_inputs``). No
    file is read. A running job has no route to name yet, so it is not read."""
    if job.status not in TERMINAL_STATUSES:
        return False
    return any(
        case.status == "produced"
        and isinstance(case.measurement_facts, dict)
        and bool(case.measurement_facts.get("requested"))
        for case in job.cases
    )


def _read_facts(cases: Iterable[ExperimentCase]) -> list[dict[str, Any]]:
    """The measurement facts of each case whose run ended and whose
    measurements were read, as the runner kept them when the run ended."""
    return [
        case.measurement_facts
        for case in cases
        if _ran(case)
        and isinstance(case.measurement_facts, dict)
        and "coverage" not in case.measurement_facts
    ]


def _printed(read: Iterable[Mapping[str, Any]]) -> bool | None:
    """Whether the log of at least one of these runs printed a measurement
    (their ``printed`` facts, ``log_types.measurements_printed``): None where
    no record says, one written before the server kept it. No file is read."""
    said = [facts["printed"] for facts in read if "printed" in facts]
    return any(said) if said else None


def _measurements_read(job: ExperimentJob) -> bool | None:
    """:func:`_printed` over a finished job's runs; None before it ends."""
    if job.status not in TERMINAL_STATUSES:
        return None
    return _printed(_read_facts(job.cases))


def render_jobs_receipt_snapshot(
    action: Literal["status", "wait"],
    snapshot: ReceiptSnapshot,
    *,
    timed_out: bool | None = None,
    analysis_served: Collection[str] | None = None,
) -> dict[str, Any]:
    """One jobs delivery of a job's complete answer: the answer
    (:func:`render_receipt_snapshot`) and the delivery's own fields."""
    data = render_receipt_snapshot(snapshot, analysis_served=analysis_served)
    data.update(
        {
            "action": action,
            # Only 'wait' reports whether it ran out of time; 'status' never waited.
            "timed_out": timed_out,
        }
    )
    data["hint"] = _jobs_receipt_hint(snapshot, data)
    return finalize_receipt(data)


def _jobs_receipt_hint(snapshot: ReceiptSnapshot, data: dict[str, Any]) -> str:
    """The one next step this jobs receipt offers: continuing the wait for a
    live job, with the remedies of the rules its findings name, else whatever
    the receipt renderer put on ``hint``. A jobs reply names no cancel call:
    the call that cancels a job takes its token, which only the run receipt
    carries."""
    if snapshot.status in NON_TERMINAL_LIVE_STATUSES:
        return _with_findings_said(
            f"Job {snapshot.job_id} is still {snapshot.status}; continue with "
            f"{mcp_call('jobs', {'action': 'wait', 'job_id': snapshot.job_id})}.",
            snapshot,
            None,
        )
    return data.get("hint") or f"Job {snapshot.job_id} is {snapshot.status}."


def _with_findings_said(hint: str, snapshot: ReceiptSnapshot, control_token: str | None) -> str:
    """``hint`` followed by the remedy of each rule the receipt's lint and
    circuit-check findings name (:func:`pointers.remedies`) and, for a job
    still running with circuit-check findings whose token this reply carries,
    the call that cancels it."""
    findings = snapshot.circuit_checks.get("findings") or []
    linted = [one for entry in snapshot.lint for one in entry.get("findings") or ()]
    # A sheet left unchecked for a symbol no part can use is fixed as an
    # unresolved_symbol finding is, so the hint says that rule's remedy.
    unusable = [
        {"rule_id": "unresolved_symbol"}
        for row in snapshot.circuit_checks.get("not_checked") or ()
        if row.get("reason") == "symbol_not_found"
    ]
    said = [hint, *remedies([*linted, *findings, *unusable])]
    if control_token is not None and findings and snapshot.status not in TERMINAL_STATUSES:
        said.append(say("cancel_call", job_id=snapshot.job_id, control_token=control_token))
    return " ".join(said)


def render_runs_envelope(
    snapshot: ReceiptSnapshot,
    *,
    run_fields: list[str] | None = None,
) -> dict[str, Any]:
    """One job's ``jobs(action="runs")`` answer: every recorded run, read
    from the job as it stands, with its status and progress, which the
    presenter cuts as rows (:func:`say_which_rows`)."""
    run_warnings: list[str] = []
    page = project_receipt_runs(snapshot, run_fields, warnings=run_warnings)
    return {
        "action": "runs",
        "outcome": snapshot.outcome,
        "job_id": snapshot.job_id,
        "request_id": snapshot.request_id,
        "status": snapshot.status,
        "progress": progress_from_completeness(snapshot.completeness),
        **snapshot.simulator.fields(),
        "dialect": snapshot.dialect,
        JOBS_LIST_NAMES["runs"]: page,
        "observations": [],
        "warnings": run_warnings,
        "failures": [],
        "hint": f"Returned all recorded runs for job {snapshot.job_id}.",
    }


#: What a page read from a run-rows cursor that carries no row projection
#: says: such a cursor was written before the projection travelled in it.
FIELDS_NOT_CARRIED = (
    "This cursor is from before run_fields travelled with it; every field is shown."
)


def say_which_rows(
    snapshot: ReceiptSnapshot,
    run_fields: list[str] | None,
    offset: int,
    *,
    carried: bool = True,
) -> tuple[
    Callable[[dict[str, Any], Mapping[str, ListCut], Any, str | None], None], dict[str, int]
]:
    """The words a ``jobs(action="runs")`` reply carries when its rows are
    cut: its page fields set from the cut, which rows it holds, that they were
    read from the job's record as it stands now, what the rows after it carry
    (``runs_not_shown``), and the call that reads on; and the bound
    ``runs_not_shown`` reserves of the target for a page from ``offset``.
    ``carried`` False says the page was read from a cursor that carried no
    row projection (:data:`FIELDS_NOT_CARRIED`)."""
    job_id = snapshot.job_id
    record = run_rows_record(job_id, run_fields)
    facts = RowFacts.of(list(snapshot.runs_by_key.values()))

    def annotate(
        reply: dict[str, Any], cut: Mapping[str, ListCut], _stored: Any, _paged: str | None
    ) -> None:
        entry = cut.get(RUN_ROWS)
        if entry is None:
            return
        reply[JOBS_LIST_NAMES["runs"]]["returned"] = entry.returned
        said = [
            f"Run rows {entry.offset + 1} to {entry.offset + entry.returned} of "
            f"{entry.total} of job {job_id}, read from its record now, while it is "
            f"{reply.get('status')}."
        ]
        if reply.get("status") not in TERMINAL_STATUSES:
            said.append("A row of a job still running may change between pages.")
        if not carried:
            said.append(FIELDS_NOT_CARRIED)
        if entry.next is not None:
            said.append(_the_rest_of_the_rows(entry, job_id))
            left_out = facts.not_shown(entry.offset + entry.returned, record)
            if left_out:
                reply["runs_not_shown"] = left_out
        reply["hint"] = " ".join(said)

    reserve = facts.reserve(offset + 1, record)
    return annotate, ({"runs_not_shown": reserve} if reserve else {})


#: The most ``runs_not_shown`` takes, in estimated tokens, whatever the number
#: of kinds and runs (:func:`runs_not_shown` holds it to this).
NOT_SHOWN_BOUND_TOKENS: int = not_shown.worst_bound(
    _kind_vocabulary(),
    identity={"case_id": "c" * 48, "run_index": 999_999},
    cursor=record_cursor(run_rows_record("j" * 48), 999_999),
    field="runs_not_shown",
    entries="runs",
    group=_RUNS_GROUP,
    folded=False,
)


def say_which_findings(
    findings: Sequence[Mapping[str, Any]], job_id: str
) -> tuple[
    Callable[[dict[str, Any], Mapping[str, ListCut], Any, str | None], None], dict[str, int]
]:
    """The words a page of a job's circuit-check findings carries: which
    findings it holds, that they were read from the job's record, how many of
    each rule come after it and the call that reads on; and what those words
    take at most, reserved of the target."""
    words = _FindingsLeftOut(findings)

    def annotate(
        reply: dict[str, Any], cut: Mapping[str, ListCut], _stored: Any, _paged: str | None
    ) -> None:
        entry = cut.get(CHECK_ROWS)
        if entry is None:
            return
        reply["hint"] = (
            f"Circuit-check findings {entry.offset + 1} to {entry.offset + entry.returned} "
            f"of {entry.total} of job {job_id}, read from its record."
        )
        words.annotate(reply, cut)

    return annotate, ({CHECKS_NOT_SHOWN: words.reserve} if words.reserve else {})
