"""Server configuration with TOML and environment variable support."""

import logging
import os
import tomllib
from collections.abc import Callable, Mapping
from dataclasses import MISSING, dataclass, field
from pathlib import Path
from typing import Any, Literal, get_args

import tomlkit
from tomlkit import comment, document, nl, table

from ltspice_mcp.lib import atomic_write_text

logger = logging.getLogger(__name__)

ToolListing = Literal["full", "compact"]
VALID_TOOL_LISTINGS: frozenset[str] = frozenset(get_args(ToolListing))

VALID_LOG_LEVELS: frozenset[str] = frozenset({"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"})


def _validate_numeric(
    config_dict: dict,
    key: str,
    type_fn: type,
    min_val: float,
    max_val: float,
    *,
    exclusive_min: bool = False,
    source: str = "config",
) -> None:
    """Validate a numeric config value in-place, dropping it on failure.

    Unlike ``_load_bounded_env`` this operates on an already-loaded dict
    so it can validate TOML values using the same bounds as env overrides.
    """
    if key not in config_dict:
        return
    raw = config_dict[key]
    try:
        val = type_fn(raw)
    except (ValueError, TypeError):
        logger.warning("%s: invalid value %r for %s; ignoring", source, raw, key)
        del config_dict[key]
        return
    too_low = val <= min_val if exclusive_min else val < min_val
    if too_low or val > max_val:
        low = f">{min_val}" if exclusive_min else str(min_val)
        logger.warning("%s: %s must be %s-%s, got %s; ignoring", source, key, low, max_val, val)
        del config_dict[key]
    else:
        config_dict[key] = val


def _load_bounded_env(
    env_var: str,
    config_dict: dict,
    key: str,
    type_fn: type,
    min_val: float,
    max_val: float,
    *,
    exclusive_min: bool = False,
) -> None:
    """Load a numeric env var into *config_dict* if it passes bounds validation."""
    raw = os.getenv(env_var)
    if raw is None:
        return
    try:
        val = type_fn(raw)
    except (ValueError, TypeError):
        logger.warning("%s: invalid value %r; ignoring", env_var, raw)
        return
    too_low = val <= min_val if exclusive_min else val < min_val
    if too_low or val > max_val:
        low = f">{min_val}" if exclusive_min else str(min_val)
        logger.warning("%s must be %s-%s, got %s; ignoring", env_var, low, max_val, val)
    else:
        config_dict[key] = val


def _validated_choice(value: object, valid: frozenset[str], what: str, source: str) -> str | None:
    """Return value if it is one of ``valid``, else warn and return None."""
    if isinstance(value, str) and value in valid:
        return value
    logger.warning(
        "Unknown %s %r in %s; ignoring it. Valid values are %s",
        what,
        value,
        source,
        ", ".join(sorted(valid)),
    )
    return None


def _validated_string_list(
    value: object, field_name: str, source: str = "config"
) -> list[str] | None:
    """Return *value* if it is a genuine list of strings, else warn and return None.

    Guards the list-of-strings TOML fields against the common mistake of writing
    a bare scalar (``symbol_paths = "/home/me"`` instead of ``["/home/me"]``).
    A scalar string is iterable, so ``[Path(p) for p in value]`` would silently
    expand it character-wise into one-character Paths (including ``Path("/")``
    for every slash) rather than failing. Callers keep their default when this
    returns None.
    """
    if isinstance(value, list) and all(isinstance(x, str) for x in value):
        return value
    logger.warning("%s: %s must be a list of strings; ignoring %r", source, field_name, value)
    return None


# The exact simulator-resolution keys the loader reads, exported as constants
# and used AT THE READ SITES below: the capabilities remediation and the
# no-simulator error compose their guidance from these same names, so the key
# a message tells the user to set is the key the loader honors — a
# hand-written key name in guidance text drifts; a shared constant cannot.
SIM_SECTION = "simulator"
SIM_PATH_KEY = "path"
SIM_ENABLED_KEY = "enabled"
SIM_PATH_ENV = "LTSPICE_MCP_SIMULATOR_EXE"
SIM_ENABLED_ENV = "LTSPICE_MCP_ENABLED_SIMULATORS"
SIM_EXECUTABLES_KEY = "executables"
SIM_EXECUTABLES_ENV = "LTSPICE_MCP_SIMULATOR_EXECUTABLES"
# The sandbox keys, named for the same reason: every refusal names them.
SANDBOX_SECTION = "security"
SANDBOX_KEY = "allowed_paths"
SANDBOX_ENV = "LTSPICE_MCP_ALLOWED_PATHS"


#: Returned by a coercer that rejected its input: the field keeps whatever the
#: lower-precedence source (or the dataclass default) already put there. It is
#: not the same as ``None``, which several fields use as a real value.
_SKIP: Any = object()


def _toml_simulator(value: Any) -> Any:
    """An empty ``default`` means auto-select, not the empty string."""
    return value or None


def _toml_optional_path(value: Any) -> Any:
    return Path(value) if value else _SKIP


def _toml_enabled_simulators(value: Any) -> Any:
    names = _validated_string_list(value, f"{SIM_SECTION}.{SIM_ENABLED_KEY}")
    return _SKIP if names is None else [x.strip().lower() for x in names]


def _add_executable(entries: dict[str, Path], key: str, path: object, source: str) -> None:
    """Add one named executable under its lower-cased key, if it has a shape.

    Whether the key names a family that can run, and whether the path is a
    simulator at all, is decided at detection, where the verdict reaches the
    capabilities report instead of the log only.
    """
    if not key.strip():
        logger.warning("%s: a named executable needs a name; ignoring %r", source, path)
    elif not isinstance(path, str) or not path.strip():
        logger.warning("%s: executable %r must be a path string; ignoring %r", source, key, path)
    else:
        entries[key.strip().lower()] = Path(path.strip())


def _toml_simulator_executables(value: Any) -> Any:
    """``[simulator.executables]``: ``name = "path"``, or a table per family.

    ``[simulator.executables.ngspice]`` with ``dev = "..."`` is the same entry
    as ``"ngspice:dev" = "..."`` one level up.
    """
    source = f"config: {SIM_SECTION}.{SIM_EXECUTABLES_KEY}"
    if not isinstance(value, dict):
        logger.warning("%s must be a table of name = path; ignoring %r", source, value)
        return _SKIP
    entries: dict[str, Path] = {}
    for key, item in value.items():
        if isinstance(item, dict):
            for name, path in item.items():
                _add_executable(entries, f"{key}:{name}", path, source)
        else:
            _add_executable(entries, key, item, source)
    return entries


def _toml_ngbehavior(value: Any) -> Any:
    if not isinstance(value, str):
        logger.warning("config: simulator.ngbehavior must be a string; ignoring %r", value)
        return _SKIP
    return value.strip() or _SKIP


def _toml_path_list(field_name: str, *, one_path: bool = False) -> Callable[[Any], Any]:
    """Coercer for a TOML list-of-strings read as filesystem paths.

    With ``one_path`` a bare string is read as a list of that one path. The
    sandbox reads its list this way: ignored, the slip would leave the server
    with no sandbox at all, the opposite of what writing the key asked for.
    """

    def coerce(value: Any) -> Any:
        if one_path and isinstance(value, str):
            return [Path(value)]
        paths = _validated_string_list(value, field_name)
        return _SKIP if paths is None else [Path(p) for p in paths]

    return coerce


def _toml_log_level(value: Any) -> Any:
    level = str(value).upper()
    if level in VALID_LOG_LEVELS:
        return level
    logger.warning(
        "config: invalid log level %r; must be one of %s", value, sorted(VALID_LOG_LEVELS)
    )
    return _SKIP


def _toml_choice(valid: frozenset[str], what: str) -> Callable[[Any], Any]:
    """A TOML reader for one key that takes one of ``valid``."""

    def read(value: Any) -> Any:
        return _validated_choice(value, valid, what, "config") or _SKIP

    return read


def _toml_bool(name: str) -> Callable[[Any], Any]:
    """A TOML reader for one boolean key, refusing anything but a real boolean."""

    def read(value: Any) -> Any:
        if isinstance(value, bool):
            return value
        logger.warning("config: %s must be boolean; ignoring %r", name, value)
        return _SKIP

    return read


def _toml_preload_recent_count(value: Any) -> Any:
    if isinstance(value, int) and value >= 0:
        return value
    logger.warning(
        "config: state.preload_recent_count must be a non-negative integer; ignoring %r", value
    )
    return _SKIP


def _absolute(path: Path) -> Path:
    """``path`` made absolute against the process's folder, its ``..`` kept: a
    sandbox entry is resolved at each check, where a link before a ``..`` is
    followed as the open would follow it (``pathutil.resolve_safe_path``)."""
    return path.absolute()


def _env_path(value: str) -> Any:
    return Path(value)


def _env_path_list(value: str) -> Any:
    return [Path(p) for p in value.split(os.pathsep)]


def _env_enabled_simulators(value: str) -> Any:
    # Comma- or os.pathsep-separated list of simulator names.
    sep = "," if "," in value else os.pathsep
    return [x.strip().lower() for x in value.split(sep) if x.strip()]


def _env_simulator_executables(value: str) -> Any:
    # ``name=path`` entries, separated by ';' on every platform: not os.pathsep,
    # which on POSIX is the ':' that joins a family to a name (``ngspice:dev``),
    # and a Windows path has a ':' after its drive letter. Split on the first
    # '=' only, so a path may hold one.
    entries: dict[str, Path] = {}
    for item in filter(str.strip, value.split(";")):
        key, sep, path = item.partition("=")
        if sep:
            _add_executable(entries, key, path, SIM_EXECUTABLES_ENV)
        else:
            logger.warning("%s: expected name=path, got %r; ignoring", SIM_EXECUTABLES_ENV, item)
    return entries


def _env_ngbehavior(value: str) -> Any:
    return value.strip() or _SKIP


def _env_log_level(value: str) -> Any:
    level = value.upper()
    if level in VALID_LOG_LEVELS:
        return level
    logger.warning(
        "LTSPICE_MCP_LOG_LEVEL: invalid value %r; must be one of %s",
        value,
        sorted(VALID_LOG_LEVELS),
    )
    return _SKIP


def _env_choice(valid: frozenset[str], what: str, name: str) -> Callable[[str], Any]:
    """An environment reader for one variable that takes one of ``valid``."""

    def read(value: str) -> Any:
        return _validated_choice(value.strip(), valid, what, name) or _SKIP

    return read


def _env_bool(name: str) -> Callable[[str], Any]:
    """An environment reader for one boolean variable (1/true/yes/on, 0/false/no/off)."""

    def read(value: str) -> Any:
        normalized = value.strip().lower()
        if normalized in ("1", "true", "yes", "on"):
            return True
        if normalized in ("0", "false", "no", "off"):
            return False
        logger.warning("%s: invalid boolean %r; ignoring", name, value)
        return _SKIP

    return read


def _env_preload_recent_count(value: str) -> Any:
    try:
        parsed = int(value)
        if parsed < 0:
            raise ValueError("must be >= 0")
    except ValueError as e:
        logger.warning(
            "LTSPICE_MCP_PRELOAD_RECENT_COUNT: invalid integer %r (%s); ignoring", value, e
        )
        return _SKIP
    return parsed


@dataclass(frozen=True)
class _Bounds:
    """Range a numeric setting is validated against, from either source."""

    type_fn: type
    min_val: float
    max_val: float
    exclusive_min: bool = False


@dataclass(frozen=True)
class _Setting:
    """One config field and the two places a value for it can come from.

    ``bounds`` replaces both coercers for a numeric field: the TOML value is
    taken as written and range-checked after the whole file is read (so the
    file's own values are validated with the same bounds as the environment's),
    and the environment value goes through the same check as it is read.
    """

    field: str
    section: str | None = None
    key: str | None = None
    from_toml: Callable[[Any], Any] | None = None
    env: str | None = None
    from_env: Callable[[str], Any] | None = None
    bounds: _Bounds | None = None
    env_accepts_empty: bool = False
    """Whether an empty environment value is a value to validate (and warn
    about) rather than an absent override. True only for the two settings
    whose readers distinguish 'set to something invalid' from 'unset'."""


#: Every setting the loader reads, in TOML-section order. Driven once for the
#: TOML file and once for the environment, so a new setting is one row rather
#: than one branch in each pass — the shape that let a key be added to one pass
#: and forgotten in the other.
_SETTINGS: tuple[_Setting, ...] = (
    _Setting(
        field="simulator",
        section=SIM_SECTION,
        key="default",
        from_toml=_toml_simulator,
        env="LTSPICE_MCP_SIMULATOR",
    ),
    _Setting(
        field="simulator_exe",
        section=SIM_SECTION,
        key=SIM_PATH_KEY,
        from_toml=_toml_optional_path,
        env=SIM_PATH_ENV,
        from_env=_env_path,
    ),
    _Setting(
        field="ltspice_ini",
        section=SIM_SECTION,
        key="ltspice_ini",
        from_toml=_toml_optional_path,
        env="LTSPICE_MCP_LTSPICE_INI",
        from_env=_env_path,
    ),
    _Setting(
        field="hidden_desktop",
        section=SIM_SECTION,
        key="hidden_desktop",
        from_toml=_toml_bool("simulator.hidden_desktop"),
        env="LTSPICE_MCP_HIDDEN_DESKTOP",
        from_env=_env_bool("LTSPICE_MCP_HIDDEN_DESKTOP"),
    ),
    _Setting(
        field="enabled_simulators",
        section=SIM_SECTION,
        key=SIM_ENABLED_KEY,
        from_toml=_toml_enabled_simulators,
        env=SIM_ENABLED_ENV,
        from_env=_env_enabled_simulators,
    ),
    _Setting(
        field="simulator_executables",
        section=SIM_SECTION,
        key=SIM_EXECUTABLES_KEY,
        from_toml=_toml_simulator_executables,
        env=SIM_EXECUTABLES_ENV,
        from_env=_env_simulator_executables,
    ),
    _Setting(
        field="ngbehavior",
        section=SIM_SECTION,
        key="ngbehavior",
        from_toml=_toml_ngbehavior,
        env="LTSPICE_MCP_NGBEHAVIOR",
        from_env=_env_ngbehavior,
    ),
    _Setting(
        field="allowed_paths",
        section=SANDBOX_SECTION,
        key=SANDBOX_KEY,
        from_toml=_toml_path_list(f"{SANDBOX_SECTION}.{SANDBOX_KEY}", one_path=True),
        env=SANDBOX_ENV,
        from_env=_env_path_list,
    ),
    _Setting(
        field="max_parallel_sims",
        section="simulation",
        key="max_parallel",
        env="LTSPICE_MCP_MAX_PARALLEL",
        bounds=_Bounds(int, 1, 128),
    ),
    _Setting(
        field="max_experiment_cases",
        section="simulation",
        key="max_experiment_cases",
        env="LTSPICE_MCP_MAX_EXPERIMENT_CASES",
        bounds=_Bounds(int, 1, 1_000_000),
    ),
    _Setting(
        field="default_timeout",
        section="simulation",
        key="timeout",
        env="LTSPICE_MCP_TIMEOUT",
        bounds=_Bounds(float, 0, 86400, exclusive_min=True),
    ),
    _Setting(
        field="run_timeout",
        section="simulation",
        key="run_timeout",
        env="LTSPICE_MCP_RUN_TIMEOUT",
        # 30 days; spicelib's own process bound is clamped past this anyway.
        bounds=_Bounds(float, 0, 2_592_000, exclusive_min=True),
    ),
    _Setting(
        field="max_estimated_points",
        section="simulation",
        key="max_estimated_points",
        env="LTSPICE_MCP_MAX_ESTIMATED_POINTS",
        bounds=_Bounds(int, 1, 100_000_000_000),
    ),
    _Setting(
        field="max_raw_mb",
        section="simulation",
        key="max_raw_mb",
        env="LTSPICE_MCP_MAX_RAW_MB",
        bounds=_Bounds(int, 1, 10_000_000),
    ),
    _Setting(
        field="max_points_returned",
        section="analysis",
        key="max_points",
        env="LTSPICE_MCP_MAX_POINTS",
        bounds=_Bounds(int, 1, 10_000_000),
    ),
    _Setting(
        field="analysis_budget_s",
        section="analysis",
        key="analysis_budget_s",
        env="LTSPICE_MCP_ANALYSIS_BUDGET_S",
        bounds=_Bounds(float, 0, 3600, exclusive_min=True),
    ),
    _Setting(
        field="default_budget",
        section="analysis",
        key="default_budget",
        env="LTSPICE_MCP_DEFAULT_BUDGET",
        bounds=_Bounds(int, 0, 10_000_000),
    ),
    _Setting(
        field="result_set_ttl_hours",
        section="analysis",
        key="result_set_ttl_hours",
        env="LTSPICE_MCP_RESULT_SET_TTL_HOURS",
        bounds=_Bounds(float, 0, 87600, exclusive_min=True),
    ),
    _Setting(
        field="max_stored_answers_mb",
        section="analysis",
        key="max_stored_answers_mb",
        env="LTSPICE_MCP_MAX_STORED_ANSWERS_MB",
        bounds=_Bounds(float, 50, 1_000_000),
    ),
    _Setting(
        field="open_plot",
        section="analysis",
        key="open_plot",
        from_toml=_toml_bool("analysis.open_plot"),
        env="LTSPICE_MCP_OPEN_PLOT",
        from_env=_env_bool("LTSPICE_MCP_OPEN_PLOT"),
    ),
    _Setting(
        field="check_log_pairing",
        section="analysis",
        key="check_log_pairing",
        from_toml=_toml_bool("analysis.check_log_pairing"),
        env="LTSPICE_MCP_CHECK_LOG_PAIRING",
        from_env=_env_bool("LTSPICE_MCP_CHECK_LOG_PAIRING"),
    ),
    _Setting(
        field="attach_plot",
        section="analysis",
        key="attach_plot",
        from_toml=_toml_bool("analysis.attach_plot"),
        env="LTSPICE_MCP_ATTACH_PLOT",
        from_env=_env_bool("LTSPICE_MCP_ATTACH_PLOT"),
    ),
    _Setting(
        field="log_level",
        section="logging",
        key="level",
        from_toml=_toml_log_level,
        env="LTSPICE_MCP_LOG_LEVEL",
        from_env=_env_log_level,
    ),
    _Setting(
        field="symbol_paths",
        section="schematic",
        key="symbol_paths",
        from_toml=_toml_path_list("schematic.symbol_paths"),
        env="LTSPICE_MCP_SYMBOL_PATHS",
        from_env=_env_path_list,
    ),
    _Setting(
        field="sync_open_window",
        section="schematic",
        key="sync_open_window",
        from_toml=_toml_bool("schematic.sync_open_window"),
        env="LTSPICE_MCP_SYNC_OPEN_WINDOW",
        from_env=_env_bool("LTSPICE_MCP_SYNC_OPEN_WINDOW"),
    ),
    _Setting(
        field="start_ltspice",
        section="schematic",
        key="start_ltspice",
        from_toml=_toml_bool("schematic.start_ltspice"),
        env="LTSPICE_MCP_START_LTSPICE",
        from_env=_env_bool("LTSPICE_MCP_START_LTSPICE"),
    ),
    _Setting(
        field="tool_listing",
        section="tools",
        key="listing",
        from_toml=_toml_choice(VALID_TOOL_LISTINGS, "tool listing"),
        env="LTSPICE_MCP_TOOL_LISTING",
        from_env=_env_choice(VALID_TOOL_LISTINGS, "tool listing", "LTSPICE_MCP_TOOL_LISTING"),
    ),
    _Setting(
        field="run_code",
        section="tools",
        key="run_code",
        from_toml=_toml_bool("tools.run_code"),
        env="LTSPICE_MCP_RUN_CODE",
        from_env=_env_bool("LTSPICE_MCP_RUN_CODE"),
    ),
    _Setting(
        field="run_code_memory_mb",
        section="tools",
        key="run_code_memory_mb",
        env="LTSPICE_MCP_RUN_CODE_MEMORY_MB",
        bounds=_Bounds(int, 1, 10_000_000),
    ),
    _Setting(
        field="persist_jobs",
        section="state",
        key="persist_jobs",
        from_toml=_toml_bool("state.persist_jobs"),
        env="LTSPICE_MCP_PERSIST_JOBS",
        from_env=_env_bool("LTSPICE_MCP_PERSIST_JOBS"),
        env_accepts_empty=True,
    ),
    _Setting(
        field="preload_recent_count",
        section="state",
        key="preload_recent_count",
        from_toml=_toml_preload_recent_count,
        env="LTSPICE_MCP_PRELOAD_RECENT_COUNT",
        from_env=_env_preload_recent_count,
        env_accepts_empty=True,
    ),
    # Environment-only: the working directory is where the config file itself
    # is looked up, so it cannot be configured from inside that file.
    _Setting(
        field="working_dir",
        env="LTSPICE_MCP_WORKING_DIR",
        from_env=_env_path,
    ),
    # Environment-only: the default config is written only when no file exists,
    # so a key inside a config file could never take effect.
    _Setting(
        field="write_config",
        env="LTSPICE_MCP_WRITE_CONFIG",
        from_env=_env_bool("LTSPICE_MCP_WRITE_CONFIG"),
    ),
)


def config_key(field: str) -> str:
    """The ``section.key`` an operator writes for one ``ServerConfig`` field."""
    for setting in _SETTINGS:
        if setting.field == field and setting.section is not None:
            return f"{setting.section}.{setting.key}"
    raise KeyError(field)


@dataclass
class ServerConfig:
    """Configuration for the LTSpice MCP server.

    Configuration sources (in order of precedence, highest to lowest):
    1. Environment variables (LTSPICE_MCP_*)
    2. TOML configuration file
    3. Hardcoded defaults
    """

    simulator: str | None = None
    """Preferred (default) simulator name (ltspice, ngspice, qspice, xyce).
    None = auto-select. Must be one of ``enabled_simulators`` when that list
    is non-empty."""

    enabled_simulators: list[str] = field(default_factory=list)
    """Allowlist of simulators to make available (ltspice, ngspice, qspice,
    xyce). Empty (default) = auto-detect every supported simulator. When
    non-empty, only the listed simulators are probed/exposed."""

    simulator_exe: Path | None = None
    """Explicit path to simulator executable. Overrides auto-detection."""

    simulator_executables: dict[str, Path] = field(default_factory=dict)
    """Further executables of a simulator family, by name, each selected per
    run as ``execution.simulator = "<family>:<name>"`` (``"ltspice:xvii"``)
    while the plain family name keeps running ``simulator_exe`` or the detected
    install. A key is ``name`` or ``family:name``; without the family it is
    read off the executable's file name (``XVIIx64.exe`` is LTspice), and an
    executable whose name says nothing needs it written. Lower-cased as read.
    ``[simulator.executables]``, or ``LTSPICE_MCP_SIMULATOR_EXECUTABLES`` as
    ``name=path`` entries separated by ``;``. Probed at startup."""

    ltspice_ini: Path | None = None
    """Established LTspice settings to capture for native Windows recovery.
    None uses the current user's APPDATA/LTspice.ini. The source is never written."""

    hidden_desktop: bool = True
    """On Windows, start LTspice on a desktop of its own. LTspice opens a
    window for every batch run and export and takes the keyboard focus for as
    long as it lasts; on another desktop it cannot. A message box LTspice
    stops on there ends the run with what the box said. ``False`` starts
    LTspice on the user's desktop, where its window and any message box can be
    seen. No effect under WSL or Wine. ``[simulator] hidden_desktop`` or
    ``LTSPICE_MCP_HIDDEN_DESKTOP``."""

    ngbehavior: str | None = None
    """ngspice compatibility mode (``ngbehavior``). ``None`` leaves spicelib's
    default (``kiltpsa``), whose LTspice (``lt``) and PSPICE (``ps``) tokens each
    make ngspice read a sectioned ``.lib <file> <section>`` (the PDK corner idiom)
    as two plain includes, dropping the section. Set a mode with neither token,
    nor ``s3``, which reads no ``.lib`` (e.g. ``"hsa"`` or ``"kia"``), for
    standard-SPICE / PDK decks. Applied at
    startup to ``NGspiceSimulator._compatibility_mode``; ngspice-only, ignored by
    other simulators. This is the only place the mode is set: ngspice runs with
    ``-n``, so a ``set ngbehavior`` in a ``.spiceinit`` is not read."""

    working_dir: Path = field(default_factory=Path.cwd)
    """Working directory for circuit files: where a relative path is taken
    from and the store is kept. ``LTSPICE_MCP_WORKING_DIR``; a relative value
    is taken from the folder the process was started in. Resolved when the
    configuration is built."""

    allowed_paths: list[Path] | None = None
    """The sandbox: the directories every path a caller names must lie in.
    ``None`` (unset, or an empty list) is no sandbox: a path is resolved
    wherever it lands. ``[security] allowed_paths`` (a bare string there names
    one directory), ``LTSPICE_MCP_ALLOWED_PATHS`` or
    ``Api(allowed_paths=...)``. A relative entry is taken from
    ``working_dir``, and every entry is absolute once the configuration is
    built."""

    max_parallel_sims: int = field(default_factory=lambda: min(os.cpu_count() or 4, 8))
    """Maximum concurrent simulations.

    Defaults to the host core count capped at 8 (a 64-core box otherwise sat at
    4). The cap keeps parallel cold simulator processes from thrashing memory/IO;
    raise it via ``[simulation] max_parallel`` or ``LTSPICE_MCP_MAX_PARALLEL`` (to
    128) when the box can take it.
    """

    max_experiment_cases: int = 1024
    """Maximum expanded cases accepted by one ``run_experiments`` call."""

    default_timeout: float = 300.0
    """Bound on one LTspice schematic netlist export, in seconds.
    ``[simulation] timeout``. It does not bound simulations: see
    ``run_timeout``."""

    run_timeout: float | None = None
    """Per-case simulation timeout in seconds for a ``run_experiments`` request
    that sets no ``execution.run_timeout_s``. None (the default) leaves such a
    case unbounded: it runs until it ends or is cancelled, and a running job
    reports how far each case has got. ``[simulation] run_timeout``."""

    max_estimated_points: int = 20_000_000
    """Preflight WARN threshold: a .tran/.ac/.dc whose estimated point count
    exceeds this gets a warning (large raws are slow to produce and parse).
    Estimate only — .tran uses adaptive stepping. ``[simulation] max_estimated_points``."""

    max_raw_mb: int = 4096
    """Preflight REFUSE threshold: reject a run whose estimated raw size exceeds
    this. Estimated as a single-trace lower bound (8 bytes/point), so it never
    false-refuses (a real multi-trace raw is only larger) — it catches a runaway
    directive (e.g. a fs step for a ns run) before it fills the disk.
    ``[simulation] max_raw_mb``."""

    max_points_returned: int = 10000
    """Maximum waveform data points to return."""

    analysis_budget_s: float = 60.0
    """Whole-call work budget for ``analyze_results``."""

    result_set_ttl_hours: float = 24.0
    """Hours a cut reply's stored answer can be read on, and a result set
    read only from files (with its artifacts) is kept. A result set read from
    jobs is kept as long as its jobs. A change keeps the expiry of every
    answer stored before it; ``max_stored_answers_mb`` then takes one stored
    under a shorter time-to-live as older than it is."""

    max_stored_answers_mb: float = 500.0
    """Megabytes the stored answers of cut replies may hold together: past
    it, the answers that expire first are removed first, sparing any stored
    in the last ten minutes. ``[analysis] max_stored_answers_mb``."""

    open_plot: bool = True
    """Whether ``plot_waveform`` opens the chart it writes in a local browser
    window when the client cannot show it in-chat. A call's own ``open`` wins.
    Set false in a terminal session that should only get the file path.
    ``[analysis] open_plot``."""

    check_log_pairing: bool = True
    """Whether a results file read by path is checked against the log of its
    name: when the two name different runs, nothing is read from the log and
    the reply says so. Set false to read such a log as before.
    ``[analysis] check_log_pairing``."""

    attach_plot: bool = False
    """Whether ``plot_waveform`` attaches a static PNG of the chart for a vision
    model to read. A call's own ``attach_plot`` wins. Off by default: the image
    costs roughly a thousand tokens and is of no use to a client without vision.
    Needs the ``raster`` extra; without it the reply says the image was skipped.
    ``[analysis] attach_plot``."""

    default_budget: int = 4000
    """Server-side response budget, in estimated tokens, for a consolidated-profile
    call that sets no ``budget`` of its own. It engages only the ladder's trim rung
    — empty presentation blocks and the identity echo — so it can never cut a fact
    or revoke a detail the caller explicitly asked for. For a tool with no
    ``budget`` argument (``verify_circuit``) it is the size a reply is presented
    to: a longer answer is stored whole and its lists cut (``lib/presenter.py``).
    Set 0 to leave every default response undegraded and send every answer
    whole. ``[analysis] default_budget``."""

    log_level: str = "WARNING"
    """Stderr logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL).

    WARNING by default because the server's stderr is not always a log file. A
    caller using the Python API in-process, or spawning a server per script, gets
    it interleaved with their own output — and a ~34-line INFO startup banner
    there is answered with a blanket ``2>/dev/null``, which then hides the
    tracebacks that mattered. Startup detail is still one setting away
    (``[logging] level`` or ``LTSPICE_MCP_LOG_LEVEL``), and an ``inspect``
    capabilities query reports the same facts on demand. Stderr is the server's
    only log channel: the MCP logging capability that once carried these
    messages to the client is deprecated as of the 2026-07-28 revision and is
    no longer served."""

    symbol_paths: list[Path] = field(default_factory=list)
    """Custom paths to LTspice symbol (.asy) files for .asc schematic support.
    On Windows and WSL these are auto-detected; set this to override."""

    sync_open_window: bool = True
    """Keep a sheet that is open in an LTspice window in step with
    ``edit_schematic``. LTspice never reads a file again once it is open, so
    without this an edit stays invisible there and the window's next save
    writes the old sheet back. With it the committed sheet is shown in the
    window, as one step of its undo history, and an edit is refused while the
    window holds changes nobody saved. Needs LTspice 26.1 or later and the
    server on Windows itself; LTspice is never started for it. ``False``
    leaves open windows alone. ``[schematic] sync_open_window`` or
    ``LTSPICE_MCP_SYNC_OPEN_WINDOW``."""

    start_ltspice: bool = True
    """Start LTspice when a caller asks for a sheet or a run to be shown in it
    (``in_ltspice``) and no LTspice window is open. It opens where the person
    can see it and takes the keyboard focus, which is what was asked for; it
    is the only time the server starts LTspice in view, and it is never
    started for anything else. ``False`` shows things only in a window that is
    already open, and says so when there is none. Has no effect where
    ``sync_open_window`` is off. ``[schematic] start_ltspice`` or
    ``LTSPICE_MCP_START_LTSPICE``."""

    tool_listing: ToolListing = "compact"
    """How much of each tool definition the tool list carries.

    ``"compact"`` (the default) advertises the served tools with every
    per-argument description removed from the published schema; structure,
    enums, defaults and ``$defs`` are untouched, the tools accept exactly what
    they do under ``"full"``, and ``inspect(queries=[{"kind": "reference"}])``
    and every validation error carry the descriptions on demand. ``"full"``
    advertises the definitions exactly as registered, about 45% more to load
    per session. Both listings are static — the same for every connection, and
    unchanged by anything called on it — so a client may cache either one."""

    run_code: bool = True
    """Advertise the ``run_code`` tool: a Python snippet run in a warm worker
    process that holds this server's Python API as ``api``. On by default: the
    server is a local stdio process serving one trusted client, and the snippet
    runs with that process's own file and process authority rather than inside
    ``allowed_paths``, so an operator who exposes the server more widely (a
    proxy in front of it, more than one client) sets this false. Takes effect
    at the next start."""

    run_code_memory_mb: int | None = None
    """The most memory, in MiB, the ``run_code`` worker may hold while a
    snippet runs; past it the worker is stopped, the call answers an error of
    type ``MemoryLimit``, and the next call starts a fresh worker; a worker
    already over it when a snippet arrives is replaced first. It counts the
    worker process alone, not a simulator it starts: resident memory, or on
    Windows the memory it has committed. None (the default) is half the
    machine's physical memory. ``[tools] run_code_memory_mb``."""

    persist_jobs: bool = True
    """Persist experiment job records to the working directory's
    ``.ltspice-mcp/`` store so a restarted server can surface prior runs."""

    preload_recent_count: int = 10
    """At startup, eagerly load persisted jobs for this many recently-touched
    circuits (capped by ``recent.json``). Set to 0 to disable preload and
    fall back to lazy loading on first tool call. Bounded-IO; typical
    cost is a handful of millisecond-scale JSON reads."""

    write_config: bool = True
    """Write a self-documenting default config to ``config_path`` on the first
    tool call when no file exists there. ``LTSPICE_MCP_WRITE_CONFIG=false``
    turns it off, for a server that should leave the directory it was started
    in untouched. Environment-only: an existing file is never rewritten, so a
    key inside one would have nothing to switch off."""

    config_path: Path = field(default_factory=lambda: Path.cwd() / "ltspice-mcp.toml")
    """Path that was resolved for the config file (set by load())."""

    def __post_init__(self) -> None:
        """Anchor the working directory, the config file and the sandbox, once.

        The working directory (resolved) and the config file are taken from the
        folder the process was started in, and a relative sandbox entry from the working
        directory, so a relative entry such as ``allowed_paths = ["."]`` names
        the working directory and every later reader (a tool call, the Python
        API, a ``run_code`` worker or a detached job's owner, each started in a
        folder of its own) sees the same absolute folders. An empty
        ``allowed_paths`` is no sandbox, the same as an unset one.
        """
        # Resolved, as ``Api(working_dir=...)`` resolves it: the folder every
        # report names and the store is written under.
        self.working_dir = self.working_dir.resolve()
        self.config_path = _absolute(self.config_path)
        if not self.allowed_paths:
            self.allowed_paths = None
        else:
            self.allowed_paths = [_absolute(self.working_dir / p) for p in self.allowed_paths]

    @classmethod
    def load(
        cls,
        config_path: Path | None = None,
        *,
        overrides: Mapping[str, object] | None = None,
    ) -> "ServerConfig":
        """Load configuration from defaults, TOML, environment, and overrides.

        Args:
            config_path: Path to TOML config file. If None, looks for ltspice-mcp.toml
                        in the current working directory.
            overrides: Explicit values applied after environment variables. Callers
                       are responsible for validating names and value types.

        Returns:
            Populated ServerConfig instance.
        """
        config_dict: dict = {}

        if config_path is None:
            env_config = os.getenv("LTSPICE_MCP_CONFIG")
            config_path = Path(env_config) if env_config else Path.cwd() / "ltspice-mcp.toml"

        if config_path.exists():
            with open(config_path, "rb") as f:
                toml_data = tomllib.load(f)

            for setting in _SETTINGS:
                if setting.section is None or setting.section not in toml_data:
                    continue
                section = toml_data[setting.section]
                if setting.key not in section:
                    continue
                raw = section[setting.key]
                value = setting.from_toml(raw) if setting.from_toml else raw
                if value is not _SKIP:
                    config_dict[setting.field] = value

            # Range-checked after the whole file is read, so a numeric key gets
            # the same bounds (and the same warning) from the file as from the
            # environment; a value outside them is dropped, not clamped.
            for setting in _SETTINGS:
                if setting.bounds is not None:
                    _validate_numeric(
                        config_dict,
                        setting.field,
                        setting.bounds.type_fn,
                        setting.bounds.min_val,
                        setting.bounds.max_val,
                        exclusive_min=setting.bounds.exclusive_min,
                        source="config",
                    )

        for setting in _SETTINGS:
            if setting.env is None:
                continue
            if setting.bounds is not None:
                _load_bounded_env(
                    setting.env,
                    config_dict,
                    setting.field,
                    setting.bounds.type_fn,
                    setting.bounds.min_val,
                    setting.bounds.max_val,
                    exclusive_min=setting.bounds.exclusive_min,
                )
                continue
            raw_env = os.getenv(setting.env)
            if raw_env is None or (not raw_env and not setting.env_accepts_empty):
                continue
            value = setting.from_env(raw_env) if setting.from_env else raw_env
            if value is not _SKIP:
                config_dict[setting.field] = value

        if overrides:
            config_dict.update(overrides)

        config_dict["config_path"] = config_path
        return cls(**config_dict)


def _shown_default(tbl: Any, field_name: str, *, example: Any = MISSING) -> None:
    """Show ``field_name``'s setting in ``tbl`` as a comment, never as a live key.

    The comment holds the field's default, or ``example`` for a field whose
    default is not a value a file can spell (unset, or computed at start-up).
    The key is the one the loader reads (``config_key``), so the two cannot
    drift apart. Written live, the key would pin the default of the release
    that wrote the file: a later release's default, or a value detection would
    have chosen, would never reach the server reading it.
    """
    key = config_key(field_name).rsplit(".", 1)[1]
    value = (
        ServerConfig.__dataclass_fields__[field_name].default if example is MISSING else example
    )
    tbl.add(comment(f"{key} = {tomlkit.item(value).as_string()}"))


def generate_default_config(path: Path) -> None:
    """Generate a self-documenting default configuration file.

    Every key is commented out, its default shown, so the file sets nothing:
    each setting keeps the default of the release reading it until a user
    uncomments it.

    Args:
        path: Path where the TOML config file should be written.
    """
    doc = document()

    # Simulator section
    doc.add(comment("LTSpice MCP Server Configuration"))
    doc.add(comment("Each setting has a default, and an environment variable can override it."))
    doc.add(comment("Every key is commented out and shows its default, or an example where there"))
    doc.add(comment("is no default to write. Uncomment a line to set it."))
    doc.add(nl())

    sim = table()
    sim.add(comment("Preferred simulator: ltspice, ngspice, qspice, xyce"))
    sim.add(comment("Unset: auto-detect, preferring LTspice when it is found"))
    _shown_default(sim, "simulator", example="ltspice")
    sim.add(nl())
    sim.add(comment('Allowlist of simulators to expose, e.g. ["ltspice", "ngspice"].'))
    sim.add(comment("Empty = auto-detect every supported simulator."))
    _shown_default(sim, "enabled_simulators", example=[])
    sim.add(nl())
    sim.add(comment("Explicit path to simulator executable (overrides auto-detection)"))
    sim.add(comment("Unset: auto-detect"))
    _shown_default(sim, "simulator_exe", example="C:\\Program Files\\ADI\\LTspice\\LTspice.exe")
    sim.add(comment("LTspice.ini whose settings recoverable LTspice runs use (native Windows)."))
    sim.add(comment("Each run gets a private copy, so this file is never changed."))
    sim.add(comment("Unset: %APPDATA%/LTspice.ini."))
    _shown_default(sim, "ltspice_ini", example="C:/SPICE/LTspice.ini")
    sim.add(nl())
    sim.add(comment("On Windows, start LTspice on a desktop of its own, so its window does not"))
    sim.add(comment("take the keyboard focus on every run. Set false to show the window, and"))
    sim.add(comment("any message box that stops LTspice, on your own desktop."))
    _shown_default(sim, "hidden_desktop")
    sim.add(nl())
    sim.add(comment("ngspice compatibility mode (ngbehavior). Unset = spicelib's default"))
    sim.add(comment("'kiltpsa'; its lt (LTspice) and ps (PSPICE) tokens both break sectioned"))
    sim.add(comment("'.lib <file> <section>' PDK corner selection. Set a mode with neither,"))
    sim.add(comment('"hsa" or "kia", for standard-SPICE / PDK decks.'))
    _shown_default(sim, "ngbehavior", example="hsa")
    sim.add(nl())
    sim.add(comment("Additional executables of one simulator family. Select one per call with"))
    sim.add(comment('execution.simulator = "ltspice:<name>"; the plain family name still runs'))
    sim.add(comment("the executable above. The family is taken from the file name. If the file"))
    sim.add(comment('name does not identify it, write the key as "family:name". Each executable'))
    sim.add(comment("is probed at startup."))
    xvii = tomlkit.inline_table()
    xvii.update({"xvii": "C:/Program Files/LTC/LTspiceXVII/XVIIx64.exe"})
    _shown_default(sim, "simulator_executables", example=xvii)
    doc.add(SIM_SECTION, sim)
    doc.add(nl())

    # Security section
    sec = table()
    sec.add(comment("Sandbox. Every path given to a tool must be inside one of these"))
    sec.add(comment("directories. If unset (the default), there is no sandbox and a path may"))
    sec.add(
        comment('name any file this process can open. A relative entry, such as ".", is taken')
    )
    sec.add(comment("from the working directory, and so is a relative path given to a tool, or"))
    sec.add(comment("from the first entry when the list leaves the working directory out. The"))
    sec.add(comment("list does not confine run_code,"))
    sec.add(comment("so also set [tools] run_code = false to keep a client inside these"))
    sec.add(comment("directories. The server reads the list again on the next call after you"))
    sec.add(comment("save the file."))
    _shown_default(sec, "allowed_paths", example=["."])
    doc.add(SANDBOX_SECTION, sec)
    doc.add(nl())

    # Simulation section
    sim_conf = table()
    sim_conf.add(comment("Maximum number of concurrent simulations."))
    sim_conf.add(comment("Default: number of CPU cores, capped at 8."))
    _shown_default(sim_conf, "max_parallel_sims", example=4)
    sim_conf.add(nl())
    sim_conf.add(comment("Maximum cases after run_experiments variation expansion."))
    _shown_default(sim_conf, "max_experiment_cases")
    sim_conf.add(nl())
    sim_conf.add(comment("Time limit, in seconds, for LTspice to export one schematic's netlist"))
    _shown_default(sim_conf, "default_timeout")
    sim_conf.add(nl())
    sim_conf.add(comment("Per-case simulation timeout in seconds when a request sets none."))
    sim_conf.add(comment("Default: no limit. execution.run_timeout_s overrides it."))
    _shown_default(sim_conf, "run_timeout", example=3600)
    sim_conf.add(nl())
    sim_conf.add(comment("Before a run, the server estimates its output size from the .tran, .ac"))
    sim_conf.add(comment("and .dc directives. It warns when the estimated point count exceeds"))
    sim_conf.add(comment("max_estimated_points."))
    _shown_default(sim_conf, "max_estimated_points")
    sim_conf.add(
        comment("It refuses a run whose estimated raw file exceeds max_raw_mb megabytes.")
    )
    sim_conf.add(comment("The estimate counts one trace, so a real raw file is larger."))
    _shown_default(sim_conf, "max_raw_mb")
    doc.add("simulation", sim_conf)
    doc.add(nl())

    # Analysis section
    analysis = table()
    analysis.add(comment("Maximum waveform data points to return per trace"))
    _shown_default(analysis, "max_points_returned")
    analysis.add(comment("Whole-call work budget for analyze_results, in seconds"))
    _shown_default(analysis, "analysis_budget_s")
    analysis.add(comment("Default response budget, in tokens, for run_experiments, jobs,"))
    analysis.add(comment("analyze_results and inspect replies (0 disables)"))
    _shown_default(analysis, "default_budget")
    analysis.add(
        comment("Hours a cut reply's stored answer can be read on, and an analyze_results")
    )
    analysis.add(
        comment("result set read only from files is kept; one read from jobs lives as its jobs.")
    )
    analysis.add(comment("A change keeps the expiry of answers stored before it."))
    _shown_default(analysis, "result_set_ttl_hours")
    analysis.add(
        comment("Megabytes cut replies' stored answers may hold together; past it the answers")
    )
    analysis.add(comment("that expire first are removed first, sparing any under ten minutes old"))
    _shown_default(analysis, "max_stored_answers_mb")
    analysis.add(
        comment("Open plot_waveform's chart in a local browser window (a call's open wins)")
    )
    _shown_default(analysis, "open_plot")
    analysis.add(comment("Read nothing from a log that names another run than the raw beside it"))
    _shown_default(analysis, "check_log_pairing")
    analysis.add(comment("Attach a PNG of plot_waveform's chart for a vision model (needs the"))
    analysis.add(comment("raster extra; a call's attach_plot wins)"))
    _shown_default(analysis, "attach_plot")
    doc.add("analysis", analysis)
    doc.add(nl())

    # Tools section
    tools_tbl = table()
    tools_tbl.add(comment('How much of each tool definition the tool list includes. "compact"'))
    tools_tbl.add(comment("(the default) advertises the tools with the per-argument descriptions"))
    tools_tbl.add(comment('removed, read on demand through inspect(queries=[{"kind": "reference"}]);'))
    tools_tbl.add(comment('"full" advertises them as registered. Both give the same capabilities.'))
    _shown_default(tools_tbl, "tool_listing")
    tools_tbl.add(comment("run_code = false removes the tool that runs a Python snippet with the"))
    tools_tbl.add(
        comment("Python API in scope (loops over runs, numpy on samples). The snippet has")
    )
    tools_tbl.add(
        comment("the server's own file and process authority, which allowed_paths does not")
    )
    tools_tbl.add(
        comment("confine. Approve it in your client as you would a shell command, and turn")
    )
    tools_tbl.add(
        comment("it off when the server is reachable by more than one trusted client, for")
    )
    tools_tbl.add(comment("example through a proxy."))
    _shown_default(tools_tbl, "run_code")
    tools_tbl.add(comment("The most memory, in MiB, the run_code worker may hold while a snippet"))
    tools_tbl.add(comment("runs; past it the worker is stopped and the call answers an error."))
    tools_tbl.add(comment("Default: half the machine's physical memory."))
    _shown_default(tools_tbl, "run_code_memory_mb", example=4096)
    doc.add("tools", tools_tbl)
    doc.add(nl())

    # Schematic section
    schem = table()
    schem.add(comment("Custom paths to LTspice symbol (.asy) files for .asc schematic support"))
    schem.add(comment("On Windows and WSL these are auto-detected from the LTspice installation"))
    schem.add(comment("Set this to override auto-detection or for non-standard installs"))
    _shown_default(schem, "symbol_paths", example=["/path/to/LTspice/lib/sym"])
    schem.add(nl())
    schem.add(comment("Show each edit_schematic change in the LTspice window that has the sheet"))
    schem.add(comment("open, and refuse an edit while that window has unsaved changes. Needs"))
    schem.add(comment("Windows and LTspice 26.1 or later; LTspice is never started for it. Set"))
    schem.add(comment("false to leave LTspice windows unchanged."))
    _shown_default(schem, "sync_open_window")
    schem.add(nl())
    schem.add(comment("Start LTspice when asked to show a sheet or a run in it and no LTspice"))
    schem.add(comment("window is open. It opens in view and takes the keyboard focus. Set false"))
    schem.add(comment("to show sheets and runs only in a window that is already open."))
    _shown_default(schem, "start_ltspice")
    doc.add("schematic", schem)
    doc.add(nl())

    # Logging section
    logging_tbl = table()
    logging_tbl.add(comment("Stderr logging level: DEBUG, INFO, WARNING, ERROR, CRITICAL."))
    logging_tbl.add(comment('Set "INFO" for the startup banner and per-run detail.'))
    _shown_default(logging_tbl, "log_level")
    doc.add("logging", logging_tbl)
    doc.add(nl())

    # State section
    state_tbl = table()
    state_tbl.add(
        comment("Persist experiment job records to .ltspice-mcp/experiments/ in the working")
    )
    state_tbl.add(comment("directory."))
    state_tbl.add(
        comment("A restarted server can then list earlier runs and recent circuits. Set false")
    )
    state_tbl.add(comment("to disable."))
    _shown_default(state_tbl, "persist_jobs")
    state_tbl.add(comment("At startup, load the saved jobs of this many recently used circuits."))
    state_tbl.add(comment("0 disables preloading, so jobs load only when they are requested."))
    _shown_default(state_tbl, "preload_recent_count")
    doc.add("state", state_tbl)

    atomic_write_text(path, tomlkit.dumps(doc), durable=False)
