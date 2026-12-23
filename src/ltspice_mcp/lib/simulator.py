"""Simulator detection and selection logic."""

import logging
import os
import platform
import re
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from typing import Final

from spicelib.simulators.ltspice_simulator import LTspice  # noqa: TID251 - the LTspice simulator class that detects and starts LTspice
from spicelib.simulators.ngspice_simulator import NGspiceSimulator  # noqa: TID251 - the simulator class that detects and starts ngspice
from spicelib.simulators.qspice_simulator import Qspice  # noqa: TID251 - the simulator class that detects and starts QSPICE
from spicelib.simulators.xyce_simulator import XyceSimulator  # noqa: TID251 - the simulator class that detects and starts Xyce

from ltspice_mcp.config import (
    SIM_ENABLED_KEY,
    SIM_EXECUTABLES_ENV,
    SIM_EXECUTABLES_KEY,
    SIM_PATH_ENV,
    SIM_PATH_KEY,
    SIM_SECTION,
    ServerConfig,
)
from ltspice_mcp.lib import (
    capabilities,
    hidden_desktop,
    simulator_env,  # noqa: F401 - routes spicelib's launches through simulator_environment
)
from ltspice_mcp.lib.families import FAMILIES
from ltspice_mcp.lib.ngspice_compat import mode_as_given
from ltspice_mcp.lib.symbol_library import SymbolLibrary
from ltspice_mcp.lib.wsl import is_wsl

logger = logging.getLogger(__name__)


def _detection_disabled() -> bool:
    """Return True when env var ``LTSPICE_MCP_DISABLE_SIMULATOR_DETECTION`` is truthy.

    Lets tests force the "degraded mode" code path on systems where a
    simulator binary happens to be on ``PATH`` (e.g. CI hosts with
    ngspice installed for unrelated reasons).
    """
    val = os.environ.get("LTSPICE_MCP_DISABLE_SIMULATOR_DETECTION", "").strip().lower()
    return val in ("1", "true", "yes", "on")


def _get_ltspice_class() -> type:
    """Return the appropriate LTspice class for the current platform.

    On WSL, returns LTspiceWSL which overrides run() to convert paths
    via wslpath instead of using Wine's Z: drive mapping. On Windows itself,
    the subclass that starts LTspice on a hidden desktop, so that its window
    does not take the keyboard focus on every run.
    """
    if is_wsl():
        from ltspice_mcp.lib.ltspice_wsl import LTspiceWSL

        return LTspiceWSL
    if sys.platform == "win32":
        from ltspice_mcp.lib.ltspice_windows import LTspice as LTspiceOffDesktop

        return LTspiceOffDesktop
    return LTspice


# Map simulator names to spicelib classes
SIMULATORS: dict[str, type] = {
    "ltspice": _get_ltspice_class(),
    "ngspice": NGspiceSimulator,
    "qspice": Qspice,
    "xyce": XyceSimulator,
}

# Each family's spicelib base class: the detected class, except that LTspice's
# platform subclass (LTspiceWSL) is widened to its base, so every LTspice class
# belongs to the family.
_FAMILY_BASES: dict[str, type] = {**SIMULATORS, "ltspice": LTspice}

# The family of each class name a job records (``job.simulator`` is the class's
# ``__name__``), so a persisted record resolves without the class at hand.
_FAMILY_BY_CLASS_NAME: dict[str, str] = {
    cls.__name__: family for family, cls in (*SIMULATORS.items(), *_FAMILY_BASES.items())
}
# A record written on WSL names its class LTspiceWSL, and is read on every
# host (``lib/ltspice_wsl.py``; Windows' own class keeps the name LTspice).
_FAMILY_BY_CLASS_NAME.setdefault("LTspiceWSL", "ltspice")
# The class each of those names is, for what a recorded name needs the class for.
_CLASS_BY_NAME: dict[str, type] = {
    cls.__name__: cls for cls in (*SIMULATORS.values(), *_FAMILY_BASES.values())
}


def raw_extension_for(simulator: type | str | None) -> str:
    """The extension a simulator gives the raw it writes: its class's
    ``raw_extension`` (QSPICE's is ``.qraw``). A string is a recorded class
    name (``job.simulator``), read through the class it names; anything else
    writes ``.raw``."""
    if isinstance(simulator, str):
        simulator = _CLASS_BY_NAME.get(simulator)
    extension = getattr(simulator, "raw_extension", None)
    return extension if isinstance(extension, str) and extension else ".raw"


def simulator_family(simulator: type | str | None) -> str | None:
    """The supported family a simulator belongs to, or None for anything else.

    A class is judged by its spicelib lineage; a string is a recorded class
    name (``job.simulator``), judged by the classes the families are made of.
    """
    if isinstance(simulator, str):
        return _FAMILY_BY_CLASS_NAME.get(simulator)
    if not isinstance(simulator, type):
        return None
    return next(
        (family for family, base in _FAMILY_BASES.items() if issubclass(simulator, base)),
        None,
    )


def family_refusal(family: str | None) -> str | None:
    """Why runs on ``family`` cannot happen on this host, or None when they can.

    The capability table's ``run`` entry says which hosts a family runs on
    (``capabilities``). QSPICE is a Windows program, and spicelib starts it
    with this host's own file paths. Only LTspice has an adapter that
    translates them for a Windows simulator (``LTspiceWSL``, and spicelib's
    Wine prefix for LTspice), so off native Windows a QSPICE run is handed
    paths it cannot open. spicelib itself looks for QSPICE only on Windows and
    documents no Wine support for it.
    """
    return capabilities.host_refusal(family, platform_key())


def asc_export_refusal(simulator_class: type | None) -> str | None:
    """Why a schematic cannot be run on ``simulator_class``, or None when it can.

    A schematic runs through the netlist LTspice exports from it, which is in
    LTspice's own dialect (``.backanno``, its ``§`` name prefix and ``µ`` unit
    suffix, ``.lib`` lines into LTspice's model library). LTspice reads it, and
    ngspice reads it once ``deck_prep`` has scrubbed those; any other family is
    refused rather than handed a dialect it was never checked against, as the
    capability table's ``reads_asc_export`` entries declare. A class outside
    the supported families is left to the export as before.
    """
    return capabilities.gap_reason(simulator_family(simulator_class), "reads_asc_export")


#: The families a run can be put on (``run_experiments``' ``execution.simulator``),
#: and so the families a named executable may belong to: every supported one.
#: Whether this host can run a family is asked per run (``family_refusal``).
_RUN_FAMILIES: tuple[str, ...] = FAMILIES

#: The family a deck is read as when nothing names one: LTspice, the primary
#: simulator. The one fallback, for lint and for ``verify_circuit``.
DEFAULT_FAMILY = "ltspice"


def family_for(dialect: str | None, simulator: type | str | None) -> str | None:
    """The family a deck is linted and validated for, or None when nothing names
    one. A raw dialect names its family for every simulator but LTspice, whose
    dialect is also what a raw nothing names reads as, so a non-LTspice
    dialect decides; otherwise the simulator class or recorded class name does."""
    named_by_dialect = dialect if dialect in SIMULATORS and dialect != "ltspice" else None
    return named_by_dialect or simulator_family(simulator)


#: A named executable's own name: lower case, so a selector is spelled one way.
_EXECUTABLE_NAME_PATTERN = r"[a-z0-9][a-z0-9._-]{0,31}"
_EXECUTABLE_NAME_RE = re.compile(_EXECUTABLE_NAME_PATTERN)


def selector_pattern(families: Iterable[str]) -> str:
    """A selector of one of ``families``: a family, or a family and the name of
    one of its executables (``ltspice:xvii``)."""
    return rf"^(?:{'|'.join(families)})(?::{_EXECUTABLE_NAME_PATTERN})?$"


#: What ``execution.simulator`` accepts.
SIMULATOR_SELECTOR_PATTERN = selector_pattern(_RUN_FAMILIES)


def _exe_simulator_hint(exe_path: object) -> str | None:
    """Best-guess which simulator an executable path belongs to, by filename.

    Returns a simulator key (ltspice/ngspice/qspice/xyce) or None when the name
    matches no known pattern (in which case callers should trust the user).
    """
    name = Path(str(exe_path)).name.lower()
    if "ngspice" in name:
        return "ngspice"
    if "ltspice" in name or "xvii" in name or "scad3" in name:
        return "ltspice"
    if "qspice" in name:
        return "qspice"
    if "xyce" in name:
        return "xyce"
    return None


def default_family(config: ServerConfig) -> str | None:
    """The simulator family ``[simulator] default`` names, or None when unset.

    ``default`` takes a family; a selector there (``ltspice:xvii``) names its
    own family. The one answer for every reader of the setting: the
    ``[simulator] path`` override applies to this family, and the session's
    default simulator is chosen from it (``select_default_simulator``).
    """
    preferred = (config.simulator or "").strip().lower()
    return preferred.partition(":")[0] or None


def _apply_simulator_exe(config: ServerConfig, diagnostics: list[str] | None = None) -> bool:
    """Apply config.simulator_exe to the appropriate spicelib simulator class.

    If the user has configured an explicit simulator executable path,
    use spicelib's create_from() to register it before auto-detection.
    This is essential for WSL where LTspice lives on the Windows side
    and spicelib's default search paths won't find it.

    Appends a human-readable note to ``diagnostics`` (if provided) when the
    configured path is missing or rejected, so ``server_status`` can surface
    the misconfiguration instead of leaving it buried in the server log.

    Returns:
        True if an explicit path was successfully applied (so callers can
        suppress auto-detection — a working hardcoded path wins). False when
        no path was configured, or it was missing / rejected.
    """
    if not config.simulator_exe:
        return False

    exe_path = config.simulator_exe
    target_name = default_family(config) or "ltspice"
    # The setting as written, with its family where it names a build.
    named_default = (
        f"'{config.simulator}', of the {target_name} family"
        if config.simulator and config.simulator.strip().lower() != target_name
        else f"'{target_name}'"
    )
    if not exe_path.exists():
        msg = (
            f"Configured simulator path does not exist: {exe_path} "
            f"(requested '{target_name}'). Falling back to auto-detection."
        )
        logger.warning(msg)
        if diagnostics is not None:
            diagnostics.append(msg)
        return False

    # Guard against binding a path to the wrong simulator: if the exe filename
    # clearly belongs to a *different* known simulator than ``default``, skip it
    # (and fall back to auto-detection) rather than binding e.g. LTspice.exe to
    # ngspice — which silently mis-runs and hangs to timeout.
    guessed = _exe_simulator_hint(exe_path)
    if guessed is not None and guessed != target_name:
        msg = (
            f"Configured simulator path {exe_path} looks like a {guessed} "
            f"executable, but [simulator] default is {named_default}. Ignoring "
            f"the path to avoid binding the wrong binary — set the correct path "
            f"or change [simulator] default."
        )
        logger.warning(msg)
        if diagnostics is not None:
            diagnostics.append(msg)
        return False

    # Determine which simulator class to configure
    target_cls = SIMULATORS.get(target_name)
    if target_cls is None:
        msg = f"Unknown simulator '{target_name}' for exe override"
        logger.warning(msg)
        if diagnostics is not None:
            diagnostics.append(msg)
        return False

    try:
        target_cls.create_from(str(exe_path))
        logger.info(f"Applied simulator_exe override for {target_name}: {exe_path}")
        return True
    except Exception as e:
        msg = f"Failed to apply configured simulator path for {target_name}: {e}"
        logger.warning(msg)
        if diagnostics is not None:
            diagnostics.append(msg)
        return False


#: The attribute a class bound to a named executable declares its selector in
#: (``bind_named_executable``). Read by :func:`simulator_selector` only.
SELECTOR_ATTRIBUTE: Final = "named_selector"


def simulator_selector(
    simulator: type | None, offered: Mapping[str, type] | None = None
) -> str | None:
    """The selector a run names ``simulator`` by in ``execution.simulator``:
    the selector a class bound to an executable declares (``family:name`` for
    a named executable, the family for a detected one), else the key the
    session holds it under in ``offered`` (``SessionState.offered_simulators``),
    else its family. None for a class outside all of them.

    The one answer to "which simulator is this, in words a caller can pass
    back": ``resolve_run_simulator`` resolves a selector through the same
    tables, so every selector a session offers comes back as itself. A
    detected simulator is held under its family (``detect_simulators``), so
    the key and the family agree for every real class. The bound selector is
    read from the class's own namespace: a subclass never inherits a name.
    """
    if not isinstance(simulator, type):
        return None
    named = vars(simulator).get(SELECTOR_ATTRIBUTE)
    if isinstance(named, str):
        return named
    held = next((key for key, cls in (offered or {}).items() if cls is simulator), None)
    return held or simulator_family(simulator)


def bind_named_executable(base: type, selector: str, exe_path: Path) -> type:
    """A subclass of the family's ``base`` launching ``exe_path``.

    ``create_from`` writes the program onto the class it is called on
    (``docs/spicelib_bugs.md``, Bug 18), so it is called on a subclass: binding
    to ``base`` itself would retarget every runner holding it. The subclass
    keeps ``base.__name__``, which records, the raw dialect and the linter key
    on; a job's ``simulator_executable`` is what tells two builds apart. The
    selector it is bound to is declared on it (:data:`SELECTOR_ATTRIBUTE`),
    which :func:`simulator_selector` reads. ``detect_simulators`` binds a
    family's own class the same way, under the family as its selector, when
    spicelib holds it by a bare name.
    """
    cls = type(
        base.__name__,
        (base,),
        {
            "__module__": __name__,
            # Only for reading a traceback.
            "__qualname__": f"{base.__qualname__}[{selector}]",
            SELECTOR_ATTRIBUTE: selector,
        },
    )
    cls.create_from(exe_path)
    return cls


def _bind_entry(key: str, exe_path: Path, enabled: list[str]) -> tuple[str, type]:
    """The selector one configured entry binds, and its class. Raises
    ValueError saying why an entry binds none."""
    family, _, name = key.rpartition(":")
    if not _EXECUTABLE_NAME_RE.fullmatch(name):
        raise ValueError(
            f"name {name!r} is not a valid executable name: lower-case letters, digits, "
            "'.', '_' and '-', starting with a letter or digit, at most 32 characters."
        )
    hint = _exe_simulator_hint(exe_path)
    family = family or hint
    if family is None:
        raise ValueError(
            f"its file name does not say which simulator it is; write the key as "
            f'"<family>:{name}" with a family from {list(_RUN_FAMILIES)}.'
        )
    if family not in _RUN_FAMILIES:
        raise ValueError(f"a run can be put on {list(_RUN_FAMILIES)} only, not {family!r}.")
    if hint is not None and hint != family:
        raise ValueError(
            f"{exe_path.name} looks like a {hint} executable, not {family}; it was not "
            "bound, to avoid running the wrong program."
        )
    if family not in enabled:
        raise ValueError(f"{family!r} is excluded by {SIM_SECTION}.{SIM_ENABLED_KEY}.")
    if not exe_path.is_file():
        wsl = (
            " On WSL, write a Windows path in its /mnt/<drive>/ form."
            if is_wsl() and PureWindowsPath(str(exe_path)).drive
            else ""
        )
        raise ValueError(f"{exe_path} does not exist or is not a file.{wsl}")
    selector = f"{family}:{name}"
    return selector, bind_named_executable(SIMULATORS[family], selector, exe_path)


def detect_named_simulators(
    config: ServerConfig | None,
    diagnostics: list[str] | None = None,
) -> dict[str, type]:
    """Bind each ``[simulator.executables]`` entry to a simulator class of its own,
    keyed by the selector a run names (``"ltspice:xvii"``). An entry that cannot
    be bound is left out with a diagnostic saying why."""
    if config is None or not config.simulator_executables or _detection_disabled():
        return {}
    enabled = _resolve_enabled_names(config)
    named: dict[str, type] = {}
    for key, exe_path in config.simulator_executables.items():
        try:
            selector, cls = _bind_entry(key, exe_path, enabled)
            if selector in named:
                raise ValueError(f"{selector} is named twice.")
        except Exception as exc:  # spicelib's own refusal to bind included
            _note(
                diagnostics,
                f"Named executable {SIM_SECTION}.{SIM_EXECUTABLES_KEY} "
                f"({SIM_EXECUTABLES_ENV}) entry {key!r} skipped: {exc}",
            )
            continue
        named[selector] = cls
        logger.info("Named executable %s: %s", selector, exe_path)
    return named


def _note(diagnostics: list[str] | None, message: str) -> None:
    logger.warning(message)
    if diagnostics is not None:
        diagnostics.append(message)


# spicelib's shipped ngspice compatibility default, captured before we ever
# override it, so an unset config can restore it. The attribute is process-wide,
# so a prior override in the same process (re-entrant config load, embedded use)
# would otherwise leak into a later unset config.
_SPICELIB_DEFAULT_NGBEHAVIOR: str = getattr(NGspiceSimulator, "_compatibility_mode", "kiltpsa")


def _apply_ngbehavior(config: ServerConfig | None) -> None:
    """Set ngspice's compatibility mode from ``config.ngbehavior`` (see that
    config field for why the shipped default breaks a sectioned ``.lib``).

    Writes spicelib's process-wide ``NGspiceSimulator._compatibility_mode`` (the
    ``-D ngbehavior=`` it injects on every run). Set once at startup, not per run.
    When unset it RESETS to spicelib's captured default rather than no-opping —
    otherwise a prior override would leak into a later re-entrant config load.
    """
    override = mode_as_given(config.ngbehavior) if config and config.ngbehavior else ""
    mode = override or _SPICELIB_DEFAULT_NGBEHAVIOR
    # spicelib's public setter for the ``-D ngbehavior=`` it injects on every run.
    NGspiceSimulator.set_compatibility_mode(mode)
    if override and override != _SPICELIB_DEFAULT_NGBEHAVIOR:
        logger.info("Applied ngspice ngbehavior override: %s", override)


def current_ngbehavior() -> str | None:
    """Return the ngbehavior string ngspice runs with (spicelib class attribute).

    It is the mode ngspice reads a deck in because every run passes it as
    ``-D ngbehavior=`` together with ``NGSPICE_NO_USER_INIT``, so no user
    startup file can replace it. A ``set ngbehavior`` in the installation's
    own ``spinit`` still would: an ordinary run reads that file, for its code
    models, and the server does not model what it sets. So each run's log is
    checked against the mode (``ngspice_mode.check_run``). A recoverable run
    replaces it with an empty one.

    ``getattr`` (not attribute access) is deliberate: it reads the protected
    ``_compatibility_mode`` without tripping pyright's reportPrivateUsage, and
    spicelib exposes no public getter.

    This is the session's configured mode. The mode a run passes is
    ``run_ngbehavior``'s.
    """
    return getattr(NGspiceSimulator, "_compatibility_mode", None)


def run_ngbehavior(simulator: type | None = None, mode: str | None = None) -> str:
    """The compatibility mode a run passes ngspice, which the server reads its
    deck in.

    ``mode`` when the run sets its own: a native setup's policy, a query's
    ``ngbehavior``, or a caller that already holds the run's mode. Otherwise
    the mode the run's ngspice class passes as ``-D ngbehavior=``: the
    session's ``[simulator] ngbehavior`` (``current_ngbehavior``), or for a
    recoverable run's controlled class the mode its record holds. Admission
    (the lint, the hierarchy profile, the recovery record), the launch, the
    failure classifier and the per-run mode check all take the mode from here,
    so none can read a deck in a mode the run does not pass.
    """
    if mode is not None:
        return mode
    owner = simulator if simulator is not None else NGspiceSimulator
    return getattr(owner, "_compatibility_mode", None) or ""


NGSPICE_NO_USER_INIT = "-n"
"""The switch every ngspice run starts with, so that ngspice reads the deck
in the mode the server passes it and models (``current_ngbehavior``).

ngspice applies the ``-D ngbehavior=<mode>`` it is given before it runs its
startup files, so a ``set ngbehavior`` in a user's ``.spiceinit`` (or
``spice.rc``) replaces the mode. ngspice looks for that file in the folder
``SPICE_USERINIT_DIR`` names, then in its working directory, then in
``HOME``, then in ``USERPROFILE``, trying the next place when one has none.
Pointing ``SPICE_USERINIT_DIR`` at an empty folder therefore still reads the
others. ``-n`` stops ngspice reading any of them (measured with ngspice-42).
It leaves the installation's ``spinit``, which loads ngspice's code models.
"""


def generation_of(simulator_class: type | None) -> str | None:
    """Which LTspice a class launches, as ``simulator_build.which_ltspice``
    answers it from the program itself: ``"xvii"``, ``"iv"`` or ``"current"``
    (LTspice 24 and later), None for a class that is not LTspice or a program
    nothing shows to be one (a wrapper script, a copy without its version
    resource). The builds keep their model libraries in different places, so
    a run's library roots are the ones of the build it runs on
    (``simulator_library_roots``). Blocking: it may read the program file.

    It asks without the build a run reported, which only a session's records
    hold: the library is chosen where there is none (the symbol library built
    at startup, a library search), so an LTspice the program itself does not
    show keeps every build's library even after a run on it named its build
    (pinned by ``test_an_xvii_is_known_by_what_it_is_or_what_its_runs_report``).
    """
    from ltspice_mcp.lib.simulator_build import executable_path, which_ltspice

    if not is_ltspice(simulator_class):
        return None
    found = which_ltspice(executable_path(simulator_class), None)
    return found.generation if found is not None else None


def _in_generation(path: Path, generation: str | None) -> bool:
    """Whether one of spicelib's default library directories belongs to the
    build ``generation`` (``generation_of``) names.

    Not a second answer to which build an executable is: it takes that answer
    and says which library folders go with it. spicelib lists every LTspice's
    library directory for every LTspice class and keeps whichever exist, so
    with XVII and a later build both installed a class would report both.
    XVII's are the ``LTspiceXVII`` folders. With the generation not
    established, or LTspice IV, whose library layout is not recorded, every
    folder is kept.
    """
    if generation not in ("xvii", "current"):
        return True
    xvii = any(part.casefold() == "ltspicexvii" for part in PureWindowsPath(str(path)).parts)
    return xvii if generation == "xvii" else not xvii


def simulator_library_roots(simulator_class: type | None) -> list[Path]:
    """Directories holding the detected simulator's own shipped model library.

    Same trust class as the ``.asy`` symbol paths resolved from the same
    install (see ``engine.configure_asc_editor``): both are read out of the
    simulator the server already runs, so a deck referencing a file inside one
    is naming the simulator, not the user's filesystem. Staging therefore
    accepts and snapshots them without the sandbox being widened — LTspice's
    ``.asc`` netlister appends ``.lib <install>/lib/cmp/standard.mos`` to every
    schematic carrying a MOSFET symbol, so under an ``allowed_paths`` that
    leaves the install out no transistor schematic could otherwise be staged.

    Resolution mirrors the symbol path's: on WSL the install lives behind
    ``%LOCALAPPDATA%`` (``%USERPROFILE%\\Documents`` for XVII) and only the
    interop probe finds it, because spicelib's own derivation expands ``~``
    against the Linux home. The roots are the library of the build the class
    launches (``generation_of``), not of every LTspice on the machine: a
    server running XVII beside a later build, one per named executable, stages
    each run against its own simulator's library. Nonexistent directories and
    any root already contained in an earlier one are dropped, so the result is
    a minimal list of real directories.
    """
    if simulator_class is None:
        return []
    candidates: list[Path] = []
    generation = generation_of(simulator_class)
    if is_ltspice(simulator_class):
        from ltspice_mcp.lib.wsl import get_ltspice_lib_paths

        # IV's library layout is not recorded: probed as when the build is
        # not established.
        candidates += [
            Path(p) for p in get_ltspice_lib_paths(generation if generation != "iv" else None)
        ]
    try:
        candidates += [
            Path(p)
            for p in simulator_class.get_default_library_paths()
            if _in_generation(Path(p), generation)
        ]
    except Exception as exc:
        # spicelib derives these from spice_exe and the platform; a simulator
        # class without one, or an install shape it does not know, must cost
        # the caller nothing beyond the roots already found.
        logger.debug(f"No default library paths for {simulator_class.__name__}: {exc}")

    found: list[Path] = []
    for candidate in candidates:
        try:
            resolved = candidate.resolve(strict=True)
        except OSError:
            continue
        if resolved.is_dir() and resolved not in found:
            found.append(resolved)
    # Drop any root a broader one already covers, whichever order they arrived
    # in: the probe reports both ``lib`` and ``lib/sym``, and the nested one
    # adds no reach while giving the same files a second staging destination.
    return [
        root
        for root in found
        if not any(other != root and root.is_relative_to(other) for other in found)
    ]


#: Where each LTspice generation keeps its model library, as the last parts
#: of the folder's path, recorded on LTspice 26 and LTspice XVII
#: (``library.root`` of each build's manifest under
#: ``tests/fixtures/ltspice_recorded``; a test holds the two to each other).
#: Compared with the last parts of a root, so a Wine prefix
#: (``drive_c/users/<u>/AppData/...``) and WSL (``/mnt/c/Users/<u>/...``)
#: match as Windows does.
LIBRARY_PLACE: Final[dict[str, tuple[str, ...]]] = {
    "current": ("AppData", "Local", "LTspice", "lib"),
    "xvii": ("Documents", "LTspiceXVII", "lib"),
}

#: The settings file each LTspice generation keeps in ``%APPDATA%``, which
#: holds its ``LibrarySearchPath`` (the recorder reads the same files).
SETTINGS_FILE: Final[dict[str, str]] = {"current": "LTspice.ini", "xvii": "LTspiceXVII.ini"}


@dataclass(frozen=True)
class LtspiceLibrary:
    """The model library of the LTspice an executable is (``ltspice_library_of``).

    ``build`` is the build as a reader names it (``LTspice 26``,
    ``LTspice XVII``), None when the executable shows none. ``root`` is the
    one ``lib`` folder searched for a bare name, None when none was found or
    none could be chosen. ``others`` are the other library folders found,
    which staging still admits and the lookup never searches. ``unplaced``
    are the libraries found when the build's own place is not recorded: one
    is taken as ``root``, more than one leaves ``root`` None and a bare name
    that would come from a library is refused.
    """

    build: str | None
    root: Path | None
    others: tuple[Path, ...] = ()
    unplaced: tuple[Path, ...] = ()


def _ends_with(path: Path, tail: tuple[str, ...]) -> bool:
    parts = [part.casefold() for part in PureWindowsPath(str(path)).parts]
    return len(parts) >= len(tail) and parts[-len(tail) :] == [part.casefold() for part in tail]


def _holds_library(root: Path) -> bool:
    return (root / "sub").is_dir() or (root / "cmp").is_dir()


def ltspice_library_of(simulator_class: type | None) -> LtspiceLibrary | None:
    """The library of the LTspice build ``simulator_class`` launches, or None
    for a class that is not LTspice. Blocking: it may read the program file.

    The build is the one the program itself shows (``generation_of``), named
    by its recorded build (``stored_values.recorded_build``, the key of every
    table of recorded rules; None for LTspice IV, which has no recording). Its library is the root of
    ``simulator_library_roots`` that stands at the build's recorded place
    (``LIBRARY_PLACE``); every other root is in ``others``. For a program
    whose build is not shown, or LTspice IV, whose library's place is not
    recorded, the one root holding a ``sub`` or ``cmp`` folder is taken; with
    more than one none is, and ``unplaced`` names them.
    """
    from ltspice_mcp.lib.stored_values import recorded_build

    if not is_ltspice(simulator_class):
        return None
    generation = generation_of(simulator_class)
    build = recorded_build(generation) if generation is not None else None
    roots = tuple(simulator_library_roots(simulator_class))
    place = LIBRARY_PLACE.get(generation or "")
    if place is not None:
        placed = [root for root in roots if _ends_with(root, place)]
        root = placed[0] if placed else None
        return LtspiceLibrary(build, root, tuple(other for other in roots if other != root))
    libraries = tuple(root for root in roots if _holds_library(root))
    if len(libraries) == 1:
        (root,) = libraries
        return LtspiceLibrary(build, root, tuple(o for o in roots if o != root), libraries)
    return LtspiceLibrary(build, None, roots, libraries)


@dataclass(frozen=True)
class SearchPath:
    """LTspice's own ``LibrarySearchPath`` setting, as the server could read
    it (``ltspice_search_path_of``).

    ``ini`` is the settings file, None when where it is was not established
    (Wine, an LTspice whose build is not shown). ``value`` is the setting as
    written, None when the file could not be read; ``disabled`` whether
    ``LibrarySearchPathDisabled`` reads true; ``conflicting`` whether the
    file gives the setting more than once, differently, so which value
    LTspice reads is not known.
    """

    ini: Path | None
    value: str | None = None
    disabled: bool = False
    conflicting: bool = False

    @property
    def folders(self) -> tuple[str, ...] | None:
        """The folders the setting names, as written: separated by ``;``, as
        both builds read two folders (``sp/searchpath_two_folders`` of
        ``deck-library-names``). None when they cannot be read from it."""
        if self.value is None or self.conflicting:
            return None
        return tuple(entry.strip() for entry in self.value.split(";") if entry.strip())

    @property
    def readable(self) -> bool:
        return self.value is not None

    @property
    def in_force(self) -> bool:
        """The file was read, and the setting names something and is not
        switched off."""
        return self.value is not None and bool(self.value.strip()) and not self.disabled


def _settings_values(raw: bytes, keys: Iterable[str]) -> dict[str, list[str]]:
    """Every value of ``keys`` in an LTspice settings file, in any section
    (which section holds them is not recorded). UTF-16LE when the file opens
    with its byte order mark, else the ANSI code page."""
    if raw.startswith(b"\xff\xfe"):
        text = raw[2:].decode("utf-16-le", "replace")
    else:
        text = raw.decode("mbcs" if sys.platform == "win32" else "cp1252", "replace")
    wanted = {key.casefold(): key for key in keys}
    found: dict[str, list[str]] = {key: [] for key in keys}
    for line in text.splitlines():
        key, sep, value = line.partition("=")
        if sep and key.strip().casefold() in wanted:
            found[wanted[key.strip().casefold()]].append(value.strip())
    return found


def ltspice_search_path_of(simulator_class: type | None, ini: Path | None) -> SearchPath | None:
    """LTspice's ``LibrarySearchPath`` for the build ``simulator_class``
    launches, or None for a class that is not LTspice. Blocking.

    ``ini`` (``[simulator] ltspice_ini``) names the settings file when set.
    Otherwise it is the build's file (``SETTINGS_FILE``) in ``%APPDATA%``:
    the environment's on Windows, the Windows user's through interop on WSL.
    Under Wine where the prefix keeps it is not established, so it is not
    read. A value written more than once, differently, is kept as written
    and ``conflicting``, so it stays in force but names no folder the server
    searches, since which one LTspice reads is not known.
    """
    from ltspice_mcp.lib.simulator_build import executable_path, which_ltspice

    if not is_ltspice(simulator_class):
        return None
    if ini is None:
        found = which_ltspice(executable_path(simulator_class), None)
        name = SETTINGS_FILE.get(found.generation) if found is not None else None
        appdata: Path | None = None
        if name is not None:
            if sys.platform == "win32":
                appdata = Path(os.environ["APPDATA"]) if os.environ.get("APPDATA") else None
            else:
                from ltspice_mcp.lib import wsl

                appdata = wsl.windows_env_path("APPDATA") if wsl.is_wsl() else None
        if appdata is None or name is None:
            return SearchPath(None)
        ini = appdata / name
    try:
        raw = ini.read_bytes()
    except OSError:
        # Missing too: what LTspice searches without its settings file is
        # not recorded.
        return SearchPath(ini)
    values = _settings_values(raw, ("LibrarySearchPath", "LibrarySearchPathDisabled"))
    paths = values["LibrarySearchPath"]
    disabled = values["LibrarySearchPathDisabled"]
    return SearchPath(
        ini,
        value=paths[0] if len(set(paths)) == 1 else " | ".join(paths),
        disabled=bool(disabled) and all(v.casefold() == "true" for v in disabled),
        conflicting=len(set(paths)) > 1,
    )


def symbol_library_for(symbol_paths: Sequence[Path], ltspice: type | None) -> SymbolLibrary:
    """The symbol library a session reads: the configured folders that exist,
    then the library of the LTspice build ``ltspice`` launches.

    The build's ``lib`` folders come from ``simulator_library_roots``, so a
    session running LTspice XVII reads XVII's symbols even when a later LTspice
    is installed beside it, as its model libraries already are.
    """
    configured = [Path(path) for path in symbol_paths if Path(path).is_dir()]
    return SymbolLibrary(configured, simulator_library_roots(ltspice))


def is_ltspice(simulator_class: type | None) -> bool:
    """True when the simulator is an LTspice: the family default, its WSL
    class, or a named executable of the family."""
    return simulator_family(simulator_class) == "ltspice"


def is_ngspice(simulator_class: type | None) -> bool:
    """True when the simulator is ngspice — whose compat-mode / sectioned-.lib
    quirks the ngbehavior diagnostic keys off. Checks class identity, not the
    RawRead dialect table (a header-parsing concern), so the two can't drift.
    """
    return simulator_family(simulator_class) == "ngspice"


def _autodetect_wsl_ltspice(diagnostics: list[str] | None = None) -> None:
    """Register LTspice on WSL by probing standard Windows install locations.

    spicelib's stock LTspice detection only searches Wine paths on Linux, so
    on WSL it never finds the Windows-side install under ``/mnt/<drive>/``.
    When no explicit ``simulator_exe`` has already populated ``spice_exe``,
    probe the common locations and register the first hit via ``create_from``.

    This is a no-op off WSL, when LTspice is already configured, or when no
    install is found. ``diagnostics`` (if provided) records a successful
    auto-detection so the user can see where it was found.
    """
    if not is_wsl():
        return

    ltspice_cls = SIMULATORS["ltspice"]
    # Already configured (explicit simulator_exe applied, or a prior call).
    if getattr(ltspice_cls, "spice_exe", None):
        return

    from ltspice_mcp.lib.wsl import find_windows_ltspice_exe

    exe = find_windows_ltspice_exe()
    if exe is None:
        return

    try:
        ltspice_cls.create_from(str(exe))
        logger.info(f"Auto-detected LTspice on WSL: {exe}")
        if diagnostics is not None:
            diagnostics.append(f"Auto-detected LTspice on WSL at {exe}.")
    except Exception as e:
        logger.warning(f"WSL LTspice auto-detection failed for {exe}: {e}")


# Recorded producer names identify the expected RAW dialect, including LTspice.
_DIALECT_MAP: dict[str, str] = {
    **_FAMILY_BY_CLASS_NAME,
    "LTspiceWSL": "ltspice",
}


def simulator_dialect(simulator_class: type | None) -> str | None:
    """Return the spicelib ``RawRead`` dialect for a simulator class.

    Known simulators, including LTspice and its WSL subclass, return explicit
    producing evidence so parser preflight can reject a contradictory writer.
    """
    return dialect_for_simulator_name(simulator_class.__name__) if simulator_class else None


def dialect_for_simulator_name(name: str | None) -> str | None:
    """``RawRead`` dialect for a simulator class *name* (e.g. ``job.simulator``).

    Same mapping as :func:`simulator_dialect` but keyed off the recorded name
    string, so a persisted job's dialect resolves even when that simulator is
    no longer configured (an ngspice sweep read back under an LTspice-only
    session still parses as ngspice). Unknown names return ``None``.
    """
    if not name:
        return None
    return _DIALECT_MAP.get(name)


def detect_simulators(
    config: ServerConfig | None = None,
    diagnostics: list[str] | None = None,
) -> dict[str, type]:
    """Detect available SPICE simulators on the system.

    If config is provided and has simulator_exe set, applies that override
    before running auto-detection. This allows WSL users to point to the
    Windows-side LTspice executable. On WSL, also probes standard Windows
    LTspice install locations (which spicelib's Wine-only search misses) so
    users don't have to hand-configure the path — but only when no explicit
    working path was pinned (a valid hardcoded path wins and suppresses
    auto-detection).

    ``config.enabled_simulators`` is an allowlist: when non-empty, only the
    listed simulators are probed/exposed. Empty (default) = probe all.

    Args:
        config: Optional server config with simulator_exe / enabled override.
        diagnostics: Optional list to collect human-readable notes about
            misconfiguration / fallback for surfacing via ``server_status``.

    Returns:
        Dictionary mapping simulator name to class for all available simulators.
        Returns empty dict if no simulators are detected (server can still start).
    """
    if _detection_disabled():
        logger.info("Simulator detection disabled via LTSPICE_MCP_DISABLE_SIMULATOR_DETECTION")
        return {}

    # A valid explicit path takes control: when applied, skip auto-detection.
    applied = _apply_simulator_exe(config, diagnostics) if config is not None else False

    # Apply the ngspice compatibility-mode override (if configured) before any run.
    _apply_ngbehavior(config)
    hidden_desktop.configure(enabled=config is None or config.hidden_desktop)

    # Resolve the candidate set: empty allowlist = every supported simulator.
    names = _resolve_enabled_names(config, diagnostics)

    # On WSL, fill in LTspice from the Windows side — unless an explicit path
    # was already applied, or the user excluded ltspice from the allowlist.
    if not applied and "ltspice" in names:
        _autodetect_wsl_ltspice(diagnostics)

    available: dict[str, type] = {}

    for name in names:
        cls = SIMULATORS[name]
        try:
            if cls.is_available():
                logger.info(f"Detected simulator: {name}")
                available[name] = _launched_by_path(name, cls)
            else:
                logger.debug(f"Simulator not available: {name}")
        except Exception as e:
            # spicelib may raise on import if platform incompatible
            logger.debug(f"Error checking {name} availability: {e}")

    if not available:
        logger.warning("No simulators detected - server will start in degraded mode")
    else:
        logger.info(f"Total simulators detected: {len(available)}")

    return available


def _launched_by_path(family: str, cls: type) -> type:
    """``cls``, or a subclass bound to the file its bare command name finds on
    ``PATH``, so a run starts the simulator by its full path.

    spicelib keeps a simulator it found only on ``PATH`` (ngspice, Xyce) as the
    bare name (``docs/spicelib_bugs.md``, Bug 50). ngspice on Windows finds its
    ``spinit``, which loads its code models and sets ``filetype=ascii``,
    relative to the folder of the name it was started by, so a bare name
    makes that depend on the server's working folder. The file is the one
    ``executable_path`` names for the class, which is what a run records; a
    name ``PATH`` does not find leaves the class as spicelib holds it.
    LTspice and QSPICE are always held by an absolute path.
    """
    from ltspice_mcp.lib.simulator_build import executable_path

    command = getattr(cls, "spice_exe", None) or []
    if not command or Path(str(command[-1])).is_absolute():
        return cls
    found = executable_path(cls)
    if found is None or not Path(found).is_absolute():
        return cls
    return bind_named_executable(cls, family, Path(found))


def install_hint() -> str:
    """Platform-appropriate one-liner for getting a simulator onto this host.

    Backs the no-simulator startup instructions and the run-time "no simulator"
    error so a host with neither LTspice nor ngspice (a cloud sandbox, a fresh
    CI runner) gives the agent a concrete next step instead of a dead end.
    """
    # Every platform ends with the same clause: pointing the config at an
    # executable is the one route that exists everywhere, and the key it names
    # is what an agent needs to act on the message.
    configure = f"or set {SIM_PATH_ENV} ({SIM_SECTION}.{SIM_PATH_KEY} in ltspice-mcp.toml) to a "
    if is_wsl():
        return (
            "install ngspice (`sudo apt-get install -y ngspice`), "
            + configure
            + "Windows LTspice.exe path"
        )
    system = platform.system()
    if system == "Darwin":
        install = "install ngspice (`brew install ngspice`) or LTspice"
    elif system == "Windows":
        install = "install LTspice or ngspice and add it to PATH"
    else:
        install = "install ngspice (`sudo apt-get install -y ngspice`)"
    return f"{install}, {configure}simulator executable"


def platform_key() -> str:
    """The host this server runs on, as the capability table names hosts:
    ``windows``, ``wsl``, ``linux`` or ``darwin`` (``families.HOSTS``)."""
    if is_wsl():
        return "wsl"
    return {"Windows": "windows", "Darwin": "darwin"}.get(platform.system(), "linux")


# Realistic executable locations per simulator and platform, shown as the
# example value beside the config key that takes them. WSL reaches Windows
# binaries through /mnt/c — the LTspice example is the path this project's
# own development box uses. QSPICE has a Windows entry only: elsewhere it
# cannot run (``family_refusal``), so no path is suggested. The Windows Xyce
# path is the install location spicelib's own detection looks in.
_SIMULATOR_EXE_EXAMPLES: dict[str, dict[str, str]] = {
    "ltspice": {
        "wsl": "/mnt/c/Program Files/ADI/LTspice/LTspice.exe",
        "windows": "C:\\Program Files\\ADI\\LTspice\\LTspice.exe",
        "darwin": "/Applications/LTspice.app/Contents/MacOS/LTspice",
        "linux": "~/.wine/drive_c/Program Files/ADI/LTspice/LTspice.exe",
    },
    "ngspice": {
        "wsl": "/usr/bin/ngspice",
        "linux": "/usr/bin/ngspice",
        "darwin": "/opt/homebrew/bin/ngspice",
        "windows": "C:\\Spice64\\bin\\ngspice_con.exe",
    },
    "qspice": {
        "windows": "C:\\Program Files\\QSPICE\\QSPICE64.exe",
    },
    "xyce": {
        "linux": "/usr/local/bin/Xyce",
        "wsl": "/usr/local/bin/Xyce",
        "darwin": "/usr/local/bin/Xyce",
        "windows": "C:\\Program Files\\Xyce 7.9 NORAD\\bin\\xyce.exe",
    },
}


def simulator_remediation(name: str, config: ServerConfig) -> dict[str, object]:
    """How to make one undetected simulator available, as facts.

    Composed from the SAME constants the config loader reads
    (``SIM_SECTION``/``SIM_PATH_KEY``/``SIM_PATH_ENV`` — see config.py), so the
    key this tells a caller to set is the key the loader honors. When a
    non-empty allowlist is the reason the simulator is off, that is the first
    fact — pointing at an install would send the caller past the actual cause.
    """
    enabled = _resolve_enabled_names(config)
    excluded = name not in enabled
    key = f"{SIM_SECTION}.{SIM_PATH_KEY}"
    restart = "then restart this MCP server — detection runs at startup."
    refusal = family_refusal(name)
    if refusal is not None:
        # Installing it would not help: a run on it would still be refused, so
        # the platform is the fact to state, not a path to set.
        action = f"{refusal} Installing it on this host would not make it runnable."
    elif excluded:
        action = (
            f"'{name}' is excluded by {SIM_SECTION}.{SIM_ENABLED_KEY} = "
            f"{config.enabled_simulators} in {config.config_path}; add it there "
            f"(or clear the list), {restart}"
        )
    else:
        action = (
            f"Install {name}, or set {key} in {config.config_path} "
            f"(env {SIM_PATH_ENV}) to its executable; {restart}"
        )
    remediation: dict[str, object] = {
        "config_file": str(config.config_path),
        "config_key": key,
        "env_var": SIM_PATH_ENV,
        "excluded_by_allowlist": excluded,
        "action": action,
    }
    example = _SIMULATOR_EXE_EXAMPLES.get(name, {}).get(platform_key())
    if example is not None:
        remediation["example_value"] = example
    return remediation


def no_simulator_message(short: bool = False) -> str:
    """Actionable 'no simulator detected' text shared by instructions and errors.

    Detection runs once at startup, so a simulator installed into a running
    sandbox is not picked up until the server is restarted — say so, or the
    agent installs ngspice and then loops on the same error.

    ``short`` is the compact form for the consolidated profile's instructions,
    which must fit a client-side truncation budget with the guide body intact.
    """
    if short:
        return (
            f"No SPICE simulator detected — {install_hint()}, then restart this "
            "MCP server (it detects at startup). Authoring and .asc editing "
            "still work."
        )
    return (
        f"No SPICE simulator detected. To run simulations, {install_hint()}, then "
        "restart (reconnect) this MCP server so it re-detects — detection happens "
        "at startup, so a just-installed simulator is invisible until then. If you "
        "cannot install one, tell the user. Netlist authoring/validation and .asc "
        "editing work without a simulator."
    )


def _resolve_enabled_names(
    config: ServerConfig | None,
    diagnostics: list[str] | None = None,
) -> list[str]:
    """Resolve which simulator names to probe from ``config.enabled_simulators``.

    Empty / unset allowlist → all supported simulators (preserving registry
    order). Unknown names are dropped with a diagnostic. If a non-empty
    allowlist contains no recognised names, returns an empty list (the user's
    explicit — if mistaken — intent; the diagnostics explain the degraded mode).
    """
    enabled = list(config.enabled_simulators) if config and config.enabled_simulators else []
    if not enabled:
        return list(SIMULATORS)

    names: list[str] = []
    for raw in enabled:
        name = raw.strip().lower()
        if name in SIMULATORS:
            if name not in names:
                names.append(name)
        else:
            msg = (
                f"Unknown simulator '{raw}' in [{SIM_SECTION}] {SIM_ENABLED_KEY} "
                f"(valid: {list(SIMULATORS)}); ignoring."
            )
            logger.warning(msg)
            if diagnostics is not None:
                diagnostics.append(msg)
    return names


def _default_names_a_selector(
    selector: str,
    family: str,
    fallback_name: str,
    fallback: type,
    available: Mapping[str, type],
    named: Mapping[str, type],
) -> str:
    """The startup note for a ``[simulator] default`` that names a build
    (``family:name``): default takes a family, what a request without
    ``execution.simulator`` runs instead, and how to pin a build."""
    from ltspice_mcp.lib.simulator_build import executable_path

    setting = f"[{SIM_SECTION}] default (LTSPICE_MCP_SIMULATOR) is '{selector}'"
    families = ", ".join(available)
    path_setting = f"[{SIM_SECTION}] {SIM_PATH_KEY} ({SIM_PATH_ENV})"
    bound = named.get(selector)
    if bound is None:
        return (
            f"{setting}, which names no executable this server bound (named: "
            f"{sorted(named)}; a skipped [{SIM_SECTION}.{SIM_EXECUTABLES_KEY}] entry has "
            f"its own startup note). default takes a simulator family ({families}); a "
            f"request without execution.simulator runs '{fallback_name}'. To make a build "
            f"the default, set {path_setting} to its executable."
        )
    runs = f"'{fallback_name}' ({executable_path(fallback)})"
    pin = f"set {path_setting} to {executable_path(bound)}"
    if family == "ltspice":
        pin = (
            "To make it the build every request uses, and the LTspice that exports "
            f"sheets for edit_schematic and verify_circuit, {pin} and default to "
            f"'{family}'; to keep the other build selectable, name it in "
            f"[{SIM_SECTION}.{SIM_EXECUTABLES_KEY}]."
        )
    else:
        pin = f"To make it the build every request uses, {pin}."
    return (
        f"{setting}, a named executable; default takes a simulator family ({families}), "
        f"so a request without execution.simulator runs {runs}. "
        f"execution.simulator='{selector}' runs that build per request. {pin}"
    )


def select_default_simulator(
    available: dict[str, type],
    config: ServerConfig,
    diagnostics: list[str] | None = None,
    *,
    named: Mapping[str, type] | None = None,
) -> type | None:
    """Select the default simulator based on config and availability.

    Selection logic:
    1. If config.simulator is set and available, use it
    2. If config.simulator is a selector (``family:name``), use its family
       when detected, else fall back, and say how to pin a build
    3. If config.simulator is set but NOT available, log warning and fall back
    4. If no config preference, prefer LTSpice if available
    5. Otherwise use first available simulator
    6. If no simulators available, return None

    ``[simulator] default`` takes a family only: a request that names no
    simulator runs a family's own executable, which ``[simulator] path`` sets.

    Args:
        available: Dictionary of available simulators from detect_simulators()
        config: Server configuration with simulator preference
        diagnostics: Optional list to collect a human-readable note when the
            requested simulator is unavailable and a fallback is chosen.
        named: The named executables ``detect_named_simulators`` bound, by
            selector, which the note for a selector names.

    Returns:
        Simulator class to use as default, or None if no simulators available
    """
    if not available:
        logger.warning("No simulators available - operations requiring simulation will fail")
        return None

    # Check user preference (case-insensitive, whitespace tolerant)
    if config.simulator:
        preferred = config.simulator.strip().lower()
        if preferred in available:
            logger.info(f"Using configured simulator: {preferred}")
            return available[preferred]
        # A build named there (``family:name``) leaves the default on its family.
        family = default_family(config) if ":" in preferred else None
        # Requested simulator missing — pick a fallback and record WHY, so the
        # user isn't silently handed results from a simulator they didn't ask
        # for. A selector falls back to its own family.
        fallback_name = (
            family
            if family in available
            else ("ltspice" if "ltspice" in available else next(iter(available)))
        )
        fallback = available[fallback_name]
        if family is not None:
            msg = _default_names_a_selector(
                preferred, family, fallback_name, fallback, available, named or {}
            )
        else:
            msg = (
                f"Requested simulator '{config.simulator}' is not available "
                f"(detected: {list(available.keys())}). Using '{fallback_name}' instead. "
                f"Results will come from {fallback_name}, not {config.simulator}. "
                f"To use '{config.simulator}', {install_hint()}, then restart; "
                "if it is installed, check it isn't excluded by [simulator] enabled."
            )
        logger.warning(msg)
        if diagnostics is not None:
            diagnostics.append(msg)
        return fallback

    # Prefer LTSpice if available (default when multiple simulators detected)
    if "ltspice" in available:
        logger.info("Defaulting to LTSpice (multiple simulators detected)")
        return available["ltspice"]

    # Use first available
    default_name = next(iter(available))
    logger.info(f"Using first available simulator: {default_name}")
    return available[default_name]
