"""Encoding detection for SPICE library / netlist files.

LTspice's bundled ``lib/cmp/standard.{mos,bjt,...}`` files are UTF-16 LE
— sometimes with a BOM, sometimes without. Earlier versions of this
codebase assumed UTF-8 (Python's default for ``Path.read_text``) and
silently produced empty parses for those files. The detection here is
shared by ``library_parser`` and ``spice_lex.cards_from_path``.

Resolution order:

1. BOM sniff (UTF-32 LE/BE, UTF-16 LE/BE, UTF-8 with BOM).
2. Heuristic null-byte scan for UTF-16 LE/BE without BOM (the
   LTspice 26+ ``standard.bjt`` / ``standard.mos`` shape).
3. UTF-8 strict — if the bytes are clean UTF-8 (including pure ASCII),
   decode as-is. This branch is the common case for hand-edited
   netlists.
4. Windows-1252 for anything else. Windows-edited LTspice files often
   carry a single non-ASCII character (degree sign, mu, en-dash) in a
   comment without any BOM, and a deck saved in a double-byte code page
   (Japanese, Chinese) is 8-bit text too. Every byte has a character
   here, so this step never fails and the text encodes back to the bytes
   it came from.

Nothing in an 8-bit file is replaced. A rewritten copy of a deck must keep
every byte the rewrite did not touch: LTspice reads those bytes one at a
time, so a comment or an include path in a code page this module cannot
name is still exactly what the simulator was given.
"""

from __future__ import annotations

import codecs
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from ltspice_mcp.lib.redirect import same_location

if TYPE_CHECKING:
    from _typeshed import ReadableBuffer

# Order matters: UTF-32 BOMs start with the same two bytes as UTF-16,
# so check the longer ones first.
_BOM_ENCODINGS: tuple[tuple[bytes, str], ...] = (
    (codecs.BOM_UTF32_LE, "utf-32-le"),
    (codecs.BOM_UTF32_BE, "utf-32-be"),
    (codecs.BOM_UTF16_LE, "utf-16-le"),
    (codecs.BOM_UTF16_BE, "utf-16-be"),
    (codecs.BOM_UTF8, "utf-8-sig"),
)


def leading_byte_order_mark(data: bytes) -> str | None:
    """The codec named by the byte order mark ``data`` starts with, or None."""
    return next((encoding for bom, encoding in _BOM_ENCODINGS if data.startswith(bom)), None)


#: The byte order marks neither LTspice 26 nor LTspice XVII reads a sheet
#: behind, by the codec each names, with the name a message gives it
#: (``export/micro_utf8_bom`` and ``export/micro_utf16le_bom`` in the recordings).
_MARKS_LTSPICE_REFUSES = {"utf-8-sig": "UTF-8", "utf-16-le": "UTF-16 LE"}


def refused_sheet_mark(data: bytes) -> str | None:
    """The name of the mark ``data`` starts with, if LTspice refuses a sheet behind it."""
    return _MARKS_LTSPICE_REFUSES.get(leading_byte_order_mark(data) or "")


def refused_sheet_mark_note(name: str) -> str:
    """What a refusal or a finding says of a sheet that starts with the mark ``name``."""
    return (
        f"starts with a {name} byte order mark; neither LTspice 26 nor LTspice XVII reads "
        'a sheet that does (26 exports nothing from it, XVII stops on "Unknown schematic '
        'syntax"). Save it without the mark.'
    )


def detect_utf16_endianness(probe: bytes) -> str | None:
    """Return ``"utf-16-le"`` / ``"utf-16-be"`` if every other byte is null.

    ASCII text in UTF-16 LE produces a null byte at every odd position;
    UTF-16 BE puts the null at every even position. Counting nulls in a
    small head-of-file probe disambiguates ASCII-in-UTF-16 from real
    binary (which has mixed null distributions).
    """
    if len(probe) < 4 or len(probe) % 2:
        probe = probe[: (len(probe) // 2) * 2]
        if not probe:
            return None
    odd_nulls = sum(1 for i in range(1, len(probe), 2) if probe[i] == 0)
    even_nulls = sum(1 for i in range(0, len(probe), 2) if probe[i] == 0)
    half = len(probe) // 2
    if odd_nulls > 0.8 * half and even_nulls < 0.2 * half:
        return "utf-16-le"
    if even_nulls > 0.8 * half and odd_nulls < 0.2 * half:
        return "utf-16-be"
    return None


#: The five bytes cp1252 gives no character. Windows reads each as the control
#: character of the same number, and so do LTspice 26 and LTspice XVII
#: (``deck/bytes_in_node_names`` in the recordings).
_CP1252_UNDEFINED = (0x81, 0x8D, 0x8F, 0x90, 0x9D)

#: cp1252 with those five filled in: a character for every byte, and a byte
#: for each of those characters, so text decoded with it encodes back exactly.
_WINDOWS_1252 = "".join(
    chr(byte) if byte in _CP1252_UNDEFINED else bytes([byte]).decode("cp1252")
    for byte in range(256)
)
_WINDOWS_1252_BYTES = codecs.charmap_build(_WINDOWS_1252)
_WINDOWS_1252_CHARS = {byte: ord(char) for byte, char in enumerate(_WINDOWS_1252)}
#: The same table as the characters that differ from Latin-1, which is how a
#: byte string is turned into text without a codec of its own.
_WINDOWS_1252_OVER_LATIN_1 = {
    byte: char for byte, char in enumerate(_WINDOWS_1252) if char != chr(byte)
}


#: The name the table above is registered under as a Python codec, so a reader
#: that opens a file by codec name (spicelib's schematic editor) reads and
#: writes 8-bit text byte for byte as the decoders here do. The standard
#: ``cp1252`` codec refuses the five undefined bytes.
WHOLE_BYTE_CP1252 = "ltspice_mcp_cp1252"


def _whole_byte_cp1252(name: str) -> codecs.CodecInfo | None:
    if name != WHOLE_BYTE_CP1252:
        return None

    def encode(text: str, errors: str = "strict") -> tuple[bytes, int]:
        return codecs.charmap_encode(text, errors, _WINDOWS_1252_BYTES)

    def decode(data: ReadableBuffer, errors: str = "strict") -> tuple[str, int]:
        return codecs.charmap_decode(data, errors, _WINDOWS_1252_CHARS)

    class IncrementalEncoder(codecs.IncrementalEncoder):
        def encode(self, input: str, final: bool = False) -> bytes:
            return encode(input, self.errors)[0]

    class IncrementalDecoder(codecs.IncrementalDecoder):
        def decode(self, input: ReadableBuffer, final: bool = False) -> str:
            return decode(input, self.errors)[0]

    class StreamWriter(codecs.StreamWriter):
        def encode(self, input: str, errors: str = "strict") -> tuple[bytes, int]:
            return encode(input, errors)

    class StreamReader(codecs.StreamReader):
        def decode(self, input: ReadableBuffer, errors: str = "strict") -> tuple[str, int]:
            return decode(input, errors)

    return codecs.CodecInfo(
        name=WHOLE_BYTE_CP1252,
        encode=encode,
        decode=decode,
        incrementalencoder=IncrementalEncoder,
        incrementaldecoder=IncrementalDecoder,
        streamwriter=StreamWriter,
        streamreader=StreamReader,
    )


codecs.register(_whole_byte_cp1252)


_LATIN_1_OVER_WINDOWS_1252 = {ord(char): byte for byte, char in _WINDOWS_1252_OVER_LATIN_1.items()}


def latin1_reading(text: str) -> str:
    """``text`` decoded from an 8-bit file, as LTspice reads the same bytes.

    Both recorded builds read an 8-bit deck as Latin-1: every byte from 0x80
    to 0x9F is the control character of the same number, where the table this
    module decodes with shows cp1252's character (``€``, curly quotes,
    dashes). Every other character is the same either way.
    """
    return text.translate(_LATIN_1_OVER_WINDOWS_1252)


def _decode(raw: bytes, errors: str) -> tuple[str, str]:
    for bom, encoding in _BOM_ENCODINGS:
        if raw.startswith(bom):
            return raw[len(bom) :].decode(encoding, errors=errors), encoding
    encoding = detect_utf16_endianness(raw[:256])
    if encoding is not None:
        return raw.decode(encoding, errors=errors), encoding
    # UTF-8 strict for clean ASCII and well-formed UTF-8 (no replacement).
    try:
        return raw.decode("utf-8"), "utf-8"
    except UnicodeDecodeError:
        pass
    # Anything else is 8-bit text. The degree signs, mus and en-dashes that
    # Windows-edited LTspice files put in comments read as themselves, and
    # text in a code page this cannot name (cp932, cp936) keeps its bytes.
    return decode_windows_1252(raw), "cp1252"


def decode_windows_1252(raw: bytes) -> str:
    """Every byte as Windows-1252 reads it, the five it leaves undefined as the
    control character of the same number.

    This is how LTspice reads an 8-bit sheet or deck whatever its bytes were
    written as, so it is also the reading to compare with what LTspice shows:
    a micro sign stored as UTF-8 is two characters there.
    """
    return raw.decode("latin-1").translate(_WINDOWS_1252_OVER_LATIN_1)


def decode_spice_bytes_with_encoding(raw: bytes) -> tuple[str, str]:
    """Decode a SPICE-text byte string and name the codec that decoded it.

    The name matters where a character's meaning depends on the reader: a
    micro sign stored as UTF-8 is two characters to a cp1252 reader. An 8-bit
    file is named ``cp1252`` whatever code page it was written in, and
    ``encode_spice_text`` gives its bytes back. Only a UTF-16 or UTF-32 file
    can lose anything, where it is malformed.
    """
    return _decode(raw, "replace")


def decode_spice_bytes_strictly(raw: bytes) -> tuple[str, str]:
    """``decode_spice_bytes_with_encoding`` that refuses instead of replacing.

    Raises ``UnicodeError`` for a UTF-16 or UTF-32 file that is malformed. No
    8-bit file is refused: every byte of one has a character.
    """
    return _decode(raw, "strict")


def eight_bit_codec(raw: bytes, otherwise: str) -> str:
    """``WHOLE_BYTE_CP1252`` where a deck holding ``raw`` reads as 8-bit text
    (``decode_spice_bytes_with_encoding`` names ``cp1252``), else ``otherwise``.

    A reader that opens text by codec name, such as a results file's header
    (``raw_header``, ``raw_parser``), asks this so it reads the bytes as a
    deck of the same bytes reads them.
    """
    _, codec = decode_spice_bytes_with_encoding(raw)
    return WHOLE_BYTE_CP1252 if codec == "cp1252" else otherwise


def sheet_codec(raw: bytes) -> str | None:
    """The codec a reader that opens a sheet by codec name opens ``raw`` with,
    so it reads the text ``decode_spice_bytes_strictly`` does; None where the
    schematic editor does not read the sheet.

    A UTF-16 sheet behind a mark is opened as ``utf-16``, which reads past the
    mark, and an 8-bit sheet with the whole-byte table (``WHOLE_BYTE_CP1252``).
    The editor reads no sheet behind a UTF-8 or UTF-32 mark, which neither
    LTspice build reads either, and none whose text does not start with its
    ``Version`` line.
    """
    try:
        text, encoding = decode_spice_bytes_strictly(raw)
    except UnicodeError:
        return None
    if not text[:8].upper().startswith("VERSION "):
        return None
    if encoding == "cp1252":
        return WHOLE_BYTE_CP1252
    if encoding in ("utf-16-le", "utf-16-be") and bom_of(raw):
        return "utf-16"
    if encoding in ("utf-8-sig", "utf-32-le", "utf-32-be"):
        return None
    return encoding


#: What a circuit file read by a call is to the deck or sheet it answers for:
#: the sheet, the deck, or a file the deck includes. Each names itself in the
#: statement of an 8-bit reading, in this order.
CircuitPart = Literal["sheet", "deck", "include"]
#: The text an 8-bit reading is stated of: a part of the circuit, or the names
#: a results file's header gives (``result_observations.eight_bit_names_observation``).
ReadText = Literal["sheet", "deck", "include", "results file's header"]
_PART_PHRASES: dict[str, str] = {
    "sheet": "the sheet",
    "deck": "the deck",
    "include": "a file the deck includes",
    "results file's header": "the results file's header",
}

#: The parts of the circuit the current tool call read as 8-bit text with
#: bytes above 0x7F, by the path each was read from (None for bytes with no
#: file); None outside a call that records them (``recording_eight_bit_reads``).
_EIGHT_BIT_READS: ContextVar[dict[str | None, set[str]] | None] = ContextVar(
    "_EIGHT_BIT_READS", default=None
)


def eight_bit_reading_note(raw: bytes | str, codec: str, *, of: ReadText = "sheet") -> str | None:
    """What a reply says of text read as 8-bit with bytes above 0x7F, or None.

    The one test of such a reading. ``raw`` is the bytes read, or the text
    they were decoded to, which holds a character outside ASCII where they
    held a byte above 0x7F. ``codec`` is the name the decoder gave
    (``cp1252``) or the one the schematic editor opens a sheet with
    (``WHOLE_BYTE_CP1252``). Such a file names no code page, and these bytes
    read as Windows-1252 here. Where they were written in another code page,
    the characters shown are not the ones written, though an edit of a sheet
    keeps their bytes. ``of`` names the text read: a part of the circuit
    (``CircuitPart``) or a results file's header.
    """
    if codec not in (WHOLE_BYTE_CP1252, "cp1252") or raw.isascii():
        return None
    return _eight_bit_statement({of})


def _eight_bit_statement(parts: set[str]) -> str:
    """The one statement of an 8-bit reading of ``parts``."""
    if parts == {"sheet"}:
        return (
            "The sheet is 8-bit text with bytes above 0x7F and names no code page; "
            "they are shown as Windows-1252 reads them. Text written in another code "
            "page (Japanese, Chinese) reads differently here, and an edit keeps its bytes."
        )
    subject, one = _subject(parts)
    return (
        f"{subject} {'is' if one else 'are'} 8-bit text with bytes "
        f"above 0x7F and {'names' if one else 'name'} no code page; they are shown as "
        "Windows-1252 reads them. Text written in another code page (Japanese, Chinese) "
        "reads differently here."
    )


def _subject(parts: set[str]) -> tuple[str, bool]:
    """``parts`` named as the subject of a sentence, and whether it is one."""
    phrases = [phrase for part, phrase in _PART_PHRASES.items() if part in parts]
    subject = phrases[0] if len(phrases) == 1 else f"{', '.join(phrases[:-1])} and {phrases[-1]}"
    return f"{subject[0].upper()}{subject[1:]}", len(phrases) == 1


#: The decks the current call exported from a sheet (:func:`exported_from_sheet`).
_SHEET_EXPORTS: ContextVar[list[Path] | None] = ContextVar("_SHEET_EXPORTS", default=None)


@contextmanager
def recording_eight_bit_reads() -> Iterator[bool]:
    """Record, for the reply of the call inside, each circuit file it reads as
    8-bit text with bytes above 0x7F (:func:`note_reading`).

    Yields True where this opened the record, False inside a record already
    open: the call that opened it states the reading, once.
    """
    if _EIGHT_BIT_READS.get() is not None:
        yield False
        return
    token = _EIGHT_BIT_READS.set({})
    exports = _SHEET_EXPORTS.set([])
    try:
        yield True
    finally:
        _SHEET_EXPORTS.reset(exports)
        _EIGHT_BIT_READS.reset(token)


#: The 8-bit reads of some work, by file (None for text read from no file):
#: the parts of the circuit each held (:func:`note_reading`).
EightBitReads = dict[str | None, set[str]]


@contextmanager
def keeping_reads() -> Iterator[EightBitReads]:
    """Record apart the 8-bit reads of the work inside, and yield them, so
    what keeps that work's result (a memo of a file read once per call) can
    record them again where the result is used (:func:`note_reads`). On exit
    they join the record they were made inside."""
    outer = _EIGHT_BIT_READS.get()
    mine: EightBitReads = {}
    token = _EIGHT_BIT_READS.set(mine)
    try:
        yield mine
    finally:
        _EIGHT_BIT_READS.reset(token)
        if outer is not None:
            note_reads(mine, into=outer)


def note_reads(reads: EightBitReads, *, into: EightBitReads | None = None) -> None:
    """Record ``reads`` (:func:`keeping_reads`) in ``into``, or in the record
    of the current call or part of it."""
    record = _EIGHT_BIT_READS.get() if into is None else into
    if record is not None:
        for path, parts in reads.items():
            record.setdefault(path, set()).update(parts)


@contextmanager
def recording_reads_apart() -> Iterator[Callable[[], str | None]]:
    """Record apart the 8-bit reads of one part of a call, such as one query
    of a batch, inside the call's own record.

    Yields a function returning the statement of this part's reads, or None.
    Inside, a refusal (:func:`unmatched_name_note`) sees this part's reads.
    On exit the part's reads join the call's record, which states them once.
    """
    with keeping_reads() as mine:
        yield lambda: _eight_bit_statement(set().union(*mine.values())) if mine else None


def exported_from_sheet(path: str | Path) -> None:
    """Note that the deck at ``path`` is a sheet the current call exported or
    copied as a deck: a read of it is stated as a read of the sheet, since
    its text is the sheet's. Called by each writer of such a deck."""
    exports = _SHEET_EXPORTS.get()
    if exports is not None:
        exports.append(Path(path).absolute())


def note_reading(
    raw: bytes, codec: str, part: CircuitPart, path: str | Path | None = None
) -> str | None:
    """:func:`eight_bit_reading_note` of a circuit file, recorded for the
    reply of the call reading it (:func:`recording_eight_bit_reads`)."""
    note = eight_bit_reading_note(raw, codec, of=part)
    reads = _EIGHT_BIT_READS.get()
    if note is not None and reads is not None:
        # Only the deck: a model file staged beside an export is not the sheet.
        if part == "deck" and path is not None and _is_sheet_export(Path(path).absolute()):
            part = "sheet"
        reads.setdefault(None if path is None else str(path), set()).add(part)
    return note


def _is_sheet_export(path: Path) -> bool:
    return any(same_location(path, export) for export in _SHEET_EXPORTS.get() or ())


def eight_bit_statement() -> str | None:
    """The statement of every 8-bit reading the current call recorded, or None."""
    reads = _EIGHT_BIT_READS.get()
    if not reads:
        return None
    return _eight_bit_statement(set().union(*reads.values()))


#: The code of the observation that states an 8-bit reading.
_READ_AS_WINDOWS_1252 = "read_as_windows_1252"


def reading_observation(statement: str) -> dict[str, str]:
    """The observation that states an 8-bit reading (``statement``, from
    :func:`eight_bit_statement`), as every reply that carries one states it."""
    return {"code": _READ_AS_WINDOWS_1252, "kind": "provenance", "detail": statement}


def is_reading_observation(note: object) -> bool:
    """Whether ``note`` is the observation of an 8-bit reading."""
    return isinstance(note, Mapping) and note.get("code") == _READ_AS_WINDOWS_1252


def job_reading_observations() -> list[dict[str, str]]:
    """What a job submitted by the current call records of how the call read
    its circuit files: the reading observation, or nothing.

    Recorded on the job when it is made, so every later delivery of it (a
    status, a wait, a replay, a resume) states the reading the job's names
    were read in, without reading the files again: they may have changed.
    """
    statement = eight_bit_statement()
    return [] if statement is None else [reading_observation(statement)]


def unmatched_name_note(
    asked: str | Iterable[str],
    files: Iterable[str | Path] = (),
    *,
    texts: Iterable[tuple[ReadText, str, str]] = (),
) -> str | None:
    """What a refusal of a name the caller asked for (``asked``, one or
    several) that the text searched does not hold adds, or None.

    The text searched is ``files``, each a circuit file the current call read
    (:func:`note_reading`), and ``texts``, each text read without a record of
    its file as (what it is, the text, the codec it was read with). Where one
    of them was read as 8-bit text with bytes above 0x7F (Windows-1252), and
    an asked name holds a character outside ASCII, the name may be in it,
    written in another code page and read as other characters: the refusal
    says so after its own text. An ASCII name reads the same in every code page, so
    its refusal is the one an ASCII file gives, word for word.

    Every refusal of a name looked up in such text asks this function, so
    none tests the condition or words the sentence itself.
    """
    names = [asked] if isinstance(asked, str) else list(asked)
    if all(name.isascii() for name in names):
        return None
    reads = _EIGHT_BIT_READS.get() or {}
    parts: set[str] = set()
    for file in files:
        for path, read in reads.items():
            if path is not None and same_location(Path(path).absolute(), Path(file).absolute()):
                parts |= read
    for part, text, codec in texts:
        if eight_bit_reading_note(text, codec, of=part) is not None:
            parts.add(part)
    if not parts:
        return None
    subject, one = _subject(parts)
    return (
        f"{subject} {'is' if one else 'are'} read as Windows-1252 text, so a name "
        "written in another code page is spelled otherwise here."
    )


def decode_circuit_bytes(
    raw: bytes, part: CircuitPart, path: str | Path | None = None
) -> tuple[str, str]:
    """:func:`decode_spice_bytes_with_encoding` of a sheet, deck or included
    file whose text a reply may show, with its reading noted (:func:`note_reading`)."""
    text, encoding = decode_spice_bytes_with_encoding(raw)
    note_reading(raw, encoding, part, path)
    return text, encoding


def read_circuit_text(path: Path, part: CircuitPart = "deck") -> tuple[str, str]:
    """:func:`decode_circuit_bytes` of the file at ``path``."""
    return decode_circuit_bytes(path.read_bytes(), part, path)


#: The codecs a rewritten deck keeps. Each is ASCII-compatible, so every
#: directive keeps its bytes and the byte-level edits made to a deck at run time
#: (``runner_base``'s injected ``.options``/``write`` lines) still land.
_KEPT_CODECS = frozenset({"utf-8", "utf-8-sig", "cp1252"})


def rewrite_codec(encoding: str) -> str:
    """The codec a rewritten copy of a deck read as ``encoding`` is written in.

    ``encoding`` is the name ``decode_spice_bytes_with_encoding`` gave. The
    copy keeps it, so the characters a rewrite does not touch keep their
    bytes: a ``§`` in a cp1252 deck stays the one byte A7 LTspice XVII reads,
    rather than becoming the two UTF-8 bytes it reads as ``Â§``. A UTF-16 or
    UTF-32 deck is rewritten as UTF-8, which spells every character it held and
    is what every simulator here reads.
    """
    return encoding if encoding in _KEPT_CODECS else "utf-8"


def bom_of(raw: bytes) -> bytes:
    """The byte order mark ``raw`` starts with, or ``b""``.

    The decoders here drop the mark, so a caller that writes a file back as it
    was read keeps it from this.
    """
    return next((bom for bom, _ in _BOM_ENCODINGS if raw.startswith(bom)), b"")


def encode_spice_text_strictly(text: str, codec: str) -> bytes:
    """``text`` in ``codec``, a name a decoder here gave, without a byte order mark.

    Raises ``UnicodeEncodeError`` for a character the codec cannot spell.
    ``cp1252`` is the whole-byte table the decoder reads 8-bit files with, so
    text it decoded comes back as its bytes; ``utf-8-sig`` is written as UTF-8,
    the mark being the caller's to keep (``bom_of``).
    """
    if codec == "cp1252":
        return codecs.charmap_encode(text, "strict", _WINDOWS_1252_BYTES)[0]
    return text.encode("utf-8" if codec == "utf-8-sig" else codec)


def encode_spice_text(text: str, codec: str) -> bytes:
    """``text`` in ``codec`` (a ``rewrite_codec`` name), else as UTF-8.

    UTF-8 is the fallback for text the codec cannot spell, such as a rewritten
    include path naming a character outside cp1252: it is the encoding LTspice
    24 and later write and read. ``cp1252`` here is the whole-byte table the
    decoder reads 8-bit files with, so text it decoded comes back as its bytes.
    """
    try:
        if codec == "cp1252":
            return codecs.charmap_encode(text, "strict", _WINDOWS_1252_BYTES)[0]
        return text.encode(codec)
    except UnicodeEncodeError:
        return text.encode("utf-8")


def decode_spice_bytes(raw: bytes) -> str:
    """Decode a SPICE-text byte string with BOM sniffing + UTF-16 heuristic."""
    return decode_spice_bytes_with_encoding(raw)[0]


def read_spice_text(path: Path) -> str:
    """Read a SPICE library/netlist file and return its decoded text."""
    return decode_spice_bytes(path.read_bytes())


def read_spice_text_with_encoding(path: Path) -> tuple[str, str]:
    """``read_spice_text`` plus the name of the codec that decoded the file."""
    return decode_spice_bytes_with_encoding(path.read_bytes())
