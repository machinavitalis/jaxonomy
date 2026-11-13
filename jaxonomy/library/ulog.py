# SPDX-License-Identifier: MIT

"""Reader for PX4 ULog flight logs (``.ulg``), written from the published
"ULog File Format" specification, file format version 1 (the version byte
after the magic), with NumPy and :mod:`struct` only.

Messages read:
    the 16-byte header (magic ``ULog\\x01\\x12\\x35``, version, start time);
    ``B`` flag bits (compat bit ``DEFAULT_PARAMETERS``; incompat bit
    ``DATA_APPENDED``, whose appended segments are read from their offsets);
    ``F`` formats, with arrays, nested formats and ``_padding`` fields (never
    returned; a trailing top-level padding field is not logged by writers, so
    a data message may omit it); ``I`` info; ``M`` multi info (a continued
    value joins the previous one's list); ``P`` parameters (before the first
    subscription: initial values; after it: changes); ``Q`` parameter
    defaults; ``A``/``R`` subscriptions, with multi-instance ids; ``D`` data;
    ``L`` and ``C`` (tagged) logged strings; ``O`` dropouts.

Skipped:
    ``S`` sync messages (not used to resynchronise: a malformed message is an
    error instead), and any message type this reader does not know, by its
    size, as the specification's forward-compatibility rule asks; their
    counts are in :attr:`ULogDataset.unknown_message_types`.

Refused with :class:`ULogError`:
    a bad magic number; a header or message cut short (unless
    ``allow_truncated=True``); a set ``incompat_flags`` bit other than
    ``DATA_APPENDED``, named by byte and bit; a data message whose size does
    not match its format or that has no subscription.

Time and units: every topic instance gets ``time_ns``, its ``timestamp``
field converted from the specification's microseconds to int64 nanoseconds.
All timestamps, the header's start time included, come from the logger's
one clock, so every topic and instance shares that time base. The format
states no other unit: ``timestamp`` is in microseconds and dropout durations
in milliseconds (returned here in nanoseconds). Field names carry no unit
the format defines and none is inferred from naming conventions; the user
states one per mapped signal (``units=`` next to ``signal_map=``).
"""

from __future__ import annotations

import os
import re
import warnings
from typing import Any, NamedTuple, Optional, Union

import numpy as np

from .tables import LookupTable1d

__all__ = [
    "ULogDataset",
    "ULogDropout",
    "ULogError",
    "ULogMessage",
    "ULogParameterChange",
    "ULogSignal",
    "ULogTopic",
    "read_ulog",
]

_MAGIC = b"ULog\x01\x12\x35"
_HEADER_SIZE = 16
_SPEC_VERSION = 1
_DATA_APPENDED = 0x01  # incompat_flags[0] bit 0
_MAX_TIMESTAMP_US = (2**63 - 1) // 1000

_BASE_TYPES = {
    "int8_t": "<i1",
    "uint8_t": "<u1",
    "int16_t": "<i2",
    "uint16_t": "<u2",
    "int32_t": "<i4",
    "uint32_t": "<u4",
    "int64_t": "<i8",
    "uint64_t": "<u8",
    "float": "<f4",
    "double": "<f8",
    "bool": "<u1",
    "char": "S1",
}
_TYPE_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)(?:\[(\d+)\])?$")

# Logged-string levels are the ASCII digits '0'..'7', as in the Linux kernel.
_LOG_LEVELS = (
    "EMERGENCY", "ALERT", "CRITICAL", "ERROR", "WARNING", "NOTICE", "INFO", "DEBUG",
)
_MSG_NAMES = {
    "B": "flag bits", "F": "format", "I": "info", "M": "multi info",
    "P": "parameter", "Q": "parameter default", "A": "add logged",
    "R": "remove logged", "D": "data", "L": "logging", "C": "tagged logging",
    "S": "sync", "O": "dropout",
}
_DATA_SECTION_TYPES = frozenset("ARDLCOS")
_DEFAULT_TYPE_BITS = ((0x01, "system"), (0x02, "current_setup"))


class ULogError(ValueError):
    """A ULog file this reader cannot read as the specification defines it."""


class ULogMessage(NamedTuple):
    """A logged string (``L``, or ``C`` with a ``tag``)."""

    time_ns: int
    level: Optional[int]
    level_name: str
    text: str
    tag: Optional[int]


class ULogDropout(NamedTuple):
    """Messages lost by the logger. ``time_ns`` is the timestamp of the last
    data message before it (the header's start time if there is none)."""

    time_ns: int
    duration_ns: int


class ULogParameterChange(NamedTuple):
    """A parameter set while logging, stamped like :class:`ULogDropout`."""

    time_ns: int
    name: str
    value: Any


class ULogSignal(NamedTuple):
    """One mapped model signal: its samples and where they come from.

    ``unit`` is the unit the format states for the field (``"us"`` for a
    ``timestamp``), else the :class:`~jaxonomy.framework.units.Unit` stated
    with the signal map, else ``None``.
    """

    time_ns: np.ndarray
    values: np.ndarray
    topic: str
    field: str
    instance: int
    unit: Optional[Any]


class ULogTopic:
    """The samples of one instance of one logged topic.

    ``fields`` maps flattened field names to arrays: an array element is
    ``name[i]``, a nested field ``outer.inner`` (``outer[i].inner`` in a
    nested array), a ``char[n]`` field one string per sample. ``time_ns`` is
    the ``timestamp`` field in int64 nanoseconds. ``units`` lists only the
    units the format states, i.e. ``{"timestamp": "us"}``.
    """

    def __init__(self, name, instance, time_ns, fields):
        self.name = name
        self.instance = instance
        self.time_ns = time_ns
        self.fields = fields
        self.units = {"timestamp": "us"}

    @property
    def field_names(self) -> list[str]:
        return list(self.fields)

    def __len__(self):
        return int(self.time_ns.shape[0])

    def __getitem__(self, field):
        if field in self.fields:
            return self.fields[field]
        # A whole array field, one column per element.
        cols = []
        while f"{field}[{len(cols)}]" in self.fields:
            cols.append(self.fields[f"{field}[{len(cols)}]"])
        if cols:
            return np.stack(cols, axis=-1)
        raise KeyError(
            f"topic {self.name!r} (instance {self.instance}) has no field "
            f"{field!r}; its fields are {self.field_names}"
        )

    def __repr__(self):
        return (
            f"ULogTopic({self.name!r}, instance={self.instance}, "
            f"samples={len(self)}, fields={self.field_names})"
        )


class ULogDataset:
    """What :func:`read_ulog` returns.

    Attributes:
        version: the header's file format version.
        start_time_ns: the header's start of logging, in int64 nanoseconds.
        time_base: ``"ns"``: every ``time_ns`` here is an int64 count of
            nanoseconds on the logger's clock.
        topics: ``{(name, instance): ULogTopic}``; see :meth:`topic`.
        units: ``{"<topic>.timestamp": "us"}`` for every topic, plus each
            mapped signal whose field has a unit the format states, or that
            was stated with the signal map (a
            :class:`~jaxonomy.framework.units.Unit`, as in
            ``SimulationResults.units``).
        info: ``I`` messages by key (``char[n]`` as ``str``, numbers as
            Python scalars, arrays as NumPy arrays, other types as bytes).
        info_multiple: ``M`` messages by key, a list of values per message
            that is not a continuation.
        parameters: initial parameter values (``P`` messages before the first
            subscription).
        parameter_defaults: ``{name: {"system": v, "current_setup": v}}``,
            with only the defaults the log gives.
        changed_parameters: :class:`ULogParameterChange` records.
        messages: :class:`ULogMessage` records, in file order.
        dropouts: :class:`ULogDropout` records, in file order.
        compat_flags, incompat_flags, appended_offsets: the ``B`` message
            (zeros when absent).
        unknown_message_types: counts of message types skipped as unknown.
        truncated_at: byte offset of the first message cut short, when
            ``allow_truncated=True`` let the read go on; else ``None``.
        signal_map: ``{signal: (topic, field, instance)}`` stated by the
            user, through ``read_ulog(..., signal_map=)`` or
            :meth:`with_signal_map`; empty when none was stated.

    A mapped signal drives a model through :meth:`table` (a
    :class:`~jaxonomy.library.LookupTable1d` over time, fed by a ``Clock``)
    and is compared with a simulated output through :meth:`resample` on a
    common grid (:meth:`common_grid`). Model time 0 is the start of logging,
    :attr:`start_time_ns`.
    """

    time_base = "ns"

    def __init__(self, **attrs):
        self.signal_map: dict[str, tuple[str, str, int]] = {}
        self._signals: dict[str, ULogSignal] = {}
        self.__dict__.update(attrs)

    @property
    def units(self) -> dict[str, str]:
        units = {f"{name}.timestamp": "us" for name, _ in self.topics}
        units.update({k: s.unit for k, s in self._signals.items() if s.unit})
        return units

    def topic(self, name: str, instance: int = 0) -> ULogTopic:
        """The topic ``name`` of multi-instance id ``instance``."""
        try:
            return self.topics[(name, instance)]
        except KeyError:
            pass
        instances = sorted(i for n, i in self.topics if n == name)
        if instances:
            raise KeyError(
                f"topic {name!r} has no instance {instance}; it has "
                f"instances {instances}"
            ) from None
        raise KeyError(
            f"no topic {name!r} in the log; its topics are "
            f"{sorted({n for n, _ in self.topics})}"
        ) from None

    # ------------------------------------------------------------------
    # Signals the user maps from topic fields
    # ------------------------------------------------------------------

    def with_signal_map(
        self, signal_map: dict, units: Optional[dict] = None
    ) -> "ULogDataset":
        """A copy of this dataset (sharing its topics) with ``signal_map``.

        ``signal_map`` maps a model signal name to ``(topic, field)`` or
        ``(topic, field, instance)``; ``field`` is a flattened field name
        (``"x"``, ``"q[0]"``, ``"esc[1].rpm"``) and ``instance`` defaults
        to 0. Values become float64. Samples with equal timestamps keep the
        last one; a timestamp going backwards raises :class:`ULogError`.

        ``units`` maps some of those signals to the unit their values are in
        (``"m"``, ``"m/s^2"``, or a :class:`~jaxonomy.framework.units.Unit`),
        which the log itself does not record; :attr:`units` then has it. A
        field whose unit the format states keeps that one.
        """
        signal_map = dict(signal_map)
        units = dict(units or {})
        unknown = [name for name in units if name not in signal_map]
        if unknown:
            raise KeyError(
                f"units are given for {unknown}, which the signal map does not "
                f"name; it maps {list(signal_map)}"
            )
        signals = {}
        normalized = {}
        for name, spec in signal_map.items():
            if not isinstance(spec, (tuple, list)) or len(spec) not in (2, 3):
                raise TypeError(
                    f"signal {name!r}: expected (topic, field) or (topic, field, "
                    f"instance), got {spec!r}"
                )
            topic_name, field = spec[0], spec[1]
            instance = int(spec[2]) if len(spec) == 3 else 0
            signal = self._extract_signal(name, topic_name, field, instance)
            if name in units:
                signal = signal._replace(unit=_stated_unit(signal, name, units[name]))
            signals[name] = signal
            normalized[name] = (topic_name, field, instance)
        mapped = ULogDataset(**self.__dict__)
        mapped.signal_map = normalized
        mapped._signals = signals
        return mapped

    def _extract_signal(self, name, topic_name, field, instance):
        topic = self.topic(topic_name, instance)
        values = topic[field]
        where = f"signal {name!r} ({topic_name}[{instance}].{field})"
        if values.ndim != 1:
            raise ValueError(
                f"{where} is an array of {values.shape[1]} elements; map its "
                f"elements one by one, e.g. {field + '[0]'!r}"
            )
        if values.dtype.kind not in "biuf":
            raise ValueError(f"{where} is not numeric (dtype {values.dtype})")
        t = topic.time_ns
        if t.size == 0:
            raise ValueError(f"{where} has no samples in the log")
        step = np.diff(t)
        if np.any(step < 0):
            i = int(np.argmax(step < 0)) + 1
            raise ULogError(
                f"{where}: time goes backwards at sample {i} "
                f"({t[i - 1]} ns, then {t[i]} ns)"
            )
        keep = np.append(step > 0, True)  # the last of equal timestamps
        return ULogSignal(
            time_ns=t[keep],
            values=values[keep].astype(np.float64),
            topic=topic_name,
            field=field,
            instance=instance,
            unit=topic.units.get(field),
        )

    def _require_signal_map(self):
        if not self._signals:
            raise ValueError(
                "this dataset has no signal map: pass signal_map= to read_ulog "
                "or call with_signal_map({...})"
            )

    def signal(self, name: str) -> ULogSignal:
        """The samples of mapped signal ``name``."""
        self._require_signal_map()
        try:
            return self._signals[name]
        except KeyError:
            raise KeyError(
                f"no mapped signal {name!r}; the signal map has "
                f"{list(self.signal_map)}"
            ) from None

    def time_s(self, name: str) -> np.ndarray:
        """Sample times of signal ``name`` in seconds since the log start."""
        return (self.signal(name).time_ns - self.start_time_ns) / 1e9

    def table(self, name: str, interpolation: str = "linear", **kwargs):
        """A ``LookupTable1d`` from model time (seconds since the log start)
        to signal ``name``; connect a ``Clock`` to its input. Outside the
        logged span it holds the first or last sample; across a dropout it
        interpolates as ``interpolation`` says."""
        sig = self.signal(name)
        kwargs.setdefault("name", name)
        return LookupTable1d(self.time_s(name), sig.values, interpolation, **kwargs)

    def span(self, signals=None) -> tuple[float, float]:
        """Start and end, in seconds since the log start, of the time all
        ``signals`` (default: every mapped signal) were logged."""
        self._require_signal_map()
        sigs = [self.signal(n) for n in (signals or self.signal_map)]
        start = max(int(s.time_ns[0]) for s in sigs)
        end = min(int(s.time_ns[-1]) for s in sigs)
        if end < start:
            raise ValueError(
                f"the signals {list(signals or self.signal_map)} were never "
                f"logged at the same time"
            )
        return (start - self.start_time_ns) / 1e9, (end - self.start_time_ns) / 1e9

    def common_grid(self, dt: float, signals=None) -> np.ndarray:
        """Times ``dt`` apart, in seconds since the log start, over
        :meth:`span`."""
        if not dt > 0:
            raise ValueError(f"dt must be positive, got {dt!r}")
        start, end = self.span(signals)
        n = int(np.floor((end - start) / dt + 1e-9)) + 1
        return start + dt * np.arange(n)

    def resample(self, times_s, mask_dropouts: bool = True) -> dict[str, np.ndarray]:
        """Every mapped signal at ``times_s`` (seconds since the log start),
        linearly interpolated, e.g. on a simulation's ``results.time``.

        A time outside a signal's logged span is NaN. With
        ``mask_dropouts``, so is a time between two samples that straddle a
        dropout, since the log cannot say what was lost there.
        """
        self._require_signal_map()
        q_ns = np.rint(np.asarray(times_s, dtype=np.float64) * 1e9).astype(np.int64)
        q_ns = q_ns + self.start_time_ns
        out = {}
        for name in self.signal_map:
            sig = self.signal(name)
            ts = sig.time_ns
            y = np.interp(
                (q_ns - ts[0]).astype(np.float64),
                (ts - ts[0]).astype(np.float64),
                sig.values,
            )
            y[(q_ns < ts[0]) | (q_ns > ts[-1])] = np.nan
            if mask_dropouts and self.dropouts and ts.size > 1:
                idx = np.searchsorted(ts, q_ns, side="right")
                left = ts[np.clip(idx - 1, 0, ts.size - 1)]
                right = ts[np.clip(idx, 0, ts.size - 1)]
                between = (idx > 0) & (idx < ts.size) & (q_ns > left)
                for drop in self.dropouts:
                    d0, d1 = drop.time_ns, drop.time_ns + drop.duration_ns
                    y[between & (left < d1) & (right > d0)] = np.nan
            out[name] = y
        return out

    def __repr__(self):
        topics = ", ".join(f"{n}[{i}]" for n, i in sorted(self.topics))
        return (
            f"ULogDataset(version={self.version}, start_time_ns={self.start_time_ns}, "
            f"topics=[{topics}], parameters={len(self.parameters)}, "
            f"messages={len(self.messages)}, dropouts={len(self.dropouts)}, "
            f"signal_map={self.signal_map})"
        )


def _stated_unit(signal, name, spec):
    """The unit ``spec`` stated for mapped signal ``name``, as a ``Unit``."""
    from ..framework.units import Unit, parse_unit

    try:
        unit = spec if isinstance(spec, Unit) else parse_unit(spec)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"signal {name!r}: unit {spec!r} is not a unit: {exc}") from exc
    if signal.unit is not None:
        if unit != parse_unit(signal.unit):
            raise ValueError(
                f"signal {name!r}: the log states {signal.field!r} in "
                f"{signal.unit!r}, not {spec!r}"
            )
        return signal.unit
    return unit


def read_ulog(
    source: Union[str, os.PathLike, bytes, bytearray, memoryview],
    signal_map: Optional[dict] = None,
    *,
    units: Optional[dict] = None,
    allow_truncated: bool = False,
) -> ULogDataset:
    """Read a PX4 ULog file (a path, or its bytes) into a :class:`ULogDataset`.

    Args:
        source: path of a ``.ulg`` file, or its contents.
        signal_map: optional ``{signal: (topic, field[, instance])}``; see
            :meth:`ULogDataset.with_signal_map`.
        units: optional ``{signal: unit}`` for signals of ``signal_map``; see
            :meth:`ULogDataset.with_signal_map`.
        allow_truncated: a log cut short (power loss, a crash) raises
            :class:`ULogError` by default. With ``True`` the messages before
            the cut are kept and ``truncated_at`` gives its byte offset.
    """
    if isinstance(source, (bytes, bytearray, memoryview)):
        data = bytes(source)
    else:
        with open(os.fspath(source), "rb") as f:
            data = f.read()
    ds = _Parser(data, allow_truncated).parse()
    if signal_map:
        ds = ds.with_signal_map(signal_map, units=units)
    elif units:
        raise ValueError("units= names signals of a signal_map; none was given")
    return ds


class _TopicState:
    __slots__ = ("name", "instance", "fields", "dtype", "full_size", "ts_offset", "chunks")

    def __init__(self, name, instance, fields, dtype, full_size, ts_offset):
        self.name = name
        self.instance = instance
        self.fields = fields
        self.dtype = dtype
        self.full_size = full_size
        self.ts_offset = ts_offset
        self.chunks = []


class _Parser:
    def __init__(self, data: bytes, allow_truncated: bool):
        self.data = data
        self.allow_truncated = allow_truncated
        self.formats: dict[str, list[tuple[str, int, str]]] = {}
        self.topics: dict[tuple[str, int], _TopicState] = {}
        self.subscriptions: dict[int, _TopicState] = {}
        self.info: dict[str, Any] = {}
        self.info_multiple: dict[str, list[list[Any]]] = {}
        self.parameters: dict[str, Any] = {}
        self.parameter_defaults: dict[str, dict[str, Any]] = {}
        self.changed_parameters: list[ULogParameterChange] = []
        self.messages: list[ULogMessage] = []
        self.dropouts: list[ULogDropout] = []
        self.unknown: dict[str, int] = {}
        self.compat_flags = bytes(8)
        self.incompat_flags = bytes(8)
        self.appended_offsets = (0, 0, 0)
        self.in_data_section = False
        self.last_timestamp_us: Optional[int] = None
        self.truncated_at: Optional[int] = None
        self.segments: list[list[int]] = []

    # -- framing -------------------------------------------------------

    def parse(self) -> ULogDataset:
        data = self.data
        if len(data) < _HEADER_SIZE:
            raise ULogError(
                f"not a ULog file: {len(data)} bytes, shorter than the 16-byte header"
            )
        if data[:7] != _MAGIC:
            raise ULogError(
                f"not a ULog file: the magic number is {data[:7]!r}, expected {_MAGIC!r}"
            )
        self.version = data[7]
        if self.version > _SPEC_VERSION:
            warnings.warn(
                f"ULog file format version {self.version} is newer than version "
                f"{_SPEC_VERSION}, which this reader implements; reading it as "
                f"version {_SPEC_VERSION}",
                stacklevel=3,
            )
        self.start_us = int.from_bytes(data[8:16], "little")
        self.segments = [[_HEADER_SIZE, len(data)]]
        i = 0
        while i < len(self.segments):
            self._read_segment(i)
            i += 1
        return self._dataset()

    def _read_segment(self, i):
        data = self.data
        view = memoryview(data)
        pos = self.segments[i][0]
        while True:
            stop = self.segments[i][1]  # a flag-bits message may move it
            if pos >= stop:
                return
            if stop - pos < 3:
                return self._truncated(pos, None, 3, stop - pos)
            size = data[pos] | (data[pos + 1] << 8)
            mtype = chr(data[pos + 2])
            end = pos + 3 + size
            if end > stop:
                return self._truncated(pos, mtype, 3 + size, stop - pos)
            self._dispatch(mtype, view[pos + 3 : end], pos)
            pos = end

    def _truncated(self, pos, mtype, needed, available):
        what = (
            f"the {_MSG_NAMES.get(mtype, 'unknown')} message ({mtype!r})"
            if mtype
            else "a message header"
        )
        if not self.allow_truncated:
            raise ULogError(
                f"the log is truncated: {what} at byte {pos} needs {needed} bytes "
                f"but only {available} remain. Pass allow_truncated=True to keep "
                f"the messages before it."
            )
        if self.truncated_at is None:
            self.truncated_at = pos

    def _malformed(self, mtype, pos, why):
        return ULogError(
            f"{_MSG_NAMES[mtype]} message ({mtype!r}) at byte {pos} is malformed: {why}"
        )

    # -- messages ------------------------------------------------------

    def _dispatch(self, t, p, pos):
        if t in _DATA_SECTION_TYPES:
            self.in_data_section = True
        if t == "D":
            self._on_data(p, pos)
        elif t == "F":
            self._on_format(p, pos)
        elif t == "A":
            self._on_add_logged(p, pos)
        elif t == "R":
            if len(p) < 2:
                raise self._malformed(t, pos, "shorter than its 2-byte msg_id")
            self.subscriptions.pop(p[0] | (p[1] << 8), None)
        elif t in ("I", "P"):
            key, value = self._keyed(t, p, 0, pos)
            if t == "I":
                self.info[key] = value
            elif self.in_data_section:
                self.changed_parameters.append(
                    ULogParameterChange(self._last_time_ns(), key, value)
                )
            else:
                self.parameters[key] = value
        elif t == "M":
            if len(p) < 2:
                raise self._malformed(t, pos, "shorter than its 2-byte header")
            key, value = self._keyed(t, p, 1, pos)
            values = self.info_multiple.setdefault(key, [])
            if p[0] and values:
                values[-1].append(value)
            else:
                values.append([value])
        elif t == "Q":
            if len(p) < 2:
                raise self._malformed(t, pos, "shorter than its 2-byte header")
            key, value = self._keyed(t, p, 1, pos)
            defaults = self.parameter_defaults.setdefault(key, {})
            for bit, kind in _DEFAULT_TYPE_BITS:
                if p[0] & bit:
                    defaults[kind] = value
        elif t in ("L", "C"):
            self._on_logging(t, p, pos)
        elif t == "O":
            if len(p) < 2:
                raise self._malformed(t, pos, "shorter than its 2-byte duration")
            duration_ms = p[0] | (p[1] << 8)
            self.dropouts.append(ULogDropout(self._last_time_ns(), duration_ms * 1_000_000))
        elif t == "B":
            self._on_flag_bits(p, pos)
        elif t == "S":
            pass
        else:
            self.unknown[t] = self.unknown.get(t, 0) + 1

    def _last_time_ns(self):
        us = self.start_us if self.last_timestamp_us is None else self.last_timestamp_us
        return us * 1000

    def _on_flag_bits(self, p, pos):
        if pos != _HEADER_SIZE:
            raise ULogError(
                f"flag bits message ('B') at byte {pos}: the specification "
                f"requires it right after the header, at byte {_HEADER_SIZE}"
            )
        if len(p) < 40:
            raise self._malformed("B", pos, f"{len(p)} bytes, expected 40")
        self.compat_flags = bytes(p[0:8])
        self.incompat_flags = bytes(p[8:16])
        self.appended_offsets = tuple(
            int.from_bytes(p[16 + 8 * k : 24 + 8 * k], "little") for k in range(3)
        )
        for byte_index, byte in enumerate(self.incompat_flags):
            known = _DATA_APPENDED if byte_index == 0 else 0
            for bit in range(8):
                if byte & ~known & (1 << bit):
                    raise ULogError(
                        f"incompat_flags[{byte_index}] bit {bit} is set: the log "
                        f"uses an incompatible feature this reader does not know "
                        f"(it knows only DATA_APPENDED, incompat_flags[0] bit 0)"
                    )
        offsets = sorted(o for o in self.appended_offsets if o)
        if self.incompat_flags[0] & _DATA_APPENDED and offsets:
            msg_end = pos + 3 + len(p)
            for o in offsets:
                if not msg_end <= o <= len(self.data):
                    raise ULogError(
                        f"appended data offset {o} lies outside the file "
                        f"(bytes {msg_end} to {len(self.data)})"
                    )
            bounds = [_HEADER_SIZE] + offsets + [len(self.data)]
            self.segments[:] = [
                [bounds[k], bounds[k + 1]] for k in range(len(bounds) - 1)
            ]

    def _on_format(self, p, pos):
        text = bytes(p).rstrip(b"\0").decode("ascii", "replace")
        name, sep, body = text.partition(":")
        if not sep or not name:
            raise self._malformed("F", pos, f"{text!r} is not 'name:fields;'")
        fields = []
        for item in body.split(";"):
            item = item.strip()
            if not item:
                continue
            type_str, _, field_name = item.partition(" ")
            base, count = self._parse_type(type_str, "F", pos)
            if not field_name.strip():
                raise self._malformed("F", pos, f"field {item!r} of {name!r} has no name")
            fields.append((base, count, field_name.strip()))
        self.formats[name] = fields

    def _parse_type(self, type_str, mtype, pos):
        m = _TYPE_RE.match(type_str.strip())
        if not m:
            raise self._malformed(mtype, pos, f"{type_str!r} is not a ULog type")
        return m.group(1), int(m.group(2) or 0)

    def _on_add_logged(self, p, pos):
        if len(p) < 3:
            raise self._malformed("A", pos, "shorter than its 3-byte header")
        instance = p[0]
        msg_id = p[1] | (p[2] << 8)
        name = bytes(p[3:]).rstrip(b"\0").decode("ascii", "replace")
        state = self.topics.get((name, instance))
        if state is None:
            state = self._topic_state(name, instance, pos)
            self.topics[(name, instance)] = state
        self.subscriptions[msg_id] = state

    def _topic_state(self, name, instance, pos):
        if name not in self.formats:
            raise ULogError(
                f"add logged message ('A') at byte {pos} subscribes to {name!r}, "
                f"which no format message ('F') defines"
            )
        full = self.formats[name]
        # Writers do not log a trailing top-level padding field.
        fields = list(full)
        while fields and fields[-1][2].startswith("_padding"):
            fields.pop()
        dtype = self._dtype(fields, (name,))
        full_size = self._dtype(full, (name,)).itemsize
        if ("uint64_t", 0, "timestamp") not in fields:
            raise ULogError(
                f"topic {name!r} has no 'uint64_t timestamp' field, which the "
                f"specification requires of every logged topic"
            )
        ts_offset = dtype.fields["timestamp"][1]
        return _TopicState(name, instance, fields, dtype, full_size, ts_offset)

    def _dtype(self, fields, stack):
        spec = []
        for base, count, field_name in fields:
            if base == "char":
                spec.append((field_name, f"S{count or 1}"))
                continue
            if base in _BASE_TYPES:
                inner = np.dtype(_BASE_TYPES[base])
            elif base in self.formats:
                if base in stack:
                    raise ULogError(
                        f"format {base!r} contains itself: {' -> '.join(stack + (base,))}"
                    )
                inner = self._dtype(self.formats[base], stack + (base,))
            else:
                raise ULogError(
                    f"format {stack[-1]!r} field {field_name!r} has type {base!r}, "
                    f"which is neither a ULog base type nor a format in the log"
                )
            spec.append((field_name, inner, (count,)) if count else (field_name, inner))
        try:
            return np.dtype(spec)
        except (TypeError, ValueError) as e:
            raise ULogError(f"format {stack[-1]!r} cannot be laid out: {e}") from e

    def _on_data(self, p, pos):
        if len(p) < 2:
            raise self._malformed("D", pos, "shorter than its 2-byte msg_id")
        msg_id = p[0] | (p[1] << 8)
        state = self.subscriptions.get(msg_id)
        if state is None:
            raise ULogError(
                f"data message ('D') at byte {pos} has msg_id {msg_id}, which no "
                f"add logged message ('A') subscribed"
            )
        body = p[2:]
        size = state.dtype.itemsize
        if len(body) != size:
            if len(body) != state.full_size:
                raise ULogError(
                    f"data message ('D') at byte {pos} for topic {state.name!r} "
                    f"(instance {state.instance}) carries {len(body)} bytes, but "
                    f"its format defines {size}"
                    + (f" ({state.full_size} with the trailing padding)" if state.full_size != size else "")
                )
            body = body[:size]
        state.chunks.append(body)
        off = state.ts_offset
        self.last_timestamp_us = int.from_bytes(body[off : off + 8], "little")

    def _on_logging(self, t, p, pos):
        head = 9 if t == "L" else 11
        if len(p) < head:
            raise self._malformed(t, pos, f"shorter than its {head}-byte header")
        level = p[0] - 48 if 48 <= p[0] <= 55 else None
        tag = None if t == "L" else p[1] | (p[2] << 8)
        ts = int.from_bytes(p[head - 8 : head], "little")
        self.messages.append(
            ULogMessage(
                time_ns=ts * 1000,
                level=level,
                level_name=_LOG_LEVELS[level] if level is not None else "UNKNOWN",
                text=bytes(p[head:]).rstrip(b"\0").decode("utf-8", "replace"),
                tag=tag,
            )
        )

    def _keyed(self, t, p, head, pos):
        """(name, value) of an I/M/P/Q message whose key length is at p[head]."""
        key_len = p[head] if len(p) > head else None
        if key_len is None or head + 1 + key_len > len(p):
            raise self._malformed(t, pos, "its key runs past the message")
        key = bytes(p[head + 1 : head + 1 + key_len]).decode("ascii", "replace")
        type_str, _, name = key.partition(" ")
        if not name:
            raise self._malformed(t, pos, f"key {key!r} is not 'type name'")
        base, count = self._parse_type(type_str, t, pos)
        return name, self._decode_value(base, count, p[head + 1 + key_len :], name, t, pos)

    def _decode_value(self, base, count, raw, name, t, pos):
        if base == "char":
            return bytes(raw).rstrip(b"\0").decode("utf-8", "replace")
        if base not in _BASE_TYPES:
            return bytes(raw)
        dtype = np.dtype(_BASE_TYPES[base])
        n = count or 1
        if len(raw) != dtype.itemsize * n:
            raise self._malformed(
                t, pos, f"{name!r} has {len(raw)} value bytes, its type needs {dtype.itemsize * n}"
            )
        values = np.frombuffer(raw, dtype=dtype, count=n)
        values = values != 0 if base == "bool" else values.astype(dtype.newbyteorder("="))
        return values.copy() if count else values[0].item()

    # -- assembling the dataset -----------------------------------------

    def _dataset(self) -> ULogDataset:
        topics = {}
        for key, state in self.topics.items():
            records = np.frombuffer(b"".join(state.chunks), dtype=state.dtype)
            fields: dict[str, np.ndarray] = {}
            self._flatten(records, state.fields, "", fields)
            stamps = records["timestamp"]
            if stamps.size and int(stamps.max()) > _MAX_TIMESTAMP_US:
                raise ULogError(
                    f"topic {state.name!r} (instance {state.instance}) has a "
                    f"timestamp of {int(stamps.max())} us, beyond int64 nanoseconds"
                )
            time_ns = stamps.astype(np.int64) * 1000
            topics[key] = ULogTopic(state.name, state.instance, time_ns, fields)
        return ULogDataset(
            version=self.version,
            start_time_ns=self.start_us * 1000,
            topics=topics,
            info=self.info,
            info_multiple=self.info_multiple,
            parameters=self.parameters,
            parameter_defaults=self.parameter_defaults,
            changed_parameters=self.changed_parameters,
            messages=self.messages,
            dropouts=self.dropouts,
            compat_flags=self.compat_flags,
            incompat_flags=self.incompat_flags,
            appended_offsets=self.appended_offsets,
            unknown_message_types=self.unknown,
            truncated_at=self.truncated_at,
        )

    def _flatten(self, records, fields, prefix, out):
        for base, count, field_name in fields:
            if field_name.startswith("_padding"):
                continue
            col = records[field_name]
            path = prefix + field_name
            if base == "char":
                out[path] = np.char.decode(col, "utf-8", "replace")
            elif base in _BASE_TYPES:
                col = col != 0 if base == "bool" else col.astype(col.dtype.newbyteorder("="))
                if count:
                    for k in range(count):
                        out[f"{path}[{k}]"] = np.ascontiguousarray(col[:, k])
                else:
                    out[path] = np.ascontiguousarray(col)
            else:
                nested = self.formats[base]
                if count:
                    for k in range(count):
                        self._flatten(col[:, k], nested, f"{path}[{k}].", out)
                else:
                    self._flatten(col, nested, f"{path}.", out)
