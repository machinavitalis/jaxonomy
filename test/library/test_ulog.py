# SPDX-License-Identifier: MIT

"""Tests for the PX4 ULog reader.

No real flight log is used: every file is built byte by byte from the
published ULog file-format specification by the small writer below.
"""

import math
import struct

import numpy as np
import pytest

import jaxonomy
import jaxonomy.library as lib

pytestmark = pytest.mark.minimal

ULOG_MAGIC = b"ULog\x01\x12\x35"
SYNC_MAGIC = bytes([0x2F, 0x73, 0x13, 0x20, 0x25, 0x0C, 0xBB, 0x12])


def u64(v):
    return struct.pack("<Q", v)


def i32(v):
    return struct.pack("<i", v)


def f32(v):
    return struct.pack("<f", v)


class ULogWriter:
    """Writes a ULog byte stream message by message (``uint16 size,
    uint8 type`` header, little-endian payloads)."""

    def __init__(self, start_us, version=1, magic=ULOG_MAGIC):
        self.buf = bytearray(magic + bytes([version]) + u64(start_us))

    def msg(self, mtype, payload):
        self.buf += struct.pack("<HB", len(payload), ord(mtype)) + payload
        return len(self.buf)

    def flag_bits(self, compat=0, incompat=0, appended=(0, 0, 0)):
        payload = bytes([compat]) + bytes(7) + bytes([incompat]) + bytes(7)
        self.msg("B", payload + struct.pack("<3Q", *appended))

    def format(self, text):
        self.msg("F", text.encode())

    def _keyed(self, key, value):
        k = key.encode()
        return bytes([len(k)]) + k + value

    def info(self, key, value):
        self.msg("I", self._keyed(key, value))

    def info_multiple(self, key, value, continued):
        self.msg("M", bytes([int(continued)]) + self._keyed(key, value))

    def parameter(self, key, value):
        self.msg("P", self._keyed(key, value))

    def parameter_default(self, default_types, key, value):
        self.msg("Q", bytes([default_types]) + self._keyed(key, value))

    def add_logged(self, multi_id, msg_id, name):
        self.msg("A", struct.pack("<BH", multi_id, msg_id) + name.encode())

    def remove_logged(self, msg_id):
        self.msg("R", struct.pack("<H", msg_id))

    def data(self, msg_id, payload):
        self.msg("D", struct.pack("<H", msg_id) + payload)

    def logging(self, level, t_us, text):
        self.msg("L", level.encode() + u64(t_us) + text.encode())

    def logging_tagged(self, level, tag, t_us, text):
        self.msg("C", level.encode() + struct.pack("<H", tag) + u64(t_us) + text.encode())

    def sync(self):
        self.msg("S", SYNC_MAGIC)

    def dropout(self, duration_ms):
        self.msg("O", struct.pack("<H", duration_ms))

    def bytes(self):
        return bytes(self.buf)


# The test flight: logging starts 1 s after boot; the input topic carries
# u = cos(t) and the position topic x = sin(t), sampled every 10 ms for 3 s
# (t counted from the start of logging). A 200 ms dropout after t = 1.50 s
# loses the samples in (1.50, 1.70].
START_US = 1_000_000
DT_US = 10_000
N_SAMPLES = 301
LOST = set(range(151, 171))
KEPT = [k for k in range(N_SAMPLES) if k not in LOST]
DROPOUT_MS = 200


def _t_us(k):
    return START_US + k * DT_US


def build_flight_log(writer=None):
    w = writer or ULogWriter(START_US)
    w.flag_bits(compat=0x01)  # DEFAULT_PARAMETERS
    w.info("char[9] sys_name", b"TestBench")
    w.info("uint32_t ver_sw_release", struct.pack("<I", 0x010E00FF))
    w.info("int32_t time_ref_utc", i32(-3600))
    w.info_multiple("char[5] boot_log", b"line1", continued=False)
    w.info_multiple("char[5] boot_log", b"line2", continued=True)
    w.info_multiple("char[5] boot_log", b"again", continued=False)
    w.format("actuator_input:uint64_t timestamp;float u;")
    w.format("vehicle_local_position:uint64_t timestamp;float x;float vx;")
    # Trailing padding: the writer does not log it.
    w.format("sensor_accel:uint64_t timestamp;float x;float y;float z;uint8_t[4] _padding0;")
    # A nested array of a format defined only further down, an inner
    # padding field (logged) and a trailing one (not logged).
    w.format(
        "esc_status:uint64_t timestamp;uint8_t esc_count;uint8_t[3] _padding0;"
        "esc_report[2] esc;float[3] q;bool armed;uint8_t[7] _padding1;"
    )
    w.format("esc_report:int32_t rpm;float voltage;")
    w.parameter("float MC_ROLL_P", f32(6.5))
    w.parameter("int32_t SYS_AUTOSTART", i32(4001))
    w.parameter_default(0b01, "float MC_ROLL_P", f32(6.0))
    w.parameter_default(0b10, "float MC_ROLL_P", f32(6.5))
    w.parameter_default(0b11, "int32_t SYS_AUTOSTART", i32(0))
    w.add_logged(0, 0, "actuator_input")
    w.add_logged(0, 1, "vehicle_local_position")
    w.add_logged(0, 2, "sensor_accel")
    w.add_logged(1, 3, "sensor_accel")
    w.add_logged(0, 4, "esc_status")
    w.logging("6", START_US, "Logging started")
    pos_id = 1
    for k in KEPT:
        t_us = _t_us(k)
        t = k * DT_US * 1e-6
        if k % 10 == 0:
            # Instance 1 runs 500 us ahead of instance 0; this one also
            # writes its trailing padding, which the reader accepts.
            w.data(3, u64(t_us + 500) + f32(-k) + f32(1.0) + f32(-9.80) + bytes(4))
            w.data(2, u64(t_us) + f32(k) + f32(0.0) + f32(-9.81))
        if k % 50 == 0:
            esc = i32(1000 + k) + f32(12.5) + i32(-(1000 + k)) + f32(12.25)
            payload = (
                u64(t_us) + bytes([2]) + bytes(3) + esc
                + f32(0.5) + f32(0.25) + f32(k) + bytes([1 if k >= 100 else 0])
            )
            w.data(4, payload)
        w.data(0, u64(t_us) + f32(math.cos(t)))
        w.data(pos_id, u64(t_us) + f32(math.sin(t)) + f32(math.cos(t)))
        if k == 100:
            w.sync()
            w.msg("X", b"\x01\x02\x03")  # a type this reader does not know
        if k == 150:
            w.dropout(DROPOUT_MS)
        if k == 200:
            w.parameter("float MC_ROLL_P", f32(7.0))
            w.logging_tagged("4", 7, t_us, "Low battery")
        if k == 250:
            # Unsubscribe and subscribe again under another msg_id.
            w.remove_logged(pos_id)
            pos_id = 9
            w.add_logged(0, pos_id, "vehicle_local_position")
    return w.bytes()


@pytest.fixture(scope="module")
def flight_log():
    return build_flight_log()


@pytest.fixture(scope="module")
def ds(flight_log):
    return lib.read_ulog(flight_log)


# --------------------------------------------------------------------------
# Reading the file
# --------------------------------------------------------------------------


def test_read_ulog_reads_header_info_and_multi_info(ds):
    assert ds.version == 1
    assert ds.start_time_ns == START_US * 1000
    assert ds.compat_flags[0] == 0x01
    assert ds.info["sys_name"] == "TestBench"
    assert ds.info["ver_sw_release"] == 0x010E00FF
    assert ds.info["time_ref_utc"] == -3600
    assert ds.info_multiple["boot_log"] == [["line1", "line2"], ["again"]]
    assert ds.truncated_at is None


def test_read_ulog_accepts_a_path(flight_log, tmp_path):
    path = tmp_path / "flight.ulg"
    path.write_bytes(flight_log)
    from_path = lib.read_ulog(path)
    from_str = lib.read_ulog(str(path))
    assert sorted(from_path.topics) == sorted(from_str.topics)
    np.testing.assert_array_equal(
        from_path.topic("actuator_input")["u"], from_str.topic("actuator_input")["u"]
    )


def test_topic_time_base_is_integer_nanoseconds_per_instance(ds):
    assert ("sensor_accel", 0) in ds.topics and ("sensor_accel", 1) in ds.topics
    acc0 = ds.topic("sensor_accel")
    acc1 = ds.topic("sensor_accel", instance=1)
    ks = np.array([k for k in KEPT if k % 10 == 0])
    assert acc0.time_ns.dtype == np.int64 and acc1.time_ns.dtype == np.int64
    np.testing.assert_array_equal(acc0.time_ns, (START_US + ks * DT_US) * 1000)
    np.testing.assert_array_equal(acc1.time_ns, (START_US + ks * DT_US + 500) * 1000)
    np.testing.assert_array_equal(acc0["x"], ks.astype(np.float32))
    np.testing.assert_array_equal(acc1["x"], -ks.astype(np.float32))
    assert acc1["z"].dtype == np.float32
    # The raw timestamp field stays in the format's microseconds.
    np.testing.assert_array_equal(acc1["timestamp"], START_US + ks * DT_US + 500)


def test_padding_skipped_and_nested_array_fields_flattened(ds):
    acc = ds.topic("sensor_accel")
    assert acc.field_names == ["timestamp", "x", "y", "z"]
    esc = ds.topic("esc_status")
    assert esc.field_names == [
        "timestamp", "esc_count",
        "esc[0].rpm", "esc[0].voltage", "esc[1].rpm", "esc[1].voltage",
        "q[0]", "q[1]", "q[2]", "armed",
    ]
    ks = np.array([k for k in KEPT if k % 50 == 0])
    np.testing.assert_array_equal(esc["esc_count"], 2)
    np.testing.assert_array_equal(esc["esc[0].rpm"], 1000 + ks)
    np.testing.assert_array_equal(esc["esc[1].rpm"], -(1000 + ks))
    np.testing.assert_array_equal(esc["esc[1].voltage"], np.float32(12.25))
    assert esc["armed"].dtype == np.bool_
    np.testing.assert_array_equal(esc["armed"], ks >= 100)
    # An array field is also returned whole, one column per element.
    q = esc["q"]
    assert q.shape == (len(ks), 3)
    np.testing.assert_array_equal(q[:, 2], ks.astype(np.float32))


def test_time_base_and_units_are_only_those_the_format_states(ds):
    assert ds.time_base == "ns"
    # The format gives a unit for the timestamp field only.
    assert ds.topic("vehicle_local_position").units == {"timestamp": "us"}
    assert ds.units["vehicle_local_position.timestamp"] == "us"
    assert ds.units["esc_status.timestamp"] == "us"
    assert "vehicle_local_position.x" not in ds.units


def test_parameters_defaults_and_changes(ds):
    assert ds.parameters == {"MC_ROLL_P": 6.5, "SYS_AUTOSTART": 4001}
    assert isinstance(ds.parameters["SYS_AUTOSTART"], int)
    assert ds.parameter_defaults == {
        "MC_ROLL_P": {"system": 6.0, "current_setup": 6.5},
        "SYS_AUTOSTART": {"system": 0, "current_setup": 0},
    }
    assert len(ds.changed_parameters) == 1
    change = ds.changed_parameters[0]
    assert change.name == "MC_ROLL_P" and change.value == 7.0
    # Stamped with the last data message before it.
    assert change.time_ns == _t_us(200) * 1000


def test_logged_strings_carry_level_tag_and_time(ds):
    assert len(ds.messages) == 2
    first, second = ds.messages
    assert first.text == "Logging started"
    assert (first.level, first.level_name, first.tag) == (6, "INFO", None)
    assert first.time_ns == START_US * 1000
    assert second.text == "Low battery"
    assert (second.level, second.level_name, second.tag) == (4, "WARNING", 7)
    assert second.time_ns == _t_us(200) * 1000


def test_dropout_has_time_and_duration(ds):
    assert len(ds.dropouts) == 1
    drop = ds.dropouts[0]
    # Stamped with the last data message before it (the position at k=150).
    assert drop.time_ns == _t_us(150) * 1000
    assert drop.duration_ns == DROPOUT_MS * 1_000_000


def test_resubscribed_topic_keeps_every_sample(ds):
    pos = ds.topic("vehicle_local_position")
    assert len(pos) == len(KEPT)
    np.testing.assert_array_equal(
        pos.time_ns, (START_US + np.array(KEPT) * DT_US) * 1000
    )


def test_unknown_message_type_is_skipped_by_its_size(ds):
    assert ds.unknown_message_types == {"X": 1}
    # Everything after the unknown message is still read.
    assert len(ds.topic("actuator_input")) == len(KEPT)


def test_topic_lookup_names_the_available_instances(ds):
    with pytest.raises(KeyError, match=r"sensor_accel.*instances \[0, 1\]"):
        ds.topic("sensor_accel", instance=2)
    with pytest.raises(KeyError, match="vehicle_attitude"):
        ds.topic("vehicle_attitude")


def test_newer_format_version_warns_and_is_read():
    data = build_flight_log(ULogWriter(START_US, version=2))
    with pytest.warns(UserWarning, match="version 2"):
        ds = lib.read_ulog(data)
    assert ds.version == 2
    assert len(ds.topic("actuator_input")) == len(KEPT)


def test_appended_data_segment_is_read():
    w = ULogWriter(START_US)
    w.flag_bits(incompat=0x01, appended=(0, 0, 0))  # offsets patched below
    w.format("actuator_input:uint64_t timestamp;float u;")
    w.add_logged(0, 0, "actuator_input")
    w.data(0, u64(START_US) + f32(1.0))
    offset = len(w.buf)
    w.data(0, u64(START_US + DT_US) + f32(2.0))
    data = bytearray(w.bytes())
    # appended_offsets[0] sits after the two 8-byte flag arrays.
    struct.pack_into("<Q", data, 16 + 3 + 16, offset)
    ds = lib.read_ulog(bytes(data))
    assert ds.appended_offsets == (offset, 0, 0)
    np.testing.assert_array_equal(ds.topic("actuator_input")["u"], [1.0, 2.0])


# --------------------------------------------------------------------------
# Refusals
# --------------------------------------------------------------------------


def test_truncated_file_is_refused_unless_allowed(flight_log):
    cut = flight_log[:-5]
    with pytest.raises(lib.ULogError, match=r"truncated.*allow_truncated=True"):
        lib.read_ulog(cut)
    ds = lib.read_ulog(cut, allow_truncated=True)
    # The last position sample is the message that was cut.
    last_msg_size = 3 + 2 + 8 + 4 + 4
    assert ds.truncated_at == len(flight_log) - last_msg_size
    assert len(ds.topic("vehicle_local_position")) == len(KEPT) - 1
    assert len(ds.topic("actuator_input")) == len(KEPT)


def test_truncated_header_is_refused(flight_log):
    with pytest.raises(lib.ULogError, match="16-byte header"):
        lib.read_ulog(flight_log[:10])


def test_bad_magic_is_refused():
    data = build_flight_log(ULogWriter(START_US, magic=b"ULog\x01\x12\x36"))
    with pytest.raises(lib.ULogError, match="magic"):
        lib.read_ulog(data)


def test_unknown_incompatible_flag_bit_is_refused_by_name():
    w = ULogWriter(START_US)
    w.flag_bits(incompat=0b100)
    with pytest.raises(lib.ULogError, match=r"incompat_flags\[0\] bit 2"):
        lib.read_ulog(w.bytes())


def test_data_message_of_wrong_size_is_refused():
    w = ULogWriter(START_US)
    w.format("actuator_input:uint64_t timestamp;float u;")
    w.add_logged(0, 0, "actuator_input")
    w.data(0, u64(START_US) + f32(1.0) + b"\x00")
    with pytest.raises(lib.ULogError, match=r"actuator_input.*13 bytes.*12"):
        lib.read_ulog(w.bytes())


def test_data_message_without_subscription_is_refused():
    w = ULogWriter(START_US)
    w.format("actuator_input:uint64_t timestamp;float u;")
    w.data(5, u64(START_US) + f32(1.0))
    with pytest.raises(lib.ULogError, match="msg_id 5"):
        lib.read_ulog(w.bytes())


# --------------------------------------------------------------------------
# Mapping topic fields to model signals
# --------------------------------------------------------------------------

SIGNAL_MAP = {
    "u": ("actuator_input", "u"),
    "pos_x": ("vehicle_local_position", "x"),
    "acc1_x": ("sensor_accel", "x", 1),
}


def test_signal_map_set_when_reading_or_afterwards(flight_log, ds):
    mapped = lib.read_ulog(flight_log, signal_map=SIGNAL_MAP)
    assert mapped.signal_map == {
        "u": ("actuator_input", "u", 0),
        "pos_x": ("vehicle_local_position", "x", 0),
        "acc1_x": ("sensor_accel", "x", 1),
    }
    later = ds.with_signal_map(SIGNAL_MAP)
    assert later.signal_map == mapped.signal_map
    assert ds.signal_map == {}  # the unmapped dataset is unchanged
    assert later.topics is ds.topics
    for unmapped_call in (
        lambda: ds.time_s("u"), lambda: ds.common_grid(0.01), lambda: ds.resample([0.0])
    ):
        with pytest.raises(ValueError, match="with_signal_map"):
            unmapped_call()


def test_mapped_signals_use_the_log_start_as_time_origin(ds):
    mapped = ds.with_signal_map(
        {"u": ("actuator_input", "u"), "acc1_x": ("sensor_accel", "x", 1),
         "acc1_t": ("sensor_accel", "timestamp", 1)}
    )
    np.testing.assert_allclose(mapped.time_s("u"), np.array(KEPT) * 0.01, atol=1e-12)
    ks = np.array([k for k in KEPT if k % 10 == 0])
    np.testing.assert_allclose(mapped.time_s("acc1_x"), ks * 0.01 + 5e-4, atol=1e-12)
    acc1 = mapped.signal("acc1_x")
    assert acc1.time_ns.dtype == np.int64
    assert acc1.values.dtype == np.float64
    np.testing.assert_array_equal(acc1.values, -ks)
    assert (acc1.topic, acc1.field, acc1.instance) == ("sensor_accel", "x", 1)
    assert acc1.unit is None
    assert mapped.signal("acc1_t").unit == "us"
    assert mapped.units["acc1_t"] == "us"
    assert "acc1_x" not in mapped.units


def test_units_stated_with_the_signal_map_reach_the_dataset_units(flight_log, ds):
    from jaxonomy.framework.units import Unit, meter, parse_unit

    units = {"pos_x": "m", "acc1_x": "m/s^2"}
    mapped = lib.read_ulog(flight_log, signal_map=SIGNAL_MAP, units=units)
    # As SimulationResults.units has them: a Unit, keyed by signal name.
    assert isinstance(mapped.units["pos_x"], Unit) and mapped.units["pos_x"] == meter
    assert mapped.units["acc1_x"] == parse_unit("m/s**2")
    assert mapped.signal("pos_x").unit == meter
    assert "u" not in mapped.units  # stated for no one
    assert mapped.units["vehicle_local_position.timestamp"] == "us"
    later = ds.with_signal_map(SIGNAL_MAP, units=units)
    assert later.units["pos_x"] == meter and later.units["acc1_x"] == mapped.units["acc1_x"]


def test_a_stated_unit_names_a_mapped_signal_and_parses(ds):
    with pytest.raises(KeyError, match=r"pos_y.*pos_x"):
        ds.with_signal_map(SIGNAL_MAP, units={"pos_y": "m"})
    with pytest.raises(ValueError, match="pos_x.*blorp"):
        ds.with_signal_map(SIGNAL_MAP, units={"pos_x": "blorp"})
    pytest.importorskip("pint")  # "us" is outside the curated unit set
    t_map = {"t": ("actuator_input", "timestamp")}
    with pytest.raises(ValueError, match="'t'.*us"):
        ds.with_signal_map(t_map, units={"t": "s"})
    assert ds.with_signal_map(t_map, units={"t": "us"}).units["t"] == "us"


def test_signal_map_names_a_missing_field_or_bad_entry(ds):
    with pytest.raises(KeyError, match=r"no field 'y'.*'vx'"):
        ds.with_signal_map({"pos_y": ("vehicle_local_position", "y")})
    with pytest.raises(TypeError, match="pos_x"):
        ds.with_signal_map({"pos_x": "vehicle_local_position.x"})
    with pytest.raises(ValueError, match=r"q.*q\[0\]"):
        ds.with_signal_map({"q": ("esc_status", "q")})


def test_signal_with_repeated_time_keeps_last_and_backwards_time_is_refused():
    w = ULogWriter(START_US)
    w.format("actuator_input:uint64_t timestamp;float u;")
    w.add_logged(0, 0, "actuator_input")
    for t_us, u in [(START_US, 1.0), (START_US + 10, 2.0), (START_US + 10, 3.0), (START_US + 20, 4.0)]:
        w.data(0, u64(t_us) + f32(u))
    mapped = lib.read_ulog(w.bytes(), signal_map={"u": ("actuator_input", "u")})
    np.testing.assert_array_equal(mapped.signal("u").values, [1.0, 3.0, 4.0])

    w.data(0, u64(START_US + 5) + f32(5.0))
    with pytest.raises(lib.ULogError, match="backwards at sample 4"):
        lib.read_ulog(w.bytes(), signal_map={"u": ("actuator_input", "u")})


def _integrator_driven_by(table):
    builder = jaxonomy.DiagramBuilder()
    clock = builder.add(lib.Clock(name="clock"))
    builder.add(table)
    integ = builder.add(lib.Integrator(0.0, name="x"))
    builder.connect(clock.output_ports[0], table.input_ports[0])
    builder.connect(table.output_ports[0], integ.input_ports[0])
    diagram = builder.build()
    results = jaxonomy.simulate(
        diagram,
        diagram.create_context(),
        (0.0, 3.0),
        # Major steps of at most 10 ms record x on the log's sample grid.
        options=jaxonomy.SimulatorOptions(
            rtol=1e-9, atol=1e-11, max_major_step_length=0.01
        ),
        recorded_signals={"x": integ.output_ports[0]},
    )
    return np.asarray(results.time), np.asarray(results.outputs["x"])


def test_logged_input_drives_model_to_known_output(flight_log, tmp_path):
    path = tmp_path / "flight.ulg"
    path.write_bytes(flight_log)
    mapped = lib.read_ulog(path, signal_map={"u": ("actuator_input", "u")})
    table = mapped.table("u")
    assert isinstance(table, lib.LookupTable1d)
    t, x = _integrator_driven_by(table)
    # x' = u = cos(t), x(0) = 0, so x = sin(t), up to the linear
    # interpolation of u between samples (and across the dropout).
    np.testing.assert_allclose(x, np.sin(t), atol=1e-4)
    assert t[-1] == pytest.approx(3.0)
    assert x[-1] == pytest.approx(math.sin(3.0), abs=1e-4)


def test_logged_signal_compares_with_simulation_on_common_grid(ds):
    mapped = ds.with_signal_map(SIGNAL_MAP)
    t_sim, x_sim = _integrator_driven_by(mapped.table("u"))
    grid = mapped.common_grid(0.01, signals=["u", "pos_x"])
    np.testing.assert_allclose(grid, np.arange(N_SAMPLES) * 0.01, atol=1e-12)
    logged = mapped.resample(grid)["pos_x"]
    simulated = np.interp(grid, t_sim, x_sim)
    # Points interpolated across the dropout are not data: they are NaN.
    lost = np.isnan(logged)
    np.testing.assert_array_equal(np.flatnonzero(lost), sorted(LOST))
    np.testing.assert_allclose(logged[~lost], simulated[~lost], atol=1e-4)
    # Without masking the gap is bridged linearly, which visibly differs.
    bridged = mapped.resample(grid, mask_dropouts=False)["pos_x"]
    assert not np.any(np.isnan(bridged))
    assert np.max(np.abs(bridged[lost] - simulated[lost])) > 1e-3
    # Outside a signal's logged span there is no value either.
    outside = mapped.resample(np.array([-0.5, 3.5]))["pos_x"]
    assert np.all(np.isnan(outside))
    # The overlap of all three mapped signals starts at the first
    # instance-1 accelerometer sample.
    assert mapped.common_grid(0.01)[0] == pytest.approx(5e-4)
