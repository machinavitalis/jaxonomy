# SPDX-License-Identifier: MIT

"""A windowed tare: the offset of each channel read over a stated window.

A record that starts at rest carries its sensors' offsets in that rest;
removing the whole record's mean (``detrend``) removes the excitation's
mean as well. The tare reads the offsets over the window only, and the
validation report applies and reports it.
"""

import numpy as np
import pytest

import jaxonomy
from jaxonomy import library as lib
from jaxonomy.optimization import detrend, tare, validation_report

pytestmark = pytest.mark.minimal

OFFSET = np.array([0.3, -1.5])
REST = 1.0


def _record(noise=0.0):
    t = np.arange(0.0, 5.0, 0.01)
    drive = np.where(t >= REST, 1.0, 0.0)  # a step after a rest
    clean = np.column_stack([drive * (1.0 - np.exp(-(t - REST))), 2.0 * drive])
    clean = clean + noise * np.random.default_rng(3).standard_normal(clean.shape)
    return t, drive, clean, clean + OFFSET


def test_tare_reads_each_channel_offset_over_its_window():
    t, _, clean, y = _record()
    tared = tare(t, y, window=(0.0, REST))
    np.testing.assert_allclose(tared.offset, OFFSET, atol=1e-12)
    np.testing.assert_allclose(tared.y, clean, atol=1e-12)
    assert tared.window == (0.0, REST) and tared.samples == 100
    # the whole record's mean takes the step's mean away too
    assert np.max(np.abs(detrend(y) - clean)) > 1.0


def test_a_tare_window_without_samples_is_refused_with_the_record_span():
    t, _, _, y = _record()
    with pytest.raises(ValueError, match=r"no sample in the window \[6.0, 7.0\).*\[0.0, 4.99\]"):
        tare(t, y, window=(6.0, 7.0))


def test_validation_report_tares_the_record_and_reports_the_offsets():
    t, drive, clean, y = _record(noise=0.01)
    model = lib.LTISystem(A=-np.eye(1), B=np.ones((1, 1)), C=np.array([[1.0], [0.0]]),
                          D=np.array([[0.0], [2.0]]), name="model")
    model.input_ports[0].fix_value(0.0)
    raw = validation_report(model, model.create_context(), t, drive, y)
    report = validation_report(model, model.create_context(), t, drive, y, tare=(0.0, REST))
    assert raw.tare is None
    rest = t < REST
    np.testing.assert_allclose(report.tare.offset, OFFSET + clean[rest].mean(axis=0), atol=1e-12)
    assert np.all(np.asarray(report.fit) > 95.0) and np.all(np.asarray(raw.fit) < 80.0)
    assert report.family_wise_white and not raw.family_wise_white
