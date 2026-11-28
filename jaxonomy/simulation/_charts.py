# SPDX-License-Identifier: MIT

"""The check that a run's charts settled, with the chart's module imported on
use, so the block library loads on first use rather than with the package."""


def settle_charts(diagram, context):
    """Raise if a chart of ``diagram`` ended the run in ``context`` unsettled."""
    from ..library.state_machine import raise_if_unsettled, unsettled_charts

    raise_if_unsettled(diagram, unsettled_charts(context))
