# SPDX-License-Identifier: MIT

import json
import traceback

from jaxonomy.mcp._helpers import collect_blocks
from jaxonomy.mcp.server import mcp


@mcp.tool()
def list_blocks() -> str:
    """
    List the block kinds a model document may use.

    Returns JSON with one entry per kind: the `kind` string that goes in a
    node's `type` field (for example `core.Gain` or
    `acausal.electrical.Resistor`) and the first line of the block's
    description. These are the kinds the strict loader accepts, so a model
    built from them can be passed to validate_model, explain_model,
    run_simulation and linearize_model. An entry marked `alias` is a legacy
    spelling that loads as another block.
    """
    try:
        from jaxonomy.dashboard.serialization import block_interface

        blocks = []
        for kind in sorted(block_interface.STRICT_KINDS):
            cls = block_interface.class_for_kind(kind)
            doc = ((cls.__doc__ or "").strip().split("\n")[0]) if cls else ""
            entry = {"kind": kind, "doc": doc}
            if cls is None:
                entry["alias"] = True
            blocks.append(entry)
        return json.dumps({"blocks": blocks}, indent=2)
    except Exception as e:
        return json.dumps({"error": str(e), "traceback": traceback.format_exc()})


@mcp.tool()
def validate_model(model_json: str) -> str:
    """
    Validate a Jaxonomy model JSON string.

    Args:
        model_json: JSON string of the model
                    (Jaxonomy model format)

    Returns JSON with:
        valid: bool
        errors: list of error strings
        warnings: list of warning strings
    """
    try:
        model_dict = json.loads(model_json)
        from jaxonomy.dashboard.serialization.from_model_json import load_model
        from jaxonomy.framework.validation import validate_diagram

        sim_context = load_model(model_dict)
        result = validate_diagram(sim_context.diagram)
        return json.dumps(
            {
                "valid": result.valid,
                "errors": [str(e) for e in result.errors],
                "warnings": [str(w) for w in result.warnings],
            },
            indent=2,
        )
    except Exception as e:
        return json.dumps(
            {
                "valid": False,
                "error": str(e),
                "errors": [str(e)],
                "warnings": [],
                "traceback": traceback.format_exc(),
            }
        )


@mcp.tool()
def explain_model(model_json: str) -> str:
    """
    Generate a plain English description of what a
    Jaxonomy model does.

    Args:
        model_json: JSON string of the model

    Returns a human-readable description of the model
    structure, blocks, and signal flow.
    """
    try:
        model_dict = json.loads(model_json)
        from jaxonomy.dashboard.serialization.from_model_json import load_model

        sim_context = load_model(model_dict)
        diagram = sim_context.diagram

        params = diagram.list_parameters()
        blocks = collect_blocks(diagram)

        lines = [
            f"Model: {diagram.name}",
            f"Blocks: {len(blocks)}",
            "",
            "Block summary:",
        ]
        for block_name in sorted(blocks.keys()):
            block = blocks[block_name]
            lines.append(f"  {block_name}: {type(block).__name__}")

        if params:
            lines.append("")
            lines.append("Parameters:")
            items = list(params.items())[:20]
            for k, v in items:
                lines.append(f"  {k} = {v!r}")
            if len(params) > 20:
                lines.append(f"  ... and {len(params) - 20} more")

        return json.dumps({"description": "\n".join(lines)})
    except Exception as e:
        return json.dumps({"error": str(e), "traceback": traceback.format_exc()})
