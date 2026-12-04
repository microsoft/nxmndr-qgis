# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Print the Local tab's fallback model class list from a WORKING worker environment.

Run it with the worker environment's own Python after its lock is frozen, and save the
output in the plugin package:

    <worker-python> worker/freeze_model_catalog.py > src/model_catalog.json

It imports the backend's model catalog (``nxmndr.models.catalog``, which imports
torchvision and torchgeo) and records the catalog names this environment serves, in the
order and form of the server's Capabilities entry ``pytorch_model_classes``, with the
constructor arguments each name takes (``num_classes``, ``in_channels``; the catalog's own
``parse_arguments`` decides) and, for a name whose model takes one square chip size only,
that size in pixels (``input_size``; the catalog's ``list_input_sizes``, which the server
advertises as the Capabilities entry ``pytorch_model_input_sizes``). The plugin offers this
list on the Local tab, and sets the inference view's chip size from these sizes, until a
local worker is ready; then it uses what that worker advertises.

    <worker-python> worker/freeze_model_catalog.py --check src/model_catalog.json

exits 0 when that file lists the same names, arguments and input sizes as this
environment, else 1 with the difference (package versions are not compared: a Linux lock
pins ``+cpu`` builds).
"""

from __future__ import annotations

import argparse
import json
import sys

CAPABILITY = "pytorch_model_classes"
# One value per argument that every model taking it accepts: parse_arguments refuses
# num_classes for a model without a class head and an in_channels other than 3 for a
# model without an input-channel argument.
PROBES = (("num_classes", "2"), ("in_channels", "4"))


def current():
    """``{"versions": {...}, "classes": [{"name", "arguments"[, "input_size"]}, ...]}`` of this environment."""

    from nxmndr.models import catalog

    sizes = dict(catalog.list_input_sizes())
    classes = []
    for name in catalog.list_model_classes():
        arguments = []
        for key, value in PROBES:
            try:
                catalog.parse_arguments({key: value}, name)
            except catalog.CatalogError:
                continue
            arguments.append(key)
        entry = {"name": name, "arguments": arguments}
        if name in sizes:
            entry["input_size"] = int(sizes[name])
        classes.append(entry)
    versions = {}
    for family in catalog.FAMILIES:
        try:
            versions[family] = __import__(family).__version__
        except ImportError:
            versions[family] = ""
    return {"versions": versions, "classes": classes}


def render(data) -> str:
    """The file text: one class per line, so a changed class is a one-line diff."""

    lines = [
        "{",
        f'  "generated_by": "worker/freeze_model_catalog.py",',
        f'  "capability": {json.dumps(CAPABILITY)},',
        f'  "versions": {json.dumps(data["versions"], sort_keys=True)},',
        '  "classes": [',
    ]
    rows = [f"    {json.dumps(entry)}" for entry in data["classes"]]
    lines.append(",\n".join(rows))
    lines += ["  ]", "}"]
    return "\n".join(lines) + "\n"


def check(path: str) -> str:
    """'' when ``path`` lists this environment's classes and arguments, else the difference."""

    with open(path, encoding="utf-8") as fh:
        recorded = json.load(fh).get("classes", [])
    have = current()["classes"]
    if recorded == have:
        return ""
    names_recorded = [c["name"] for c in recorded]
    names_have = [c["name"] for c in have]
    missing = [n for n in names_have if n not in names_recorded]
    extra = [n for n in names_recorded if n not in names_have]
    if missing or extra:
        return f"{path} differs from this environment: served but not listed {missing}, listed but not served {extra}"
    if names_recorded != names_have:
        return f"{path} lists the served names in another order"
    changed = [c["name"] for c in have if c not in recorded]
    return f"{path} records other constructor arguments or input sizes for {changed}"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", metavar="FILE", help="compare FILE with this environment instead of printing")
    args = parser.parse_args(argv)
    if args.check:
        problem = check(args.check)
        print(problem or f"{args.check} lists the {len(current()['classes'])} classes this environment serves")
        return 1 if problem else 0
    sys.stdout.write(render(current()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
