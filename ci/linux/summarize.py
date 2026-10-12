# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Markdown for the job summary from a JUnit file of a Linux lane stage (runner side).

    python3 ci/linux/summarize.py junit TITLE FILE.xml

Only formats; the exit status of the stage decides success.
"""

import collections
import os
import sys
import xml.etree.ElementTree as ET


def junit(title, path):
    print(f"### {title}\n")
    if not os.path.exists(path):
        print(f"no JUnit file at `{path}`\n")
        return
    root = ET.parse(path).getroot()
    suites = [root] if root.tag == "testsuite" else list(root.iter("testsuite"))
    totals = collections.Counter()
    bad, skips = [], collections.Counter()
    for suite in suites:
        for key in ("tests", "failures", "errors", "skipped"):
            totals[key] += int(suite.get(key, 0))
        for case in suite.iter("testcase"):
            name = f"{case.get('classname')}::{case.get('name')}"
            for tag in ("failure", "error"):
                node = case.find(tag)
                if node is not None:
                    bad.append((tag, name, (node.get("message") or "").splitlines()[0][:300] if node.get("message") else ""))
            node = case.find("skipped")
            if node is not None:
                skips[(node.get("message") or "")[:200]] += 1
    passed = totals["tests"] - totals["failures"] - totals["errors"] - totals["skipped"]
    print(f"{totals['tests']} tests: {passed} passed, {totals['failures']} failed, {totals['errors']} errors, "
          f"{totals['skipped']} skipped\n")
    if bad:
        print("| outcome | test | message |\n|---|---|---|")
        for tag, name, message in bad[:60]:
            print(f"| {tag} | `{name}` | {message.replace('|', '/')} |")
        print()
    if skips:
        print("| skipped | reason |\n|---|---|")
        for reason, count in skips.most_common(20):
            print(f"| {count} | {reason.replace('|', '/')} |")
        print()


if __name__ == "__main__":
    kind, *args = sys.argv[1:]
    {"junit": junit}[kind](*args)
