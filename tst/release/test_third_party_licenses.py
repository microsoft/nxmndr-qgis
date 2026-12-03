# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""scripts/third_party_licenses.py: LICENSE-THIRD-PARTY.md lists exactly the pinned packages.

The check passes on this checkout and fails on a copy with each kind of drift.
"""

import os
import shutil

import pytest

from _release_support import REPO, run_script

import third_party_licenses as licenses  # scripts/ is on sys.path through _release_support


@pytest.fixture
def root(tmp_path):
    for rel in ("LICENSE-THIRD-PARTY.md", "requirements-host.txt", os.path.join("worker", "requirements-worker.txt"),
                os.path.join("worker", "requirements-yolo.txt")):
        os.makedirs(os.path.dirname(tmp_path / rel), exist_ok=True)
        shutil.copy(os.path.join(REPO, rel), tmp_path / rel)
    shutil.copytree(os.path.join(REPO, "worker", "locks"), tmp_path / "worker" / "locks")
    return str(tmp_path)


def edit(root, rel, old, new):
    path = os.path.join(root, rel)
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    assert old in text, old
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text.replace(old, new, 1))


def test_this_checkout_lists_every_pin():
    result = run_script("third_party_licenses.py")
    assert result.returncode == 0, result.stdout + result.stderr


def test_a_new_lock_pin_must_be_listed(root):
    with open(os.path.join(root, "worker", "locks", "macos-arm64-cp312.txt"), "a", encoding="utf-8") as fh:
        fh.write("new-dist==1.0  # a comment\n\n")
    assert licenses.check(root) == ["worker: new-dist 1.0 (macOS) is pinned but not in LICENSE-THIRD-PARTY.md"]


def test_a_bumped_pin_must_be_relisted(root):
    for lock in ("macos-arm64-cp312.txt", "linux-x86_64-cp312.txt", "linux-x86_64-cp313.txt"):
        edit(root, os.path.join("worker", "locks", lock), "affine==3.0.1", "affine==3.0.2")
    assert licenses.check(root) == ["worker: affine is pinned at 3.0.2, LICENSE-THIRD-PARTY.md lists 3.0.1"]


def test_versions_are_named_by_lock_when_the_locks_differ(root):
    edit(root, "LICENSE-THIRD-PARTY.md", "2.13.0 (macOS), 2.13.0+cpu (Linux)", "2.13.0+cpu (macOS), 2.13.0 (Linux)")
    assert licenses.check(root) == ["worker: torch is pinned at 2.13.0 (macOS), 2.13.0+cpu (Linux), "
                                    "LICENSE-THIRD-PARTY.md lists 2.13.0+cpu (macOS), 2.13.0 (Linux)"]


def test_what_with_yolo_adds_is_listed_in_its_own_section(root):
    edit(root, os.path.join("worker", "requirements-yolo.txt"), "psutil==7.2.2", "psutil==7.2.3\nnew-dist==1.0")
    assert licenses.check(root) == ["yolo: new-dist 1.0 is pinned but not in LICENSE-THIRD-PARTY.md",
                                    "yolo: psutil is pinned at 7.2.3, LICENSE-THIRD-PARTY.md lists 7.2.2"]


def test_a_package_of_the_yolo_section_is_refused_in_the_worker_section(root):
    entry = "- **ultralytics** 8.4.142: AGPL-3.0-only\n  - https://github.com/ultralytics/ultralytics/blob/main/LICENSE\n"
    edit(root, "LICENSE-THIRD-PARTY.md", "- **urllib3** ", entry + "- **urllib3** ")
    assert licenses.check(root) == ["worker: LICENSE-THIRD-PARTY.md lists ultralytics, which nothing pins"]


def test_the_wire_version_comes_from_its_release_url(root):
    edit(root, "requirements-host.txt", "nxmndr-wire-0.2.0/nxmndr_wire-0.2.0-", "nxmndr-wire-0.3.0/nxmndr_wire-0.3.0-")
    assert licenses.check(root) == ["host: nxmndr-wire is pinned at 0.3.0, LICENSE-THIRD-PARTY.md lists 0.2.0"]


def test_an_unpinned_entry_and_a_missing_link_fail(root):
    link = "  - https://github.com/rasterio/affine/blob/main/LICENSE.txt\n"
    edit(root, "LICENSE-THIRD-PARTY.md", link, link + "- **gone** 1.0: MIT\n")
    problems = licenses.check(root)
    assert any("gone has no license link" in p for p in problems), problems
    assert "worker: LICENSE-THIRD-PARTY.md lists gone, which nothing pins" in problems
