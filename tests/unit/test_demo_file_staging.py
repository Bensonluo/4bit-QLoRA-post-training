"""The demo files a test stages for a page must never be seen half written.

Tests that hand a page the repository's own PROJECT_ROOT share one examples
directory. A parallel test process that reads a demo sample while another one is
staging it must see the complete file: the product identifies its built-in sample
by content digest, and a half-written file reads as "not the built-in sample".
"""

from __future__ import annotations

import threading

import pytest

pytest.importorskip("streamlit")

from src.workbench.demo_task import DEMO_SAMPLE_NAME
from tests.unit.test_data_intake_ui import REPO_EXAMPLES, stage_demo_files

STAGINGS = 300


def test_staging_demo_files_never_shows_a_half_written_file(tmp_path):
    expected = (REPO_EXAMPLES / DEMO_SAMPLE_NAME).read_bytes()
    stage_demo_files(tmp_path)
    target = tmp_path / "data" / "custom" / "examples" / DEMO_SAMPLE_NAME
    sizes: list[int] = []
    stop = threading.Event()

    def read_until_stopped() -> None:
        while not stop.is_set():
            sizes.append(len(target.read_bytes()))

    reader = threading.Thread(target=read_until_stopped)
    reader.start()
    try:
        for _ in range(STAGINGS):
            stage_demo_files(tmp_path)
    finally:
        stop.set()
        reader.join()
    short = [size for size in sizes if size != len(expected)]
    assert sizes, "the reader never read the staged file"
    assert not short, (
        f"{len(short)} of {len(sizes)} reads saw a file of a size other than {len(expected)}"
    )
