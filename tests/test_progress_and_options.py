"""Unit tests for job progress calculation and worker scan options parsing."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from worker.job_progress import (
    OCR_STAGE_ORDER,
    VALID_HEARTBEAT_STAGES,
    compute_progress,
    parse_job_options,
    parse_scan_options,
)


def test_progress_monotonic_and_bounded() -> None:
    for n_pages in (0, 1, 2, 5):
        prev = -1
        eff_pages = max(1, n_pages)
        for p in range(eff_pages):
            for stage in OCR_STAGE_ORDER:
                val = compute_progress(p, n_pages, stage)
                assert 5 <= val <= 95
                assert val >= prev
                prev = val
        assert compute_progress(eff_pages - 1, n_pages, "LAYOUT") > compute_progress(
            eff_pages - 1, n_pages, "OCR"
        )

    assert "EXPORTING" in VALID_HEARTBEAT_STAGES
    assert 5 <= compute_progress(99, 4, "LAYOUT") <= 95


def test_parse_job_options_and_scan_options() -> None:
    assert parse_job_options(None) == {"localOnly": False, "redactPii": False}
    assert parse_job_options({"options": None}) == {"localOnly": False, "redactPii": False}
    parsed = parse_job_options(
        {
            "jobId": "j1",
            "options": {
                "localOnly": "true",
                "redactPii": "false",
                "deskew": True,
            },
        }
    )
    assert parsed == {"localOnly": True, "redactPii": False}

    scan_on = parse_scan_options({"options": {"useUnet": True}}, default_unet=False)
    assert scan_on["useUnet"] is True
    scan_off = parse_scan_options({"options": {"useUnet": False}}, default_unet=True)
    assert scan_off["useUnet"] is False
    scan_mode = parse_scan_options({"options": {"restoreMode": "unet_v5_1"}}, default_unet=False)
    assert scan_mode["useUnet"] is True
