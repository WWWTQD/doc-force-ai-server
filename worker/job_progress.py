"""Pure stdlib helpers for worker job options parsing and monotonic progress calculation."""

from __future__ import annotations

from typing import Any

# Subset of Backend JobDtos.JobHeartbeatRequest stage @Pattern values used in OCR jobs.
OCR_STAGE_ORDER: tuple[str, ...] = (
    "PREPROCESSING",
    "RESTORING",
    "OCR",
    "LAYOUT",
)

STAGE_FRACTIONS: dict[str, float] = {
    "PREPROCESSING": 0.0,
    "RESTORING": 0.30,
    "OCR": 0.60,
    "LAYOUT": 0.85,
}

VALID_HEARTBEAT_STAGES: frozenset[str] = frozenset(
    OCR_STAGE_ORDER + ("EXPORTING",)
)


def _as_bool(value: Any, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("true", "1", "yes"):
            return True
        if lowered in ("false", "0", "no", ""):
            return False
    return default


def parse_job_options(job_or_options: dict[str, Any] | None) -> dict[str, bool]:
    """Extract supported boolean flags from a claimed job or options dict."""
    if not isinstance(job_or_options, dict):
        opts: Any = {}
    elif "options" in job_or_options and (
        isinstance(job_or_options.get("options"), dict) or job_or_options.get("options") is None
    ):
        opts = job_or_options.get("options") or {}
    else:
        opts = job_or_options

    if not isinstance(opts, dict):
        opts = {}

    return {
        "localOnly": _as_bool(opts.get("localOnly"), False),
        "redactPii": _as_bool(opts.get("redactPii"), False),
    }


def parse_scan_options(
    job_or_options: dict[str, Any] | None,
    *,
    default_unet: bool | None = None,
) -> dict[str, bool]:
    """Parse per-job scan flags (`useUnet`, `localOnly`, `redactPii`)."""
    import os

    if default_unet is None:
        raw_unet_env = os.getenv("ENABLE_IMAGE_RESTORATION", "true")
        default_unet = _as_bool(raw_unet_env, True)

    if not isinstance(job_or_options, dict):
        opts: Any = {}
    elif "options" in job_or_options and (
        isinstance(job_or_options.get("options"), dict) or job_or_options.get("options") is None
    ):
        opts = job_or_options.get("options") or {}
    else:
        opts = job_or_options

    if not isinstance(opts, dict):
        opts = {}

    if "useUnet" in opts:
        use_unet = _as_bool(opts.get("useUnet"), default_unet)
    elif str(opts.get("restoreMode") or "").strip().lower() in ("unet", "unet_v5_1", "unet_hybrid"):
        use_unet = True
    else:
        use_unet = bool(default_unet)

    return {
        "useUnet": use_unet,
        "localOnly": _as_bool(opts.get("localOnly"), False),
        "redactPii": _as_bool(opts.get("redactPii"), False),
    }


def compute_progress(page_index: int, total_pages: int, stage: str) -> int:
    """Compute monotonic progress in [5, 95] across pages and OCR stages."""
    eff_pages = max(1, int(total_pages))
    idx = max(0, min(int(page_index), eff_pages - 1))
    frac = STAGE_FRACTIONS.get(stage, 0.0)
    raw = 5.0 + 90.0 * (idx + frac) / eff_pages
    return max(5, min(95, int(round(raw))))
