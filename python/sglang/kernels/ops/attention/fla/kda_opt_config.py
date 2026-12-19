# SPDX-License-Identifier: Apache-2.0
"""Lightweight switch for optional Mars kernels; no kernel imports here."""

import os

_KDA_OPTIMIZED_KERNELS_ENV = "MX_ENABLE_KDA_OPTIMIZED_KERNELS"
_HCOPLIB_KDA_ENV = "MX_USE_HCOPLIB_KDA"
_KDA_OPT_TRUTHY = ("1", "true", "on", "yes")


def _env_truthy(name: str) -> bool:
    # Unset (or any value outside the truthy set) counts as off, matching the
    # EnvBool(False) default of MX_USE_HCOPLIB_KDA in sglang.srt.environ.
    return os.environ.get(name, "").lower() in _KDA_OPT_TRUTHY


def _kda_opt_enabled() -> bool:
    """Master switch for the Mars-optimized KDA kernels (default: off).

    Read from the environment on every call so the flag can be flipped for a
    new process without any caching surprises; the read is a dict lookup.

    Mutually exclusive with the hcoplib KDA kernels (MX_USE_HCOPLIB_KDA):
    enabling both raises on the first guarded dispatch (fail-fast during
    warmup) instead of silently resolving the conflict. MX_USE_HCOPLIB_KDA
    unset or =0 is not a conflict; with the master switch unset nothing here
    raises and behavior is unchanged.
    """
    enabled = _env_truthy(_KDA_OPTIMIZED_KERNELS_ENV)
    if enabled and _env_truthy(_HCOPLIB_KDA_ENV):
        raise RuntimeError(
            f"{_KDA_OPTIMIZED_KERNELS_ENV} and {_HCOPLIB_KDA_ENV} are "
            "mutually exclusive; enable exactly one of them:\n"
            "  - optimized Mars Triton kernels: "
            "MX_ENABLE_KDA_OPTIMIZED_KERNELS=1 with MX_USE_HCOPLIB_KDA "
            "unset or =0\n"
            "  - hcoplib KDA kernels: MX_USE_HCOPLIB_KDA=1 with "
            "MX_ENABLE_KDA_OPTIMIZED_KERNELS unset or =0"
        )
    return enabled
