"""Single source of truth for the package version.

Kept in its own module so `_base_client` can build the User-Agent without
importing the package root (which would be circular).
"""

from __future__ import annotations

__title__ = "snowflake-cortex-agent-sdk"
__version__ = "1.0.0"

__all__ = ["__title__", "__version__"]
