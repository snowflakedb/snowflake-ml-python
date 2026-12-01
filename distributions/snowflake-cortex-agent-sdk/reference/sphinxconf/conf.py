"""Sphinx configuration for the standalone Cortex Agent SDK API reference."""

from snowflake.cortex.agents import __version__

project = "Snowflake Cortex Agent SDK for Python"
author = "Snowflake, Inc."
release = __version__
version = release
extensions = ["sphinx.ext.autodoc", "sphinx.ext.autosummary", "sphinx.ext.napoleon"]
autosummary_generate = True
autodoc_typehints = "description"
html_theme = "alabaster"
exclude_patterns = ["build"]
