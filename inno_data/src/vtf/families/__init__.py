"""Task family registry — importing this package registers all 12 task families."""

from vtf.families import (  # noqa: F401
    bar,
    clock,
    detection,
    geometry,
    graph,
    grid,
    line,
    moderation,
    ocr_doc,
    pie,
    table,
    ui_debug,
)
from vtf.families.base import get_family, list_families, register_family

__all__ = ["get_family", "list_families", "register_family"]
