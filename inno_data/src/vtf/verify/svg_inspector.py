"""Independent SVG DOM and path-geometry inspection utilities (Path B1)."""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass

_TOKEN_RE = re.compile(r"[MLHVCSQTAZmlhvcsqtaz]|[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?")


@dataclass(frozen=True)
class SvgBBox:
    """Axis-aligned bounding box in SVG user coordinates."""

    xmin: float
    ymin: float
    xmax: float
    ymax: float

    @property
    def width(self) -> float:
        return max(0.0, self.xmax - self.xmin)

    @property
    def height(self) -> float:
        return max(0.0, self.ymax - self.ymin)

    @property
    def cx(self) -> float:
        return 0.5 * (self.xmin + self.xmax)

    @property
    def cy(self) -> float:
        return 0.5 * (self.ymin + self.ymax)


def parse_svg_path_points(d: str) -> list[tuple[float, float]]:
    """Extract vertex points from an SVG path `d` attribute (M/L/H/V/C/Q/Z)."""
    tokens = _TOKEN_RE.findall(d)
    pts: list[tuple[float, float]] = []
    idx = 0
    cmd = ""
    cx, cy = 0.0, 0.0
    sx, sy = 0.0, 0.0

    def next_float() -> float:
        nonlocal idx
        val = float(tokens[idx])
        idx += 1
        return val

    while idx < len(tokens):
        tok = tokens[idx]
        if tok.isalpha():
            cmd = tok
            idx += 1
            if cmd in ("Z", "z"):
                cx, cy = sx, sy
            continue

        if cmd in ("M", "L", "T"):
            x, y = next_float(), next_float()
            cx, cy = x, y
            if cmd == "M":
                sx, sy = cx, cy
                cmd = "L"
            pts.append((cx, cy))
        elif cmd in ("m", "l", "t"):
            dx, dy = next_float(), next_float()
            cx += dx
            cy += dy
            if cmd == "m":
                sx, sy = cx, cy
                cmd = "l"
            pts.append((cx, cy))
        elif cmd == "H":
            cx = next_float()
            pts.append((cx, cy))
        elif cmd == "h":
            cx += next_float()
            pts.append((cx, cy))
        elif cmd == "V":
            cy = next_float()
            pts.append((cx, cy))
        elif cmd == "v":
            cy += next_float()
            pts.append((cx, cy))
        elif cmd in ("C", "c"):
            x0, y0 = cx, cy
            x1, y1 = next_float(), next_float()
            x2, y2 = next_float(), next_float()
            x3, y3 = next_float(), next_float()
            if cmd == "c":
                x1, y1 = x0 + x1, y0 + y1
                x2, y2 = x0 + x2, y0 + y2
                x3, y3 = x0 + x3, y0 + y3
            for step in range(1, 9):
                t = step / 8.0
                mt = 1.0 - t
                bx = (mt**3) * x0 + 3 * (mt**2) * t * x1 + 3 * mt * (t**2) * x2 + (t**3) * x3
                by = (mt**3) * y0 + 3 * (mt**2) * t * y1 + 3 * mt * (t**2) * y2 + (t**3) * y3
                pts.append((bx, by))
            cx, cy = x3, y3
        elif cmd in ("S", "Q"):
            x1, y1 = next_float(), next_float()
            x, y = next_float(), next_float()
            pts.extend([(x1, y1), (x, y)])
            cx, cy = x, y
        elif cmd in ("s", "q"):
            dx1, dy1 = next_float(), next_float()
            dx, dy = next_float(), next_float()
            pts.extend([(cx + dx1, cy + dy1), (cx + dx, cy + dy)])
            cx += dx
            cy += dy
        else:
            idx += 1
    return pts


def bbox_from_points(pts: list[tuple[float, float]]) -> SvgBBox | None:
    """Compute an SvgBBox from a list of (x, y) coordinates."""
    if not pts:
        return None
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return SvgBBox(min(xs), min(ys), max(xs), max(ys))


def find_elements_by_id_prefix(svg_text: str, prefix: str) -> dict[str, list[ET.Element]]:
    """Return mapping from element id (matching prefix) to descendant/self <path>/<rect> nodes."""
    root = ET.fromstring(svg_text)
    found: dict[str, list[ET.Element]] = {}
    for elem in root.iter():
        elem_id = elem.attrib.get("id", "")
        if elem_id.startswith(prefix):
            shapes = [
                node
                for node in elem.iter()
                if node.tag.endswith("path") or node.tag.endswith("rect")
            ]
            found[elem_id] = shapes if shapes else [elem]
    return found


def element_bbox(nodes: list[ET.Element]) -> SvgBBox | None:
    """Compute combined bounding box across SVG <path> or <rect> nodes."""
    all_pts: list[tuple[float, float]] = []
    for node in nodes:
        if node.tag.endswith("rect"):
            x = float(node.attrib.get("x", 0.0))
            y = float(node.attrib.get("y", 0.0))
            w = float(node.attrib.get("width", 0.0))
            h = float(node.attrib.get("height", 0.0))
            all_pts.extend([(x, y), (x + w, y + h)])
        elif node.tag.endswith("path"):
            d = node.attrib.get("d", "")
            if d:
                all_pts.extend(parse_svg_path_points(d))
    return bbox_from_points(all_pts)


def element_points(nodes: list[ET.Element]) -> list[tuple[float, float]]:
    """Collect raw vertices from SVG <path> nodes."""
    pts: list[tuple[float, float]] = []
    for node in nodes:
        if node.tag.endswith("path"):
            d = node.attrib.get("d", "")
            if d:
                pts.extend(parse_svg_path_points(d))
    return pts


def polygon_area_svg(pts: list[tuple[float, float]]) -> float:
    """Shoelace area of a 2D polygon in SVG coordinates."""
    if len(pts) < 3:
        return 0.0
    area = 0.0
    for i in range(len(pts)):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % len(pts)]
        area += x1 * y2 - x2 * y1
    return 0.5 * abs(area)


def vector_angle_deg(p0: tuple[float, float], p1: tuple[float, float]) -> float:
    """Angle in degrees [0, 360) clockwise from 12-o'clock (negative SVG Y is up)."""
    dx = p1[0] - p0[0]
    dy = p1[1] - p0[1]  # SVG y increases downward, so up is negative dy
    angle = math.degrees(math.atan2(dx, -dy)) % 360.0
    return angle


_TRANSLATE_RE = re.compile(r"translate\(\s*([-+]?\d*\.?\d+)\s*[,\s]\s*([-+]?\d*\.?\d+)\s*\)")


def _parse_text_xy(elem: ET.Element) -> tuple[float, float]:
    """Extract approximate (x, y) anchor for an SVG <text> element."""
    if "x" in elem.attrib and "y" in elem.attrib:
        return float(elem.attrib["x"]), float(elem.attrib["y"])
    tr = elem.attrib.get("transform", "")
    m = _TRANSLATE_RE.search(tr)
    if m:
        return float(m.group(1)), float(m.group(2))
    return 0.0, 0.0


def extract_svg_texts(svg_text: str, group_prefix: str | None = None) -> list[dict[str, object]]:
    """Extract SVG <text> items with text content, optional parent group id, and (x, y)."""
    root = ET.fromstring(svg_text)
    results: list[dict[str, object]] = []

    def walk(node: ET.Element, current_group: str = "") -> None:
        nid = node.attrib.get("id", "")
        grp = nid if nid else current_group
        if node.tag.endswith("text"):
            txt = "".join(node.itertext()).strip()
            if txt and (group_prefix is None or grp.startswith(group_prefix)):
                x, y = _parse_text_xy(node)
                results.append({"id": grp, "text": txt, "x": x, "y": y})
        for child in node:
            walk(child, grp)

    walk(root)
    return results

