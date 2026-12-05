"""2D grid / floor-plan navigation and wall-counting task family."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from collections import deque
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from pydantic import BaseModel

from vtf.core.renderer import RenderedArtifacts, deterministic_style, render_figure
from vtf.core.rng import make_rng
from vtf.core.schema import BaseSceneSpec, DifficultyKnobs, QuestionSpec
from vtf.families.base import TaskFamily, register_family
from vtf.verify.cv_ocr import decode_png, hex_to_bgr, ocr_extract_tokens

WALL_COLOR = "#333333"
OPEN_COLOR = "#f7f7f7"
START_COLOR = "#1f77b4"
GOAL_COLOR = "#2ca02c"


class GridPayload(BaseModel):
    """Structured scene spec for a 2D floor-plan grid."""

    rows: int
    cols: int
    walls: list[tuple[int, int]]
    start: tuple[int, int]
    goal: tuple[int, int]
    distractor_markers: list[tuple[int, int]] = []


def _grid_bfs(
    rows: int,
    cols: int,
    walls: set[tuple[int, int]],
    start: tuple[int, int],
    goal: tuple[int, int],
) -> tuple[int | None, int]:
    """Return (shortest_path_length, reachable_within_3_steps)."""
    q = deque([(start, 0)])
    dists = {start: 0}
    while q:
        (r, c), d = q.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and (nr, nc) not in walls and (nr, nc) not in dists:
                dists[(nr, nc)] = d + 1
                q.append(((nr, nc), d + 1))
    sp = dists.get(goal)
    reach3 = sum(1 for cell, d in dists.items() if cell != start and d <= 3)
    return sp, reach3


def _solve_grid(
    rows: int,
    cols: int,
    walls: list[tuple[int, int]],
    start: tuple[int, int],
    goal: tuple[int, int],
    template_id: str,
) -> QuestionSpec:
    wall_set = set(walls)
    sp, reach3 = _grid_bfs(rows, cols, wall_set, start, goal)
    if template_id == "grid_lookup":
        cnt = len(wall_set)
        return QuestionSpec(
            question_id=f"{template_id}_walls",
            template_id=template_id,
            depth="lookup",
            prompt="How many blocked dark-gray wall cells are in the floor-plan grid? Answer with an integer.",
            answer_type="number",
            gold_answer=str(cnt),
            numeric_value=float(cnt),
            tolerance=0.0,
        )
    if template_id == "grid_comparison":
        top_walls = sum(1 for r, _ in wall_set if r < rows // 2)
        bot_walls = sum(1 for r, _ in wall_set if r >= rows // 2)
        ans = "top" if top_walls > bot_walls else "bottom"
        return QuestionSpec(
            question_id=f"{template_id}_half",
            template_id=template_id,
            depth="comparison",
            prompt="Which half of the grid has more dark-gray wall cells: 'top' or 'bottom'?",
            answer_type="choice",
            gold_answer=ans,
            choices=["top", "bottom"],
        )
    if template_id == "grid_arithmetic":
        ans = -1 if sp is None else sp
        return QuestionSpec(
            question_id=f"{template_id}_shortest_path",
            template_id=template_id,
            depth="arithmetic",
            prompt=(
                "What is the shortest 4-directional path length (number of steps) from blue cell 'S' "
                "to green cell 'G' without crossing dark-gray walls? Answer with an integer."
            ),
            answer_type="number",
            gold_answer=str(ans),
            numeric_value=float(ans),
            tolerance=0.0,
        )
    return QuestionSpec(
        question_id="grid_multi_hop_reach3",
        template_id="grid_multi_hop",
        depth="multi_hop",
        prompt=(
            "Starting at blue cell 'S', how many distinct other open cells can be reached in at most "
            "3 orthogonal steps without crossing dark-gray walls? Answer with an integer."
        ),
        answer_type="number",
        gold_answer=str(reach3),
        numeric_value=float(reach3),
        tolerance=0.0,
    )


class GridFamily(TaskFamily):
    """2D floor-plan / grid navigation task family."""

    name = "grid"

    def make_title(self, seed: int, knobs: DifficultyKnobs) -> str:
        return "Floor-Plan Grid Navigation"

    def sample_payload(self, seed: int, knobs: DifficultyKnobs) -> dict[str, Any]:
        py_rng, _ = make_rng(seed)
        size = max(4, min(knobs.n_elements, 8))
        rows, cols = size, size

        # Pick start in top-left quadrant, goal in bottom-right quadrant
        start = (0, py_rng.randrange(0, max(1, cols // 2)))
        goal = (rows - 1, py_rng.randrange(cols // 2, cols))

        # Place deterministic walls while ensuring start->goal remains connected & top != bot wall count
        n_walls = max(2, int(round(rows * cols * (0.16 + 0.14 * knobs.clutter_level))))
        candidates = [(r, c) for r in range(rows) for c in range(cols) if (r, c) not in (start, goal)]
        py_rng.shuffle(candidates)
        walls: list[tuple[int, int]] = []
        for cell in candidates:
            if len(walls) >= n_walls:
                break
            trial = set(walls) | {cell}
            sp, _ = _grid_bfs(rows, cols, trial, start, goal)
            if sp is not None:
                walls.append(cell)

        # Ensure top half vs bottom half wall count is strictly unequal for comparison questions
        top_w = sum(1 for r, _ in walls if r < rows // 2)
        bot_w = sum(1 for r, _ in walls if r >= rows // 2)
        if top_w == bot_w and len(walls) > 1:
            for cell in candidates:
                if cell not in walls and cell[0] < rows // 2:
                    trial = set(walls) | {cell}
                    sp, _ = _grid_bfs(rows, cols, trial, start, goal)
                    if sp is not None:
                        walls.append(cell)
                        break

        return GridPayload(
            rows=rows,
            cols=cols,
            walls=sorted(walls),
            start=start,
            goal=goal,
        ).model_dump()

    def _template_for_depth(self, depth: str) -> str:
        return {
            "lookup": "grid_lookup",
            "comparison": "grid_comparison",
            "arithmetic": "grid_arithmetic",
            "multi_hop": "grid_multi_hop",
        }[depth]

    def solve(self, payload: dict[str, Any], knobs: DifficultyKnobs, seed: int) -> QuestionSpec:
        data = GridPayload.model_validate(payload)
        return _solve_grid(
            rows=data.rows,
            cols=data.cols,
            walls=data.walls,
            start=data.start,
            goal=data.goal,
            template_id=self._template_for_depth(knobs.question_depth),
        )

    def render(self, spec: BaseSceneSpec) -> RenderedArtifacts:
        data = GridPayload.model_validate(spec.payload)
        wall_set = set(data.walls)

        with deterministic_style(spec.knobs.font_family):
            fig, ax = plt.subplots(figsize=(5.4, 5.4))
            ax.set_xlim(0, data.cols)
            ax.set_ylim(0, data.rows)
            ax.set_aspect("equal")
            ax.axis("off")

            for r in range(data.rows):
                y = data.rows - 1 - r
                for c in range(data.cols):
                    if (r, c) == data.start:
                        fc, label = START_COLOR, "S"
                    elif (r, c) == data.goal:
                        fc, label = GOAL_COLOR, "G"
                    elif (r, c) in wall_set:
                        fc, label = WALL_COLOR, ""
                    else:
                        fc, label = OPEN_COLOR, ""

                    rect = Rectangle((c, y), 1.0, 1.0, facecolor=fc, edgecolor="#666666", linewidth=1.2)
                    rect.set_gid(f"vtf_grid_{r}_{c}")
                    ax.add_patch(rect)
                    if label:
                        ax.text(c + 0.5, y + 0.5, label, ha="center", va="center", fontsize=12, fontweight="bold", color="#ffffff")

            ax.set_title(spec.title, fontsize=12, fontweight="bold", pad=8)
            fig.tight_layout()
            return render_figure(fig)

    def check_ambiguity(self, spec: BaseSceneSpec) -> list[str]:
        data = GridPayload.model_validate(spec.payload)
        issues: list[str] = []
        sp, _ = _grid_bfs(data.rows, data.cols, set(data.walls), data.start, data.goal)
        if sp is None:
            issues.append("Goal 'G' is unreachable from Start 'S'.")
        if spec.knobs.question_depth == "comparison":
            top_w = sum(1 for r, _ in data.walls if r < data.rows // 2)
            bot_w = sum(1 for r, _ in data.walls if r >= data.rows // 2)
            if top_w == bot_w:
                issues.append("Top and bottom halves have identical wall counts.")
        return issues

    def _classify_hex_color(self, style_str: str) -> str:
        s = style_str.lower()
        if WALL_COLOR in s:
            return "wall"
        if START_COLOR in s:
            return "start"
        if GOAL_COLOR in s:
            return "goal"
        return "open"

    def verify_svg(self, spec: BaseSceneSpec, svg_text: str) -> dict[str, Any]:
        data = GridPayload.model_validate(spec.payload)
        root = ET.fromstring(svg_text)
        walls: list[tuple[int, int]] = []
        start: tuple[int, int] | None = None
        goal: tuple[int, int] | None = None
        cell_count = 0

        for elem in root.iter():
            eid = elem.attrib.get("id", "")
            if eid.startswith("vtf_grid_"):
                parts = eid.split("_")
                r, c = int(parts[2]), int(parts[3])
                cell_count += 1
                # Matplotlib puts fill in child <path style="fill: #...">
                styles = " ".join(node.attrib.get("style", "") + " " + node.attrib.get("fill", "") for node in elem.iter())
                kind = self._classify_hex_color(styles)
                if kind == "wall":
                    walls.append((r, c))
                elif kind == "start":
                    start = (r, c)
                elif kind == "goal":
                    goal = (r, c)

        if cell_count != data.rows * data.cols or start is None or goal is None:
            return {"answer": None, "error": f"Incomplete SVG grid ({cell_count} cells)."}

        re_q = _solve_grid(data.rows, data.cols, walls, start, goal, spec.question.template_id)
        return {"answer": re_q.gold_answer, "svg_walls": len(walls)}

    def verify_cv_ocr(self, spec: BaseSceneSpec, png_bytes: bytes) -> dict[str, Any]:
        data = GridPayload.model_validate(spec.payload)
        img = decode_png(png_bytes)
        ocr_ok, ocr_tokens = ocr_extract_tokens(img)

        # Locate grid bounding box via non-white pixel extent below title
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        h_img, w_img = gray.shape
        # Grid outer border is #666666 (gray ~ 102) or darker walls (#333333 ~ 51)
        # Exclude title region (top 12% of figure)
        body = gray[int(h_img * 0.10) :, :]
        non_white = np.where(body < 235)
        if len(non_white[0]) == 0:
            return {"answer": None, "ocr_available": ocr_ok, "ocr_labels": ocr_tokens, "error": "Empty grid image."}
        y0 = int(non_white[0].min()) + int(h_img * 0.10)
        y1 = int(non_white[0].max()) + int(h_img * 0.10)
        x0 = int(non_white[1].min())
        x1 = int(non_white[1].max())

        cw = (x1 - x0) / data.cols
        ch = (y1 - y0) / data.rows

        ref_colors = {
            "wall": np.array(hex_to_bgr(WALL_COLOR), dtype=np.float32),
            "open": np.array(hex_to_bgr(OPEN_COLOR), dtype=np.float32),
            "start": np.array(hex_to_bgr(START_COLOR), dtype=np.float32),
            "goal": np.array(hex_to_bgr(GOAL_COLOR), dtype=np.float32),
        }

        walls: list[tuple[int, int]] = []
        start: tuple[int, int] | None = None
        goal: tuple[int, int] | None = None

        for r in range(data.rows):
            for c in range(data.cols):
                cx0 = int(x0 + (c + 0.25) * cw)
                cx1 = int(x0 + (c + 0.75) * cw)
                cy0 = int(y0 + (r + 0.25) * ch)
                cy1 = int(y0 + (r + 0.75) * ch)
                patch = img[cy0:cy1, cx0:cx1]
                # Use corner strip inside patch to avoid white 'S'/'G' text in the middle
                corner = patch[: max(2, patch.shape[0] // 3), : max(2, patch.shape[1] // 3)]
                med = np.median(corner.reshape(-1, 3), axis=0).astype(np.float32)
                kind = min(ref_colors, key=lambda k: float(np.linalg.norm(med - ref_colors[k])))
                if kind == "wall":
                    walls.append((r, c))
                elif kind == "start":
                    start = (r, c)
                elif kind == "goal":
                    goal = (r, c)

        if start is None or goal is None:
            return {"answer": None, "ocr_available": ocr_ok, "ocr_labels": ocr_tokens, "error": "Start or Goal cell missed by OpenCV."}

        re_q = _solve_grid(data.rows, data.cols, walls, start, goal, spec.question.template_id)
        return {
            "answer": re_q.gold_answer,
            "cv_walls": len(walls),
            "ocr_available": ocr_ok,
            "ocr_labels": ocr_tokens,
        }

    def mutate_counterfactual(
        self, spec: BaseSceneSpec
    ) -> tuple[BaseSceneSpec, str, str] | None:
        payload = dict(spec.payload)
        walls = [tuple(w) for w in payload["walls"]]
        rows, cols = payload["rows"], payload["cols"]
        start = tuple(payload["start"])
        goal = tuple(payload["goal"])
        depth = spec.knobs.question_depth

        if depth == "lookup":
            if walls:
                rem = walls.pop()
                desc = f"Remove wall at {rem}"
            else:
                return None
            prop = "walls"
        elif depth == "comparison":
            top_w = sum(1 for r, _ in walls if r < rows // 2)
            bot_w = sum(1 for r, _ in walls if r >= rows // 2)
            target_half = range(rows // 2, rows) if top_w > bot_w else range(0, rows // 2)
            diff = abs(top_w - bot_w) + 1
            added = 0
            for r in target_half:
                for c in range(cols):
                    if (r, c) not in walls and (r, c) not in (start, goal):
                        trial = set(walls) | {(r, c)}
                        if _grid_bfs(rows, cols, trial, start, goal)[0] is not None:
                            walls.append((r, c))
                            added += 1
                            if added >= diff:
                                break
                if added >= diff:
                    break
            if added < diff:
                return None
            desc = f"Add {added} wall(s) to flip majority half"
            prop = "walls"
        else:
            # Remove a wall or add a wall adjacent to start to change shortest path / reachability
            open_cells = [
                (r, c)
                for r in range(rows)
                for c in range(cols)
                if (r, c) not in walls and (r, c) not in (start, goal)
            ]
            base_ans = spec.question.gold_answer
            changed = False
            for cell in open_cells:
                trial = walls + [cell]
                if _grid_bfs(rows, cols, set(trial), start, goal)[0] is None:
                    continue
                cand_q = _solve_grid(rows, cols, trial, start, goal, spec.question.template_id)
                if cand_q.gold_answer != base_ans:
                    walls = trial
                    desc = f"Place wall at {cell}"
                    prop = "walls"
                    changed = True
                    break
            if not changed and walls:
                for idx in range(len(walls)):
                    trial = walls[:idx] + walls[idx + 1 :]
                    cand_q = _solve_grid(rows, cols, trial, start, goal, spec.question.template_id)
                    if cand_q.gold_answer != base_ans:
                        desc = f"Remove wall at {walls[idx]}"
                        walls = trial
                        prop = "walls"
                        changed = True
                        break
            if not changed:
                return None

        payload["walls"] = [list(w) for w in walls]
        mutated = self.rebuild_question(spec.model_copy(update={"payload": payload}))
        if mutated.question.gold_answer == spec.question.gold_answer:
            return None
        return mutated, desc, prop


register_family(GridFamily())
