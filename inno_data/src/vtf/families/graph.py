"""Directed graph / flowchart task family with degree, reachability, and shortest-path Q&A."""

from __future__ import annotations

import math
from collections import deque
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle
from pydantic import BaseModel

from vtf.core.renderer import RenderedArtifacts, deterministic_style, render_figure
from vtf.core.rng import make_rng
from vtf.core.schema import BaseSceneSpec, DifficultyKnobs, QuestionSpec
from vtf.families.base import TaskFamily, register_family
from vtf.verify.ambiguity import check_distinct_labels, check_unique_extrema
from vtf.verify.cv_ocr import color_mask, decode_png, ocr_extract_tokens
from vtf.verify.svg_inspector import element_bbox, element_points, find_elements_by_id_prefix

NODE_NAMES = ["Gateway", "AuthSvc", "Cache", "Broker", "Worker", "Catalog", "Monitor", "Sink"]
GRAPH_TITLES = [
    "Microservice Request Topology",
    "Streaming ETL Pipeline DAG",
    "Zero-Trust Service Dependency Graph",
]
NODE_COLOR = "#1f77b4"
ARROW_TIP_COLOR = "#d62728"


class GraphPayload(BaseModel):
    """Structured scene spec for a directed graph / flowchart."""

    nodes: list[str]
    positions: list[tuple[float, float]]
    edges: list[tuple[int, int]]  # directed (u_idx, v_idx)
    distractor_edges: int = 0


def _bfs_distance(n: int, edges: list[tuple[int, int]], src: int, dst: int) -> int | None:
    adj: list[list[int]] = [[] for _ in range(n)]
    for u, v in edges:
        adj[u].append(v)
    q = deque([(src, 0)])
    seen = {src}
    while q:
        cur, dist = q.popleft()
        if cur == dst:
            return dist
        for nxt in adj[cur]:
            if nxt not in seen:
                seen.add(nxt)
                q.append((nxt, dist + 1))
    return None


def _reachable_within_k(n: int, edges: list[tuple[int, int]], src: int, k: int) -> int:
    adj: list[list[int]] = [[] for _ in range(n)]
    for u, v in edges:
        adj[u].append(v)
    q = deque([(src, 0)])
    seen = {src}
    while q:
        cur, dist = q.popleft()
        if dist == k:
            continue
        for nxt in adj[cur]:
            if nxt not in seen:
                seen.add(nxt)
                q.append((nxt, dist + 1))
    return len(seen) - 1


def _solve_graph(
    nodes: list[str],
    edges: list[tuple[int, int]],
    template_id: str,
    src_idx: int,
    dst_idx: int,
) -> QuestionSpec:
    n = len(nodes)
    out_deg = [sum(1 for u, _ in edges if u == i) for i in range(n)]
    in_deg = [sum(1 for _, v in edges if v == i) for i in range(n)]
    tot_deg = [in_deg[i] + out_deg[i] for i in range(n)]

    if template_id == "graph_lookup":
        return QuestionSpec(
            question_id=f"{template_id}_{nodes[src_idx]}",
            template_id=template_id,
            depth="lookup",
            prompt=f"How many outgoing arrows (red tips) leave node '{nodes[src_idx]}'? Answer with an integer.",
            answer_type="number",
            gold_answer=str(out_deg[src_idx]),
            numeric_value=float(out_deg[src_idx]),
            tolerance=0.0,
        )
    if template_id == "graph_comparison":
        best = int(np.argmax(tot_deg))
        return QuestionSpec(
            question_id=f"{template_id}_max_deg",
            template_id=template_id,
            depth="comparison",
            prompt="Which node has the highest total number of connected edges (incoming + outgoing)?",
            answer_type="string",
            gold_answer=nodes[best],
            choices=list(nodes),
        )
    if template_id == "graph_arithmetic":
        dist = _bfs_distance(n, edges, src_idx, dst_idx)
        ans = -1 if dist is None else dist
        return QuestionSpec(
            question_id=f"{template_id}_{nodes[src_idx]}_{nodes[dst_idx]}",
            template_id=template_id,
            depth="arithmetic",
            prompt=(
                f"Following directed arrows (toward red tips), what is the shortest path length "
                f"(number of edges) from '{nodes[src_idx]}' to '{nodes[dst_idx]}'? Answer with an integer (-1 if unreachable)."
            ),
            answer_type="number",
            gold_answer=str(ans),
            numeric_value=float(ans),
            tolerance=0.0,
        )
    reach2 = _reachable_within_k(n, edges, src_idx, 2)
    return QuestionSpec(
        question_id=f"graph_multi_hop_{nodes[src_idx]}",
        template_id="graph_multi_hop",
        depth="multi_hop",
        prompt=(
            f"Starting from '{nodes[src_idx]}' and following directed arrows, how many distinct other nodes "
            "can be reached in at most 2 steps? Answer with an integer."
        ),
        answer_type="number",
        gold_answer=str(reach2),
        numeric_value=float(reach2),
        tolerance=0.0,
    )


class GraphFamily(TaskFamily):
    """Directed graph / flowchart task family."""

    name = "graph"

    def make_title(self, seed: int, knobs: DifficultyKnobs) -> str:
        return GRAPH_TITLES[seed % len(GRAPH_TITLES)]

    def sample_payload(self, seed: int, knobs: DifficultyKnobs) -> dict[str, Any]:
        py_rng, _ = make_rng(seed)
        n = max(4, min(knobs.n_elements, len(NODE_NAMES), 8))
        nodes = list(NODE_NAMES[:n])

        # Convex regular polygon layout guarantees no three nodes are collinear
        rot = math.radians(knobs.rotation_deg)
        positions = [
            (round(50.0 + 36.0 * math.cos(rot + 2 * math.pi * i / n), 2), round(50.0 + 36.0 * math.sin(rot + 2 * math.pi * i / n), 2))
            for i in range(n)
        ]

        edges: set[tuple[int, int]] = set()
        # Ensure connected backbone path so shortest paths exist cleanly
        order = list(range(n))
        py_rng.shuffle(order)
        for a, b in zip(order, order[1:]):
            edges.add((a, b))
        # Add extra non-bidirectional edges for branching & unique max degree
        extra_count = min(n, 2 + int(round(knobs.clutter_level * 3)) + knobs.n_distractors)
        attempts = 0
        while len(edges) < (n - 1) + extra_count and attempts < 60:
            attempts += 1
            u, v = py_rng.sample(range(n), 2)
            if (u, v) not in edges and (v, u) not in edges:
                edges.add((u, v))

        # Ensure unique maximum total degree for unambiguous comparison questions
        edge_list = sorted(edges)
        tot_deg = [sum(1 for u, v in edge_list if u == i or v == i) for i in range(n)]
        top_two = sorted(tot_deg)[-2:]
        if top_two[0] == top_two[1]:
            # Promote the highest-degree node u by connecting to the lowest-degree non-neighbor v
            u = max(range(n), key=lambda i: tot_deg[i])
            candidates = sorted(
                (v for v in range(n) if v != u and (u, v) not in edges and (v, u) not in edges),
                key=lambda v: tot_deg[v],
            )
            if candidates:
                edges.add((u, candidates[0]))
            else:
                # u already has max possible degree n-1; drop an edge from a tied runner-up (not u)
                runner = [i for i in sorted(range(n), key=lambda i: tot_deg[i], reverse=True) if i != u][0]
                for e in sorted(edges):
                    if runner in e and u not in e:
                        edges.remove(e)
                        break

        edge_list = sorted(edges)
        src_idx = order[0]
        dst_idx = order[min(len(order) - 1, 2)]

        payload = GraphPayload(
            nodes=nodes,
            positions=positions,
            edges=edge_list,
            distractor_edges=knobs.n_distractors,
        ).model_dump()
        payload["_q_params"] = {"src_idx": src_idx, "dst_idx": dst_idx}
        return payload

    def _template_for_depth(self, depth: str) -> str:
        return {
            "lookup": "graph_lookup",
            "comparison": "graph_comparison",
            "arithmetic": "graph_arithmetic",
            "multi_hop": "graph_multi_hop",
        }[depth]

    def solve(self, payload: dict[str, Any], knobs: DifficultyKnobs, seed: int) -> QuestionSpec:
        data = GraphPayload.model_validate(payload)
        qp = payload.get("_q_params", {})
        n = len(data.nodes)
        return _solve_graph(
            nodes=data.nodes,
            edges=data.edges,
            template_id=self._template_for_depth(knobs.question_depth),
            src_idx=int(qp.get("src_idx", 0)) % n,
            dst_idx=int(qp.get("dst_idx", 1)) % n,
        )

    def render(self, spec: BaseSceneSpec) -> RenderedArtifacts:
        data = GraphPayload.model_validate(spec.payload)
        node_r = 7.2

        with deterministic_style(spec.knobs.font_family):
            fig, ax = plt.subplots(figsize=(6.4, 6.4))
            ax.set_xlim(0, 100)
            ax.set_ylim(0, 100)
            ax.set_aspect("equal")
            ax.axis("off")

            # Draw edges as crisp dark lines + red directional dot near destination node
            for e_idx, (u, v) in enumerate(data.edges):
                x0, y0 = data.positions[u]
                x1, y1 = data.positions[v]
                dx, dy = x1 - x0, y1 - y0
                dist = math.hypot(dx, dy)
                ux, uy = dx / dist, dy / dist
                sx, sy = x0 + ux * (node_r + 0.5), y0 + uy * (node_r + 0.5)
                ex, ey = x1 - ux * (node_r + 1.0), y1 - uy * (node_r + 1.0)
                line = ax.plot([sx, ex], [sy, ey], color="#222222", linewidth=2.0, zorder=2)[0]
                line.set_gid(f"vtf_edge_{u}_{v}")
                # Red directional arrowhead marker at destination end
                tip = Circle((ex, ey), 1.4, facecolor=ARROW_TIP_COLOR, edgecolor="none", zorder=4)
                tip.set_gid(f"vtf_tip_{u}_{v}")
                ax.add_patch(tip)

            for i, (name, (cx, cy)) in enumerate(zip(data.nodes, data.positions)):
                circ = Circle((cx, cy), node_r, facecolor=NODE_COLOR, edgecolor="#111111", linewidth=1.6, zorder=5)
                circ.set_gid(f"vtf_node_{i}")
                ax.add_patch(circ)
                ax.text(cx, cy, name, ha="center", va="center", fontsize=9, fontweight="bold", color="#ffffff", zorder=6)

            ax.set_title(spec.title, fontsize=12, fontweight="bold", pad=8)
            fig.tight_layout()
            return render_figure(fig)

    def check_ambiguity(self, spec: BaseSceneSpec) -> list[str]:
        data = GraphPayload.model_validate(spec.payload)
        issues = check_distinct_labels(data.nodes)
        if spec.knobs.question_depth == "comparison":
            tot_deg = sorted(sum(1 for u, v in data.edges if u == i or v == i) for i in range(len(data.nodes)))
            if len(tot_deg) >= 2 and tot_deg[-1] == tot_deg[-2]:
                issues.append("Ambiguous maximum in node degrees: top two nodes tied.")
        return issues

    def verify_svg(self, spec: BaseSceneSpec, svg_text: str) -> dict[str, Any]:
        data = GraphPayload.model_validate(spec.payload)
        n = len(data.nodes)
        nodes_map = find_elements_by_id_prefix(svg_text, "vtf_node_")
        edges_map = find_elements_by_id_prefix(svg_text, "vtf_edge_")
        tips_map = find_elements_by_id_prefix(svg_text, "vtf_tip_")

        if len(nodes_map) != n:
            return {"answer": None, "error": f"Expected {n} SVG nodes, found {len(nodes_map)}."}

        centers: list[tuple[float, float]] = []
        for i in range(n):
            box = element_bbox(nodes_map[f"vtf_node_{i}"])
            if box is None:
                return {"answer": None, "error": f"Missing bbox for SVG node {i}."}
            centers.append((box.cx, box.cy))

        def nearest_node(pt: tuple[float, float]) -> int:
            return min(range(n), key=lambda i: (pt[0] - centers[i][0]) ** 2 + (pt[1] - centers[i][1]) ** 2)

        reconstructed_edges: list[tuple[int, int]] = []
        for eid, e_nodes in edges_map.items():
            pts = element_points(e_nodes)
            if len(pts) < 2:
                continue
            p_a, p_b = pts[0], pts[-1]
            tip_id = eid.replace("vtf_edge_", "vtf_tip_")
            if tip_id in tips_map:
                tbox = element_bbox(tips_map[tip_id])
                if tbox is not None:
                    tx, ty = tbox.cx, tbox.cy
                    if math.hypot(p_a[0] - tx, p_a[1] - ty) < math.hypot(p_b[0] - tx, p_b[1] - ty):
                        p_a, p_b = p_b, p_a
            u, v = nearest_node(p_a), nearest_node(p_b)
            if u != v:
                reconstructed_edges.append((u, v))

        qp = spec.payload.get("_q_params", {})
        re_q = _solve_graph(
            nodes=data.nodes,
            edges=reconstructed_edges,
            template_id=spec.question.template_id,
            src_idx=int(qp.get("src_idx", 0)) % n,
            dst_idx=int(qp.get("dst_idx", 1)) % n,
        )
        return {"answer": re_q.gold_answer, "svg_edges": len(reconstructed_edges)}

    def verify_cv_ocr(self, spec: BaseSceneSpec, png_bytes: bytes) -> dict[str, Any]:
        data = GraphPayload.model_validate(spec.payload)
        img = decode_png(png_bytes)
        ocr_ok, ocr_tokens = ocr_extract_tokens(img)

        # Detect blue node blobs via OpenCV
        import cv2

        node_mask = color_mask(img, NODE_COLOR, tolerance=25)
        cnts, _ = cv2.findContours(node_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        blobs = [c for c in cnts if cv2.contourArea(c) > 200]
        if len(blobs) != len(data.nodes):
            return {
                "answer": None,
                "detected_nodes": len(blobs),
                "ocr_available": ocr_ok,
                "ocr_labels": ocr_tokens,
                "error": f"Expected {len(data.nodes)} node blobs, found {len(blobs)}.",
            }

        # Match detected pixel centroids to angular positions around graph center
        detected_centers: list[tuple[float, float]] = []
        for c in blobs:
            M = cv2.moments(c)
            detected_centers.append((M["m10"] / M["m00"], M["m01"] / M["m00"]))

        # Map each node index using relative normalized position inside bounding square
        xs_spec = [p[0] for p in data.positions]
        ys_spec = [p[1] for p in data.positions]
        gx_c = float(np.mean([p[0] for p in detected_centers]))
        gy_c = float(np.mean([p[1] for p in detected_centers]))
        sx_c = float(np.mean(xs_spec))
        sy_c = float(np.mean(ys_spec))

        # Match by angle from centroid (note: image Y is flipped relative to matplotlib Y)
        def spec_ang(x: float, y: float) -> float:
            return math.atan2(y - sy_c, x - sx_c)

        def img_ang(x: float, y: float) -> float:
            return math.atan2(-(y - gy_c), x - gx_c)

        matched_centers: list[tuple[float, float]] = []
        for x, y in data.positions:
            sa = spec_ang(x, y)
            best_c = min(
                detected_centers,
                key=lambda pt: abs((img_ang(pt[0], pt[1]) - sa + math.pi) % (2 * math.pi) - math.pi),
            )
            matched_centers.append(best_c)

        # Check every candidate pair (u, v) for dark edge line + red directional dot near v
        gray = img.mean(axis=2)
        dark_mask = gray < 70
        tip_mask = color_mask(img, ARROW_TIP_COLOR, tolerance=28) > 0
        reconstructed_edges: list[tuple[int, int]] = []

        for u in range(len(data.nodes)):
            for v in range(len(data.nodes)):
                if u == v:
                    continue
                x0, y0 = matched_centers[u]
                x1, y1 = matched_centers[v]
                # Sample points along [0.22 .. 0.78] of segment to avoid node circles
                hits = 0
                for t in np.linspace(0.25, 0.75, 15):
                    px = int(round(x0 + t * (x1 - x0)))
                    py = int(round(y0 + t * (y1 - y0)))
                    patch = dark_mask[max(0, py - 2) : py + 3, max(0, px - 2) : px + 3]
                    if patch.any():
                        hits += 1
                if hits < 11:
                    continue
                # Verify red tip exists near the v-end (t in 0.70..0.88)
                tip_hits = 0
                for t in np.linspace(0.68, 0.88, 8):
                    px = int(round(x0 + t * (x1 - x0)))
                    py = int(round(y0 + t * (y1 - y0)))
                    patch = tip_mask[max(0, py - 5) : py + 6, max(0, px - 5) : px + 6]
                    if patch.any():
                        tip_hits += 1
                if tip_hits >= 1:
                    reconstructed_edges.append((u, v))

        qp = spec.payload.get("_q_params", {})
        n = len(data.nodes)
        re_q = _solve_graph(
            nodes=data.nodes,
            edges=reconstructed_edges,
            template_id=spec.question.template_id,
            src_idx=int(qp.get("src_idx", 0)) % n,
            dst_idx=int(qp.get("dst_idx", 1)) % n,
        )
        return {
            "answer": re_q.gold_answer,
            "cv_edges": len(reconstructed_edges),
            "ocr_available": ocr_ok,
            "ocr_labels": ocr_tokens,
        }

    def mutate_counterfactual(
        self, spec: BaseSceneSpec
    ) -> tuple[BaseSceneSpec, str, str] | None:
        payload = dict(spec.payload)
        edges = [tuple(e) for e in payload["edges"]]
        nodes = list(payload["nodes"])
        n = len(nodes)
        qp = dict(payload.get("_q_params", {}))
        src_idx = int(qp.get("src_idx", 0)) % n
        dst_idx = int(qp.get("dst_idx", 1)) % n
        depth = spec.knobs.question_depth

        if depth == "lookup":
            # Add or remove an outgoing edge from src_idx
            existing_out = [e for e in edges if e[0] == src_idx]
            candidates = [v for v in range(n) if v != src_idx and (src_idx, v) not in edges and (v, src_idx) not in edges]
            if candidates:
                v = candidates[0]
                edges.append((src_idx, v))
                desc = f"Add directed edge {nodes[src_idx]} -> {nodes[v]}"
            elif existing_out:
                rem = existing_out[0]
                edges.remove(rem)
                desc = f"Remove directed edge {nodes[rem[0]]} -> {nodes[rem[1]]}"
            else:
                return None
            prop = "edges"
        elif depth == "comparison":
            tot_deg = [sum(1 for u, v in edges if u == i or v == i) for i in range(n)]
            order = sorted(range(n), key=lambda i: tot_deg[i])
            winner, runner = order[-1], order[-2]
            # First try adding edges to runner (preferring non-winner endpoints)
            trial_edges = list(edges)
            for v in range(n):
                if v != runner and (runner, v) not in trial_edges and (v, runner) not in trial_edges:
                    trial_edges.append((runner, v))
                    t_deg = [sum(1 for a, b in trial_edges if a == i or b == i) for i in range(n)]
                    if max(t_deg) == t_deg[runner] and t_deg.count(t_deg[runner]) == 1:
                        edges = trial_edges
                        break
            else:
                # Otherwise remove edges from winner (not incident to runner) until runner leads uniquely
                trial_edges = list(edges)
                for e in list(trial_edges):
                    if winner in e and runner not in e:
                        trial_edges.remove(e)
                        t_deg = [sum(1 for a, b in trial_edges if a == i or b == i) for i in range(n)]
                        if max(t_deg) == t_deg[runner] and t_deg.count(t_deg[runner]) == 1:
                            edges = trial_edges
                            break
                else:
                    return None
            desc = f"Shift graph connectivity so '{nodes[runner]}' overtakes '{nodes[winner]}'"
            prop = "edges"
        elif depth == "arithmetic":
            # Add direct shortcut edge src -> dst (or remove an edge on shortest path)
            if (src_idx, dst_idx) not in edges and (dst_idx, src_idx) not in edges:
                edges.append((src_idx, dst_idx))
                desc = f"Add shortcut edge {nodes[src_idx]} -> {nodes[dst_idx]}"
            else:
                edges = [e for e in edges if e != (src_idx, dst_idx)]
                desc = f"Remove direct edge {nodes[src_idx]} -> {nodes[dst_idx]}"
            prop = "edges"
        else:
            base_r2 = _reachable_within_k(n, edges, src_idx, 2)
            candidates = [v for v in range(n) if v != src_idx and (src_idx, v) not in edges and (v, src_idx) not in edges]
            found = False
            for v in candidates:
                trial = edges + [(src_idx, v)]
                if _reachable_within_k(n, trial, src_idx, 2) != base_r2:
                    edges = trial
                    desc = f"Add edge {nodes[src_idx]} -> {nodes[v]}"
                    prop = "edges"
                    found = True
                    break
            if not found:
                for e in list(edges):
                    trial = [x for x in edges if x != e]
                    if _reachable_within_k(n, trial, src_idx, 2) != base_r2:
                        edges = trial
                        desc = f"Remove edge {nodes[e[0]]} -> {nodes[e[1]]}"
                        prop = "edges"
                        found = True
                        break
            if not found:
                return None

        payload["edges"] = [list(e) for e in edges]
        mutated = self.rebuild_question(spec.model_copy(update={"payload": payload}))
        if mutated.question.gold_answer == spec.question.gold_answer:
            return None
        return mutated, desc, prop


register_family(GraphFamily())
