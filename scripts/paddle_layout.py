"""PP-DocLayoutV4 ONNX layout detection + reading order for PaddleOCR-VL base test.

The PaddleOCR-VL-1.8 HuggingFace checkpoint is an element-level recognizer; its
official page pipeline pairs it with the PP-DocLayoutV4 layout model.  This
module runs the public ONNX export of PP-DocLayoutV4 (no paddle install
required) and decodes its detection quads + reading-order heads using the same
post-processing rules as the upstream model card / transformers implementation.

Input image is resized to 800x800 (BICUBIC), rescaled to [0,1] and passed as
NCHW; ONNX returns:
  fetch_name_0 [300,10]  label_id, score, 4 quad points (x,y)*4 (800 space)
  fetch_name_1 [300]     (unused / aux)
  fetch_name_2 [1,300]   query index for each detection row
  fetch_name_3 [1,300,300] relative-order logits
  fetch_name_4 [1,300,300] successor-order logits
  fetch_name_5 [1,5]     page geometry (not used here)
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
from PIL import Image

LAYOUT_LABELS = [
    "abstract", "algorithm", "aside_text", "chart", "content",
    "display_formula", "doc_title", "figure_title", "footer", "footer_image",
    "footnote", "formula_number", "header", "header_image", "image",
    "inline_formula", "number", "paragraph_title", "reference",
    "reference_content", "seal", "table", "text", "vertical_text",
    "vision_footnote",
]
QUAD_CATEGORIES_SKIP = {
    "inline_formula", "image", "chart", "seal", "header_image", "footer_image",
}


def _find_cycle(num_nodes: int, edges: dict[tuple[int, int], float]):
    graph: dict[int, list[int]] = defaultdict(list)
    for a, b in edges:
        graph[a].append(b)
    visited = [False] * num_nodes
    on_path = [False] * num_nodes

    def visit(node: int, path: list[int]):
        visited[node] = True
        on_path[node] = True
        path.append(node)
        for nb in graph[node]:
            if not visited[nb]:
                cyc = visit(nb, path)
                if cyc is not None:
                    return cyc
            elif on_path[nb]:
                return path[path.index(nb):]
        path.pop()
        on_path[node] = False
        return None

    for node in range(num_nodes):
        if not visited[node]:
            cyc = visit(node, [])
            if cyc is not None:
                return cyc
    return None


def _remove_cycles(num_nodes: int, edges: dict[tuple[int, int], float]):
    edges = dict(edges)
    while True:
        cyc = _find_cycle(num_nodes, edges)
        if cyc is None:
            return list(edges)
        cycle_edges = list(zip(cyc, cyc[1:] + cyc[:1]))
        weakest = min(cycle_edges, key=edges.__getitem__)
        del edges[weakest]


def _components(num_nodes: int, edges: list[tuple[int, int]]) -> list[list[int]]:
    adj: dict[int, list[int]] = defaultdict(list)
    for a, b in edges:
        adj[a].append(b)
        adj[b].append(a)
    seen = set()
    comps = []
    for i in range(num_nodes):
        if i in seen:
            continue
        stack = [i]
        seen.add(i)
        comp = []
        while stack:
            node = stack.pop()
            comp.append(node)
            for nb in adj[node]:
                if nb not in seen:
                    seen.add(nb)
                    stack.append(nb)
        comps.append(comp)
    return comps


def _topological_sort(num_nodes: int, edges: list[tuple[int, int]], scores: np.ndarray) -> list[int]:
    in_deg = [0] * num_nodes
    graph: dict[int, list[int]] = defaultdict(list)
    for a, b in edges:
        graph[a].append(b)
        in_deg[b] += 1
    candidates = [i for i in range(num_nodes) if in_deg[i] == 0]
    order: list[int] = []
    while candidates:
        if len(candidates) == 1:
            best = candidates[0]
        else:
            best = None
            best_score = -1.0
            for cand in candidates:
                score = sum(scores[cand][other] for other in candidates if other != cand)
                if score > best_score or (score == best_score and (best is None or cand < best)):
                    best_score = score
                    best = cand
        candidates.remove(best)
        order.append(best)
        for nb in graph[best]:
            in_deg[nb] -= 1
            if in_deg[nb] == 0:
                candidates.append(nb)
    if len(order) < num_nodes:
        missing = set(order)
        order.extend(i for i in range(num_nodes) if i not in missing)
    return order


def decode_reading_order(relative_logits: np.ndarray, successor_logits: np.ndarray) -> np.ndarray:
    """Return 0-based reading-order ranks for boxes (matches PaddleX decoder)."""
    n = successor_logits.shape[0]
    if n <= 1:
        return np.zeros(n, dtype=np.int64)
    edges = {
        (i, j): float(successor_logits[i][j])
        for i in range(n) for j in range(n)
        if i != j and successor_logits[i][j] > 0
    }
    dag_edges = _remove_cycles(n, edges)
    comps = _components(n, dag_edges)
    rel = np.asarray(relative_logits, dtype=np.float64)
    succ = np.asarray(successor_logits, dtype=np.float64)
    del succ
    relative_scores = np.where(
        rel >= 0,
        1.0 / (1.0 + np.exp(-np.abs(rel))),
        np.exp(-np.abs(rel)) / (1.0 + np.exp(-np.abs(rel))),
    )
    np.fill_diagonal(relative_scores, 0.0)
    node_votes = relative_scores.sum(axis=0)
    comp_orders = []
    for comp in comps:
        if len(comp) == 1:
            comp_orders.append(list(comp))
            continue
        nodes = sorted(comp)
        local_index = {node: idx for idx, node in enumerate(nodes)}
        local_edges = [
            (local_index[i], local_index[j])
            for i, j in dag_edges if i in local_index and j in local_index
        ]
        local_scores = relative_scores[np.ix_(nodes, nodes)]
        local_order = _topological_sort(len(nodes), local_edges, local_scores)
        comp_orders.append([nodes[idx] for idx in local_order])
    comp_orders.sort(key=lambda comp: float(np.mean(node_votes[comp])))
    ranks = np.zeros(n, dtype=np.int64)
    for rank, node in enumerate(node for comp in comp_orders for node in comp):
        ranks[node] = rank
    return ranks


class LayoutDetector:
    def __init__(self, onnx_path: str | Any, input_size: int = 800):
        import onnxruntime as ort

        ort.set_default_logger_severity(3)
        self.session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        self.input_size = input_size

    def detect(self, image: Image.Image, threshold: float = 0.5) -> list[dict[str, Any]]:
        img = image.convert("RGB")
        width, height = img.size
        size = self.input_size
        arr = np.asarray(
            img.resize((size, size), Image.Resampling.BICUBIC), dtype=np.float32
        ) * (1.0 / 255.0)
        arr = arr.transpose(2, 0, 1)[None]
        feeds = {
            "image": arr,
            "im_shape": np.array([[size, size]], dtype=np.float32),
            "scale_factor": np.array([[1.0, 1.0]], dtype=np.float32),
        }
        o0, _o1, o2, o3, o4, _o5 = self.session.run(None, feeds)
        keep = [i for i in range(o0.shape[0]) if float(o0[i, 1]) >= threshold]
        if not keep:
            return []
        # o2 maps each top-k row to its original query index; decode ranks on
        # unique queries, then sort kept rows by rank.
        query_indices = [int(o2[0][i]) for i in keep]
        unique_q = sorted(set(query_indices))
        qpos = {q: idx for idx, q in enumerate(unique_q)}
        rel = o3[0][np.ix_(unique_q, unique_q)]
        succ = o4[0][np.ix_(unique_q, unique_q)]
        ranks_u = decode_reading_order(rel, succ)
        ranks = [int(ranks_u[qpos[q]]) for q in query_indices]
        rows = list(zip(keep, ranks))
        rows.sort(key=lambda item: (item[1], -float(o0[item[0], 1])))
        elements = []
        for row_idx, rank in rows:
            rec = o0[row_idx]
            label_id = int(rec[0])
            if label_id < 0 or label_id >= len(LAYOUT_LABELS):
                continue
            score = float(rec[1])
            quad = np.asarray(rec[2:10], dtype=np.float64).reshape(4, 2)
            poly_px = [[float(x / size * width), float(y / size * height)] for x, y in quad]
            xs = [p[0] for p in poly_px]
            ys = [p[1] for p in poly_px]
            x1 = max(0.0, min(float(width), min(xs)))
            y1 = max(0.0, min(float(height), min(ys)))
            x2 = max(0.0, min(float(width), max(xs)))
            y2 = max(0.0, min(float(height), max(ys)))
            if x2 - x1 < 1 or y2 - y1 < 1:
                continue
            bbox1000 = [
                max(0, min(998, int(round(x1 / width * 1000)))),
                max(0, min(998, int(round(y1 / height * 1000)))),
                max(1, min(999, int(round(x2 / width * 1000)))),
                max(1, min(999, int(round(y2 / height * 1000)))),
            ]
            if bbox1000[2] <= bbox1000[0] or bbox1000[3] <= bbox1000[1]:
                continue
            elements.append({
                "rank": int(rank),
                "category": LAYOUT_LABELS[label_id],
                "score": round(score, 4),
                "poly_px": poly_px,
                "bbox_px": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                "bbox1000": bbox1000,
            })
        return elements
