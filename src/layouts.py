"""Persist a visual layout for an original graph across lab and kernel restarts."""

import hashlib
import json
import os
import tempfile
from functools import lru_cache
from pathlib import Path

from .config import resolve
from .data import load_graph
from .runner import view_graph
from .storage import scratch_root


@lru_cache(maxsize=2)
def _cora_preview(graph):
    cfg = resolve({"graph": graph})
    return view_graph(cfg, load_graph(cfg))


def _topology_key(graph):
    n, edges = graph["n"], graph["edges"]
    if (
        type(n) is not int
        or not 1 <= n <= 10_000
        or not isinstance(edges, list)
        or len(edges) > 50_000
    ):
        raise ValueError("Layout exceeds the lab graph limits")
    pairs = []
    for edge in edges:
        if (
            not isinstance(edge, list)
            or len(edge) != 2
            or any(type(v) is not int or not 0 <= v < n for v in edge)
        ):
            raise ValueError("Invalid layout edge")
        pairs.append(tuple(sorted(edge)))
    # Original row IDs and undirected edges, independent of frame, method,
    # dataset display name and ordering of the edge list.
    canonical = json.dumps([n, sorted(pairs)], separators=(",", ":")).encode()
    return hashlib.sha256(canonical).hexdigest()


def _validate(layout, n):
    if not isinstance(layout, dict):
        raise TypeError("Missing layout")
    ids, coords, communities = layout["ids"], layout["xy"], layout["communities"]
    if (
        not isinstance(ids, list)
        or not 1 <= len(ids) <= min(320, n)
        or any(type(i) is not int or not 0 <= i < n for i in ids)
        or len(set(ids)) != len(ids)
        or not isinstance(coords, list)
        or len(coords) != len(ids)
        or type(communities) is not int
        or not 1 <= communities <= n
    ):
        raise ValueError("Invalid layout node IDs or community count")
    for point in coords:
        if (
            not isinstance(point, list)
            or len(point) != 2
            or any(type(v) not in (float, int) or not 0 <= v <= 1 for v in point)
        ):
            raise ValueError("Invalid layout coordinates")
    return {"ids": ids, "xy": coords, "communities": communities}


def layout_request(request):
    if not isinstance(request, dict) or not isinstance(request.get("graph"), dict):
        raise TypeError("A graph is required for the layout")
    action = request["action"]
    if action not in ("get", "save", "reset"):
        raise ValueError("Unknown layout action")
    graph = request["graph"]
    response = {"layout": None}
    if graph.get("preview") is True:
        if graph.get("id") not in ("cora", "cora-tunedgnn"):
            raise ValueError("Unknown graph preview")
        graph = _cora_preview(graph["id"])
        response["graph"] = graph
    path = scratch_root() / "layouts" / (_topology_key(graph) + ".json")
    if action == "reset":
        path.unlink(missing_ok=True)
    elif action == "get":
        try:
            response["layout"] = _validate(json.loads(path.read_text()), graph["n"])
        except FileNotFoundError:
            pass
    else:
        value = _validate(request["layout"], graph["n"])
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            dir=path.parent, mode="w", delete=False
        ) as file:
            tmp = Path(file.name)
            try:
                json.dump(value, file, allow_nan=False, separators=(",", ":"))
                file.flush()
                os.replace(tmp, path)
            finally:
                tmp.unlink(missing_ok=True)
        response["layout"] = value
    return response
