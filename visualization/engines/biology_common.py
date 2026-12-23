from pathlib import Path
from functools import lru_cache
import json
import hashlib

ASPECTS = {
    "BP": "BP",
    "MF": "MF",
    "CC": "CC",
    "biological_process": "BP",
    "molecular_function": "MF",
    "cellular_component": "CC",
}
ROOTS = {"GO:0008150", "GO:0005575", "GO:0003674"}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    temporary.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


class Ontology:
    """Active GO IDs, aliases, names and typed is_a/part_of edges only."""

    def __init__(self, path):
        self.path = Path(path).resolve()
        self.nodes = {}
        self.aliases = {}
        current = None

        def flush():
            if current and "id" in current and not current.get("obsolete"):
                self.nodes[current["id"]] = current.copy()

        for raw in Path(path).read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if line.startswith("["):
                flush()
                current = {"parents": [], "aliases": []} if line == "[Term]" else None
            elif current is not None:
                if line.startswith("id: "):
                    current["id"] = line[4:]
                elif line.startswith("name: "):
                    current["name"] = line[6:]
                elif line.startswith("namespace: "):
                    current["aspect"] = ASPECTS.get(line[11:])
                elif line.startswith("alt_id: "):
                    current["aliases"].append(line[8:])
                elif line == "is_obsolete: true":
                    current["obsolete"] = True
                elif line.startswith("is_a: "):
                    current["parents"].append((line.split()[1], "is_a"))
                elif line.startswith("relationship: part_of "):
                    current["parents"].append((line.split()[2], "part_of"))
        flush()
        self.nodes = {g: n for g, n in self.nodes.items() if n.get("aspect")}
        for g, n in self.nodes.items():
            for alias in n["aliases"]:
                if alias in self.nodes or alias in self.aliases:
                    raise ValueError("Ambiguous GO alias " + alias)
                self.aliases[alias] = g
        # Reject cyclic propagation graphs before a cached ancestor traversal.
        import networkx as nx

        graph = nx.DiGraph()
        graph.add_nodes_from(self.nodes)
        graph.add_edges_from(
            (g, p)
            for g, n in self.nodes.items()
            for p, _ in n["parents"]
            if p in self.nodes and n["aspect"] == self.nodes[p]["aspect"]
        )
        if not nx.is_directed_acyclic_graph(graph):
            raise ValueError("Cyclic GO propagation graph")

    def canonical(self, go):
        go = self.aliases.get(go, go)
        if go not in self.nodes:
            raise ValueError("Unknown or obsolete GO ID: " + go)
        return go

    @lru_cache(maxsize=None)
    def ancestors(self, go):
        seen = {go}
        pending = [go]
        while pending:
            for parent, _ in self.nodes[pending.pop()]["parents"]:
                if (
                    parent in self.nodes
                    and parent not in seen
                    and self.nodes[parent]["aspect"] == self.nodes[go]["aspect"]
                ):
                    seen.add(parent)
                    pending.append(parent)
        return frozenset(seen)

    @lru_cache(maxsize=None)
    def depth(self, go):
        parents = [
            p
            for p, _ in self.nodes[go]["parents"]
            if p in self.nodes and self.nodes[p]["aspect"] == self.nodes[go]["aspect"]
        ]
        return 0 if not parents else 1 + min(self.depth(p) for p in parents)
