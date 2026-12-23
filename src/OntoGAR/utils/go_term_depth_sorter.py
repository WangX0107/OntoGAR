"""Utilities for sorting GO term TSV files by ontology depth.

This module is designed to mirror the notebook workflow used to add a GO term
``depth`` column and then sort terms from shallowest to deepest. It operates on
split annotation TSV/CSV files with at least the following columns:

- ``EntryID``
- ``aspect``
- ``term``

The output is a new table with an additional ``depth`` column. When requested,
the table is sorted by ``EntryID``, ``aspect``, ``depth``, and ``term`` so that
terms within each protein/aspect group are ordered by ontology depth.
"""
from __future__ import annotations
import csv
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import DefaultDict, Dict, Iterable, List, Optional, Sequence, Set, Tuple
ASPECT_TO_NAMESPACE = {'MF': 'molecular_function', 'MFO': 'molecular_function', 'BP': 'biological_process', 'BPO': 'biological_process', 'CC': 'cellular_component', 'CCO': 'cellular_component'}
ASPECT_MAP = {'MFO': 'MF', 'BPO': 'BP', 'CCO': 'CC', 'MF': 'MF', 'BP': 'BP', 'CC': 'CC'}

@dataclass(frozen=True)
class GONode:
    go_id: str
    namespace: Optional[str]
    parents: Tuple[str, ...]
    is_obsolete: bool = False

def _parse_obo_graph(obo_path: Path) -> Dict[str, GONode]:
    """Parse GO OBO into a lightweight parent graph.

    Only ``is_a`` and ``relationship: part_of`` edges are used for depth
    computation. This is sufficient for ontology depth sorting and avoids an
    additional networkx dependency.
    """
    nodes: Dict[str, GONode] = {}
    current_id: Optional[str] = None
    current_ns: Optional[str] = None
    current_parents: List[str] = []
    current_obsolete = False

    def flush_current() -> None:
        nonlocal current_id, current_ns, current_parents, current_obsolete
        if current_id:
            nodes[current_id] = GONode(current_id, current_ns, tuple(current_parents), current_obsolete)
        current_id = None
        current_ns = None
        current_parents = []
        current_obsolete = False
    with open(obo_path, 'r', encoding='utf-8') as f:
        for raw_line in f:
            line = raw_line.strip()
            if line == '[Term]':
                flush_current()
            elif line.startswith('id: GO:'):
                current_id = line.split('id:', 1)[1].strip()
            elif line.startswith('namespace:'):
                current_ns = line.split('namespace:', 1)[1].strip()
            elif line == 'is_obsolete: true':
                current_obsolete = True
            elif line.startswith('is_a: GO:'):
                parent = line.split('is_a:', 1)[1].split('!', 1)[0].strip()
                if parent:
                    current_parents.append(parent)
            elif line.startswith('relationship: part_of GO:'):
                parent = line.split('relationship: part_of', 1)[1].split('!', 1)[0].strip()
                if parent:
                    current_parents.append(parent)
            elif not line:
                flush_current()
    flush_current()
    return nodes

def compute_go_depth_map(obo_path: Path) -> Dict[str, int]:
    """Compute shortest depth from the namespace root for every GO term."""
    nodes = _parse_obo_graph(obo_path)
    children: DefaultDict[str, List[str]] = defaultdict(list)
    indegree: DefaultDict[str, int] = defaultdict(int)
    for node in nodes.values():
        for parent in node.parents:
            children[parent].append(node.go_id)
            indegree[node.go_id] += 1
            indegree.setdefault(parent, 0)
    roots_by_namespace: Dict[str, List[str]] = defaultdict(list)
    for go_id, node in nodes.items():
        if not node.is_obsolete and node.namespace in {'molecular_function', 'biological_process', 'cellular_component'} and (not node.parents):
            roots_by_namespace[node.namespace].append(go_id)
    depth: Dict[str, int] = {}
    queue: deque[Tuple[str, int]] = deque()
    for root_ids in roots_by_namespace.values():
        for go_id in root_ids:
            depth[go_id] = 0
            queue.append((go_id, 0))
    while queue:
        go_id, current_depth = queue.popleft()
        for child in children.get(go_id, []):
            next_depth = current_depth + 1
            if child not in depth or next_depth < depth[child]:
                depth[child] = next_depth
                queue.append((child, next_depth))
    return depth

def sort_terms_by_depth(terms: Sequence[str], depth_map: Dict[str, int]) -> List[str]:
    """Sort GO terms by depth, keeping unknown terms last."""
    return sorted(terms, key=lambda go_id: (depth_map.get(go_id, float('inf')), go_id))

def add_depth_column_and_sort_tsv(input_path: Path, output_path: Optional[Path]=None, obo_path: Optional[Path]=None, sort_rows: bool=True) -> Path:
    """Add a depth column to a GO term TSV/CSV file and optionally sort it.

    Args:
        input_path: Source TSV/CSV file containing ``EntryID``, ``aspect``, ``term``.
        output_path: Destination file. Defaults to in-place overwrite.
        obo_path: GO OBO file used to compute depths. If omitted, searches for
            ``go-basic.obo`` next to the input file and then in parent data dirs.
        sort_rows: Whether to sort rows by protein/aspect/depth/term.

    Returns:
        The path written to.
    """
    input_path = Path(input_path)
    output_path = Path(output_path) if output_path is not None else input_path
    if obo_path is None:
        candidates = [input_path.parent / 'go-basic.obo', input_path.parent.parent / 'go-basic.obo', Path('data') / 'go-basic.obo']
        for candidate in candidates:
            if candidate.exists():
                obo_path = candidate
                break
    if obo_path is None:
        raise FileNotFoundError(f'Could not locate go-basic.obo for {input_path}. Provide `obo_path` explicitly.')
    depth_map = compute_go_depth_map(Path(obo_path))
    suffix = input_path.suffix.lower()
    if suffix not in {'.tsv', '.csv'}:
        raise ValueError(f'Unsupported annotation file format: {input_path}')
    delimiter = '\t' if suffix == '.tsv' else ','
    with open(input_path, 'r', newline='') as f:
        reader = csv.DictReader(f, delimiter=delimiter)
        required = {'EntryID', 'aspect', 'term'}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f'Annotation file {input_path} must contain columns {sorted(required)}; got {reader.fieldnames}')
        rows = []
        for row in reader:
            term = (row.get('term') or '').strip()
            aspect = ASPECT_MAP.get((row.get('aspect') or '').strip())
            depth = depth_map.get(term, -1)
            row['depth'] = str(depth)
            if aspect is not None:
                row['aspect'] = aspect
            rows.append(row)
    if sort_rows:
        rows.sort(key=lambda row: (row.get('EntryID', ''), row.get('aspect', ''), int(row.get('depth', '-1')), row.get('term', '')))
    fieldnames = ['EntryID', 'aspect', 'term', 'depth']
    with open(output_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter=delimiter)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, '') for k in fieldnames})
    return output_path

def preprocess_split_terms(split_dir: Path, split_names: Sequence[str]=('train', 'val', 'test'), obo_path: Optional[Path]=None, in_place: bool=True) -> Dict[str, Path]:
    """Process ``{split}_terms.tsv`` files for a dataset split directory."""
    split_dir = Path(split_dir)
    results: Dict[str, Path] = {}
    for split_name in split_names:
        input_path = split_dir / f'{split_name}_terms.tsv'
        if not input_path.exists():
            continue
        output_path = input_path if in_place else split_dir / f'{split_name}_terms_depth.tsv'
        results[split_name] = add_depth_column_and_sort_tsv(input_path=input_path, output_path=output_path, obo_path=obo_path, sort_rows=True)
    return results
