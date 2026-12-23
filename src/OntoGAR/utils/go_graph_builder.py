from __future__ import annotations
import hashlib
import heapq
import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence, Union
import networkx as nx
import torch
from OntoGAR.utils.go_relations import EDGE_RELATION_TO_ID, edge_relation_id
try:
    import obonet
except ImportError:
    obonet = None
ONTOLOGY_RESOURCE_FILENAME = 'go_ontology_resources.pt'
ONTOLOGY_RESOURCE_TYPE = 'OntoGAR_go_ontology'
ONTOLOGY_RESOURCE_VERSION = 8
REQUIRED_RESOURCE_KEYS = ('edge_index', 'edge_type', 'node_mask', 'namespace_ids', 'ia_similarity_keys', 'ia_similarity_values')
ASPECT_TO_NAMESPACE = {'MF': 'molecular_function', 'BP': 'biological_process', 'CC': 'cellular_component'}
NAMESPACE_TO_ID = {'molecular_function': 1, 'biological_process': 2, 'cellular_component': 3}
DEFAULT_ALLOWED_RELATIONS = ('is_a', 'part_of', 'regulates', 'positively_regulates', 'negatively_regulates', 'has_part', 'occurs_in', 'happens_during', 'ends_during')

@dataclass(frozen=True)
class GOGraphCache:
    edge_index: torch.Tensor
    node_mask: torch.Tensor
    ia_similarity_keys: torch.Tensor
    ia_similarity_values: torch.Tensor
    edge_type: Optional[torch.Tensor] = None
    namespace_ids: Optional[torch.Tensor] = None
    metadata: Optional[dict[str, Any]] = None
    resource_path: Optional[Path] = None

def _require_obonet() -> None:
    if obonet is None:
        raise ImportError('`obonet` is required to build GO ontology resources. Install it in the preprocessing environment with `pip install obonet`.')

def _torch_load(path: Path) -> Any:
    try:
        return torch.load(path, map_location='cpu', weights_only=True)
    except TypeError:
        return torch.load(path, map_location='cpu')

def _normalize_token_mapping(tokenizer_or_mapping: Sequence[str] | Mapping[str, int] | object) -> dict[str, int]:
    if isinstance(tokenizer_or_mapping, Mapping):
        source = tokenizer_or_mapping
    elif hasattr(tokenizer_or_mapping, 'token_to_id'):
        source = getattr(tokenizer_or_mapping, 'token_to_id')
    else:
        source = {token: index for index, token in enumerate(tokenizer_or_mapping)}
    mapping = {str(token): int(token_id) for token, token_id in source.items()}
    if not mapping:
        raise ValueError('The tokenizer vocabulary is empty.')
    token_ids = sorted(mapping.values())
    if token_ids != list(range(token_ids[-1] + 1)):
        raise ValueError('Tokenizer IDs must be dense and start at zero.')
    return mapping

def tokenizer_mapping_hash(tokenizer_or_mapping: Sequence[str] | Mapping[str, int] | object) -> str:
    mapping = _normalize_token_mapping(tokenizer_or_mapping)
    encoded = json.dumps(sorted(mapping.items()), ensure_ascii=True, separators=(',', ':')).encode('utf-8')
    return hashlib.sha256(encoded).hexdigest()

def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()

def resolve_ontology_resource_path(path_or_dir: Union[str, Path], filename: str=ONTOLOGY_RESOURCE_FILENAME) -> Path:
    path = Path(path_or_dir)
    return path / filename if path.is_dir() or not path.suffix else path

def _resource_mapping(payload: Mapping[str, Any]) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
    resources = payload.get('resources', payload)
    metadata = payload.get('metadata', {})
    if not isinstance(resources, Mapping):
        raise TypeError('Ontology bundle `resources` must be a mapping.')
    if not isinstance(metadata, Mapping):
        raise TypeError('Ontology bundle `metadata` must be a mapping.')
    return (resources, metadata)

def validate_ontology_resource_bundle(payload: Mapping[str, Any], *, expected_vocab_size: Optional[int]=None, tokenizer_or_mapping: Optional[Sequence[str] | Mapping[str, int] | object]=None) -> dict[str, Any]:
    """Validate a loaded bundle and return normalized CPU tensors."""
    if not isinstance(payload, Mapping):
        raise TypeError('Ontology resource artifact must be a mapping.')
    if payload.get('resource_type') != ONTOLOGY_RESOURCE_TYPE:
        raise ValueError('Unsupported or missing ontology resource_type.')
    if int(payload.get('version', -1)) != ONTOLOGY_RESOURCE_VERSION:
        raise ValueError(f"""Unsupported ontology resource version: {payload.get('version')!r}; expected {ONTOLOGY_RESOURCE_VERSION}.""")
    resources, metadata = _resource_mapping(payload)
    deprecated_weight_keys = sorted((key for key in ('ic_weights', 'ia_weights') if key in resources))
    if deprecated_weight_keys:
        raise ValueError(f"""Ontology resources do not accept IC/IA weight tensors: {deprecated_weight_keys}.""")
    missing = [key for key in REQUIRED_RESOURCE_KEYS if not torch.is_tensor(resources.get(key))]
    if missing:
        raise ValueError(f"""Ontology resource artifact is missing tensors: {missing}""")
    edge_index = resources['edge_index'].long().contiguous()
    node_mask = resources['node_mask'].bool().reshape(-1).contiguous()
    ia_similarity_keys = resources['ia_similarity_keys'].long().reshape(-1).contiguous()
    ia_similarity_values = resources['ia_similarity_values']
    if ia_similarity_values.dtype != torch.uint8:
        raise TypeError('ia_similarity_values must use torch.uint8.')
    ia_similarity_values = ia_similarity_values.reshape(-1).contiguous()
    edge_type = resources.get('edge_type')
    namespace_ids = resources.get('namespace_ids')
    if edge_index.dim() != 2 or edge_index.size(0) != 2:
        raise ValueError('edge_index must have shape [2, num_edges].')
    if expected_vocab_size is None:
        expected_vocab_size = int(metadata.get('vocab_size', node_mask.numel()))
    vocab_size = int(expected_vocab_size)
    if int(metadata.get('vocab_size', vocab_size)) != vocab_size:
        raise ValueError('Ontology resources do not match the expected vocab_size.')
    if node_mask.numel() != vocab_size:
        raise ValueError('node_mask must have vocab_size entries.')
    if ia_similarity_keys.numel() != ia_similarity_values.numel():
        raise ValueError('IA-Cos sparse keys and values must have equal length.')
    if ia_similarity_keys.numel():
        if ia_similarity_keys.min() < 0 or ia_similarity_keys.max() >= vocab_size ** 2:
            raise ValueError('IA-Cos sparse keys are outside the vocabulary pair range.')
        if not bool(torch.all(ia_similarity_keys[1:] > ia_similarity_keys[:-1])):
            raise ValueError('IA-Cos sparse keys must be unique and sorted.')
        if bool((ia_similarity_values == 0).any()):
            raise ValueError('IA-Cos sparse values must be positive.')
    if edge_index.numel() and (edge_index.min() < 0 or edge_index.max() >= vocab_size):
        raise ValueError('edge_index contains token IDs outside the vocabulary.')
    if tokenizer_or_mapping is not None:
        expected_hash = tokenizer_mapping_hash(tokenizer_or_mapping)
        if metadata.get('tokenizer_mapping_hash') != expected_hash:
            raise ValueError('Ontology resources were built for a different tokenizer mapping.')
    normalized: dict[str, Any] = {'edge_index': edge_index, 'node_mask': node_mask, 'ia_similarity_keys': ia_similarity_keys, 'ia_similarity_values': ia_similarity_values, 'metadata': dict(metadata)}
    if edge_type is not None:
        if not torch.is_tensor(edge_type):
            raise TypeError('edge_type must be a tensor when present.')
        edge_type = edge_type.long().reshape(-1).contiguous()
        if edge_type.numel() != edge_index.size(1):
            raise ValueError('edge_type must align one-to-one with edge_index.')
        if edge_type.numel() and (edge_type.min() < 0 or edge_type.max() >= EDGE_RELATION_TO_ID['no_direct_edge']):
            raise ValueError('edge_type must encode is_a, part_of, or other direct edges.')
        normalized['edge_type'] = edge_type
    if namespace_ids is not None:
        if not torch.is_tensor(namespace_ids):
            raise TypeError('namespace_ids must be a tensor when present.')
        namespace_ids = namespace_ids.long().reshape(-1).contiguous()
        if namespace_ids.numel() != vocab_size:
            raise ValueError('namespace_ids must have vocab_size entries.')
        if namespace_ids.numel() and (namespace_ids.min() < 0 or namespace_ids.max() > 3):
            raise ValueError('namespace_ids must use values in 0..3.')
        if (namespace_ids[node_mask] == 0).any():
            raise ValueError('Every ontology node selected by node_mask must have a namespace ID.')
        normalized['namespace_ids'] = namespace_ids
    return normalized

def save_ontology_resource_bundle(resources: Mapping[str, Any], path: Union[str, Path], *, metadata: Mapping[str, Any]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cpu_resources = {key: value.detach().cpu().contiguous() if torch.is_tensor(value) else value for key, value in resources.items() if key not in {'metadata', 'resource_path'}}
    payload = {'resource_type': ONTOLOGY_RESOURCE_TYPE, 'version': ONTOLOGY_RESOURCE_VERSION, 'metadata': dict(metadata), 'resources': cpu_resources}
    validate_ontology_resource_bundle(payload, expected_vocab_size=int(metadata['vocab_size']))
    torch.save(payload, path)
    return path

def load_ontology_resource_bundle(path_or_dir: Union[str, Path], *, expected_vocab_size: Optional[int]=None, tokenizer_or_mapping: Optional[Sequence[str] | Mapping[str, int] | object]=None, filename: str=ONTOLOGY_RESOURCE_FILENAME) -> dict[str, Any]:
    path = resolve_ontology_resource_path(path_or_dir, filename=filename)
    if not path.is_file():
        raise FileNotFoundError(f"""GO ontology resource bundle was not found: {path}""")
    normalized = validate_ontology_resource_bundle(_torch_load(path), expected_vocab_size=expected_vocab_size, tokenizer_or_mapping=tokenizer_or_mapping)
    normalized['resource_path'] = path
    return normalized

def _edge_relation(relation_key: Any, edge_data: Mapping[str, Any]) -> Optional[str]:
    candidates = (relation_key, edge_data.get('relationship'), edge_data.get('type'), edge_data.get('relation'))
    for candidate in candidates:
        if isinstance(candidate, str):
            relation = candidate.split()[0].strip()
            if relation:
                return relation
    return None

def _iter_obo_edges(graph: Any) -> Iterable[tuple[str, str, str]]:
    if graph.is_multigraph():
        iterator = graph.edges(keys=True, data=True)
        for child, parent, relation_key, data in iterator:
            relation = _edge_relation(relation_key, data or {})
            if relation is not None:
                yield (str(child), str(parent), relation)
    else:
        for child, parent, data in graph.edges(data=True):
            relation = _edge_relation(None, data or {})
            if relation is not None:
                yield (str(child), str(parent), relation)

def _normalize_training_annotation_groups(training_annotations: Iterable[Iterable[str]], alt_to_primary: Mapping[str, str], valid_ontology_nodes: set[str]) -> list[tuple[str, ...]]:
    """Canonicalize one annotation set per protein for train-only IC."""
    groups: list[tuple[str, ...]] = []
    for annotations in training_annotations:
        canonical = {alt_to_primary.get(str(term), str(term)) for term in annotations}
        aligned = tuple(sorted(canonical & valid_ontology_nodes))
        if aligned:
            groups.append(aligned)
    if not groups:
        raise ValueError('training_annotations contains no GO terms aligned to the OBO.')
    return groups

def _compute_information_content(annotation_groups: Iterable[Iterable[str]], hierarchy_graph: nx.DiGraph, node_namespaces: Mapping[str, str], *, smoothing: float=1.0) -> tuple[dict[str, float], dict[str, int]]:
    """Compute ancestor-propagated IC without counting a protein twice."""
    if smoothing <= 0:
        raise ValueError('information_content_smoothing must be positive.')
    term_counts: Counter[str] = Counter()
    namespace_group_counts: Counter[str] = Counter()
    for annotations in annotation_groups:
        by_namespace: dict[str, set[str]] = {}
        for term in set(annotations):
            namespace = node_namespaces.get(term)
            if namespace is None or term not in hierarchy_graph:
                continue
            propagated = nx.ancestors(hierarchy_graph, term) | {term}
            by_namespace.setdefault(namespace, set()).update((node for node in propagated if node_namespaces.get(node) == namespace))
        for namespace, propagated in by_namespace.items():
            if not propagated:
                continue
            namespace_group_counts[namespace] += 1
            term_counts.update(propagated)
    information_content: dict[str, float] = {}
    for node, namespace in node_namespaces.items():
        group_count = namespace_group_counts[namespace]
        if group_count == 0:
            information_content[node] = 0.0
            continue
        probability = (term_counts[node] + smoothing) / (group_count + smoothing)
        information_content[node] = -math.log(probability)
    return (information_content, dict(namespace_group_counts))

def _compute_information_accretion(annotation_groups: Iterable[Iterable[str]], hierarchy_graph: nx.DiGraph, node_namespaces: Mapping[str, str], *, smoothing: float) -> dict[str, float]:
    if smoothing <= 0:
        raise ValueError('information_content_smoothing must be positive.')
    node_counts: Counter[str] = Counter()
    parent_counts: Counter[str] = Counter()
    for annotations in annotation_groups:
        propagated = set()
        for term in set(annotations):
            if term in hierarchy_graph:
                propagated.update(nx.ancestors(hierarchy_graph, term))
                propagated.add(term)
        node_counts.update(propagated)
        candidates = set()
        for parent in propagated:
            candidates.update(hierarchy_graph.successors(parent))
        for node in candidates:
            parents = set(hierarchy_graph.predecessors(node))
            if parents and parents.issubset(propagated):
                parent_counts[node] += 1
    values: dict[str, float] = {}
    for node in node_namespaces:
        parents = tuple(hierarchy_graph.predecessors(node))
        if not parents:
            values[node] = 0.0
            continue
        probability = (node_counts[node] + smoothing) / (parent_counts[node] + smoothing)
        values[node] = -math.log(min(1.0, probability))
    return values

def _build_sparse_ia_cosine(canonical_to_token_ids: Mapping[str, Sequence[int]], node_namespaces: Mapping[str, str], ancestor_sets: Mapping[str, set[str]], information_accretion: Mapping[str, float], vocab_size: int, *, top_k: int) -> tuple[torch.Tensor, torch.Tensor]:
    if top_k <= 0:
        raise ValueError('ia_similarity_top_k must be positive.')
    terms = tuple(canonical_to_token_ids)
    norm_sq = {term: sum((information_accretion[node] for node in ancestor_sets[term])) for term in terms}
    selected: dict[tuple[str, str], float] = {}
    for source in terms:
        source_norm = norm_sq[source]
        if source_norm <= 0:
            continue
        candidates: list[tuple[float, str]] = []
        for target in terms:
            if source == target or node_namespaces[source] != node_namespaces[target]:
                continue
            target_norm = norm_sq[target]
            if target_norm <= 0:
                continue
            shared = ancestor_sets[source] & ancestor_sets[target]
            numerator = sum((information_accretion[node] for node in shared))
            if numerator <= 0:
                continue
            similarity = numerator / math.sqrt(source_norm * target_norm)
            item = (min(1.0, similarity), target)
            if len(candidates) < top_k:
                heapq.heappush(candidates, item)
            elif item > candidates[0]:
                heapq.heapreplace(candidates, item)
        for similarity, target in candidates:
            selected[source, target] = max(similarity, selected.get((source, target), 0.0))
            selected[target, source] = max(similarity, selected.get((target, source), 0.0))
    flat_values: dict[int, int] = {}
    for (source, target), similarity in selected.items():
        quantized = int(round(255.0 * similarity))
        if quantized == 0:
            continue
        for source_id in canonical_to_token_ids[source]:
            for target_id in canonical_to_token_ids[target]:
                key = int(source_id) * vocab_size + int(target_id)
                flat_values[key] = max(quantized, flat_values.get(key, 0))
    keys = sorted(flat_values)
    return (torch.tensor(keys, dtype=torch.long), torch.tensor([flat_values[key] for key in keys], dtype=torch.uint8))

def _lin_semantic_similarity(source: str, target: str, ancestor_sets: Mapping[str, set[str]], information_content: Mapping[str, float]) -> float:
    """Lin similarity using the most informative common ancestor (MICA)."""
    denominator = information_content[source] + information_content[target]
    if denominator <= 0:
        return 0.0
    common_ancestors = ancestor_sets[source] & ancestor_sets[target]
    if not common_ancestors:
        return 0.0
    mica_ic = max((information_content[node] for node in common_ancestors))
    return min(1.0, max(0.0, 2.0 * mica_ic / denominator))

def _semantic_similarity_bin(similarity: float) -> int:
    return int(round(min(1.0, max(0.0, float(similarity))) * (NUM_SEMANTIC_SIMILARITY_BINS - 1)))

def build_go_graph_cache(obo_path: str | Path, vocab_terms: Sequence[str] | Mapping[str, int] | object, output_dir: str | Path, *, training_annotations: Iterable[Iterable[str]], resource_filename: str=ONTOLOGY_RESOURCE_FILENAME, allowed_namespaces: Sequence[str]=tuple(NAMESPACE_TO_ID), allowed_relations: Sequence[str]=DEFAULT_ALLOWED_RELATIONS, strict_vocab_alignment: bool=True, min_vocab_coverage: float=0.95, information_content_smoothing: float=1.0, ia_similarity_top_k: int=32, include_legacy_topology: bool=False) -> GOGraphCache:
    """Build the canonical parent->child graph and one unified resource PT."""
    _require_obonet()
    obo_path = Path(obo_path)
    if not obo_path.is_file():
        raise FileNotFoundError(f"""GO OBO file was not found: {obo_path}""")
    if not 0.0 <= min_vocab_coverage <= 1.0:
        raise ValueError('min_vocab_coverage must be in [0, 1].')
    token_to_id = _normalize_token_mapping(vocab_terms)
    vocab_size = max(token_to_id.values()) + 1
    graph = obonet.read_obo(str(obo_path))
    allowed_namespace_set = set(allowed_namespaces)
    allowed_relation_set = set(allowed_relations)
    alt_to_primary: dict[str, str] = {}
    valid_ontology_nodes: set[str] = set()
    for node, data in graph.nodes(data=True):
        node = str(node)
        if not node.startswith('GO:') or data.get('namespace') not in allowed_namespace_set:
            continue
        valid_ontology_nodes.add(node)
        for alt_id in data.get('alt_id', []) or []:
            alt_to_primary[str(alt_id)] = node
    annotation_groups = _normalize_training_annotation_groups(training_annotations, alt_to_primary, valid_ontology_nodes)
    node_namespaces = {node: str(graph.nodes[node].get('namespace')) for node in valid_ontology_nodes}
    canonical_to_token_ids: dict[str, list[int]] = {}
    tokenizer_go_count = 0
    for token, token_id in token_to_id.items():
        if not token.startswith('GO:'):
            continue
        tokenizer_go_count += 1
        canonical = alt_to_primary.get(token, token)
        if canonical in valid_ontology_nodes:
            canonical_to_token_ids.setdefault(canonical, []).append(token_id)
    aligned_go_count = sum(map(len, canonical_to_token_ids.values()))
    coverage = aligned_go_count / max(tokenizer_go_count, 1)
    if strict_vocab_alignment and coverage < min_vocab_coverage:
        raise ValueError(f"""GO tokenizer/ontology alignment coverage is too low: {coverage:.2%} < {min_vocab_coverage:.2%}.""")
    node_mask = torch.zeros(vocab_size, dtype=torch.bool)
    namespace_ids = torch.zeros(vocab_size, dtype=torch.uint8)
    for canonical, token_ids in canonical_to_token_ids.items():
        namespace_id = NAMESPACE_TO_ID.get(graph.nodes[canonical].get('namespace'), 0)
        for token_id in token_ids:
            node_mask[token_id] = True
            namespace_ids[token_id] = namespace_id
    if not node_mask.any():
        raise ValueError('No tokenizer GO terms could be aligned to the ontology.')
    edge_pairs: list[tuple[int, int]] = []
    edge_types: list[int] = []
    direct_relation_by_pair: dict[tuple[str, str], int] = {}
    directed_hierarchy_graph = nx.DiGraph()
    directed_hierarchy_graph.add_nodes_from(valid_ontology_nodes)
    for child, parent, relation in _iter_obo_edges(graph):
        if relation not in allowed_relation_set:
            continue
        if child not in valid_ontology_nodes or parent not in valid_ontology_nodes:
            continue
        if relation in {'is_a', 'part_of'} and node_namespaces[parent] == node_namespaces[child]:
            directed_hierarchy_graph.add_edge(parent, child)
        relation_id = edge_relation_id(relation)
        if include_legacy_topology:
            direct_pair = (parent, child)
            previous_relation_id = direct_relation_by_pair.get(direct_pair)
            if previous_relation_id is None or relation_id < previous_relation_id:
                direct_relation_by_pair[direct_pair] = relation_id
        if parent in canonical_to_token_ids and child in canonical_to_token_ids:
            for parent_id in canonical_to_token_ids[parent]:
                for child_id in canonical_to_token_ids[child]:
                    edge_pairs.append((parent_id, child_id))
                    edge_types.append(relation_id)
    if not edge_pairs:
        raise ValueError('The aligned tokenizer ontology graph contains no valid edges.')
    edge_index = torch.tensor(edge_pairs, dtype=torch.long).t().contiguous()
    edge_type = torch.tensor(edge_types, dtype=torch.long)
    ancestor_sets = {canonical: nx.ancestors(directed_hierarchy_graph, canonical) | {canonical} for canonical in canonical_to_token_ids}
    information_accretion_by_node = _compute_information_accretion(annotation_groups, directed_hierarchy_graph, node_namespaces, smoothing=information_content_smoothing)
    ia_similarity_keys, ia_similarity_values = _build_sparse_ia_cosine(canonical_to_token_ids, node_namespaces, ancestor_sets, information_accretion_by_node, vocab_size, top_k=ia_similarity_top_k)
    common_metadata = {'vocab_size': vocab_size, 'num_valid_nodes': int(node_mask.sum().item()), 'tokenizer_go_terms': tokenizer_go_count, 'vocab_coverage': coverage, 'num_edges': int(edge_index.size(1)), 'ia_similarity_top_k': int(ia_similarity_top_k), 'ia_similarity_edges': int(ia_similarity_keys.numel()), 'ia_similarity_encoding': 'sorted_flat_key_uint8', 'hierarchy_closure_relations': ['is_a', 'part_of'], 'edge_direction': 'parent_to_child', 'allowed_namespaces': list(allowed_namespaces), 'allowed_relations': list(allowed_relations), 'tokenizer_mapping_hash': tokenizer_mapping_hash(token_to_id), 'obo_sha256': _file_sha256(obo_path)}
    if not include_legacy_topology:
        resources = {'edge_index': edge_index, 'edge_type': edge_type, 'node_mask': node_mask, 'namespace_ids': namespace_ids, 'ia_similarity_keys': ia_similarity_keys, 'ia_similarity_values': ia_similarity_values}
        metadata = {**common_metadata, 'information_accretion': {'source': 'training_annotations', 'method': 'conditional_on_all_parents', 'smoothing': float(information_content_smoothing)}}
        resource_path = save_ontology_resource_bundle(resources, Path(output_dir) / resource_filename, metadata=metadata)
        return GOGraphCache(edge_index=edge_index, node_mask=node_mask, ia_similarity_keys=ia_similarity_keys, ia_similarity_values=ia_similarity_values, edge_type=edge_type, namespace_ids=namespace_ids, metadata=metadata, resource_path=resource_path)
    information_content_by_node, namespace_group_counts = _compute_information_content(annotation_groups, directed_hierarchy_graph, node_namespaces, smoothing=information_content_smoothing)
    information_content = torch.zeros(vocab_size, dtype=torch.float32)
    for canonical, token_ids in canonical_to_token_ids.items():
        information_content[token_ids] = information_content_by_node[canonical]
    information_accretion = torch.zeros(vocab_size, dtype=torch.float32)
    for canonical, token_ids in canonical_to_token_ids.items():
        information_accretion[token_ids] = information_accretion_by_node[canonical]
    similarity_bin_cache: dict[tuple[str, str], int] = {}

    def semantic_bin(source: str, target: str) -> int:
        if node_namespaces[source] != node_namespaces[target]:
            return 0
        key = tuple(sorted((source, target)))
        if key not in similarity_bin_cache:
            similarity_bin_cache[key] = _semantic_similarity_bin(_lin_semantic_similarity(source, target, ancestor_sets, information_content_by_node))
        return similarity_bin_cache[key]
    state_count = int(num_topology_states())
    if state_count <= 0:
        raise ValueError(f"""Topology schema must define at least one state, got {state_count}.""")
    if state_count <= np.iinfo(np.uint8).max + 1:
        state_dtype = np.uint8
    elif state_count <= np.iinfo(np.int16).max + 1:
        state_dtype = np.int16
    elif state_count <= np.iinfo(np.int32).max + 1:
        state_dtype = np.int32
    else:
        state_dtype = np.int64

    def checked_state_id(value: Any, *, context: str) -> int:
        state_id = int(value)
        if state_id < 0 or state_id >= state_count:
            raise ValueError(f"""Topology state ID is outside the declared schema: id={state_id}, expected=[0, {state_count - 1}], context={context}.""")
        return state_id
    unreachable_id = checked_state_id(unreachable_state_id(), context='unreachable_state_id()')
    topology_pair_ids = np.full((vocab_size, vocab_size), unreachable_id, dtype=state_dtype)
    semantic_peer_id = HIERARCHY_RELATION_TO_ID['semantic_peer']
    no_direct_edge_id = EDGE_RELATION_TO_ID['no_direct_edge']
    ancestor_id = HIERARCHY_RELATION_TO_ID['ancestor']
    descendant_id = HIERARCHY_RELATION_TO_ID['descendant']
    for query, query_token_ids in canonical_to_token_ids.items():
        for key, key_token_ids in canonical_to_token_ids.items():
            if node_namespaces[query] != node_namespaces[key]:
                continue
            similarity_bin = semantic_bin(query, key)
            if query == key:
                raw_state_id = same_state_id(similarity_bin)
                state_context = f"""same_state query={query} key={key} similarity_bin={similarity_bin}"""
            elif key in ancestor_sets[query]:
                raw_state_id = topology_state_id(ancestor_id, no_direct_edge_id, similarity_bin)
                state_context = f"""ancestor query={query} key={key} similarity_bin={similarity_bin}"""
            elif query in ancestor_sets[key]:
                raw_state_id = topology_state_id(descendant_id, no_direct_edge_id, similarity_bin)
                state_context = f"""descendant query={query} key={key} similarity_bin={similarity_bin}"""
            elif similarity_bin > 0:
                raw_state_id = topology_state_id(semantic_peer_id, no_direct_edge_id, similarity_bin)
                state_context = f"""semantic_peer query={query} key={key} similarity_bin={similarity_bin}"""
            else:
                continue
            state_id = checked_state_id(raw_state_id, context=state_context)
            for query_id in query_token_ids:
                topology_pair_ids[query_id, key_token_ids] = state_id
    for (parent, child), relation_id in direct_relation_by_pair.items():
        if parent not in canonical_to_token_ids or child not in canonical_to_token_ids:
            continue
        if relation_id not in {EDGE_RELATION_TO_ID['is_a'], EDGE_RELATION_TO_ID['part_of']}:
            continue
        if node_namespaces[parent] != node_namespaces[child]:
            continue
        similarity_bin = semantic_bin(parent, child)
        descendant_state_id = checked_state_id(topology_state_id(descendant_id, relation_id, similarity_bin), context=f"""direct_descendant parent={parent} child={child} relation_id={relation_id} similarity_bin={similarity_bin}""")
        ancestor_state_id = checked_state_id(topology_state_id(ancestor_id, relation_id, similarity_bin), context=f"""direct_ancestor parent={parent} child={child} relation_id={relation_id} similarity_bin={similarity_bin}""")
        for parent_id in canonical_to_token_ids[parent]:
            for child_id in canonical_to_token_ids[child]:
                topology_pair_ids[parent_id, child_id] = descendant_state_id
                topology_pair_ids[child_id, parent_id] = ancestor_state_id
    if topology_pair_ids.size:
        pair_state_min = int(topology_pair_ids.min())
        pair_state_max = int(topology_pair_ids.max())
        if pair_state_min < 0 or pair_state_max >= state_count:
            raise ValueError(f"""Constructed topology_pair_ids contains out-of-range IDs: min={pair_state_min}, max={pair_state_max}, expected=[0, {state_count - 1}].""")
    topology_pair_ids_tensor = torch.from_numpy(topology_pair_ids)
    resources = {'edge_index': edge_index, 'edge_type': edge_type, 'node_mask': node_mask, 'namespace_ids': namespace_ids, 'information_content': information_content, 'information_accretion': information_accretion, 'ia_similarity_keys': ia_similarity_keys, 'ia_similarity_values': ia_similarity_values, 'topology_pair_ids': topology_pair_ids_tensor}
    metadata = {**common_metadata, 'vocab_size': vocab_size, 'num_valid_nodes': int(node_mask.sum().item()), 'tokenizer_go_terms': tokenizer_go_count, 'vocab_coverage': coverage, 'num_edges': int(edge_index.size(1)), 'topology_state_count': state_count, 'topology_pair_dtype': str(topology_pair_ids_tensor.dtype), 'topology_pair_state_min': int(topology_pair_ids_tensor.min().item()) if topology_pair_ids_tensor.numel() else None, 'topology_pair_state_max': int(topology_pair_ids_tensor.max().item()) if topology_pair_ids_tensor.numel() else None, 'semantic_similarity_bins': NUM_SEMANTIC_SIMILARITY_BINS, 'information_content': {'source': 'training_annotations', 'method': 'ancestor-propagated frequency', 'relations': ['is_a', 'part_of'], 'smoothing': float(information_content_smoothing), 'namespace_group_counts': namespace_group_counts, 'annotation_groups_sha256': hashlib.sha256(json.dumps(sorted(annotation_groups), separators=(',', ':')).encode('utf-8')).hexdigest()}, 'topology_factors': ['hierarchy_relation', 'direct_edge_relation', 'lin_similarity'], 'hierarchy_relations': dict(HIERARCHY_RELATION_TO_ID), 'edge_relations': dict(EDGE_RELATION_TO_ID), 'pair_orientation': 'matrix[row_query, col_key] describes key relative to query', 'semantic_peer_definition': 'same_namespace_non_ancestral_pair_with_positive_MICA_Lin_similarity', 'hierarchy_closure_relations': ['is_a', 'part_of'], 'ogad_relations': ['is_a', 'part_of'], 'edge_direction': 'parent_to_child', 'allowed_namespaces': list(allowed_namespaces), 'allowed_relations': list(allowed_relations), 'tokenizer_mapping_hash': tokenizer_mapping_hash(token_to_id), 'obo_sha256': _file_sha256(obo_path), 'obo_path': str(obo_path.resolve())}
    resource_path = save_ontology_resource_bundle(resources, Path(output_dir) / resource_filename, metadata=metadata)
    return GOGraphCache(edge_index=edge_index, node_mask=node_mask, ia_similarity_keys=ia_similarity_keys, ia_similarity_values=ia_similarity_values, topology_pair_ids=topology_pair_ids_tensor, edge_type=edge_type, namespace_ids=namespace_ids, information_content=information_content, information_accretion=information_accretion, metadata=metadata, resource_path=resource_path)

def load_go_graph_cache(cache_dir: Union[str, Path], *, resource_filename: str=ONTOLOGY_RESOURCE_FILENAME, expected_vocab_size: Optional[int]=None, tokenizer_or_mapping: Optional[Sequence[str] | Mapping[str, int] | object]=None) -> GOGraphCache:
    loaded = load_ontology_resource_bundle(cache_dir, filename=resource_filename, expected_vocab_size=expected_vocab_size, tokenizer_or_mapping=tokenizer_or_mapping)
    return GOGraphCache(edge_index=loaded['edge_index'], node_mask=loaded['node_mask'], ia_similarity_keys=loaded['ia_similarity_keys'], ia_similarity_values=loaded['ia_similarity_values'], topology_pair_ids=loaded.get('topology_pair_ids'), edge_type=loaded.get('edge_type'), namespace_ids=loaded.get('namespace_ids'), information_content=loaded.get('information_content'), information_accretion=loaded.get('information_accretion'), metadata=loaded['metadata'], resource_path=loaded['resource_path'])
__all__ = ['DEFAULT_ALLOWED_RELATIONS', 'GOGraphCache', 'NAMESPACE_TO_ID', 'ONTOLOGY_RESOURCE_FILENAME', 'ONTOLOGY_RESOURCE_TYPE', 'ONTOLOGY_RESOURCE_VERSION', 'REQUIRED_RESOURCE_KEYS', 'build_go_graph_cache', 'load_go_graph_cache', 'load_ontology_resource_bundle', 'resolve_ontology_resource_path', 'save_ontology_resource_bundle', 'tokenizer_mapping_hash', 'validate_ontology_resource_bundle']
