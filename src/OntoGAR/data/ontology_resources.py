"""Public preprocessing/runtime API for the unified GO ontology bundle."""
from __future__ import annotations
from pathlib import Path
from typing import Any, Iterable, Optional
from OntoGAR.utils.go_graph_builder import DEFAULT_ALLOWED_RELATIONS, NAMESPACE_TO_ID, ONTOLOGY_RESOURCE_FILENAME, ONTOLOGY_RESOURCE_VERSION, build_go_graph_cache, load_ontology_resource_bundle

def build_and_save_ontology_resources(*, obo_path: str | Path, tokenizer_or_mapping: Any, training_annotations: Iterable[Iterable[str]], artifacts_dir: str | Path, allowed_namespaces: tuple[str, ...]=tuple(NAMESPACE_TO_ID), allowed_relations: tuple[str, ...]=DEFAULT_ALLOWED_RELATIONS, strict_vocab_alignment: bool=True, min_vocab_coverage: float=0.95, information_content_smoothing: float=1.0, filename: str=ONTOLOGY_RESOURCE_FILENAME) -> Path:
    """Build and persist the graph and sparse IA-Cos artifact."""
    cache = build_go_graph_cache(obo_path=obo_path, vocab_terms=tokenizer_or_mapping, output_dir=artifacts_dir, training_annotations=training_annotations, resource_filename=filename, allowed_namespaces=allowed_namespaces, allowed_relations=allowed_relations, strict_vocab_alignment=strict_vocab_alignment, min_vocab_coverage=min_vocab_coverage, information_content_smoothing=information_content_smoothing)
    return cache.resource_path or Path(artifacts_dir) / filename

def load_ontology_resources(path_or_artifacts_dir: str | Path, *, expected_vocab_size: Optional[int]=None, tokenizer_or_mapping: Any=None, filename: str=ONTOLOGY_RESOURCE_FILENAME) -> dict[str, Any]:
    return load_ontology_resource_bundle(path_or_artifacts_dir, filename=filename, expected_vocab_size=expected_vocab_size, tokenizer_or_mapping=tokenizer_or_mapping)
__all__ = ['ONTOLOGY_RESOURCE_FILENAME', 'ONTOLOGY_RESOURCE_VERSION', 'build_and_save_ontology_resources', 'load_ontology_resources']
