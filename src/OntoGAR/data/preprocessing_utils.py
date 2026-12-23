"""
Reusable preprocessing utilities for GO-GPT data preparation.
"""
import random
import re
import torch
from typing import Dict, List, Any, Optional, Tuple
from pathlib import Path
import pickle
import json
LVL_TOKEN = '<|LVL|>'
PREPROCESSING_CONTRACT_VERSION = 2
SHIFTED_GO_DATASET_FORMAT = 'shifted_go_autoregressive_v2'
LVL_SERIALIZATION_FORMAT = 'grouped_depth_with_lvl_v1'
LVL_OVERFLOW_POLICIES = {'clamp', 'error'}
LVL_UNKNOWN_DEPTH_POLICY = 'separate_last'
GO_LEVEL_IDS_COLUMN = 'go_level_ids'
DUPLICATE_GO_POLICY = 'deduplicate_preserve_order'

def build_go_level_ids(go_input_tokens: Any, *, lvl_token_id: Optional[int], max_go_levels: int) -> List[int]:
    """Build decoder level IDs without any device synchronization."""
    if max_go_levels < 1:
        raise ValueError('max_go_levels must be positive.')
    token_ids = [int(token_id) for token_id in go_input_tokens]
    if lvl_token_id is None:
        return [0] * len(token_ids)
    level_ids: List[int] = []
    current_level = 0
    for token_id in token_ids:
        level_ids.append(min(current_level, max_go_levels - 1))
        if token_id == int(lvl_token_id):
            current_level = min(current_level + 1, max_go_levels - 1)
    return level_ids

def validate_preprocessing_contract(go_tokenizer: Any, tokenizer_info: Dict[str, Any], *, expected_use_lvl_token: Optional[bool]=None, expected_max_go_levels: Optional[int]=None, expected_lvl_token: Optional[str]=None, expected_depth_column: Optional[str]=None, expected_lvl_overflow_policy: Optional[str]=None, expected_embed_model_path: Optional[str]=None) -> Dict[str, Any]:
    """Fail fast when tokenizer, manifest, and experiment disagree."""
    version = int(tokenizer_info.get('preprocessing_contract_version', -1))
    if version != PREPROCESSING_CONTRACT_VERSION:
        raise ValueError(f'Unsupported or missing preprocessing contract version: {version}; expected {PREPROCESSING_CONTRACT_VERSION}. Rebuild the preprocessed dataset and ontology artifact.')
    if tokenizer_info.get('dataset_format') != SHIFTED_GO_DATASET_FORMAT:
        raise ValueError(f'Preprocessed dataset is not using the required shifted GO format {SHIFTED_GO_DATASET_FORMAT!r}.')
    use_lvl_token = bool(tokenizer_info.get('use_lvl_token', False))
    if use_lvl_token and tokenizer_info.get('go_level_ids_column') != GO_LEVEL_IDS_COLUMN:
        raise ValueError(f'Preprocessing manifest is missing the serialized GO level-ID column {GO_LEVEL_IDS_COLUMN!r}.')
    if tokenizer_info.get('duplicate_go_policy') != DUPLICATE_GO_POLICY:
        raise ValueError('Unsupported or missing preprocessing duplicate-GO policy.')
    from OntoGAR.utils.go_graph_builder import ONTOLOGY_RESOURCE_VERSION
    if int(tokenizer_info.get('ontology_resource_version', -1)) != int(ONTOLOGY_RESOURCE_VERSION):
        raise ValueError(f'Preprocessing manifest/ontology resource version mismatch: expected {ONTOLOGY_RESOURCE_VERSION}. Rebuild preprocessing artifacts and go_ontology_resources.pt together.')
    token_to_id = getattr(go_tokenizer, 'token_to_id', None)
    if not isinstance(token_to_id, dict) or not token_to_id:
        raise ValueError('GO tokenizer does not expose a non-empty token_to_id mapping.')
    if int(tokenizer_info.get('vocab_size', -1)) != len(token_to_id):
        raise ValueError('tokenizer_info.vocab_size does not match the GO tokenizer.')
    special_fields = {'pad_token_id': '<pad>', 'mf_start_token_id': '<|MF_START|>', 'mf_end_token_id': '<|MF_END|>', 'bp_start_token_id': '<|BP_START|>', 'bp_end_token_id': '<|BP_END|>', 'cc_start_token_id': '<|CC_START|>', 'cc_end_token_id': '<|CC_END|>'}
    for field, token in special_fields.items():
        if int(tokenizer_info.get(field, -1)) != int(token_to_id.get(token, -2)):
            raise ValueError(f'{field} does not match tokenizer token {token!r}.')
    organism_vocab_size = int(tokenizer_info.get('organism_vocab_size', -1))
    if organism_vocab_size < 1:
        raise ValueError('tokenizer_info.organism_vocab_size must be positive.')
    lvl_token_id = token_to_id.get(LVL_TOKEN)
    tokenizer_use_lvl = bool(getattr(go_tokenizer, 'use_lvl_token', False))
    manifest_lvl_id = tokenizer_info.get('lvl_token_id')
    if use_lvl_token:
        if not tokenizer_use_lvl or lvl_token_id is None:
            raise ValueError('LVL is enabled in the manifest but absent from the tokenizer.')
        if int(manifest_lvl_id) != int(lvl_token_id):
            raise ValueError('tokenizer_info.lvl_token_id does not match the tokenizer.')
        if tokenizer_info.get('lvl_serialization') != LVL_SERIALIZATION_FORMAT:
            raise ValueError('Unsupported or missing LVL serialization format.')
        if tokenizer_info.get('lvl_token') != LVL_TOKEN:
            raise ValueError('Unsupported or missing LVL token string.')
        depth_column = tokenizer_info.get('depth_column')
        if not isinstance(depth_column, str) or not depth_column:
            raise ValueError('LVL preprocessing requires a named depth column.')
        overflow_policy = tokenizer_info.get('lvl_overflow_policy')
        if overflow_policy not in LVL_OVERFLOW_POLICIES:
            raise ValueError(f'Unsupported or missing LVL overflow policy: {overflow_policy!r}.')
        if tokenizer_info.get('lvl_unknown_depth_policy') != LVL_UNKNOWN_DEPTH_POLICY:
            raise ValueError('Unsupported or missing LVL unknown-depth policy.')
    elif tokenizer_use_lvl or lvl_token_id is not None or manifest_lvl_id is not None:
        raise ValueError('LVL is disabled in the manifest but present in the tokenizer.')
    max_go_levels = int(tokenizer_info.get('max_go_levels', -1))
    if max_go_levels < 1:
        raise ValueError('tokenizer_info.max_go_levels must be positive.')
    if expected_use_lvl_token is not None and use_lvl_token != bool(expected_use_lvl_token):
        raise ValueError(f'Experiment/preprocessing LVL mismatch: expected use_lvl_token={bool(expected_use_lvl_token)}, artifact has {use_lvl_token}.')
    if expected_max_go_levels is not None and max_go_levels != int(expected_max_go_levels):
        raise ValueError(f'Experiment/preprocessing max_go_levels mismatch: expected {int(expected_max_go_levels)}, artifact has {max_go_levels}.')
    if use_lvl_token:
        expected_fields = {'lvl_token': expected_lvl_token, 'depth_column': expected_depth_column, 'lvl_overflow_policy': expected_lvl_overflow_policy}
        for field, expected_value in expected_fields.items():
            if expected_value is not None and tokenizer_info.get(field) != expected_value:
                raise ValueError(f'Experiment/preprocessing {field} mismatch: expected {expected_value!r}, artifact has {tokenizer_info.get(field)!r}.')
    return tokenizer_info

def validate_preprocessed_dataset_contract(dataset_dict: Any, tokenizer_info: Dict[str, Any], *, full_scan: bool=False) -> None:
    """Validate split schemas and representative shifted-token examples."""
    required_splits = {'train', 'validation', 'test'}
    missing_splits = required_splits - set(dataset_dict.keys())
    if missing_splits:
        raise ValueError(f'Preprocessed dataset is missing splits: {sorted(missing_splits)}')
    use_lvl_token = bool(tokenizer_info.get('use_lvl_token', False))
    organism_vocab_size = int(tokenizer_info.get('organism_vocab_size', -1))
    if organism_vocab_size < 1:
        raise ValueError('tokenizer_info.organism_vocab_size must be positive.')
    start_ids = {int(tokenizer_info['mf_start_token_id']), int(tokenizer_info['bp_start_token_id']), int(tokenizer_info['cc_start_token_id'])}
    end_ids = {int(tokenizer_info['mf_end_token_id']), int(tokenizer_info['bp_end_token_id']), int(tokenizer_info['cc_end_token_id'])}
    required_columns = {'protein_tokens', 'protein_mask', 'go_input_tokens', 'go_targets', 'organism_id', 'protein_id', 'aspect', 'num_go_terms'}
    if use_lvl_token:
        required_columns.update({GO_LEVEL_IDS_COLUMN, 'use_lvl_token', 'num_go_levels', str(tokenizer_info['depth_column'])})
    for split_name in sorted(required_splits):
        split = dataset_dict[split_name]
        has_go_level_ids = GO_LEVEL_IDS_COLUMN in split.column_names
        missing_columns = required_columns - set(split.column_names)
        if missing_columns:
            raise ValueError(f'Split {split_name!r} is missing preprocessing-contract columns: {sorted(missing_columns)}')
        if len(split) == 0:
            raise ValueError(f'Split {split_name!r} is empty.')
        invalid_organism_ids = []
        for sample_index, raw_organism_id in enumerate(split['organism_id']):
            try:
                organism_id = int(raw_organism_id)
            except (TypeError, ValueError):
                invalid_organism_ids.append((sample_index, raw_organism_id))
            else:
                if not 0 <= organism_id < organism_vocab_size:
                    invalid_organism_ids.append((sample_index, organism_id))
            if len(invalid_organism_ids) >= 20:
                break
        if invalid_organism_ids:
            raise ValueError(f'Split {split_name!r} contains organism IDs outside [0, {organism_vocab_size}): {invalid_organism_ids}. Rebuild the dataset and organism mapper together.')
        special_token_ids = start_ids | end_ids | {int(tokenizer_info['pad_token_id'])}
        lvl_token_id = tokenizer_info.get('lvl_token_id')
        if lvl_token_id is not None:
            special_token_ids.add(int(lvl_token_id))
        sample_indices = sorted({0, len(split) // 2, len(split) - 1})
        validation_indices = range(len(split)) if full_scan else sample_indices
        for sample_index in validation_indices:
            example = split[sample_index]
            inputs = [int(value) for value in example['go_input_tokens']]
            if has_go_level_ids:
                level_ids = [int(value) for value in example[GO_LEVEL_IDS_COLUMN]]
                if len(level_ids) != len(inputs):
                    raise ValueError(f'Serialized GO level IDs are not aligned in {split_name}[{sample_index}].')
                expected_level_ids = build_go_level_ids(inputs, lvl_token_id=int(lvl_token_id) if use_lvl_token else None, max_go_levels=int(tokenizer_info['max_go_levels']))
                if level_ids != expected_level_ids:
                    raise ValueError(f'Serialized GO level IDs are invalid in {split_name}[{sample_index}].')
            real_go_ids = [token_id for token_id in inputs if token_id not in special_token_ids]
            if len(real_go_ids) != len(set(real_go_ids)):
                raise ValueError(f'Repeated real GO token IDs remain after preprocessing in {split_name}[{sample_index}].')
        if use_lvl_token and tokenizer_info['lvl_overflow_policy'] == 'error':
            try:
                all_level_counts = split['num_go_levels']
            except (KeyError, TypeError):
                all_level_counts = (split[index]['num_go_levels'] for index in range(len(split)))
            observed_max_levels = max((int(value) for value in all_level_counts))
            configured_max_levels = int(tokenizer_info['max_go_levels'])
            if observed_max_levels > configured_max_levels:
                raise ValueError(f'Split {split_name!r} contains {observed_max_levels} LVL groups, exceeding max_go_levels={configured_max_levels}.')
        for sample_index in sample_indices:
            example = split[sample_index]
            inputs = list(example['go_input_tokens'])
            targets = list(example['go_targets'])
            if not inputs or len(inputs) != len(targets):
                raise ValueError(f'Invalid shifted GO lengths in {split_name}[{sample_index}].')
            if inputs[1:] != targets[:-1]:
                raise ValueError(f'GO input/target shift is invalid in {split_name}[{sample_index}].')
            if int(inputs[0]) not in start_ids or int(targets[-1]) not in end_ids:
                raise ValueError(f'Aspect boundary tokens are invalid in {split_name}[{sample_index}].')
            if use_lvl_token:
                if not bool(example['use_lvl_token']):
                    raise ValueError(f'LVL is enabled but disabled in {split_name}[{sample_index}].')
                lvl_token_id = int(tokenizer_info['lvl_token_id'])
                num_go_levels = int(example['num_go_levels'])
                expected_lvl_tokens = max(0, num_go_levels - 1)
                if inputs.count(lvl_token_id) != expected_lvl_tokens:
                    raise ValueError(f'LVL separator count does not match num_go_levels in {split_name}[{sample_index}].')
                if tokenizer_info['lvl_overflow_policy'] == 'error' and num_go_levels > int(tokenizer_info['max_go_levels']):
                    raise ValueError(f'LVL level count exceeds max_go_levels under the error policy in {split_name}[{sample_index}].')
                depth_values = list(example[tokenizer_info['depth_column']])
                if len(depth_values) != int(example['num_go_terms']):
                    raise ValueError(f'Depth metadata is not aligned in {split_name}[{sample_index}].')

def _go_sort_key(term: str):
    match = re.search('(\\d+)$', term)
    if match:
        return (0, int(match.group(1)), term)
    return (1, term)

def serialize_go_terms_with_levels(go_terms: List[str], level_map: Optional[Dict[str, int]]=None, use_lvl_token: bool=False, lvl_token: str=LVL_TOKEN) -> List[str]:
    """Serialize GO terms, optionally grouping them by ontology depth.

    Flat inputs are already ordered by the data preparation step, so disabling
    LVL tokens must not silently replace that order with a GO-ID sort.
    """
    if not use_lvl_token:
        return list(go_terms)
    if not level_map:
        raise ValueError('LVL serialization requires GO depth metadata.')
    grouped = {}
    for term in go_terms:
        depth = int(level_map.get(term, -1))
        grouped.setdefault(depth, []).append(term)
    serialized = []
    for depth in sorted(grouped.keys(), key=lambda value: (value < 0, value)):
        if serialized:
            serialized.append(lvl_token)
        serialized.extend(sorted(grouped[depth], key=_go_sort_key))
    return serialized

def preprocess_single_example(example: Dict[str, Any], protein_tokenizer: Any, go_tokenizer: Any, organism_mapper: Any, embed_model_type: str='esm2', max_go_terms: int=300, max_protein_length: int=1024, seed: Optional[int]=None, use_lvl_token: bool=False, level_map: Optional[Dict[str, int]]=None, max_go_levels: int=16) -> Dict[str, Any]:
    """
    Preprocess a single example for GO-GPT model.

    Args:
        example: Dictionary containing 'sequence', 'go_terms', 'aspect', 'organism'
        protein_tokenizer: Tokenizer for protein sequences (ESM2 via transformers)
        go_tokenizer: Custom GO term tokenizer
        organism_mapper: Organism ID mapper
        embed_model_type: Type of protein model (only "esm2" supported)
        max_go_terms: Maximum number of GO terms to keep
        max_protein_length: Maximum protein sequence length
        seed: Random seed for GO term sampling
        use_lvl_token: Whether to insert <|LVL|> between depth groups
        level_map: Optional GO term -> depth mapping used when use_lvl_token is enabled

    Returns:
        Preprocessed example with tokenized inputs
    """
    if seed is not None:
        random.seed(seed)
    sequence = example['sequence']
    go_terms = example['go_terms']
    aspect = example['aspect']
    organism = example['organism']
    go_terms = list(dict.fromkeys(go_terms))
    if len(go_terms) > max_go_terms:
        go_terms = random.sample(go_terms, max_go_terms)
    inputs = protein_tokenizer(sequence, return_tensors='pt', truncation=True, max_length=max_protein_length, padding=False, add_special_tokens=False)
    protein_tokens = inputs['input_ids'][0]
    protein_mask = inputs['attention_mask'][0]
    if len(protein_tokens) > max_protein_length:
        protein_tokens = protein_tokens[:max_protein_length]
        protein_mask = protein_mask[:max_protein_length]
    go_terms = serialize_go_terms_with_levels(go_terms, level_map=level_map, use_lvl_token=use_lvl_token)
    go_tokens = go_tokenizer.encode(go_terms, aspect)
    go_tokens = torch.tensor(go_tokens, dtype=torch.long)
    go_input_tokens = go_tokens[:-1] if len(go_tokens) > 1 else go_tokens
    go_targets = go_tokens[1:] if len(go_tokens) > 1 else go_tokens
    go_level_ids = torch.tensor(build_go_level_ids(go_input_tokens.tolist(), lvl_token_id=getattr(go_tokenizer, 'token_to_id', {}).get(LVL_TOKEN) if use_lvl_token else None, max_go_levels=max_go_levels), dtype=torch.long)
    organism_id = organism_mapper.map_organism(organism)
    return {'protein_tokens': protein_tokens, 'protein_mask': protein_mask, 'go_tokens': go_tokens, 'go_input_tokens': go_input_tokens, GO_LEVEL_IDS_COLUMN: go_level_ids, 'go_targets': go_targets, 'organism_id': organism_id, 'protein_id': example.get('protein_id', 'unknown'), 'aspect': aspect, 'organism': organism, 'go_terms': go_terms}

def load_preprocessing_artifacts(artifacts_dir: Path, *, expected_use_lvl_token: Optional[bool]=None, expected_max_go_levels: Optional[int]=None, expected_lvl_token: Optional[str]=None, expected_depth_column: Optional[str]=None, expected_lvl_overflow_policy: Optional[str]=None, expected_embed_model_path: Optional[str]=None) -> Tuple[Any, Any, Dict]:
    """
    Load preprocessing artifacts (tokenizer, organism mapper, tokenizer info).

    Args:
        artifacts_dir: Directory containing the artifacts

    Returns:
        Tuple of (go_tokenizer, organism_mapper, tokenizer_info)
    """
    tokenizer_path = artifacts_dir / 'go_tokenizer.pkl'
    with open(tokenizer_path, 'rb') as f:
        go_tokenizer = pickle.load(f)
    mapper_path = artifacts_dir / 'organism_mapper.pkl'
    with open(mapper_path, 'rb') as f:
        organism_mapper = pickle.load(f)
    info_path = artifacts_dir / 'tokenizer_info.json'
    with open(info_path, 'r') as f:
        tokenizer_info = json.load(f)
    organism_mapper.validate()
    mapper_vocab_size = int(organism_mapper.get_vocab_size())
    manifest_vocab_size = int(tokenizer_info.get('organism_vocab_size', -1))
    if mapper_vocab_size != manifest_vocab_size:
        raise ValueError(f'Organism mapper/tokenizer manifest vocabulary mismatch: mapper={mapper_vocab_size}, manifest={manifest_vocab_size}. Rebuild the preprocessing artifacts together.')
    validate_preprocessing_contract(go_tokenizer, tokenizer_info, expected_use_lvl_token=expected_use_lvl_token, expected_max_go_levels=expected_max_go_levels, expected_lvl_token=expected_lvl_token, expected_depth_column=expected_depth_column, expected_lvl_overflow_policy=expected_lvl_overflow_policy, expected_embed_model_path=expected_embed_model_path)
    return (go_tokenizer, organism_mapper, tokenizer_info)

def load_preprocessing_artifacts_with_ontology(artifacts_dir: Path, *, ontology_resources_filename: Optional[str]=None, expected_use_lvl_token: Optional[bool]=None, expected_max_go_levels: Optional[int]=None, expected_lvl_token: Optional[str]=None, expected_depth_column: Optional[str]=None, expected_lvl_overflow_policy: Optional[str]=None, expected_embed_model_path: Optional[str]=None) -> Tuple[Any, Any, Dict, Dict[str, Any]]:
    """Load tokenizer metadata and its validated unified ontology bundle."""
    go_tokenizer, organism_mapper, tokenizer_info = load_preprocessing_artifacts(artifacts_dir, expected_use_lvl_token=expected_use_lvl_token, expected_max_go_levels=expected_max_go_levels, expected_lvl_token=expected_lvl_token, expected_depth_column=expected_depth_column, expected_lvl_overflow_policy=expected_lvl_overflow_policy, expected_embed_model_path=expected_embed_model_path)
    from OntoGAR.data.ontology_resources import ONTOLOGY_RESOURCE_FILENAME, load_ontology_resources
    filename = ontology_resources_filename or tokenizer_info.get('ontology_resources_file') or ONTOLOGY_RESOURCE_FILENAME
    ontology_resources = load_ontology_resources(artifacts_dir, filename=filename, expected_vocab_size=len(go_tokenizer.token_to_id), tokenizer_or_mapping=go_tokenizer)
    return (go_tokenizer, organism_mapper, tokenizer_info, ontology_resources)

def get_protein_tokenizer(embed_model_path: str, embed_model_type: str='esm2'):
    """
    Get the appropriate protein tokenizer based on model path and type.

    Args:
        embed_model_path: Path to the protein model (ESM2 via transformers)
        embed_model_type: Type of model (only "esm2" supported)

    Returns:
        Tuple of (protein_tokenizer, embed_model_type)
    """
    from transformers import AutoTokenizer
    protein_tokenizer = AutoTokenizer.from_pretrained(embed_model_path)
    return (protein_tokenizer, 'esm2')

def determine_max_protein_length(embed_model_path: str, embed_model_type: str='esm2') -> int:
    """
    Determine the maximum protein length based on the model.

    Args:
        embed_model_path: Path to the protein model
        embed_model_type: Type of model (only "esm2" supported)

    Returns:
        Maximum protein sequence length
    """
    return 1024
