"""Validate real preprocessed identities before performing GPU inference."""


def batch_protein_ids(batch, size):
    ids = batch.get("protein_ids", batch.get("protein_id"))
    if not isinstance(ids, (list, tuple)) or len(ids) != size:
        raise ValueError("Inference batch must contain one real protein_ids entry per row; synthetic IDs are forbidden")
    if any(value is None or not str(value).strip() for value in ids):
        raise ValueError("Inference batch contains an empty protein ID")
    singular = batch.get("protein_id")
    if singular is not None and "protein_ids" in batch and tuple(singular) != tuple(ids):
        raise ValueError("Conflicting protein_id and protein_ids in inference batch")
    return [str(value) for value in ids]


def validate_batch_pairs(batch, tokenizer_info, expected, observed):
    size = batch["protein_tokens"].shape[0]
    ids = batch_protein_ids(batch, size)
    starts = batch["go_tokens"][:, 0].tolist()  # Call before moving tensors to CUDA.
    namespaces = {tokenizer_info[f"{a.lower()}_start_token_id"]: a for a in ("MF", "BP", "CC")}
    pairs = [(protein, namespaces.get(start)) for protein, start in zip(ids, starts)]
    if len(pairs) != len(set(pairs)) or set(pairs) & observed:
        raise ValueError("Duplicate protein/namespace in inference batch")
    if not set(pairs).issubset(expected):
        raise ValueError("Inference batch identities/namespaces do not match the preprocessed split")
    return {a: [i for i, (_, aspect) in enumerate(pairs) if aspect == a] for a in ("MF", "BP", "CC")}
