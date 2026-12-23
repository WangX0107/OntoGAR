"""Score an autonomously selected AR path, never a reference prefix."""
from __future__ import annotations

SCORE_PROTOCOL = "generated_path_conditional_probability_max_v1"

RETRIEVAL_FLAGS = ("graph_message_passing", "relation_conditioning", "node_conditioning")


def restore_fusion_gate_mode(base, checkpoint):
    head = getattr(base, "pcrr_head", None)
    if head is None or not hasattr(head, "fusion_gate_mode"):
        return None
    saved = checkpoint.get("ontogar_fusion_gate_mode")
    if saved is None:
        if head.fusion_gate_mode != "dynamic":
            raise ValueError("Legacy checkpoint lacks saved fusion gate mode; cannot claim trained M5")
        return "dynamic"
    if saved not in ("dynamic", "fixed"):
        raise ValueError("Malformed saved fusion gate mode")
    head.fusion_gate_mode = saved
    if hasattr(base, "config"):
        base.config.fusion_gate_mode = saved
    return saved


def restore_retrieval_conditioning(base, checkpoint):
    """New ablation checkpoints carry their actual training switches, not just weights.

    Old checkpoints predate these switches and represent the default full head.
    A legacy weight file cannot substantiate a newly claimed trained ablation.
    """
    head = getattr(base, "pcrr_head", None)
    if head is None or not all(hasattr(head, k) for k in RETRIEVAL_FLAGS):
        return None
    saved = checkpoint.get("ontogar_retrieval_conditioning")
    if saved is None:
        if not all(getattr(head, k) for k in RETRIEVAL_FLAGS):
            raise ValueError("Legacy checkpoint lacks saved retrieval switches; cannot claim a retrained ablation")
        return {k: True for k in RETRIEVAL_FLAGS}
    if set(saved) != set(RETRIEVAL_FLAGS) or any(not isinstance(saved[k], bool) for k in RETRIEVAL_FLAGS):
        raise ValueError("Malformed saved retrieval conditioning switches")
    for key in RETRIEVAL_FLAGS:
        setattr(head, key, saved[key])
        if hasattr(base, "config"):
            setattr(base.config, key, saved[key])
    return dict(saved)


def path_term_scores(model, path, *, protein_tokens, protein_mask,
                     organism_id, protein_embeddings, tokenizer, tokenizer_info,
                     aspect):
    import torch

    if model.training:
        raise ValueError("Path scoring requires eval mode (dropout disabled)")
    eos = {tokenizer_info[f"{a}_end_token_id"] for a in ("mf", "bp", "cc")}
    start = tokenizer_info[f"{aspect.lower()}_start_token_id"]
    path = [int(t) for t in path]
    if not path or path[0] != start:
        raise ValueError("Generated path has the wrong namespace start token")
    scores, steps = {}, {}
    device = protein_tokens.device
    with torch.inference_mode():
        for t, selected in enumerate(path[1:], 1):
            if selected in eos:
                break
            term = tokenizer.id_to_token.get(selected, "")
            if not term.startswith("GO:"):
                continue
            prefix = torch.tensor([path[:t]], dtype=torch.long, device=device)
            logits, *_ = model(protein_tokens=protein_tokens, protein_mask=protein_mask,
                               go_tokens=prefix, go_mask=torch.ones_like(prefix, dtype=torch.bool),
                               organism_id=organism_id, protein_embeddings=protein_embeddings)
            # Beam search currently uses the unscaled full-vocabulary softmax.
            # Do not renormalize inside GO or apply sampling temperature/top-k.
            probability = torch.softmax(logits[:, -1, :].float(), -1)[0, selected].item()
            scores[term] = max(scores.get(term, 0.0), probability)
            steps.setdefault(term, t)
    return scores, steps


def batch_path_term_scores(model, paths, *, protein_tokens, protein_mask,
                           organism_id, protein_embeddings, tokenizer,
                           tokenizer_info, aspect, chunk_size=8):
    """Replay selected paths in causal batches, without targets or reference terms.

    Logit at position t-1 is the distribution used to select path[t]. Causal
    attention and the causal PCRR seen mask preserve the prefix replay protocol.
    Chunking limits the full [B, T, vocab] logits and attention memory.
    """
    import torch

    if model.training:
        raise ValueError("Path scoring requires eval mode (dropout disabled)")
    if chunk_size < 1:
        raise ValueError("scoring_batch_size must be positive")
    if len(paths) != protein_tokens.shape[0]:
        raise ValueError("Generated paths must match the protein batch")
    eos = {tokenizer_info[f"{a}_end_token_id"] for a in ("mf", "bp", "cc")}
    start = tokenizer_info[f"{aspect.lower()}_start_token_id"]
    # Keep every selected special token in the prefix; stop at the first EOS.
    prefixes, selections = [], []
    for path in paths:
        path = [int(t) for t in path]
        if not path or path[0] != start:
            raise ValueError("Generated path has the wrong namespace start token")
        end = next((t for t in range(1, len(path)) if path[t] in eos), len(path))
        chosen = [(t, path[t], tokenizer.id_to_token.get(path[t], ""))
                  for t in range(1, end)
                  if tokenizer.id_to_token.get(path[t], "").startswith("GO:")]
        prefixes.append(path[:chosen[-1][0]] if chosen else [])
        selections.append(chosen)

    results = [({}, {}) for _ in paths]
    active = [i for i, chosen in enumerate(selections) if chosen]
    device = protein_tokens.device
    with torch.inference_mode():
        for offset in range(0, len(active), chunk_size):
            indices = active[offset:offset + chunk_size]
            lengths = torch.tensor([len(prefixes[i]) for i in indices], device=device)
            width = max(len(prefixes[i]) for i in indices)
            tokens = torch.full((len(indices), width), tokenizer_info.get("pad_token_id", 0),
                                dtype=torch.long, device=device)
            for row, i in enumerate(indices):
                tokens[row, :len(prefixes[i])] = torch.tensor(prefixes[i], device=device)
            mask = torch.arange(width, device=device)[None, :] < lengths[:, None]
            logits, *_ = model(
                protein_tokens=protein_tokens[indices], protein_mask=protein_mask[indices],
                go_tokens=tokens, go_mask=mask,
                organism_id=organism_id[indices] if organism_id is not None else None,
                protein_embeddings=protein_embeddings[indices] if protein_embeddings is not None else None,
                return_all_logits=True)
            if logits.shape[:2] != tokens.shape:
                raise ValueError("Batched scoring requires all causal logits; update both OntoGAR model files")
            rows, positions, ids = [], [], []
            for row, i in enumerate(indices):
                for t, selected, _ in selections[i]:
                    rows.append(row); positions.append(t - 1); ids.append(selected)
            # Softmax only scored positions, retaining the full vocabulary denominator.
            distributions = torch.softmax(logits[rows, positions, :].float(), -1)
            probabilities = distributions.gather(1, torch.tensor(ids, device=device)[:, None]).flatten().cpu().tolist()
            cursor = 0
            for i in indices:
                scores, steps = results[i]
                for t, _, term in selections[i]:
                    scores[term] = max(scores.get(term, 0.0), probabilities[cursor])
                    steps.setdefault(term, t)
                    cursor += 1
            del logits, distributions
    return results


def restore_evaluation_stage(model, checkpoint, configured_stage=None):
    """Restore inference behavior even when manually loading a Lightning state dict."""
    base = getattr(model, "model", model)
    head = getattr(base, "pcrr_head", None)
    if head is not None:
        from OntoGAR.utils.fusion_strength import validate_fusion_strength_checkpoint
        validate_fusion_strength_checkpoint(head, checkpoint)
    restore_retrieval_conditioning(base, checkpoint)
    restore_fusion_gate_mode(base, checkpoint)
    restore_retrieval_protocol(base, checkpoint)
    if not hasattr(base, "configure_training_stage"):
        return "hocad_only"
    stage = checkpoint.get("ontogar_training_stage") or configured_stage
    if not stage:
        raise ValueError("Checkpoint lacks ontogar_training_stage; explicitly set training.stage")
    base.configure_training_stage(str(stage))
    model.training_stage = str(stage)
    return str(stage)


def restore_retrieval_protocol(base, checkpoint):
    head = getattr(base, "pcrr_head", None)
    if head is None or not hasattr(head, "protein_aggregation"):
        return None
    saved = checkpoint.get("ontogar_retrieval_protocol")
    if saved is None:
        if head.protein_aggregation != "fft_peak" or head.hard_negative_k != 2*head.top_k:
            raise ValueError("Legacy checkpoint cannot certify a trained aggregation/hard-negative ablation")
        return dict(protein_aggregation="fft_peak", top_k=head.top_k, hard_negative_k=head.hard_negative_k)
    if set(saved) != {"protein_aggregation", "top_k", "hard_negative_k"} or saved["protein_aggregation"] not in ("mean", "max", "fft_peak", "fft_peak_without_dc") or min(int(saved["top_k"]), int(saved["hard_negative_k"])) < 1:
        raise ValueError("Malformed saved retrieval protocol")
    head.protein_aggregation, head.top_k, head.hard_negative_k = saved["protein_aggregation"], int(saved["top_k"]), int(saved["hard_negative_k"])
    if hasattr(base, "config"):
        base.config.protein_aggregation = head.protein_aggregation
        base.config.graph_reasoning_top_k = head.top_k
        base.config.retrieval_hard_negative_k = head.hard_negative_k
    return dict(saved)


def validate_checkpoint_keys(model, checkpoint):
    """Only omitted pretrained frozen ESM parameters may be missing."""
    state = checkpoint["state_dict"]
    expected = set(model.state_dict())
    missing, unexpected = sorted(expected - set(state)), sorted(set(state) - expected)
    frozen_esm = bool(getattr(model, "freeze_esm", False))
    disallowed = [k for k in missing if not (frozen_esm and k.startswith("model.esm."))]
    if disallowed or unexpected:
        raise ValueError(f"Checkpoint mismatch: missing={disallowed}, unexpected={unexpected}")
    return {"allowed_missing_frozen_esm_keys": missing, "unexpected_keys": unexpected}
