"""Per-call evaluation cache for the GO-independent protein decoder branch."""
import torch

@torch.no_grad()
def prepare_decoding_cache(model, protein_embeddings, protein_mask, go_tokens):
    if model.training:
        raise ValueError('Decoding cache requires eval mode')
    initial = model.protein_projection(protein_embeddings)
    states, layers = (initial, [])
    for block in model.transformer.h:
        cached = block.prepare_protein_cache(states, protein_mask)
        layers.append(cached)
        states = cached['output_states']
    head = getattr(model, 'pcrr_head', None)
    retrieval = head.prepare_decoding_cache(states.detach(), protein_mask, go_tokens) if head is not None else None
    return dict(owner=id(model), initial_states=initial, layers=layers, retrieval=retrieval)

def expand_decoding_cache(cache, beam_size):
    """Share static protein tensors across beams; repeat small retrieval tensors.

    GO attention assembles the shared protein K/V with each beam's GO K/V one
    layer at a time. Never retain a beam-sized copy of every protein layer.
    """
    if beam_size < 1:
        raise ValueError('beam_size must be positive')
    if isinstance(cache, dict) and 'initial_states' in cache and ('layers' in cache):
        if cache.get('beam_size', 1) != 1:
            raise ValueError('Decoding cache is already expanded for beams')
        return dict(cache, beam_size=beam_size, layers=[dict(layer, beam_size=beam_size) for layer in cache['layers']], retrieval=expand_decoding_cache(cache['retrieval'], beam_size))
    if torch.is_tensor(cache):
        if beam_size == 1:
            return cache
        return cache.repeat_interleave(beam_size, dim=0)
    if isinstance(cache, dict):
        return {key: expand_decoding_cache(value, beam_size) for key, value in cache.items()}
    if isinstance(cache, list):
        return [expand_decoding_cache(value, beam_size) for value in cache]
    return cache

def validate_decoding_cache(model, cache, protein_tokens, go_tokens, *, targets, diagnostic_request, recorder, intervention):
    if model.training or targets is not None or any((value is not None for value in (diagnostic_request, recorder, intervention))):
        raise ValueError('Decoding cache is only for eval inference without targets/diagnostics/interventions')
    states = cache['initial_states']
    if cache.get('owner') != id(model) or len(cache['layers']) != len(model.transformer.h):
        raise ValueError('Decoding cache belongs to another model')
    expected_batch = states.shape[0] * cache.get('beam_size', 1)
    if (expected_batch, states.shape[1]) != tuple(protein_tokens.shape) or expected_batch != go_tokens.shape[0] or states.device != go_tokens.device:
        raise ValueError('Decoding cache shape/device does not match inference inputs')
