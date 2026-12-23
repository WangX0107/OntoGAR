"""IA-Cos ontology-aware causal decoding components."""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from OntoGAR.modules.common import LayerNorm

def build_ogad_valid_pair_mask(token_mask: torch.Tensor) -> torch.Tensor:
    """Select ontology-token pairs in strict causal history."""
    length = token_mask.size(1)
    history = torch.ones(length, length, dtype=torch.bool, device=token_mask.device).tril_(diagonal=-1)
    token_mask = token_mask.bool()
    return token_mask.unsqueeze(2) & token_mask.unsqueeze(1) & history.unsqueeze(0)

def lookup_sparse_ia_similarity(go_token_ids: torch.Tensor, pair_keys: torch.Tensor, pair_values: torch.Tensor, vocab_size: int) -> torch.Tensor:
    """Materialize the current batch's IA-Cos submatrices."""
    batch_size, sequence_length = go_token_ids.shape
    if pair_keys.numel() == 0:
        return torch.zeros(batch_size, sequence_length, sequence_length, device=go_token_ids.device)
    token_ids = go_token_ids.long()
    flat_keys = (token_ids.unsqueeze(2) * vocab_size + token_ids.unsqueeze(1)).reshape(-1)
    positions = torch.searchsorted(pair_keys, flat_keys)
    safe_positions = positions.clamp(max=pair_keys.numel() - 1)
    matched = pair_keys[safe_positions].eq(flat_keys)
    values = pair_values[safe_positions].float().mul_(1.0 / 255.0)
    values.masked_fill_(~matched, 0.0)
    return values.view(batch_size, sequence_length, sequence_length)

def build_ogad_token_mask(go_token_ids: torch.Tensor, graph_node_mask: torch.Tensor, config, go_mask: torch.Tensor | None=None) -> torch.Tensor:
    """Select real GO terms and exclude decoder control tokens."""
    vocab_size = graph_node_mask.numel()
    in_vocab = go_token_ids.ge(0) & go_token_ids.lt(vocab_size)
    safe_ids = go_token_ids.clamp(min=0, max=vocab_size - 1)
    token_mask = in_vocab & graph_node_mask.to(go_token_ids.device)[safe_ids]
    special_ids = (getattr(config, 'pad_token_id', 0), getattr(config, 'mf_start_token_id', 1), getattr(config, 'mf_end_token_id', 2), getattr(config, 'bp_start_token_id', 3), getattr(config, 'bp_end_token_id', 4), getattr(config, 'cc_start_token_id', 5), getattr(config, 'cc_end_token_id', 6), getattr(config, 'lvl_token_id', 7))
    for token_id in special_ids:
        if token_id is not None:
            token_mask &= go_token_ids.ne(int(token_id))
    if go_mask is not None:
        token_mask &= go_mask.bool()
    return token_mask

def build_ogad_attention_mask(protein_mask: torch.Tensor | None, go_mask: torch.Tensor | None, batch_size: int, protein_length: int, go_length: int, device: torch.device) -> torch.Tensor:
    """Build the prefix-causal key mask shared by all decoder layers."""
    prefix = torch.ones(go_length, protein_length, dtype=torch.bool, device=device)
    causal = torch.ones(go_length, go_length, dtype=torch.bool, device=device).tril_()
    visible = torch.cat((prefix, causal), dim=1)
    key_valid = torch.ones(batch_size, protein_length + go_length, dtype=torch.bool, device=device)
    if protein_mask is not None:
        key_valid[:, :protein_length] = protein_mask.bool()
    if go_mask is not None:
        key_valid[:, protein_length:] = go_mask.bool()
    return visible[None, None] & key_valid[:, None, None]

def masked_autoregressive_cross_entropy(logits: torch.Tensor, targets: torch.Tensor, *, expected_vocab_size: int, pad_token_id: int, go_mask: torch.Tensor | None=None, go_tokens: torch.Tensor | None=None) -> torch.Tensor:
    """Compute cross entropy over valid non-padding transitions."""
    if logits.ndim < 2 or logits.size(-1) != expected_vocab_size:
        raise ValueError(f'logits must end in the configured vocabulary dimension: shape={tuple(logits.shape)}, vocab_size={expected_vocab_size}.')
    if targets.shape != logits.shape[:-1]:
        raise ValueError(f'targets must match logits without the vocabulary axis: logits={tuple(logits.shape)}, targets={tuple(targets.shape)}.')
    if targets.dtype != torch.long:
        raise TypeError(f'targets must use torch.long, got {targets.dtype}.')
    if go_mask is not None and go_mask.shape != targets.shape:
        raise ValueError('go_mask must match targets shape.')
    if go_tokens is not None and go_tokens.shape != targets.shape:
        raise ValueError('go_tokens must match targets shape.')
    targets_flat = targets.reshape(-1)
    position_mask = torch.ones_like(targets_flat, dtype=torch.bool) if go_mask is None else go_mask.reshape(-1).bool()
    target_in_vocab = targets_flat.ge(0) & targets_flat.lt(expected_vocab_size)
    invalid_targets = position_mask & ~target_in_vocab
    if invalid_targets.any():
        bad_values = torch.unique(targets_flat[invalid_targets]).cpu()[:32]
        raise ValueError(f'target token ID is outside the configured vocabulary on a real position: bad_values={bad_values.tolist()}.')
    valid_mask = position_mask & target_in_vocab & targets_flat.ne(pad_token_id)
    if go_tokens is not None:
        inputs = go_tokens.reshape(-1).long()
        input_in_vocab = inputs.ge(0) & inputs.lt(expected_vocab_size)
        invalid_inputs = position_mask & ~input_in_vocab
        if invalid_inputs.any():
            bad_values = torch.unique(inputs[invalid_inputs]).cpu()[:32]
            raise ValueError(f'GO input token ID is outside the configured vocabulary on a real position: bad_values={bad_values.tolist()}.')
        valid_mask &= input_in_vocab & inputs.ne(pad_token_id)
    ce_targets = targets_flat.masked_fill(~valid_mask, -100)
    losses = F.cross_entropy(logits.reshape(-1, expected_vocab_size), ce_targets, ignore_index=-100, reduction='none')
    return losses.sum() / valid_mask.sum().clamp_min(1).to(losses.dtype)

class OGADPrefixCausalAttention(nn.Module):
    """Prefix-causal attention with one IA-Cos scale per layer."""

    def __init__(self, config):
        super().__init__()
        if config.n_embd % config.n_head != 0:
            raise ValueError('n_embd must be divisible by n_head.')
        self.go_qkv = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        self.protein_qkv = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        self.go_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.protein_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.use_gated_attention = getattr(config, 'use_gated_attention', True)
        if self.use_gated_attention:
            self.go_gate_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
            self.protein_gate_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.n_head = int(config.n_head)
        self.n_embd = int(config.n_embd)
        self.head_dim = self.n_embd // self.n_head
        self.dropout = float(config.dropout)
        self.ia_scale_logit = nn.Parameter(torch.tensor(-3.0))

    def _split_heads(self, states: torch.Tensor) -> torch.Tensor:
        batch_size, length, _ = states.shape
        return states.view(batch_size, length, self.n_head, self.head_dim).transpose(1, 2)

    @staticmethod
    def _merge_heads(states: torch.Tensor) -> torch.Tensor:
        batch_size, _, length, _ = states.shape
        return states.transpose(1, 2).contiguous().view(batch_size, length, -1)

    @staticmethod
    def _add_ia_bias(attention_mask: torch.Tensor, ia_bias: torch.Tensor, protein_length: int, dtype: torch.dtype) -> torch.Tensor:
        batch_size, _, go_length, memory_length = attention_mask.shape
        if ia_bias.shape != (batch_size, 1, go_length, go_length):
            raise ValueError('IA-Cos bias must have shape [B,1,T_go,T_go].')
        additive_mask = torch.zeros(batch_size, 1, go_length, memory_length, dtype=dtype, device=ia_bias.device)
        additive_mask[..., protein_length:] = ia_bias.to(dtype)
        additive_mask.masked_fill_(~attention_mask, float('-inf'))
        return additive_mask

    def forward(self, go_states, protein_states, protein_mask=None, go_mask=None, biological_bias=None, attention_mask=None, diagnostic_request=None, recorder=None, layer_index=0, total_layers=1, protein_cache=None):
        batch_size, go_length, _ = go_states.shape
        protein_length = protein_states.size(1)
        if attention_mask is None:
            attention_mask = build_ogad_attention_mask(protein_mask, go_mask, batch_size, protein_length, go_length, go_states.device)
        go_q, go_k, go_v = self.go_qkv(go_states).split(self.n_embd, dim=2)
        go_q = self._split_heads(go_q)
        go_k = self._split_heads(go_k)
        go_v = self._split_heads(go_v)
        if go_mask is not None:
            go_valid = go_mask[:, None, :, None].to(go_q.dtype)
            go_q = go_q * go_valid
            go_k = go_k * go_valid
            go_v = go_v * go_valid
        dropout_p = self.dropout if self.training else 0.0
        if protein_cache is None:
            protein_q, protein_k, protein_v = self.protein_qkv(protein_states).split(self.n_embd, dim=2)
            protein_q = self._split_heads(protein_q)
            protein_k = self._split_heads(protein_k)
            protein_v = self._split_heads(protein_v)
            protein_attention_mask = protein_mask[:, None, None].bool() if protein_mask is not None else None
            protein_output = F.scaled_dot_product_attention(protein_q, protein_k, protein_v, attn_mask=protein_attention_mask, dropout_p=dropout_p, is_causal=False)
        else:
            if self.training or diagnostic_request is not None:
                raise ValueError('Protein decoding cache requires eval mode without diagnostics')
            protein_k, protein_v = (protein_cache['key'], protein_cache['value'])
            protein_output = None
        beam_size = protein_cache.get('beam_size', 1) if protein_cache is not None else 1
        if beam_size > 1:
            source_batch, heads, _, width = protein_k.shape
            if batch_size != source_batch * beam_size:
                raise ValueError('Shared protein cache beam count does not match GO batch')
            grouped_shape = (source_batch, beam_size, heads, go_length, width)
            shared_shape = (source_batch, beam_size, heads, protein_length, width)
            memory_k = torch.cat((protein_k[:, None].expand(shared_shape), go_k.reshape(grouped_shape)), dim=3).flatten(0, 1)
            memory_v = torch.cat((protein_v[:, None].expand(shared_shape), go_v.reshape(grouped_shape)), dim=3).flatten(0, 1)
        else:
            memory_k = torch.cat((protein_k, go_k), dim=2)
            memory_v = torch.cat((protein_v, go_v), dim=2)
        go_attention_mask = attention_mask
        if biological_bias is not None:
            ia_bias = F.softplus(self.ia_scale_logit) * biological_bias[:, None]
            go_attention_mask = self._add_ia_bias(attention_mask, ia_bias, protein_length, go_q.dtype)
        go_output = F.scaled_dot_product_attention(go_q, memory_k, memory_v, attn_mask=go_attention_mask, dropout_p=dropout_p, is_causal=False)
        if protein_output is not None:
            protein_output = self._merge_heads(protein_output)
        go_output = self._merge_heads(go_output)
        if self.use_gated_attention:
            if protein_output is not None:
                protein_output = protein_output * torch.sigmoid(self.protein_gate_proj(protein_states))
            go_output = go_output * torch.sigmoid(self.go_gate_proj(go_states))
        if go_mask is not None:
            go_output = go_output * go_mask.unsqueeze(-1).to(go_output.dtype)
        if protein_output is not None:
            protein_output = self.resid_dropout(self.protein_proj(protein_output))
        go_output = self.resid_dropout(self.go_proj(go_output))
        return (protein_output, go_output)

class OGADFeedForward(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias), nn.GELU(), nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias), nn.Dropout(config.dropout))

    def forward(self, states):
        return self.fc(states)

class OGADDecoderBlock(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.ln_1_protein = LayerNorm(config.n_embd, bias=config.bias)
        self.ln_1_go = LayerNorm(config.n_embd, bias=config.bias)
        self.attn = OGADPrefixCausalAttention(config)
        self.ln_2_protein = LayerNorm(config.n_embd, bias=config.bias)
        self.ln_2_go = LayerNorm(config.n_embd, bias=config.bias)
        self.mlp_protein = OGADFeedForward(config)
        self.mlp_go = OGADFeedForward(config)

    @torch.no_grad()
    def prepare_protein_cache(self, protein_states, protein_mask=None):
        """Protein-only attention cannot depend on the growing GO prefix."""
        if self.training:
            raise ValueError('Protein decoding cache requires eval mode')
        attention = self.attn
        normalized = self.ln_1_protein(protein_states)
        q, k, v = [attention._split_heads(t) for t in attention.protein_qkv(normalized).split(attention.n_embd, dim=2)]
        mask = protein_mask[:, None, None].bool() if protein_mask is not None else None
        output = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=0.0, is_causal=False)
        output = attention._merge_heads(output)
        if attention.use_gated_attention:
            output = output * torch.sigmoid(attention.protein_gate_proj(normalized))
        output = attention.resid_dropout(attention.protein_proj(output))
        states = protein_states + output
        states = states + self.mlp_protein(self.ln_2_protein(states))
        return dict(key=k.contiguous(), value=v.contiguous(), output_states=states)

    def forward(self, go_states, protein_states, protein_mask=None, go_mask=None, biological_bias=None, attention_mask=None, diagnostic_request=None, recorder=None, layer_index=0, total_layers=1, protein_cache=None):
        protein_attn, go_attn = self.attn(self.ln_1_go(go_states), self.ln_1_protein(protein_states) if protein_cache is None else protein_states, protein_mask=protein_mask, go_mask=go_mask, biological_bias=biological_bias, attention_mask=attention_mask, diagnostic_request=diagnostic_request, recorder=recorder, layer_index=layer_index, total_layers=total_layers, protein_cache=protein_cache)
        if protein_cache is None:
            protein_states = protein_states + protein_attn
            protein_states = protein_states + self.mlp_protein(self.ln_2_protein(protein_states))
        else:
            protein_states = protein_cache['output_states']
        go_states = go_states + go_attn
        go_states = go_states + self.mlp_go(self.ln_2_go(go_states))
        return (go_states, protein_states)
__all__ = ['OGADDecoderBlock', 'OGADPrefixCausalAttention', 'build_ogad_attention_mask', 'build_ogad_token_mask', 'build_ogad_valid_pair_mask', 'lookup_sparse_ia_similarity', 'masked_autoregressive_cross_entropy']
