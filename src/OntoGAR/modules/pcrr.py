"""Protein-conditioned Gene Ontology candidate retrieval."""
from __future__ import annotations
from dataclasses import dataclass, field
import os
from typing import Dict, Optional
import torch
import torch.fft
import torch.nn as nn
import torch.nn.functional as F
try:
    from torch_geometric.nn import TransformerConv
except ImportError:
    TransformerConv = None
from OntoGAR.utils.go_relations import EDGE_RELATION_TO_ID

@dataclass
class PCRROutput:
    """Ranked protein-conditioned GO pool and retrieval supervision.

    ``candidate_scores`` are non-negative, namespace-standardized evidence
    values for fusion, not the uncalibrated raw retrieval logits.
    """
    candidate_ids: torch.Tensor
    candidate_scores: torch.Tensor
    retrieval_loss: Optional[torch.Tensor] = None
    diagnostics: Dict[str, torch.Tensor] = field(default_factory=dict)
    raw_candidate_scores: Optional[torch.Tensor] = None

class PCRRHead(nn.Module):
    """Encode the GO graph and retrieve candidates from protein evidence.

    PCRR deliberately does not alter decoder hidden states. OGAD models
    dependencies among previously generated GO terms, while PCRR supplies an
    independent protein-conditioned prior over candidate GO terms.
    """

    def __init__(self, config):
        super().__init__()
        if TransformerConv is None:
            raise ImportError('torch_geometric is required for PCRRHead.')
        self.n_embd = int(config.n_embd)
        self.graph_dim = int(getattr(config, 'graph_reasoning_dim', 256))
        self.vocab_size = int(config.vocab_size)
        self.top_k = int(getattr(config, 'graph_reasoning_top_k', 32))
        self.protein_aggregation = str(getattr(config, 'protein_aggregation', 'fft_peak'))
        if self.protein_aggregation not in ('mean', 'max', 'fft_peak', 'fft_peak_without_dc'):
            raise ValueError('Unknown protein_aggregation')
        self.num_layers = int(getattr(config, 'graph_reasoning_num_layers', 2))
        self.eval_graph_batch_size = int(os.environ.get('ONTOGAR_PCRR_GRAPH_BATCH_SIZE', '2'))
        if self.eval_graph_batch_size < 0:
            raise ValueError('ONTOGAR_PCRR_GRAPH_BATCH_SIZE must be nonnegative (0 disables splitting)')
        self.graph_message_passing = bool(getattr(config, 'graph_message_passing', True))
        self.relation_conditioning = bool(getattr(config, 'relation_conditioning', True))
        self.node_conditioning = bool(getattr(config, 'node_conditioning', True))
        self.fusion_gate_mode = str(getattr(config, 'fusion_gate_mode', 'dynamic'))
        if self.fusion_gate_mode not in ('dynamic', 'fixed'):
            raise ValueError('fusion_gate_mode must be dynamic or fixed')
        self.fusion_scale_mode = str(getattr(config, 'fusion_scale_mode', 'shared'))
        if self.fusion_scale_mode not in ('shared', 'namespace'):
            raise ValueError('fusion_scale_mode must be shared or namespace')
        self.num_heads = int(config.n_head)
        self.temperature = 0.07
        hard_k = getattr(config, 'retrieval_hard_negative_k', None)
        self.hard_negative_k = 2 * self.top_k if hard_k is None else int(hard_k)
        if self.hard_negative_k < 1:
            raise ValueError('retrieval_hard_negative_k must be positive')
        self.num_base_relations = EDGE_RELATION_TO_ID['no_direct_edge']
        if self.graph_dim <= 0 or self.top_k <= 0 or self.num_layers <= 0:
            raise ValueError('PCRR dimensions, top_k, and num_layers must be positive.')
        state_dim = getattr(config, 'graph_reasoning_state_dim', None)
        self.condition_dim = self.graph_dim if state_dim is None else int(state_dim)
        if self.num_heads <= 0 or self.condition_dim <= 0 or self.condition_dim % self.num_heads != 0:
            raise ValueError('PCRR graph state width must be positive and divisible by n_head.')
        self.node_embedding = nn.Embedding(self.vocab_size, self.graph_dim)
        self.node_projection = nn.Linear(self.graph_dim, self.condition_dim, bias=False)
        self.protein_projection = nn.Linear(self.n_embd, self.condition_dim)
        self.query_norm = nn.LayerNorm(self.condition_dim)
        self.relation_embedding = nn.Embedding(2 * self.num_base_relations, self.condition_dim)
        self.relation_router = nn.Linear(self.condition_dim, 2 * self.num_base_relations, bias=False)
        self.graph_layers = nn.ModuleList([TransformerConv(in_channels=self.condition_dim, out_channels=self.condition_dim // self.num_heads, heads=self.num_heads, dropout=float(config.dropout), edge_dim=self.condition_dim, root_weight=False) for _ in range(self.num_layers)])
        self.graph_norms = nn.ModuleList([nn.LayerNorm(self.condition_dim) for _ in range(self.num_layers)])
        self.dropout = nn.Dropout(float(config.dropout))
        self.candidate_scorer = nn.Linear(self.condition_dim, 1, bias=False)
        scale_shape = (3,) if self.fusion_scale_mode == 'namespace' else ()
        self.logit_scale = nn.Parameter(torch.zeros(scale_shape))
        self.context_gate = nn.Linear(self.n_embd, 1) if bool(getattr(config, 'use_pcrr_context_gate', False)) else None
        self.reset_fusion_gate()
        self.pad_token_id = int(getattr(config, 'pad_token_id', 0))
        self.mf_start_token_id = getattr(config, 'mf_start_token_id', None)
        self.bp_start_token_id = getattr(config, 'bp_start_token_id', None)
        self.cc_start_token_id = getattr(config, 'cc_start_token_id', None)
        self.register_buffer('edge_index', torch.empty(2, 0, dtype=torch.long), persistent=False)
        self.register_buffer('edge_type', torch.empty(0, dtype=torch.long), persistent=False)
        node_mask = torch.ones(self.vocab_size, dtype=torch.bool)
        special_ids = {0, getattr(config, 'pad_token_id', None), self.mf_start_token_id, getattr(config, 'mf_end_token_id', None), self.bp_start_token_id, getattr(config, 'bp_end_token_id', None), self.cc_start_token_id, getattr(config, 'cc_end_token_id', None), getattr(config, 'lvl_token_id', None)}
        for token_id in special_ids:
            if token_id is not None and 0 <= int(token_id) < self.vocab_size:
                node_mask[int(token_id)] = False
        self.register_buffer('base_graph_node_mask', node_mask, persistent=False)
        self.register_buffer('graph_node_mask', node_mask.clone(), persistent=False)
        self.register_buffer('namespace_ids', torch.zeros(self.vocab_size, dtype=torch.uint8), persistent=False)

    def reset_fusion_gate(self) -> None:
        """Restore identity fusion after a parent model's generic initializer."""
        if self.context_gate is not None:
            nn.init.zeros_(self.context_gate.weight)
            nn.init.zeros_(self.context_gate.bias)

    def freeze_inactive_retrieval_parameters(self) -> None:
        """Exclude bypassed branches from optimizers/DDP while keeping state keys."""
        inactive = []
        if not self.graph_message_passing:
            inactive.extend((self.graph_layers, self.graph_norms, self.relation_embedding))
        if not self.graph_message_passing or not self.relation_conditioning:
            inactive.append(self.relation_router)
        if not self.node_conditioning and (not self.graph_message_passing or not self.relation_conditioning):
            inactive.extend((self.protein_projection, self.query_norm))
        for module in inactive:
            for parameter in module.parameters():
                parameter.requires_grad = False

    @torch.no_grad()
    def project_fusion_parameters_(self) -> None:
        """Keep the learned PCRR prior from reversing its own ranking.

        ``logit_scale`` is scalar or ordered MF/BP/CC, and zero remains an
        exact no-op. Projected optimization only prevents a
        negative value from turning the retrieved Top-K prior into a penalty.
        """
        self.logit_scale.clamp_(min=0.0)

    def fusion_scale_for(self, go_tokens: torch.Tensor) -> torch.Tensor:
        """Route each protein to its own branch using its actual start token.

        Use the full prefix, including for last-position cached decoding. No
        target labels or candidate identities participate in branch selection.
        """
        scale = self.logit_scale.clamp_min(0.0)
        if self.fusion_scale_mode == 'shared':
            return scale
        indices = self._namespace_ids_for(go_tokens).long() - 1
        return scale[indices].view(-1, 1, 1)

    def fusion_scale_diagnostics(self) -> Dict[str, torch.Tensor]:
        raw = self.logit_scale.detach()
        result = {'pcrr_logit_scale_raw': raw.mean(), 'pcrr_logit_scale': raw.clamp_min(0.0).mean()}
        if self.fusion_scale_mode == 'namespace':
            for index, aspect in enumerate(('mf', 'bp', 'cc')):
                result[f'pcrr_logit_scale_{aspect}'] = raw[index].clamp_min(0.0)
        return result

    def initialize_node_embeddings_from_tokens(self, token_embeddings: torch.Tensor) -> None:
        """Initialize graph nodes from aligned decoder token embeddings."""
        if token_embeddings.dim() != 2:
            raise ValueError('token_embeddings must have shape [V, C].')
        if token_embeddings.size(0) != self.vocab_size:
            raise ValueError('Decoder and PCRR vocabularies must have equal size.')
        source = token_embeddings.detach()
        if source.size(1) >= self.graph_dim:
            source = source[:, :self.graph_dim]
        else:
            source = F.pad(source, (0, self.graph_dim - source.size(1)))
        with torch.no_grad():
            self.node_embedding.weight.copy_(source.to(device=self.node_embedding.weight.device, dtype=self.node_embedding.weight.dtype))

    def set_graph(self, edge_index: torch.Tensor, edge_type: Optional[torch.Tensor]=None, node_mask: Optional[torch.Tensor]=None, namespace_ids: Optional[torch.Tensor]=None):
        """Install directed typed edges and namespace metadata."""
        if edge_index.dim() != 2 or edge_index.size(0) != 2:
            raise ValueError('edge_index must have shape [2, E].')
        if edge_type is None:
            raise ValueError('Relation-aware PCRR requires edge_type.')
        if namespace_ids is None:
            raise ValueError('Namespace-aware PCRR requires namespace_ids.')
        device = self.node_embedding.weight.device
        edge_index = edge_index.to(device=device, dtype=torch.long)
        edge_type = edge_type.to(device=device, dtype=torch.long).view(-1)
        if edge_type.numel() != edge_index.size(1):
            raise ValueError('edge_type must align one-to-one with edge_index.')
        src, dst = edge_index
        valid = (src >= 0) & (src < self.vocab_size) & (dst >= 0) & (dst < self.vocab_size) & (edge_type >= 0) & (edge_type < self.num_base_relations)
        edge_index = edge_index[:, valid]
        edge_type = edge_type[valid]
        if edge_index.numel() == 0:
            raise ValueError('The loaded GO graph contains no valid typed edges.')
        reverse_edges = edge_index.flip(0)
        reverse_types = edge_type + self.num_base_relations
        typed_edges = torch.cat([torch.cat([edge_index, reverse_edges], dim=1), torch.cat([edge_type, reverse_types]).unsqueeze(0)], dim=0)
        typed_edges = torch.unique(typed_edges, dim=1)
        self.edge_index = typed_edges[:2].contiguous()
        self.edge_type = typed_edges[2].contiguous()
        namespace_ids = namespace_ids.to(device=device, dtype=torch.long).view(-1)
        if namespace_ids.numel() != self.vocab_size:
            raise ValueError('namespace_ids length must match vocab_size.')
        if namespace_ids.numel() and (namespace_ids.min() < 0 or namespace_ids.max() > 3):
            raise ValueError('namespace_ids must use values in 0..3.')
        self.namespace_ids = namespace_ids.to(torch.uint8)
        graph_mask = self.base_graph_node_mask
        if node_mask is not None:
            node_mask = node_mask.to(device=device, dtype=torch.bool).view(-1)
            if node_mask.numel() != self.vocab_size:
                raise ValueError('node_mask length must match vocab_size.')
            graph_mask = graph_mask & node_mask
        self.graph_node_mask = graph_mask & (self.namespace_ids > 0)
        if not self.graph_node_mask.any():
            raise ValueError('graph_node_mask excludes every ontology node.')
        return self

    def _encode_graph(self, protein_query: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Bound eval edge-message memory without changing protein inputs or graph edges.

        Each query conditions a disconnected graph copy. Splitting those copies
        preserves their neighbors/softmax domains; training and grad-enabled
        calls retain the original joint implementation and dropout sequence.
        """
        limit = self.eval_graph_batch_size
        if not self.training and (not torch.is_grad_enabled()) and self.graph_message_passing and (limit > 0) and (protein_query.size(0) > limit):
            nodes, gates = ([], [])
            for query in protein_query.split(limit, dim=0):
                encoded, gate = self._encode_graph_batch(query)
                nodes.append(encoded)
                gates.append(gate)
            return (torch.cat(nodes, dim=0), torch.cat(gates, dim=0))
        return self._encode_graph_batch(protein_query)

    def _encode_graph_batch(self, protein_query: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode a protein-conditioned copy of the GO graph."""
        if self.edge_index.numel() == 0:
            raise RuntimeError('PCRR is enabled but no GO graph has been loaded.')
        batch_size = protein_query.size(0)
        node_gate = 1.0 + 0.5 * torch.tanh(protein_query)
        if not self.node_conditioning:
            node_gate = torch.ones_like(node_gate)
        nodes = self.node_projection(self.node_embedding.weight)
        nodes = nodes.unsqueeze(0) * node_gate.unsqueeze(1)
        relation_gate = 1.0 + 0.5 * torch.tanh(self.relation_router(protein_query))
        if not self.relation_conditioning:
            relation_gate = torch.ones_like(relation_gate)
        if not self.graph_message_passing:
            return (nodes, relation_gate)
        edge_attr = self.relation_embedding(self.edge_type).unsqueeze(0)
        edge_attr = edge_attr * relation_gate[:, self.edge_type].unsqueeze(-1)
        edge_attr = edge_attr.reshape(-1, self.condition_dim)
        offsets = torch.arange(batch_size, device=nodes.device).view(batch_size, 1, 1) * self.vocab_size
        edge_index = self.edge_index.unsqueeze(0) + offsets
        edge_index = edge_index.permute(1, 0, 2).reshape(2, -1)
        for layer, norm in zip(self.graph_layers, self.graph_norms):
            flat_nodes = norm(nodes).reshape(-1, self.condition_dim)
            update = layer(flat_nodes, edge_index, edge_attr=edge_attr)
            nodes = nodes + self.dropout(F.gelu(update.reshape_as(nodes)))
        return (nodes, relation_gate)

    @staticmethod
    def _extract_spectral_features(protein_states: torch.Tensor, protein_mask: Optional[torch.Tensor]) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Return padding-invariant peaks and frequency-use diagnostics.

        Equal-length proteins share an FFT call. Boolean indexing preserves
        order and autograd, including for masks with internal gaps. DC stays
        in the original PCRR representation; the diagnostics only expose how
        often it supplies the selected peak.
        """
        if protein_states.dim() != 3:
            raise ValueError('protein_states must have shape [B, L, D].')
        if any((size == 0 for size in protein_states.shape)):
            raise ValueError('protein_states dimensions must be nonempty.')
        if protein_mask is not None and protein_mask.shape != protein_states.shape[:2]:
            raise ValueError('protein_mask must match protein_states shape [B, L].')

        def peak(states):
            spectrum = torch.fft.rfft(states.float(), dim=1, norm='ortho')
            magnitude = spectrum.abs()
            signature = magnitude.max(dim=1).values
            dc = magnitude[:, 0]
            if magnitude.size(1) > 1:
                non_dc = magnitude[:, 1:].max(dim=1).values
            else:
                non_dc = torch.zeros_like(dc)
            active = signature > torch.finfo(signature.dtype).eps
            dc_dominant = active & (dc >= non_dc)
            dc_strict = active & (dc > non_dc)
            counts = torch.stack([active.sum(), dc_dominant.sum(), dc_strict.sum()]).to(torch.float32)
            return (signature, counts)

        def diagnostics(counts):
            active_count = counts[0].clamp_min(1.0)
            return {'pcrr_dc_dominant_fraction': (counts[1] / active_count).detach(), 'pcrr_dc_strict_dominant_fraction': (counts[2] / active_count).detach(), 'pcrr_dc_tie_fraction': ((counts[1] - counts[2]) / active_count).detach()}
        if protein_mask is None:
            signature, counts = peak(protein_states)
            return (signature.to(protein_states.dtype), diagnostics(counts))
        mask = protein_mask.to(device=protein_states.device, dtype=torch.bool)
        lengths = mask.sum(dim=1)
        if (lengths == 0).any():
            raise ValueError('Each protein must have at least one valid position.')
        signature = protein_states.new_zeros((protein_states.size(0), protein_states.size(2)), dtype=torch.float32)
        counts = protein_states.new_zeros(3, dtype=torch.float32)
        for length in lengths.unique(sorted=True).tolist():
            rows = torch.nonzero(lengths == length, as_tuple=True)[0]
            states = protein_states.index_select(0, rows)
            valid_states = states[mask.index_select(0, rows)].reshape(rows.numel(), length, protein_states.size(2))
            group_signature, group_counts = peak(valid_states)
            signature = signature.index_copy(0, rows, group_signature)
            counts = counts + group_counts
        return (signature.to(protein_states.dtype), diagnostics(counts))

    @staticmethod
    def _extract_spectral_signature(protein_states: torch.Tensor, protein_mask: Optional[torch.Tensor]) -> torch.Tensor:
        """Compatibility wrapper returning only the original PCRR signature."""
        signature, _ = PCRRHead._extract_spectral_features(protein_states, protein_mask)
        return signature

    def _aggregate_protein(self, states, mask):
        if self.protein_aggregation == 'fft_peak':
            return self._extract_spectral_features(states, mask)
        if states.ndim != 3 or min(states.shape) == 0:
            raise ValueError('Require nonempty [B,L,D] protein states')
        valid = torch.ones(states.shape[:2], dtype=torch.bool, device=states.device) if mask is None else mask.bool()
        if valid.shape != states.shape[:2] or not valid.any(1).all():
            raise ValueError('Every protein needs a valid mask position')
        results = []
        for row, row_mask in zip(states, valid):
            sequence = row[row_mask]
            if self.protein_aggregation == 'mean':
                value = sequence.mean(0)
            elif self.protein_aggregation == 'max':
                value = sequence.max(0).values
            elif len(sequence) == 1:
                value = sequence[0] * 0
            else:
                value = torch.fft.rfft(sequence.float(), dim=0, norm='ortho').abs()[1:].max(0).values.to(states.dtype)
            results.append(value)
        return (torch.stack(results), {'pcrr_valid_length_mean': valid.sum(1).float().mean().detach(), 'pcrr_singleton_protein_n': valid.sum(1).eq(1).sum().detach()})

    def _namespace_ids_for(self, go_tokens: torch.Tensor) -> torch.Tensor:
        if go_tokens.dim() != 2 or go_tokens.size(1) == 0:
            raise ValueError('go_tokens must have shape [B, T] with T > 0.')
        namespace_ids = torch.zeros(go_tokens.size(0), dtype=torch.uint8, device=go_tokens.device)
        for token_id, namespace_id in ((self.mf_start_token_id, 1), (self.bp_start_token_id, 2), (self.cc_start_token_id, 3)):
            if token_id is not None:
                namespace_ids[go_tokens[:, 0] == int(token_id)] = namespace_id
        if (namespace_ids == 0).any():
            rows = torch.nonzero(namespace_ids == 0, as_tuple=False).view(-1)
            raise ValueError(f'PCRR could not infer MF/BP/CC namespace for rows {rows[:8].tolist()}.')
        return namespace_ids

    def _candidate_mask(self, namespace_ids: torch.Tensor) -> torch.Tensor:
        return (self.namespace_ids.unsqueeze(0) == namespace_ids.unsqueeze(1)) & self.graph_node_mask.unsqueeze(0)

    def _positive_mask(self, targets: torch.Tensor, namespace_ids: torch.Tensor) -> torch.Tensor:
        """Return one de-duplicated GO target set per protein."""
        mask = torch.zeros(targets.size(0), self.vocab_size, dtype=torch.bool, device=targets.device)
        ids = targets.long()
        in_range = (ids >= 0) & (ids < self.vocab_size)
        safe_ids = ids.clamp(0, self.vocab_size - 1)
        valid = in_range & self.graph_node_mask[safe_ids]
        valid &= self.namespace_ids[safe_ids] == namespace_ids.unsqueeze(1)
        rows = torch.arange(targets.size(0), device=targets.device)
        rows = rows.unsqueeze(1).expand_as(safe_ids)
        mask[rows[valid], safe_ids[valid]] = True
        return mask

    def _retrieval_loss(self, scores: torch.Tensor, candidate_ids: torch.Tensor, targets: torch.Tensor, namespace_ids: torch.Tensor, candidate_mask: torch.Tensor) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        positive_mask = self._positive_mask(targets, namespace_ids)
        positive_rows, positive_ids = torch.nonzero(positive_mask, as_tuple=True)
        if positive_ids.numel() == 0:
            zero = scores.new_zeros(())
            return (zero, {'pcrr_recall_at_k': zero.detach(), 'pcrr_mrr_at_k': zero.detach()})
        negative_mask = candidate_mask & ~positive_mask
        negative_counts = negative_mask.sum(dim=1)
        active_rows = positive_mask.any(dim=1)
        hard_k = min(self.hard_negative_k, int(negative_counts[active_rows].min().item()))
        if hard_k <= 0:
            zero = scores.new_zeros(())
            return (zero, {'pcrr_recall_at_k': zero.detach(), 'pcrr_mrr_at_k': zero.detach()})
        negative_scores = scores.masked_fill(~negative_mask, float('-inf'))
        hard_negatives = torch.topk(negative_scores, hard_k, dim=1).values
        positive_scores = scores[positive_rows, positive_ids].unsqueeze(1)
        logits = torch.cat([positive_scores, hard_negatives[positive_rows]], dim=1) / self.temperature
        positive_losses = F.cross_entropy(logits, torch.zeros(logits.size(0), dtype=torch.long, device=logits.device), reduction='none')
        positive_counts = positive_mask.sum(dim=1).to(scores.dtype)
        per_protein_loss = torch.zeros(scores.size(0), dtype=positive_losses.dtype, device=scores.device)
        per_protein_loss.index_add_(0, positive_rows, positive_losses)
        per_protein_loss = per_protein_loss / positive_counts.clamp_min(1.0)
        loss = per_protein_loss[active_rows].mean()
        matches = candidate_ids[positive_rows] == positive_ids.unsqueeze(1)
        found = matches.any(dim=1)
        ranks = matches.to(torch.int64).argmax(dim=1) + 1
        reciprocal_ranks = found.to(scores.dtype) / ranks.to(scores.dtype)
        per_protein_recall = torch.zeros_like(per_protein_loss)
        per_protein_mrr = torch.zeros_like(per_protein_loss)
        per_protein_recall.index_add_(0, positive_rows, found.to(scores.dtype))
        per_protein_mrr.index_add_(0, positive_rows, reciprocal_ranks)
        per_protein_recall = per_protein_recall / positive_counts.clamp_min(1.0)
        per_protein_mrr = per_protein_mrr / positive_counts.clamp_min(1.0)
        return (loss, {'pcrr_recall_at_k': per_protein_recall[active_rows].mean().detach(), 'pcrr_mrr_at_k': per_protein_mrr[active_rows].mean().detach()})

    @staticmethod
    def _fusion_evidence(scores: torch.Tensor, candidate_scores: torch.Tensor, candidate_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Build non-negative, T-invariant evidence from namespace z-scores."""
        if scores.dim() != 2 or candidate_mask.shape != scores.shape:
            raise ValueError('scores and candidate_mask must have shape [B, V].')
        if candidate_scores.dim() != 2 or candidate_scores.size(1) == 0:
            raise ValueError('candidate_scores must have shape [B, K] with K > 0.')
        if candidate_scores.size(0) != scores.size(0):
            raise ValueError('scores and candidate_scores must share batch size.')
        mask = candidate_mask.to(device=scores.device, dtype=torch.bool)
        counts = mask.sum(dim=1, keepdim=True)
        if (counts == 0).any():
            raise ValueError('Each row must contain at least one valid candidate.')
        safe_scores = scores.masked_fill(~mask, 0.0)
        mean = safe_scores.sum(dim=1, keepdim=True) / counts.to(scores.dtype)
        centered = (scores - mean).masked_fill(~mask, 0.0)
        variance = centered.square().sum(dim=1, keepdim=True)
        variance = variance / counts.to(scores.dtype)
        std = variance.clamp_min(1e-06).sqrt()
        evidence = F.softplus((candidate_scores - mean) / std)
        return (evidence, std.squeeze(1).detach())

    @staticmethod
    def _topk_diversity(candidate_ids: torch.Tensor, namespace_ids: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Measure candidate-set diversity only within the same namespace."""
        if candidate_ids.dim() != 2 or candidate_ids.size(1) == 0:
            raise ValueError('candidate_ids must have shape [B, K] with K > 0.')
        if namespace_ids.shape != (candidate_ids.size(0),):
            raise ValueError('namespace_ids must have shape [B].')
        batch_size, top_k = candidate_ids.shape
        dtype = torch.float32
        zero = candidate_ids.new_zeros((), dtype=dtype)
        if batch_size < 2:
            pair_count = zero
            overlap = zero
            diversity = zero
        else:
            matches = candidate_ids[:, None, :, None].eq(candidate_ids[None, :, None, :])
            intersections = matches.any(dim=-1).sum(dim=-1).to(dtype)
            same_namespace = namespace_ids[:, None].eq(namespace_ids[None, :])
            pair_mask = torch.triu(torch.ones(batch_size, batch_size, dtype=torch.bool, device=candidate_ids.device), diagonal=1) & same_namespace
            pair_count = pair_mask.sum().to(dtype)
            if pair_mask.any():
                overlap = (intersections[pair_mask] / float(top_k)).mean()
                diversity = 1.0 - overlap
            else:
                overlap = zero
                diversity = zero
        namespace_unique_fractions = []
        for namespace_id in namespace_ids.unique(sorted=True):
            rows = namespace_ids.eq(namespace_id)
            row_ids = candidate_ids[rows]
            denominator = float(row_ids.numel())
            namespace_unique_fractions.append(row_ids.unique().numel() / denominator)
        unique_fraction = torch.tensor(namespace_unique_fractions, dtype=dtype, device=candidate_ids.device).mean() if namespace_unique_fractions else zero
        return {'pcrr_topk_pairwise_overlap': overlap.detach(), 'pcrr_topk_pairwise_diversity': diversity.detach(), 'pcrr_topk_unique_fraction': unique_fraction.detach(), 'pcrr_topk_same_namespace_pair_count': pair_count.detach()}

    @torch.no_grad()
    def prepare_decoding_cache(self, protein_states, protein_mask, go_tokens):
        """Cache fixed retrieval scores; history-dependent top-K is still per step."""
        if self.training:
            raise ValueError('PCRR decoding cache requires eval mode')
        signature, _ = self._aggregate_protein(protein_states, protein_mask)
        query = self.query_norm(self.protein_projection(signature))
        nodes, _ = self._encode_graph(query)
        scores = self.candidate_scorer(nodes).squeeze(-1).float()
        mask = self._candidate_mask(self._namespace_ids_for(go_tokens))
        counts = mask.sum(dim=1)
        minimum = int(counts.min().item())
        if minimum < 1:
            raise RuntimeError('PCRR candidate mask produced an empty namespace')
        return dict(scores=scores, masked_scores=scores.masked_fill(~mask, float('-inf')), candidate_mask=mask, minimum_count=minimum)

    def retrieve_from_decoding_cache(self, cache, go_tokens):
        if self.training:
            raise ValueError('PCRR decoding cache requires eval mode')
        pool_k = min(self.top_k + go_tokens.size(1), cache['minimum_count'])
        raw_scores, candidate_ids = torch.topk(cache['masked_scores'], pool_k, dim=1)
        evidence, _ = self._fusion_evidence(cache['scores'], raw_scores, cache['candidate_mask'])
        return PCRROutput(candidate_ids=candidate_ids, candidate_scores=evidence, retrieval_loss=None, diagnostics={})

    def forward(self, protein_states: torch.Tensor, protein_mask: Optional[torch.Tensor], go_tokens: torch.Tensor, targets: Optional[torch.Tensor]=None, diagnostic_request=None, recorder=None) -> PCRROutput:
        """Rank a namespace-constrained GO candidate pool per protein."""
        if protein_states.dim() != 3 or protein_states.size(2) != self.n_embd:
            raise ValueError(f'protein_states must have shape [B, P, {self.n_embd}].')
        if go_tokens.size(0) != protein_states.size(0):
            raise ValueError('go_tokens and protein_states must share batch size.')
        if targets is not None and targets.size(0) != protein_states.size(0):
            raise ValueError('targets and protein_states must share batch size.')
        spectral_signature, spectral_diagnostics = self._aggregate_protein(protein_states, protein_mask)
        protein_query = self.query_norm(self.protein_projection(spectral_signature))
        graph_nodes, relation_gate = self._encode_graph(protein_query)
        scores = self.candidate_scorer(graph_nodes).squeeze(-1).float()
        namespace_ids = self._namespace_ids_for(go_tokens)
        candidate_mask = self._candidate_mask(namespace_ids)
        candidate_counts = candidate_mask.sum(dim=1)
        if (candidate_counts == 0).any():
            raise RuntimeError('PCRR candidate mask produced an empty namespace.')
        masked_scores = scores.masked_fill(~candidate_mask, float('-inf'))
        top_k = min(self.top_k, int(candidate_counts.min().item()))
        pool_k = min(self.top_k + go_tokens.size(1), int(candidate_counts.min().item()))
        raw_candidate_scores, candidate_ids = torch.topk(masked_scores, k=pool_k, dim=1)
        candidate_scores, namespace_score_std = self._fusion_evidence(scores, raw_candidate_scores, candidate_mask)
        retrieval_loss = None
        diagnostics = {'pcrr_candidate_score_mean': raw_candidate_scores[:, :top_k].mean().detach(), 'pcrr_fusion_evidence_mean': candidate_scores[:, :top_k].mean().detach(), 'pcrr_namespace_score_std': namespace_score_std.mean(), 'pcrr_relation_route_mean': (relation_gate - 1.0).abs().mean().detach()}
        diagnostics.update(self.fusion_scale_diagnostics())
        diagnostics.update(spectral_diagnostics)
        diagnostics.update(self._topk_diversity(candidate_ids[:, :top_k], namespace_ids))
        if targets is not None:
            retrieval_loss, retrieval_diagnostics = self._retrieval_loss(masked_scores, candidate_ids[:, :top_k], targets, namespace_ids, candidate_mask)
            diagnostics.update(retrieval_diagnostics)
        return PCRROutput(candidate_ids=candidate_ids, candidate_scores=candidate_scores, retrieval_loss=retrieval_loss, diagnostics=diagnostics, raw_candidate_scores=raw_candidate_scores if diagnostic_request is not None and diagnostic_request.capture_fusion else None)

    def fuse_logits(self, logits: torch.Tensor, output: PCRROutput, go_tokens: torch.Tensor, decoder_states: Optional[torch.Tensor]=None, go_mask: Optional[torch.Tensor]=None, diagnostic_request=None, recorder=None, last_only=False) -> torch.Tensor:
        """Add the unseen top-K prior with optional causal context modulation.

        decoder_states must be final causal states BEFORE fusion. No future
        targets or sequence-wide pooling enter the per-position gate.
        """
        history_tokens = go_tokens
        if last_only:
            go_tokens = go_tokens[:, -1:]
            go_mask = go_mask[:, -1:] if go_mask is not None else None
        if logits.shape[:2] != go_tokens.shape:
            raise ValueError('logits and go_tokens must share shape [B, T].')
        if output.candidate_ids.shape != output.candidate_scores.shape:
            raise ValueError('PCRR candidate ids and scores must have equal shape.')
        if go_mask is not None and go_mask.shape != go_tokens.shape:
            raise ValueError('go_mask must match go_tokens shape.')
        inference_mode = getattr(self, 'fusion_inference_mode', 'full')
        if inference_mode != 'full' and self.training:
            raise ValueError('Fusion inference switch cannot enter training')
        if inference_mode == 'off':
            return logits
        if inference_mode == 'constant':
            gate = logits.new_ones((*go_tokens.shape, 1))
        elif self.context_gate is not None and self.fusion_gate_mode == 'dynamic':
            if decoder_states is None or decoder_states.shape != (*go_tokens.shape, self.n_embd):
                raise ValueError('Context fusion requires decoder_states with shape [B, T, n_embd].')
            gate = 2.0 * torch.sigmoid(self.context_gate(decoder_states).float())
        else:
            gate = logits.new_ones((*go_tokens.shape, 1))
        if last_only:
            seen = history_tokens.unsqueeze(-1).eq(output.candidate_ids.unsqueeze(1)).any(dim=1, keepdim=True)
        else:
            seen = go_tokens.unsqueeze(-1).eq(output.candidate_ids.unsqueeze(1))
            seen = seen.cumsum(dim=1).bool()
        available_scores = output.candidate_scores.unsqueeze(1).expand(-1, logits.size(1), -1)
        available_scores = available_scores.masked_fill(seen, float('-inf'))
        step_k = min(self.top_k, output.candidate_ids.size(1))
        bias, pool_indices = torch.topk(available_scores, k=step_k, dim=-1)
        pool_ids = output.candidate_ids.unsqueeze(1).expand(-1, logits.size(1), -1)
        candidate_ids = pool_ids.gather(-1, pool_indices)
        finite = torch.isfinite(bias)
        bias = bias.masked_fill(~finite, 0.0).clamp_min(0.0)
        evidence = bias
        effective_scale = logits.new_tensor(self.fusion_constant_strength) if inference_mode == 'constant' else self.fusion_scale_for(history_tokens)
        bias = bias.to(logits.dtype) * effective_scale.to(logits.dtype)
        bias = bias * gate.to(logits.dtype)
        fused_logits = logits.scatter_add(-1, candidate_ids, bias)
        if last_only:
            return fused_logits
        with torch.no_grad():
            valid_steps = go_tokens.ne(self.pad_token_id)
            if go_mask is not None:
                valid_steps &= go_mask.to(device=go_tokens.device, dtype=torch.bool)
            step_count = valid_steps.sum().clamp_min(1)
            gate_values = gate.squeeze(-1).float()
            gate_mean = gate_values.masked_fill(~valid_steps, 0).sum() / step_count
            gate_var = (gate_values - gate_mean).square().masked_fill(~valid_steps, 0).sum() / step_count
            if valid_steps.any():
                gate_min = gate_values[valid_steps].amin()
                gate_max = gate_values[valid_steps].amax()
            else:
                gate_min = gate_values.new_zeros(())
                gate_max = gate_values.new_zeros(())
            valid_bias = finite & valid_steps.unsqueeze(-1)
            bias_count = valid_bias.sum().clamp_min(1)
            actual_bias = bias.detach().float().masked_fill(~valid_bias, 0)
            signed_bias_mean = actual_bias.sum() / bias_count
            bias_var = (actual_bias - signed_bias_mean).square().masked_fill(~valid_bias, 0).sum() / bias_count
            valid_logit_values = logits.detach().float()[valid_steps]
            logit_std = valid_logit_values.std(unbiased=False) if valid_logit_values.numel() else logits.new_zeros((), dtype=torch.float32)
            top1_changed = (logits.detach().argmax(dim=-1) != fused_logits.detach().argmax(dim=-1)) & valid_steps
            output.diagnostics.update({'pcrr_fusion_gate_mean': gate_mean, 'pcrr_fusion_gate_std': gate_var.sqrt(), 'pcrr_fusion_gate_min': gate_min, 'pcrr_fusion_gate_max': gate_max, 'pcrr_fusion_bias_mean': signed_bias_mean, 'pcrr_fusion_bias_std': bias_var.sqrt(), 'pcrr_fusion_bias_abs_mean': actual_bias.abs().sum() / bias_count, 'pcrr_fusion_bias_abs_max': actual_bias.abs().amax(), 'pcrr_fusion_bias_positive_fraction': (actual_bias > 0).sum() / bias_count, 'pcrr_fusion_bias_negative_fraction': (actual_bias < 0).sum() / bias_count, 'pcrr_fusion_bias_to_logit_std': actual_bias.abs().sum() / bias_count / logit_std.clamp_min(1e-06), 'pcrr_fusion_top1_change_fraction': top1_changed.sum().to(torch.float32) / step_count})
        return fused_logits
__all__ = ['PCRRHead', 'PCRROutput']
