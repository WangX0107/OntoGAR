import math
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel
from OntoGAR.modules.common import LayerNorm, ProteinProjection
from OntoGAR.modules.pcrr import PCRRHead
from OntoGAR.modules.decoding_cache import prepare_decoding_cache, expand_decoding_cache, validate_decoding_cache
from OntoGAR.modules.ogad import OGADDecoderBlock, build_ogad_attention_mask, build_ogad_token_mask, build_ogad_valid_pair_mask, lookup_sparse_ia_similarity, masked_autoregressive_cross_entropy
try:
    import wandb
except ImportError:
    wandb = None

class OntoGAR(nn.Module):
    """OntoGAR with OGAD decoding and a decoupled PCRR candidate prior.

    A single GO resource initializes sparse IA-Cos bias and PCRR metadata.
    """

    def __init__(self, config, *, defer_graph_resource_loading: bool=False):
        super().__init__()
        assert config.vocab_size is not None
        assert config.block_size is not None
        self.config = config
        self.training_stage = 'inference'
        self.finetune_last_n_decoder_layers = 2
        self.protein_projection = ProteinProjection(config)
        self.transformer = nn.ModuleDict(dict(wte=nn.Embedding(config.vocab_size, config.n_embd), wpe=nn.Embedding(config.block_size, config.n_embd), drop=nn.Dropout(config.dropout), h=nn.ModuleList([OGADDecoderBlock(config) for _ in range(config.n_layer)]), ln_f_protein=LayerNorm(config.n_embd, bias=config.bias), ln_f_go=LayerNorm(config.n_embd, bias=config.bias)))
        self.organism_embedding = nn.Embedding(config.organism_vocab_size, config.n_embd)
        self.lvl_token_id = getattr(config, 'lvl_token_id', None)
        self.use_level_encoding = getattr(config, 'use_level_encoding', False) and self.lvl_token_id is not None
        self.max_go_levels = getattr(config, 'max_go_levels', 16)
        self.level_dropout = nn.Dropout(getattr(config, 'lvl_dropout', config.dropout))
        self.level_embedding = nn.Embedding(self.max_go_levels, config.n_embd) if self.use_level_encoding else None
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.transformer.wte.weight = self.lm_head.weight
        self.pcrr_head = PCRRHead(config)
        self.ontology_resources_path = getattr(config, 'ontology_resources_path', None)
        self.defer_graph_resource_loading = bool(defer_graph_resource_loading)
        self.register_buffer('graph_node_embedding_initialized', torch.tensor(False, dtype=torch.bool), persistent=True)
        self.register_buffer('graph_node_mask', torch.ones(config.vocab_size, dtype=torch.bool), persistent=False)
        self.register_buffer('ia_similarity_keys', torch.empty(0, dtype=torch.long), persistent=False)
        self.register_buffer('ia_similarity_values', torch.empty(0, dtype=torch.uint8), persistent=False)
        self.apply(self._init_weights)
        self.pcrr_head.reset_fusion_gate()
        self.initialize_graph_node_embeddings_from_tokens()
        for pn, p in self.named_parameters():
            if pn.endswith('c_proj.weight'):
                torch.nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))
        self.embed_model_type = 'esm2'
        self.esm = AutoModel.from_pretrained(config.embed_model_path)
        print(f'Loaded ESM2 model from {config.embed_model_path}')
        for param in self.esm.parameters():
            param.requires_grad = False
        if not config.freeze_esm and config.esm_num_unfrozen_layers > 0:
            self._unfreeze_esm_layers(config.esm_num_unfrozen_layers, config.protein_layer_index)
            self.esm.train()
        else:
            self.esm.eval()
        trainable_esm = sum((p.numel() for p in self.esm.parameters() if p.requires_grad))
        total_esm = sum((p.numel() for p in self.esm.parameters()))
        print(f'ESM parameters: {trainable_esm / 1000000.0:.2f}M trainable / {total_esm / 1000000.0:.2f}M total')
        print(f'ESM training mode: {self.esm.training}')
        if not self.defer_graph_resource_loading:
            self._maybe_load_graph_reasoning_resources()
        print('number of parameters: %.2fM' % (self.get_num_params() / 1000000.0,))

    def _strict_graph_node_mask(self, node_mask: Optional[torch.Tensor]=None) -> torch.Tensor:
        """Validate ontology-node metadata and always exclude special tokens."""
        vocab_size = int(self.config.vocab_size)
        if node_mask is None:
            mask = torch.ones(vocab_size, dtype=torch.bool)
        else:
            mask = node_mask.bool().view(-1)
            if mask.numel() != vocab_size:
                raise ValueError(f'node_mask length {mask.numel()} does not match vocab_size {vocab_size}')
        special_ids = {0, getattr(self.config, 'pad_token_id', None), getattr(self.config, 'mf_start_token_id', None), getattr(self.config, 'mf_end_token_id', None), getattr(self.config, 'bp_start_token_id', None), getattr(self.config, 'bp_end_token_id', None), getattr(self.config, 'cc_start_token_id', None), getattr(self.config, 'cc_end_token_id', None), getattr(self.config, 'lvl_token_id', None)}
        for token_id in special_ids:
            if token_id is not None and 0 <= int(token_id) < vocab_size:
                mask[int(token_id)] = False
        if not mask.any():
            raise ValueError('graph_node_mask excludes every ontology node.')
        return mask

    def set_graph(self, edge_index: torch.Tensor, edge_type: Optional[torch.Tensor]=None, node_mask: Optional[torch.Tensor]=None, namespace_ids: Optional[torch.Tensor]=None):
        """Install one in-memory GO graph for hierarchy metadata and PCRR."""
        if edge_index.dim() != 2 or edge_index.size(0) != 2:
            raise ValueError(f'edge_index must have shape [2, E], got {tuple(edge_index.shape)}')
        parent_edges = edge_index.long()
        parent_edge_types = edge_type.long().view(-1) if edge_type is not None else None
        if parent_edge_types is not None and parent_edge_types.numel() != parent_edges.size(1):
            raise ValueError('edge_type must align one-to-one with edge_index.')
        if parent_edges.numel() > 0:
            parent, child = parent_edges
            valid = (parent >= 0) & (parent < self.config.vocab_size) & (child >= 0) & (child < self.config.vocab_size)
            parent_edges = parent_edges[:, valid]
            if parent_edge_types is not None:
                parent_edge_types = parent_edge_types[valid]
        if parent_edges.numel() == 0:
            raise ValueError('The loaded GO graph contains no valid ontology edges.')
        self.graph_node_mask = self._strict_graph_node_mask(node_mask)
        self.pcrr_head.set_graph(parent_edges, edge_type=parent_edge_types, node_mask=self.graph_node_mask, namespace_ids=namespace_ids)
        self.graph_node_mask = self.pcrr_head.graph_node_mask
        return self

    def load_graph_resources(self, *, resources: Optional[dict]=None):
        """Install one validated ontology bundle for OGAD and PCRR."""
        if resources is None:
            if not self.ontology_resources_path:
                raise ValueError('OGAD/PCRR requires ontology_resources_path or an injected validated ontology resource bundle.')
            from OntoGAR.data.ontology_resources import load_ontology_resources
            resources = load_ontology_resources(self.ontology_resources_path, expected_vocab_size=int(self.config.vocab_size))
        from OntoGAR.utils.go_graph_builder import ONTOLOGY_RESOURCE_TYPE, ONTOLOGY_RESOURCE_VERSION, validate_ontology_resource_bundle
        validation_payload = resources
        if 'resource_type' not in resources:
            validation_payload = {'resource_type': ONTOLOGY_RESOURCE_TYPE, 'version': ONTOLOGY_RESOURCE_VERSION, 'metadata': resources.get('metadata', {}), 'resources': resources}
        normalized = validate_ontology_resource_bundle(validation_payload, expected_vocab_size=int(self.config.vocab_size))
        self.set_graph(normalized['edge_index'], edge_type=normalized.get('edge_type'), node_mask=normalized['node_mask'], namespace_ids=normalized.get('namespace_ids'))
        print('Loaded one validated GO resource for backbone metadata, IA-OGAD, and PCRR.')
        resource_device = self.transformer.wte.weight.device
        self.ia_similarity_keys = normalized['ia_similarity_keys'].to(resource_device)
        self.ia_similarity_values = normalized['ia_similarity_values'].to(resource_device)
        print(f'Loaded IA-OGAD sparse pairs: {self.ia_similarity_keys.numel()}')
        return self

    def _maybe_load_graph_reasoning_resources(self):
        """Load the configured unified ontology resource artifact."""
        return self.load_graph_resources()

    def initialize_graph_node_embeddings_from_tokens(self, force: bool=False) -> bool:
        """Copy token embeddings once, then train ontology nodes independently."""
        already_initialized = bool(self.graph_node_embedding_initialized.item())
        if already_initialized and (not force):
            return False
        with torch.no_grad():
            self.pcrr_head.initialize_node_embeddings_from_tokens(self.transformer.wte.weight)
            self.graph_node_embedding_initialized.fill_(True)
        print('Initialized PCRR node embeddings from decoder token embeddings.')
        return True

    def train(self, mode: bool=True):
        """Apply ordinary train mode, then restore stage-frozen modules."""
        super().train(mode)
        if getattr(self.config, 'freeze_esm', True):
            self.esm.eval()
        if mode:
            self._apply_training_stage_modes()
        return self

    def eval(self):
        super().eval()
        self.esm.eval()
        return self

    @staticmethod
    def _set_module_requires_grad(module, requires_grad: bool) -> None:
        if module is None:
            return
        for parameter in module.parameters():
            parameter.requires_grad = requires_grad

    def configure_training_stage(self, stage: str, *, finetune_last_n_decoder_layers: int=2) -> dict[str, int]:
        """Select the trainable surface for one pipeline phase."""
        valid_stages = {'pcrr_retrieval', 'pcrr_fusion_calibration', 'fusion_finetune'}
        if stage not in valid_stages:
            raise ValueError(f'training stage must be one of {sorted(valid_stages)}, got {stage!r}.')
        last_n = int(finetune_last_n_decoder_layers)
        if last_n < 0 or last_n > len(self.transformer.h):
            raise ValueError(f'finetune_last_n_decoder_layers must be between 0 and {len(self.transformer.h)}, got {last_n}.')
        for parameter in self.parameters():
            parameter.requires_grad = False
        if stage == 'pcrr_retrieval':
            self._set_module_requires_grad(self.pcrr_head, True)
            self.pcrr_head.freeze_inactive_retrieval_parameters()
            self.pcrr_head.logit_scale.requires_grad = False
            self._set_module_requires_grad(self.pcrr_head.context_gate, False)
        else:
            self.pcrr_head.logit_scale.requires_grad = True
            self._set_module_requires_grad(self.pcrr_head.context_gate, self.pcrr_head.fusion_gate_mode == 'dynamic')
            if stage == 'fusion_finetune':
                for block in self.transformer.h:
                    attention = block.attn
                    attention.ia_scale_logit.requires_grad = True
                if last_n:
                    for block in self.transformer.h[-last_n:]:
                        self._set_module_requires_grad(block.ln_1_go, True)
                        self._set_module_requires_grad(block.attn.go_qkv, True)
                        self._set_module_requires_grad(block.attn.go_proj, True)
                        self._set_module_requires_grad(getattr(block.attn, 'go_gate_proj', None), True)
                        self._set_module_requires_grad(block.ln_2_go, True)
                        self._set_module_requires_grad(block.mlp_go, True)
                self._set_module_requires_grad(self.transformer.ln_f_go, True)
        self.training_stage = stage
        self.finetune_last_n_decoder_layers = last_n
        self._apply_training_stage_modes()
        counts = {'trainable': 0, 'frozen': 0}
        for parameter in self.parameters():
            key = 'trainable' if parameter.requires_grad else 'frozen'
            counts[key] += parameter.numel()
        return counts

    def _apply_training_stage_modes(self) -> None:
        """Keep every stage-frozen feature producer deterministic."""
        if not self.training:
            return
        self.esm.eval()
        if self.training_stage in {'pcrr_retrieval', 'pcrr_fusion_calibration'}:
            self.protein_projection.eval()
            self.transformer.eval()
            self.level_dropout.eval()
            self.pcrr_head.train(self.training_stage == 'pcrr_retrieval')
            return
        if self.training_stage != 'fusion_finetune':
            return
        self.protein_projection.eval()
        self.transformer.drop.eval()
        self.level_dropout.eval()
        self.pcrr_head.eval()
        for block in self.transformer.h:
            block.eval()

    def _unfreeze_esm_layers(self, num_layers, protein_layer_index=-1):
        """Unfreeze the top N transformer layers of the ESM encoder."""
        for param in self.esm.parameters():
            param.requires_grad = False
        encoder = getattr(self.esm, 'encoder', None)
        layer_stack = None
        if encoder is not None:
            layer_stack = getattr(encoder, 'layer', None) or getattr(encoder, 'layers', None)
        if layer_stack is None:
            raise AttributeError('ESM backbone does not expose encoder layers to unfreeze.')
        total_layers = len(layer_stack)
        extract_layer = protein_layer_index if protein_layer_index >= 0 else total_layers - 1
        extract_layer = min(max(extract_layer, 0), total_layers - 1)
        num_layers = int(num_layers)
        if num_layers <= 0:
            return
        if num_layers > extract_layer + 1:
            raise ValueError(f'Cannot unfreeze {num_layers} layers when only extracting from layer {extract_layer}. Maximum unfrozen layers: {extract_layer + 1}')
        start_layer = max(0, extract_layer - num_layers + 1)
        layers_to_unfreeze = list(range(start_layer, extract_layer + 1))
        print(f'Unfreezing ESM2 layers: {layers_to_unfreeze} (extracting from layer {extract_layer})')
        for layer_idx in layers_to_unfreeze:
            for param in layer_stack[layer_idx].parameters():
                param.requires_grad = True

    def get_num_params(self, non_embedding=True):
        n_params = sum((p.numel() for p in self.parameters()))
        if non_embedding:
            n_params -= self.transformer.wte.weight.numel()
        return n_params

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _build_level_ids(self, go_tokens: torch.Tensor) -> torch.Tensor:
        if not self.use_level_encoding:
            return torch.zeros_like(go_tokens, dtype=torch.long)
        separators = go_tokens.eq(int(self.lvl_token_id)).long()
        level_ids = separators.cumsum(dim=1) - separators
        return level_ids.clamp_max(self.max_go_levels - 1)

    def calculate_losses(self, logits: torch.Tensor, targets: torch.Tensor, go_mask: Optional[torch.Tensor]=None, go_tokens: Optional[torch.Tensor]=None, pcrr_loss: Optional[torch.Tensor]=None, pcrr_diagnostics: Optional[dict]=None):
        """Combine masked token CE with PCRR retrieval supervision.

        Dataset contract:
        - ``go_tokens`` are shifted decoder inputs.
        - ``targets`` are the one-step-ahead GO targets.
        - ``go_mask`` is True only for real (unpadded) sequence positions.
        - ``pad_token_id`` may also appear for an unknown GO term because the
          tokenizer falls back to ``<pad>`` for out-of-vocabulary GO terms.

        Therefore CE supervision is valid only when the batch position is real
        and neither the current input token nor its target is ``<pad>``.
        """
        ce_loss = masked_autoregressive_cross_entropy(logits, targets, expected_vocab_size=int(self.config.vocab_size), pad_token_id=int(getattr(self.config, 'pad_token_id', 0)), go_mask=go_mask, go_tokens=go_tokens)
        loss_dict = {'ce_loss': ce_loss}
        if pcrr_loss is not None:
            if pcrr_loss.ndim != 0:
                pcrr_loss = pcrr_loss.mean()
            loss_dict['graph_loss'] = pcrr_loss
        if pcrr_diagnostics:
            loss_dict.update(pcrr_diagnostics)
        return (ce_loss, loss_dict)

    def _encode_protein(self, protein_tokens, protein_mask, protein_embeddings=None):
        if protein_embeddings is not None:
            return protein_embeddings
        with torch.set_grad_enabled(self.training and (not self.config.freeze_esm)):
            use_hidden_states = hasattr(self.config, 'protein_layer_index') and self.config.protein_layer_index != -1
            protein_outputs = self.esm(input_ids=protein_tokens, attention_mask=protein_mask, output_hidden_states=use_hidden_states)
            if use_hidden_states:
                hidden_states = protein_outputs.hidden_states
                layer_idx = self.config.protein_layer_index
                if layer_idx < 0:
                    layer_idx = len(hidden_states) + layer_idx
                if not hasattr(self, '_layer_logged'):
                    print(f'Using ESM2 layer {layer_idx} out of {len(hidden_states)} total layers')
                    self._layer_logged = True
                protein_embeddings = hidden_states[layer_idx]
            else:
                protein_embeddings = protein_outputs.last_hidden_state
            if protein_mask is not None:
                mask = protein_mask.to(protein_embeddings.dtype).unsqueeze(-1)
                protein_embeddings = protein_embeddings * mask
        return protein_embeddings

    def forward(self, protein_tokens, go_tokens, targets=None, protein_mask=None, go_mask=None, organism_id=None, protein_embeddings=None, precomputed_level_ids=None, diagnostic_request=None, recorder=None, intervention=None, return_all_logits=False, decoding_cache=None):
        if getattr(self.pcrr_head, 'fusion_inference_mode', 'full') != 'full' and (self.training or targets is not None):
            raise ValueError('Fusion inference intervention requires eval mode and targets=None')
        device = go_tokens.device
        batch_size, _ = go_tokens.size()
        if decoding_cache is None:
            protein_embeddings = self._encode_protein(protein_tokens, protein_mask, protein_embeddings)
            protein_states = self.protein_projection(protein_embeddings)
        else:
            validate_decoding_cache(self, decoding_cache, protein_tokens, go_tokens, targets=targets, diagnostic_request=diagnostic_request, recorder=recorder, intervention=intervention)
            protein_states = decoding_cache['initial_states']
        protein_length = protein_states.size(1)
        go_length = go_tokens.size(1)
        total_length = protein_length + go_length
        if total_length > self.config.block_size:
            raise ValueError(f'Total sequence length ({total_length} = {protein_length} protein + {go_length} GO) exceeds block_size ({self.config.block_size}).')
        go_states = self.transformer.wte(go_tokens)
        positions = torch.arange(0, go_length, device=device, dtype=torch.long).unsqueeze(0).expand(batch_size, -1)
        go_states = go_states + self.transformer.wpe(positions)
        if organism_id is not None:
            organism_states = self.organism_embedding(organism_id).unsqueeze(1).expand(-1, go_length, -1)
            go_states = go_states + organism_states
        if self.use_level_encoding:
            if precomputed_level_ids is not None:
                if precomputed_level_ids.shape != go_tokens.shape:
                    raise ValueError(f'precomputed_level_ids must match go_tokens shape: got {tuple(precomputed_level_ids.shape)}, expected {tuple(go_tokens.shape)}.')
                level_ids = precomputed_level_ids.to(device=go_tokens.device, dtype=torch.long, non_blocking=True)
            else:
                level_ids = self._build_level_ids(go_tokens)
            go_states = go_states + self.level_dropout(self.level_embedding(level_ids))
        go_states = self.transformer.drop(go_states)
        if self.ia_similarity_keys.numel() == 0:
            raise RuntimeError('IA-OGAD similarity resources are not loaded.')
        go_token_ids = go_tokens.long()
        biological_bias = lookup_sparse_ia_similarity(go_token_ids, self.ia_similarity_keys, self.ia_similarity_values, int(self.config.vocab_size)).to(go_states.dtype)
        topology_token_mask = build_ogad_token_mask(go_token_ids, self.graph_node_mask, self.config, go_mask)
        biological_bias *= build_ogad_valid_pair_mask(topology_token_mask).to(go_states.dtype)
        if not getattr(self.config, 'use_ia_bias', True):
            biological_bias = torch.zeros_like(biological_bias)
        biological_bias = biological_bias
        attention_mask = build_ogad_attention_mask(protein_mask, go_mask, batch_size, protein_length, go_length, device)
        attention_mask = attention_mask
        for layer_index, block in enumerate(self.transformer.h):
            go_states, protein_states = block(go_states, protein_states, protein_mask, go_mask, biological_bias=biological_bias, attention_mask=attention_mask, diagnostic_request=diagnostic_request, recorder=recorder, layer_index=layer_index, total_layers=len(self.transformer.h), protein_cache=decoding_cache['layers'][layer_index] if decoding_cache is not None else None)
        go_states = self.transformer.ln_f_go(go_states)
        last_only = decoding_cache is not None and (not return_all_logits)
        logit_states = go_states[:, -1:] if last_only else go_states
        logits = self.lm_head(logit_states)
        if decoding_cache is None:
            pcrr_output = self.pcrr_head(protein_states=protein_states.detach(), protein_mask=protein_mask, go_tokens=go_tokens, targets=targets, diagnostic_request=diagnostic_request, recorder=recorder)
        else:
            pcrr_output = self.pcrr_head.retrieve_from_decoding_cache(decoding_cache['retrieval'], go_tokens)
        fusion_enabled = self.training_stage != 'pcrr_retrieval' and getattr(self.pcrr_head, 'fusion_inference_mode', 'full') != 'off'
        if fusion_enabled:
            logits = self.pcrr_head.fuse_logits(logits, pcrr_output, go_tokens, decoder_states=logit_states, go_mask=go_mask, diagnostic_request=diagnostic_request, recorder=recorder, last_only=last_only)
        loss_dict = {'ce_loss': None, 'graph_loss': None}
        if targets is not None:
            loss, calculated = self.calculate_losses(logits, targets, go_mask=go_mask, go_tokens=go_tokens, pcrr_loss=pcrr_output.retrieval_loss, pcrr_diagnostics=pcrr_output.diagnostics)
            loss_dict.update(calculated)
        else:
            if not return_all_logits:
                logits = logits[:, [-1], :]
            loss = None
        return (logits, loss, loss_dict)

    @torch.no_grad()
    def generate(self, protein_tokens, protein_mask, go_tokens, max_new_tokens, temperature=1.0, top_k=None, organism_id=None, protein_embeddings=None):
        if protein_embeddings is None:
            with torch.no_grad():
                use_hidden_states = hasattr(self.config, 'protein_layer_index') and self.config.protein_layer_index != -1
                protein_outputs = self.esm(input_ids=protein_tokens, attention_mask=protein_mask, output_hidden_states=use_hidden_states)
                if use_hidden_states:
                    hidden_states = protein_outputs.hidden_states
                    layer_idx = self.config.protein_layer_index
                    if layer_idx < 0:
                        layer_idx = len(hidden_states) + layer_idx
                    if not hasattr(self, '_layer_logged'):
                        print(f'Using ESM2 layer {layer_idx} out of {len(hidden_states)} total layers')
                        self._layer_logged = True
                    protein_embeddings = hidden_states[layer_idx]
                else:
                    protein_embeddings = protein_outputs.last_hidden_state
                if protein_mask is not None:
                    mask = protein_mask.to(protein_embeddings.dtype).unsqueeze(-1)
                    protein_embeddings = protein_embeddings * mask
        finished_sequences = torch.zeros(go_tokens.size(0), dtype=torch.bool, device=go_tokens.device)
        pad_token_id = 0
        go_mask = torch.ones_like(go_tokens, dtype=torch.bool)
        end_token_ids = [self.config.mf_end_token_id if hasattr(self.config, 'mf_end_token_id') else 2, self.config.bp_end_token_id if hasattr(self.config, 'bp_end_token_id') else 4, self.config.cc_end_token_id if hasattr(self.config, 'cc_end_token_id') else 6]
        for _ in range(max_new_tokens):
            logits, _, _ = self(protein_tokens=protein_tokens, protein_mask=protein_mask, go_tokens=go_tokens, go_mask=go_mask, organism_id=organism_id, protein_embeddings=protein_embeddings)
            logits = logits[:, -1, :]
            for idx in range(logits.size(0)):
                if finished_sequences[idx]:
                    logits[idx, :] = float('-inf')
                    logits[idx, pad_token_id] = 0.0
            logits = torch.where(finished_sequences.unsqueeze(1), logits, logits / temperature)
            if top_k is not None:
                topk_mask = ~finished_sequences
                if topk_mask.any():
                    v, _ = torch.topk(logits[topk_mask], min(top_k, logits.size(-1)))
                    logits[topk_mask] = torch.where(logits[topk_mask] < v[:, [-1]], torch.tensor(float('-inf'), device=logits.device), logits[topk_mask])
            probs = F.softmax(logits, dim=-1)
            next_tokens = torch.multinomial(probs, num_samples=1)
            go_tokens = torch.cat((go_tokens, next_tokens), dim=1)
            new_token_mask = ~finished_sequences
            go_mask = torch.cat((go_mask, new_token_mask.unsqueeze(1)), dim=1)
            for end_token_id in end_token_ids:
                finished_sequences = finished_sequences | (next_tokens.squeeze(-1) == end_token_id)
            if finished_sequences.all():
                break
        return go_tokens

    @torch.no_grad()
    def generate_beam_search(self, protein_tokens, protein_mask, go_tokens, max_new_tokens, beam_size=5, length_penalty=0.6, organism_id=None, protein_embeddings=None, use_protein_cache=False):
        batch_size = go_tokens.size(0)
        device = go_tokens.device
        vocab_size = self.config.vocab_size
        pad_token_id = 0
        if protein_embeddings is None:
            with torch.no_grad():
                use_hidden_states = hasattr(self.config, 'protein_layer_index') and self.config.protein_layer_index != -1
                protein_outputs = self.esm(input_ids=protein_tokens, attention_mask=protein_mask, output_hidden_states=use_hidden_states)
                if use_hidden_states:
                    hidden_states = protein_outputs.hidden_states
                    layer_idx = self.config.protein_layer_index
                    if layer_idx < 0:
                        layer_idx = len(hidden_states) + layer_idx
                    protein_embeddings = hidden_states[layer_idx]
                else:
                    protein_embeddings = protein_outputs.last_hidden_state
                if protein_mask is not None:
                    mask = protein_mask.to(protein_embeddings.dtype).unsqueeze(-1)
                    protein_embeddings = protein_embeddings * mask
        decoding_cache = None
        if use_protein_cache and max_new_tokens > 0:
            decoding_cache = expand_decoding_cache(prepare_decoding_cache(self, protein_embeddings, protein_mask, go_tokens), beam_size)
        end_token_ids = [self.config.mf_end_token_id if hasattr(self.config, 'mf_end_token_id') else 2, self.config.bp_end_token_id if hasattr(self.config, 'bp_end_token_id') else 4, self.config.cc_end_token_id if hasattr(self.config, 'cc_end_token_id') else 6]
        protein_tokens_expanded = protein_tokens.repeat_interleave(beam_size, dim=0)
        protein_mask_expanded = protein_mask.repeat_interleave(beam_size, dim=0)
        protein_embeddings_expanded = None if decoding_cache is not None else protein_embeddings.repeat_interleave(beam_size, dim=0)
        organism_id_expanded = organism_id.repeat_interleave(beam_size, dim=0) if organism_id is not None else None
        beam_sequences = go_tokens.repeat_interleave(beam_size, dim=0)
        go_mask = torch.ones_like(beam_sequences, dtype=torch.bool)
        if beam_size < 1:
            raise ValueError('beam_size must be positive')
        beam_scores = torch.full((batch_size, beam_size), float('-inf'), device=device)
        beam_scores[:, 0] = 0.0
        beam_scores = beam_scores.reshape(-1)
        finished_beams = torch.zeros(batch_size * beam_size, dtype=torch.bool, device=device)
        best_completed_scores = torch.full((batch_size,), float('-inf'), device=device, dtype=torch.float64)
        completed_lengths = torch.zeros(batch_size, dtype=torch.long, device=device)
        best_completed = torch.full((batch_size, go_tokens.size(1) + max_new_tokens), pad_token_id, dtype=go_tokens.dtype, device=device)
        batch_rows = torch.arange(batch_size, device=device)
        steps_taken = 0
        for step in range(max_new_tokens):
            steps_taken = step + 1
            cache_kwargs = {'decoding_cache': decoding_cache} if decoding_cache is not None else {}
            logits, *_ = self(protein_tokens=protein_tokens_expanded, protein_mask=protein_mask_expanded, go_tokens=beam_sequences, go_mask=go_mask, organism_id=organism_id_expanded, protein_embeddings=protein_embeddings_expanded, **cache_kwargs)
            next_token_logits = logits[:, -1, :]
            log_probs = F.log_softmax(next_token_logits.float(), dim=-1)
            log_probs[finished_beams] = float('-inf')
            log_probs[finished_beams, pad_token_id] = 0.0
            next_scores = beam_scores.unsqueeze(1) + log_probs
            next_scores = next_scores.view(batch_size, beam_size * vocab_size)
            top_scores, top_indices = torch.topk(next_scores, beam_size, dim=1)
            beam_indices = top_indices // vocab_size
            token_indices = top_indices % vocab_size
            batch_offsets = torch.arange(batch_size, device=device).unsqueeze(1) * beam_size
            global_beam_indices = (batch_offsets + beam_indices).view(-1)
            new_sequences = beam_sequences[global_beam_indices]
            new_go_mask = go_mask[global_beam_indices]
            new_tokens = token_indices.view(-1, 1)
            beam_sequences = torch.cat([new_sequences, new_tokens], dim=1)
            beam_scores = top_scores.view(-1)
            new_finished = torch.zeros(batch_size * beam_size, dtype=torch.bool, device=device)
            for end_token_id in end_token_ids:
                new_finished = new_finished | (new_tokens.squeeze(-1) == end_token_id)
            old_finished = finished_beams[global_beam_indices]
            finished_beams = old_finished | new_finished
            new_token_mask = ~finished_beams
            go_mask = torch.cat([new_go_mask, new_token_mask.unsqueeze(1)], dim=1)
            current_length = beam_sequences.size(1)
            newly_completed = (new_finished & ~old_finished).view(batch_size, beam_size)
            normalized_scores = beam_scores.view(batch_size, beam_size).double() / (current_length - 1) ** length_penalty
            normalized_scores = normalized_scores.masked_fill(~newly_completed, float('-inf'))
            completed_score, completed_beam = normalized_scores.max(dim=1)
            improve = completed_score > best_completed_scores
            chosen = beam_sequences.view(batch_size, beam_size, current_length)[batch_rows, completed_beam]
            best_completed[:, :current_length] = torch.where(improve[:, None], chosen, best_completed[:, :current_length])
            completed_lengths = torch.where(improve, current_length, completed_lengths)
            best_completed_scores = torch.maximum(best_completed_scores, completed_score)
            max_future_length = current_length + (max_new_tokens - step - 1)
            best_active = beam_scores.view(batch_size, beam_size).masked_fill(finished_beams.view(batch_size, beam_size), float('-inf')).max(dim=1).values.double()
            optimistic = best_active / max_future_length ** length_penalty
            cannot_improve = completed_lengths.gt(0).all() & ~(optimistic > best_completed_scores).any()
            if bool(cannot_improve | finished_beams.all()):
                break
        results = []
        lengths = completed_lengths.cpu().tolist()
        fallback_beams = beam_scores.view(batch_size, beam_size).argmax(dim=1).cpu().tolist()
        for b, length in enumerate(lengths):
            if length:
                results.append(best_completed[b, :length])
            else:
                results.append(beam_sequences[b * beam_size + fallback_beams[b]])
        max_len = max((seq.size(0) for seq in results))
        padded_results = []
        for seq in results:
            if seq.size(0) < max_len:
                padding = torch.full((max_len - seq.size(0),), pad_token_id, device=device, dtype=seq.dtype)
                seq = torch.cat([seq, padding])
            padded_results.append(seq)
        self._last_beam_profile = dict(steps=steps_taken, batch_size=batch_size, beam_size=beam_size, use_protein_cache=decoding_cache is not None)
        return torch.stack(padded_results, dim=0)

class Stage1OntoGAR(nn.Module):
    """Stage 1 OGAD backbone used before retrieval training."""

    def __init__(self, config, *, defer_graph_resource_loading: bool=False):
        super().__init__()
        assert config.vocab_size is not None
        assert config.block_size is not None
        self.config = config
        self.protein_projection = ProteinProjection(config)
        self.transformer = nn.ModuleDict(dict(wte=nn.Embedding(config.vocab_size, config.n_embd), wpe=nn.Embedding(config.block_size, config.n_embd), drop=nn.Dropout(config.dropout), h=nn.ModuleList([OGADDecoderBlock(config) for _ in range(config.n_layer)]), ln_f_protein=LayerNorm(config.n_embd, bias=config.bias), ln_f_go=LayerNorm(config.n_embd, bias=config.bias)))
        self.organism_embedding = nn.Embedding(config.organism_vocab_size, config.n_embd)
        self.lvl_token_id = getattr(config, 'lvl_token_id', None)
        self.use_level_encoding = getattr(config, 'use_level_encoding', False) and self.lvl_token_id is not None
        self.max_go_levels = getattr(config, 'max_go_levels', 16)
        self.level_dropout = nn.Dropout(getattr(config, 'lvl_dropout', config.dropout))
        self.level_embedding = nn.Embedding(self.max_go_levels, config.n_embd) if self.use_level_encoding else None
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.transformer.wte.weight = self.lm_head.weight
        self.ontology_resources_path = getattr(config, 'ontology_resources_path', None)
        self.defer_graph_resource_loading = bool(defer_graph_resource_loading)
        self.register_buffer('graph_node_mask', torch.ones(config.vocab_size, dtype=torch.bool), persistent=False)
        self.register_buffer('ia_similarity_keys', torch.empty(0, dtype=torch.long), persistent=False)
        self.register_buffer('ia_similarity_values', torch.empty(0, dtype=torch.uint8), persistent=False)
        self.apply(self._init_weights)
        for pn, p in self.named_parameters():
            if pn.endswith('c_proj.weight'):
                torch.nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))
        self.embed_model_type = 'esm2'
        self.esm = AutoModel.from_pretrained(config.embed_model_path)
        print(f'Loaded ESM2 model from {config.embed_model_path}')
        for param in self.esm.parameters():
            param.requires_grad = False
        if not config.freeze_esm and config.esm_num_unfrozen_layers > 0:
            self._unfreeze_esm_layers(config.esm_num_unfrozen_layers, config.protein_layer_index)
            self.esm.train()
        else:
            self.esm.eval()
        trainable_esm = sum((p.numel() for p in self.esm.parameters() if p.requires_grad))
        total_esm = sum((p.numel() for p in self.esm.parameters()))
        print(f'ESM parameters: {trainable_esm / 1000000.0:.2f}M trainable / {total_esm / 1000000.0:.2f}M total')
        print(f'ESM training mode: {self.esm.training}')
        if not self.defer_graph_resource_loading:
            self._maybe_load_graph_reasoning_resources()
        print('number of parameters: %.2fM' % (self.get_num_params() / 1000000.0,))

    def set_graph_node_mask(self, node_mask: torch.Tensor):
        node_mask = node_mask.bool().view(-1)
        if node_mask.numel() != self.config.vocab_size:
            raise ValueError(f'node_mask length {node_mask.numel()} does not match vocab_size {self.config.vocab_size}')
        self.graph_node_mask = node_mask.to(self.transformer.wte.weight.device)
        return self

    def load_graph_resources(self, *, resources=None):
        """Install one validated ontology bundle for the OGAD ablation."""
        if resources is None:
            if not self.ontology_resources_path:
                raise ValueError('OGAD requires ontology_resources_path or an injected ontology resource bundle.')
            from OntoGAR.data.ontology_resources import load_ontology_resources
            resources = load_ontology_resources(self.ontology_resources_path, expected_vocab_size=int(self.config.vocab_size))
        from OntoGAR.utils.go_graph_builder import ONTOLOGY_RESOURCE_TYPE, ONTOLOGY_RESOURCE_VERSION, validate_ontology_resource_bundle
        validation_payload = resources
        if 'resource_type' not in resources:
            validation_payload = {'resource_type': ONTOLOGY_RESOURCE_TYPE, 'version': ONTOLOGY_RESOURCE_VERSION, 'metadata': resources.get('metadata', {}), 'resources': resources}
        normalized = validate_ontology_resource_bundle(validation_payload, expected_vocab_size=int(self.config.vocab_size))
        self.set_graph_node_mask(normalized['node_mask'])
        resource_device = self.transformer.wte.weight.device
        self.ia_similarity_keys = normalized['ia_similarity_keys'].to(resource_device)
        self.ia_similarity_values = normalized['ia_similarity_values'].to(resource_device)
        print(f'Loaded IA-OGAD resources: sparse_pairs={self.ia_similarity_keys.numel()}')
        return self

    def _maybe_load_graph_reasoning_resources(self):
        return self.load_graph_resources()

    def _set_module_requires_grad(self, module, requires_grad: bool):
        if module is None:
            return
        for param in module.parameters():
            param.requires_grad = requires_grad

    def train(self, mode=True):
        super().train(mode)
        if getattr(self.config, 'freeze_esm', True):
            self.esm.eval()
        return self

    def eval(self):
        super().eval()
        self.esm.eval()
        return self

    def _unfreeze_esm_layers(self, num_layers, protein_layer_index=-1):
        """Unfreeze the top N transformer layers of the ESM encoder."""
        for param in self.esm.parameters():
            param.requires_grad = False
        encoder = getattr(self.esm, 'encoder', None)
        layer_stack = None
        if encoder is not None:
            layer_stack = getattr(encoder, 'layer', None) or getattr(encoder, 'layers', None)
        if layer_stack is None:
            raise AttributeError('ESM backbone does not expose encoder layers to unfreeze.')
        total_layers = len(layer_stack)
        extract_layer = protein_layer_index if protein_layer_index >= 0 else total_layers - 1
        extract_layer = min(max(extract_layer, 0), total_layers - 1)
        num_layers = int(num_layers)
        if num_layers <= 0:
            return
        if num_layers > extract_layer + 1:
            raise ValueError(f'Cannot unfreeze {num_layers} layers when only extracting from layer {extract_layer}. Maximum unfrozen layers: {extract_layer + 1}')
        start_layer = max(0, extract_layer - num_layers + 1)
        layers_to_unfreeze = list(range(start_layer, extract_layer + 1))
        print(f'Unfreezing ESM2 layers: {layers_to_unfreeze} (extracting from layer {extract_layer})')
        for layer_idx in layers_to_unfreeze:
            for param in layer_stack[layer_idx].parameters():
                param.requires_grad = True

    def get_num_params(self, non_embedding=True):
        n_params = sum((p.numel() for p in self.parameters()))
        if non_embedding:
            n_params -= self.transformer.wte.weight.numel()
        return n_params

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _build_level_ids(self, go_tokens: torch.Tensor) -> torch.Tensor:
        if not self.use_level_encoding:
            return torch.zeros_like(go_tokens, dtype=torch.long)
        separators = go_tokens.eq(int(self.lvl_token_id)).long()
        level_ids = separators.cumsum(dim=1) - separators
        return level_ids.clamp_max(self.max_go_levels - 1)

    def calculate_losses(self, logits: torch.Tensor, targets: torch.Tensor, go_mask: Optional[torch.Tensor]=None, go_tokens: Optional[torch.Tensor]=None):
        """Masked token CE for the OGAD ablation model.

        Dataset contract:
        - go_mask=True marks real autoregressive positions;
        - token ID 0 is <pad> and is also the tokenizer fallback for unknown GO terms;
        - padded / unknown targets should not contribute to CE.
        """
        ce_loss = masked_autoregressive_cross_entropy(logits, targets, expected_vocab_size=int(self.config.vocab_size), pad_token_id=int(getattr(self.config, 'pad_token_id', 0)), go_mask=go_mask, go_tokens=go_tokens)
        return (ce_loss, {'ce_loss': ce_loss})

    def _encode_protein(self, protein_tokens, protein_mask, protein_embeddings=None):
        if protein_embeddings is not None:
            return protein_embeddings
        with torch.set_grad_enabled(self.training and (not self.config.freeze_esm)):
            use_hidden_states = hasattr(self.config, 'protein_layer_index') and self.config.protein_layer_index != -1
            protein_outputs = self.esm(input_ids=protein_tokens, attention_mask=protein_mask, output_hidden_states=use_hidden_states)
            if use_hidden_states:
                hidden_states = protein_outputs.hidden_states
                layer_idx = self.config.protein_layer_index
                if layer_idx < 0:
                    layer_idx = len(hidden_states) + layer_idx
                if not hasattr(self, '_layer_logged'):
                    print(f'Using ESM2 layer {layer_idx} out of {len(hidden_states)} total layers')
                    self._layer_logged = True
                protein_embeddings = hidden_states[layer_idx]
            else:
                protein_embeddings = protein_outputs.last_hidden_state
            if protein_mask is not None:
                mask = protein_mask.to(protein_embeddings.dtype).unsqueeze(-1)
                protein_embeddings = protein_embeddings * mask
        return protein_embeddings

    def forward(self, protein_tokens, go_tokens, targets=None, protein_mask=None, go_mask=None, organism_id=None, protein_embeddings=None, precomputed_level_ids=None, diagnostic_request=None, recorder=None, intervention=None, return_all_logits=False, decoding_cache=None):
        device = go_tokens.device
        b, _ = go_tokens.size()
        if decoding_cache is None:
            protein_embeddings = self._encode_protein(protein_tokens, protein_mask, protein_embeddings)
            protein_states = self.protein_projection(protein_embeddings)
        else:
            validate_decoding_cache(self, decoding_cache, protein_tokens, go_tokens, targets=targets, diagnostic_request=diagnostic_request, recorder=recorder, intervention=intervention)
            protein_states = decoding_cache['initial_states']
        protein_length = protein_states.size(1)
        go_length = go_tokens.size(1)
        total_length = protein_length + go_length
        if total_length > self.config.block_size:
            raise ValueError(f'Total sequence length ({total_length} = {protein_length} protein + {go_length} GO) exceeds block_size ({self.config.block_size}). Consider increasing block_size in config.')
        go_states = self.transformer.wte(go_tokens)
        positions = torch.arange(0, go_length, device=device, dtype=torch.long).unsqueeze(0).expand(b, -1)
        go_states = go_states + self.transformer.wpe(positions)
        if organism_id is not None:
            org_embeddings_go = self.organism_embedding(organism_id).unsqueeze(1).expand(-1, go_length, -1)
            go_states = go_states + org_embeddings_go
        if self.use_level_encoding:
            if precomputed_level_ids is not None:
                if precomputed_level_ids.shape != go_tokens.shape:
                    raise ValueError(f'precomputed_level_ids must match go_tokens shape: got {tuple(precomputed_level_ids.shape)}, expected {tuple(go_tokens.shape)}.')
                level_ids = precomputed_level_ids.to(device=go_tokens.device, dtype=torch.long, non_blocking=True)
            else:
                level_ids = self._build_level_ids(go_tokens)
            level_embeddings = self.level_embedding(level_ids)
            go_states = go_states + self.level_dropout(level_embeddings)
        go_states = self.transformer.drop(go_states)
        if self.ia_similarity_keys.numel() == 0:
            raise RuntimeError('IA-OGAD similarity resources are not loaded.')
        go_token_ids = go_tokens.long()
        biological_bias = lookup_sparse_ia_similarity(go_token_ids, self.ia_similarity_keys, self.ia_similarity_values, int(self.config.vocab_size)).to(go_states.dtype)
        topology_token_mask = build_ogad_token_mask(go_token_ids, self.graph_node_mask, self.config, go_mask)
        biological_bias *= build_ogad_valid_pair_mask(topology_token_mask).to(go_states.dtype)
        if not getattr(self.config, 'use_ia_bias', True):
            biological_bias = torch.zeros_like(biological_bias)
        biological_bias = biological_bias
        attention_mask = build_ogad_attention_mask(protein_mask, go_mask, b, protein_length, go_length, device)
        for layer_index, block in enumerate(self.transformer.h):
            go_states, protein_states = block(go_states, protein_states, protein_mask, go_mask, biological_bias=biological_bias, attention_mask=attention_mask, diagnostic_request=diagnostic_request, recorder=recorder, layer_index=layer_index, total_layers=len(self.transformer.h), protein_cache=decoding_cache['layers'][layer_index] if decoding_cache is not None else None)
        go_states = self.transformer.ln_f_go(go_states)
        logit_states = go_states[:, -1:] if decoding_cache is not None and (not return_all_logits) else go_states
        logits = self.lm_head(logit_states)
        loss_dict = {'ce_loss': None, 'graph_loss': None}
        if targets is not None:
            loss, calc_loss_dict = self.calculate_losses(logits, targets, go_mask=go_mask, go_tokens=go_tokens)
            loss_dict.update(calc_loss_dict)
        else:
            if not return_all_logits:
                logits = logits[:, [-1], :]
            loss = None
        return (logits, loss, loss_dict)

    @torch.no_grad()
    def generate(self, protein_tokens, protein_mask, go_tokens, max_new_tokens, temperature=1.0, top_k=None, organism_id=None, protein_embeddings=None):
        if protein_embeddings is None:
            with torch.no_grad():
                use_hidden_states = hasattr(self.config, 'protein_layer_index') and self.config.protein_layer_index != -1
                protein_outputs = self.esm(input_ids=protein_tokens, attention_mask=protein_mask, output_hidden_states=use_hidden_states)
                if use_hidden_states:
                    hidden_states = protein_outputs.hidden_states
                    layer_idx = self.config.protein_layer_index
                    if layer_idx < 0:
                        layer_idx = len(hidden_states) + layer_idx
                    if not hasattr(self, '_layer_logged'):
                        print(f'Using ESM2 layer {layer_idx} out of {len(hidden_states)} total layers')
                        self._layer_logged = True
                    protein_embeddings = hidden_states[layer_idx]
                else:
                    protein_embeddings = protein_outputs.last_hidden_state
                if protein_mask is not None:
                    mask = protein_mask.to(protein_embeddings.dtype).unsqueeze(-1)
                    protein_embeddings = protein_embeddings * mask
        finished_sequences = torch.zeros(go_tokens.size(0), dtype=torch.bool, device=go_tokens.device)
        pad_token_id = 0
        go_mask = torch.ones_like(go_tokens, dtype=torch.bool)
        end_token_ids = [self.config.mf_end_token_id if hasattr(self.config, 'mf_end_token_id') else 2, self.config.bp_end_token_id if hasattr(self.config, 'bp_end_token_id') else 4, self.config.cc_end_token_id if hasattr(self.config, 'cc_end_token_id') else 6]
        for _ in range(max_new_tokens):
            logits, _, _ = self(protein_tokens=protein_tokens, protein_mask=protein_mask, go_tokens=go_tokens, go_mask=go_mask, organism_id=organism_id, protein_embeddings=protein_embeddings)
            logits = logits[:, -1, :]
            for idx in range(logits.size(0)):
                if finished_sequences[idx]:
                    logits[idx, :] = float('-inf')
                    logits[idx, pad_token_id] = 0.0
            logits = torch.where(finished_sequences.unsqueeze(1), logits, logits / temperature)
            if top_k is not None:
                topk_mask = ~finished_sequences
                if topk_mask.any():
                    v, _ = torch.topk(logits[topk_mask], min(top_k, logits.size(-1)))
                    logits[topk_mask] = torch.where(logits[topk_mask] < v[:, [-1]], torch.tensor(float('-inf'), device=logits.device), logits[topk_mask])
            probs = F.softmax(logits, dim=-1)
            next_tokens = torch.multinomial(probs, num_samples=1)
            go_tokens = torch.cat((go_tokens, next_tokens), dim=1)
            new_token_mask = ~finished_sequences
            go_mask = torch.cat((go_mask, new_token_mask.unsqueeze(1)), dim=1)
            for end_token_id in end_token_ids:
                finished_sequences = finished_sequences | (next_tokens.squeeze(-1) == end_token_id)
            if finished_sequences.all():
                break
        return go_tokens

    @torch.no_grad()
    def generate_beam_search(self, protein_tokens, protein_mask, go_tokens, max_new_tokens, beam_size=5, length_penalty=0.6, organism_id=None, protein_embeddings=None, use_protein_cache=False):
        batch_size = go_tokens.size(0)
        device = go_tokens.device
        vocab_size = self.config.vocab_size
        pad_token_id = 0
        if protein_embeddings is None:
            with torch.no_grad():
                use_hidden_states = hasattr(self.config, 'protein_layer_index') and self.config.protein_layer_index != -1
                protein_outputs = self.esm(input_ids=protein_tokens, attention_mask=protein_mask, output_hidden_states=use_hidden_states)
                if use_hidden_states:
                    hidden_states = protein_outputs.hidden_states
                    layer_idx = self.config.protein_layer_index
                    if layer_idx < 0:
                        layer_idx = len(hidden_states) + layer_idx
                    protein_embeddings = hidden_states[layer_idx]
                else:
                    protein_embeddings = protein_outputs.last_hidden_state
                if protein_mask is not None:
                    mask = protein_mask.to(protein_embeddings.dtype).unsqueeze(-1)
                    protein_embeddings = protein_embeddings * mask
        decoding_cache = None
        if use_protein_cache and max_new_tokens > 0:
            decoding_cache = expand_decoding_cache(prepare_decoding_cache(self, protein_embeddings, protein_mask, go_tokens), beam_size)
        end_token_ids = [self.config.mf_end_token_id if hasattr(self.config, 'mf_end_token_id') else 2, self.config.bp_end_token_id if hasattr(self.config, 'bp_end_token_id') else 4, self.config.cc_end_token_id if hasattr(self.config, 'cc_end_token_id') else 6]
        protein_tokens_expanded = protein_tokens.repeat_interleave(beam_size, dim=0)
        protein_mask_expanded = protein_mask.repeat_interleave(beam_size, dim=0)
        protein_embeddings_expanded = None if decoding_cache is not None else protein_embeddings.repeat_interleave(beam_size, dim=0)
        organism_id_expanded = organism_id.repeat_interleave(beam_size, dim=0) if organism_id is not None else None
        beam_sequences = go_tokens.repeat_interleave(beam_size, dim=0)
        go_mask = torch.ones_like(beam_sequences, dtype=torch.bool)
        if beam_size < 1:
            raise ValueError('beam_size must be positive')
        beam_scores = torch.full((batch_size, beam_size), float('-inf'), device=device)
        beam_scores[:, 0] = 0.0
        beam_scores = beam_scores.reshape(-1)
        finished_beams = torch.zeros(batch_size * beam_size, dtype=torch.bool, device=device)
        best_completed_scores = torch.full((batch_size,), float('-inf'), device=device, dtype=torch.float64)
        completed_lengths = torch.zeros(batch_size, dtype=torch.long, device=device)
        best_completed = torch.full((batch_size, go_tokens.size(1) + max_new_tokens), pad_token_id, dtype=go_tokens.dtype, device=device)
        batch_rows = torch.arange(batch_size, device=device)
        steps_taken = 0
        for step in range(max_new_tokens):
            steps_taken = step + 1
            cache_kwargs = {'decoding_cache': decoding_cache} if decoding_cache is not None else {}
            logits, *_ = self(protein_tokens=protein_tokens_expanded, protein_mask=protein_mask_expanded, go_tokens=beam_sequences, go_mask=go_mask, organism_id=organism_id_expanded, protein_embeddings=protein_embeddings_expanded, **cache_kwargs)
            next_token_logits = logits[:, -1, :]
            log_probs = F.log_softmax(next_token_logits.float(), dim=-1)
            log_probs[finished_beams] = float('-inf')
            log_probs[finished_beams, pad_token_id] = 0.0
            next_scores = beam_scores.unsqueeze(1) + log_probs
            next_scores = next_scores.view(batch_size, beam_size * vocab_size)
            top_scores, top_indices = torch.topk(next_scores, beam_size, dim=1)
            beam_indices = top_indices // vocab_size
            token_indices = top_indices % vocab_size
            batch_offsets = torch.arange(batch_size, device=device).unsqueeze(1) * beam_size
            global_beam_indices = (batch_offsets + beam_indices).view(-1)
            new_sequences = beam_sequences[global_beam_indices]
            new_go_mask = go_mask[global_beam_indices]
            new_tokens = token_indices.view(-1, 1)
            beam_sequences = torch.cat([new_sequences, new_tokens], dim=1)
            beam_scores = top_scores.view(-1)
            new_finished = torch.zeros(batch_size * beam_size, dtype=torch.bool, device=device)
            for end_token_id in end_token_ids:
                new_finished = new_finished | (new_tokens.squeeze(-1) == end_token_id)
            old_finished = finished_beams[global_beam_indices]
            finished_beams = old_finished | new_finished
            new_token_mask = ~finished_beams
            go_mask = torch.cat([new_go_mask, new_token_mask.unsqueeze(1)], dim=1)
            current_length = beam_sequences.size(1)
            newly_completed = (new_finished & ~old_finished).view(batch_size, beam_size)
            normalized_scores = beam_scores.view(batch_size, beam_size).double() / (current_length - 1) ** length_penalty
            normalized_scores = normalized_scores.masked_fill(~newly_completed, float('-inf'))
            completed_score, completed_beam = normalized_scores.max(dim=1)
            improve = completed_score > best_completed_scores
            chosen = beam_sequences.view(batch_size, beam_size, current_length)[batch_rows, completed_beam]
            best_completed[:, :current_length] = torch.where(improve[:, None], chosen, best_completed[:, :current_length])
            completed_lengths = torch.where(improve, current_length, completed_lengths)
            best_completed_scores = torch.maximum(best_completed_scores, completed_score)
            max_future_length = current_length + (max_new_tokens - step - 1)
            best_active = beam_scores.view(batch_size, beam_size).masked_fill(finished_beams.view(batch_size, beam_size), float('-inf')).max(dim=1).values.double()
            optimistic = best_active / max_future_length ** length_penalty
            cannot_improve = completed_lengths.gt(0).all() & ~(optimistic > best_completed_scores).any()
            if bool(cannot_improve | finished_beams.all()):
                break
        results = []
        lengths = completed_lengths.cpu().tolist()
        fallback_beams = beam_scores.view(batch_size, beam_size).argmax(dim=1).cpu().tolist()
        for b, length in enumerate(lengths):
            if length:
                results.append(best_completed[b, :length])
            else:
                results.append(beam_sequences[b * beam_size + fallback_beams[b]])
        max_len = max((seq.size(0) for seq in results))
        padded_results = []
        for seq in results:
            if seq.size(0) < max_len:
                padding = torch.full((max_len - seq.size(0),), pad_token_id, device=device, dtype=seq.dtype)
                seq = torch.cat([seq, padding])
            padded_results.append(seq)
        self._last_beam_profile = dict(steps=steps_taken, batch_size=batch_size, beam_size=beam_size, use_protein_cache=decoding_cache is not None)
        return torch.stack(padded_results, dim=0)
