from collections import Counter

class OrganismMapper:
    UNKNOWN_TOKEN = '<UNKNOWN>'

    @classmethod
    def _normalize_organism(cls, organism):
        """Return one canonical value for missing/unknown organism names."""
        if organism is None:
            return cls.UNKNOWN_TOKEN
        if isinstance(organism, str):
            organism = organism.strip()
            if not organism or organism == cls.UNKNOWN_TOKEN:
                return cls.UNKNOWN_TOKEN
        return organism

    def __init__(self, organisms, top_n_organisms=None):
        """
        Initialize organism mapper with optional top-N filtering.

        Args:
            organisms: List of organism names from the dataset
            top_n_organisms: If provided, only create embeddings for top N most frequent organisms.
                           All other organisms will be mapped to <UNKNOWN> token.
        """
        normalized_organisms = [self._normalize_organism(org) for org in organisms]
        valid_organisms = [org for org in normalized_organisms if org != self.UNKNOWN_TOKEN]
        if top_n_organisms is not None:
            organism_counts = Counter(valid_organisms)
            top_organisms = [org for org, count in organism_counts.most_common(top_n_organisms)]
            self.organism_to_idx = {self.UNKNOWN_TOKEN: 0}
            for idx, organism in enumerate(sorted(top_organisms), 1):
                self.organism_to_idx[organism] = idx
            self.top_n_organisms = top_n_organisms
            self.total_original_organisms = len(set(valid_organisms))
            print(f'OrganismMapper: Using top {top_n_organisms} organisms out of {self.total_original_organisms} total organisms')
        else:
            unique_organisms = sorted(set(valid_organisms))
            self.organism_to_idx = {self.UNKNOWN_TOKEN: 0}
            for idx, organism in enumerate(unique_organisms, 1):
                self.organism_to_idx[organism] = idx
            self.top_n_organisms = None
            self.total_original_organisms = len(unique_organisms)
        self.idx_to_organism = {idx: organism for organism, idx in self.organism_to_idx.items()}
        self.vocab_size = len(self.organism_to_idx)
        self.validate()

    def map_organism(self, organism):
        """Map organism name to index. Unknown organisms are mapped to index 0."""
        organism = self._normalize_organism(organism)
        return self.organism_to_idx.get(organism, 0)

    def validate(self):
        """Fail fast if the mapping cannot safely index an embedding table."""
        if self.organism_to_idx.get(self.UNKNOWN_TOKEN) != 0:
            raise ValueError(f'Reserved organism token {self.UNKNOWN_TOKEN!r} must have ID 0. Rebuild the preprocessing artifacts.')
        actual_ids = set(self.organism_to_idx.values())
        expected_ids = set(range(len(self.organism_to_idx)))
        if actual_ids != expected_ids:
            raise ValueError(f'Organism IDs must be unique and contiguous in the range 0..{len(self.organism_to_idx) - 1}; got {sorted(actual_ids)}. Rebuild the preprocessing artifacts.')
        if self.vocab_size != len(self.organism_to_idx):
            raise ValueError('Organism mapper vocab_size does not match organism_to_idx. Rebuild the preprocessing artifacts.')
        expected_reverse = {idx: organism for organism, idx in self.organism_to_idx.items()}
        if self.idx_to_organism != expected_reverse:
            raise ValueError('Organism mapper reverse lookup is inconsistent. Rebuild the preprocessing artifacts.')

    def get_vocab_size(self):
        """Get the size of the organism vocabulary (including <UNKNOWN>)."""
        return self.vocab_size

    def get_mapping_stats(self):
        """Get statistics about the organism mapping."""
        return {'vocab_size': self.vocab_size, 'top_n_organisms': self.top_n_organisms, 'total_original_organisms': self.total_original_organisms, 'mapped_organisms': list(self.organism_to_idx.keys())}
