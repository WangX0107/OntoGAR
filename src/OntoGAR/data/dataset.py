import torch
from collections import Counter
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence

class PreprocessedProteinGODataset(Dataset):

    def __init__(self, hf_dataset, *, use_lvl_token: bool=False):
        self.dataset = hf_dataset
        self.use_lvl_token = bool(use_lvl_token)
        print(f'Loaded preprocessed dataset with {len(self.dataset)} examples')
        if self.use_lvl_token and 'go_level_ids' not in self.dataset.column_names:
            raise ValueError('Preprocessed dataset is missing go_level_ids while use_lvl_token=true. Re-run preprocessing with contract v2.')
        if len(self.dataset) > 0:
            aspects = self.dataset['aspect']
            aspect_counts = Counter(aspects)
            print(f'Aspect distribution: {dict(aspect_counts)}')
            if 'organism_id' in self.dataset.column_names:
                organisms = self.dataset['organism_id'][:1000]
                org_counts = Counter(organisms)
                print(f'Organism distribution (first 1000): {dict(org_counts)}')

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        example = self.dataset[idx]
        if 'organism_id' not in example:
            raise ValueError('Preprocessed example is missing organism_id. Re-run preprocessing with the current data contract.')
        if 'go_input_tokens' in example:
            go_tokens_to_return = torch.tensor(example['go_input_tokens'])
            targets = torch.tensor(example['go_targets'])
            if 'go_level_ids' not in example:
                if self.use_lvl_token:
                    raise ValueError('Preprocessed example is missing go_level_ids while use_lvl_token=true. Re-run preprocessing with contract v2.')
                go_level_ids = torch.zeros(len(go_tokens_to_return), dtype=torch.long)
            else:
                go_level_ids = torch.tensor(example['go_level_ids'], dtype=torch.long)
        else:
            go_tokens = example['go_tokens']
            go_tokens_to_return = torch.tensor(go_tokens[:-1])
            targets = torch.tensor(go_tokens[1:])
            go_level_ids = torch.zeros(len(go_tokens_to_return), dtype=torch.long)
        result = {'protein_tokens': torch.tensor(example['protein_tokens']), 'protein_mask': torch.tensor(example['protein_mask']), 'go_tokens': go_tokens_to_return, 'go_level_ids': go_level_ids, 'targets': targets, 'go_mask': torch.ones(len(go_tokens_to_return), dtype=torch.bool), 'organism_id': torch.tensor(example['organism_id'], dtype=torch.long), 'protein_id': example['protein_id']}
        if 'go_terms_list' in example:
            result['go_terms_list'] = example['go_terms_list']
        return result

def collate_batch(batch):
    protein_tokens, protein_masks, go_tokens, go_masks, targets, organism_ids, protein_ids = zip(*((item['protein_tokens'], item['protein_mask'], item['go_tokens'], item['go_mask'], item['targets'], item['organism_id'], item['protein_id']) for item in batch))
    result = {'protein_tokens': pad_sequence(protein_tokens, batch_first=True, padding_value=1), 'protein_mask': pad_sequence(protein_masks, batch_first=True, padding_value=False), 'go_tokens': pad_sequence(go_tokens, batch_first=True, padding_value=0), 'go_mask': pad_sequence(go_masks, batch_first=True, padding_value=False), 'targets': pad_sequence(targets, batch_first=True, padding_value=0), 'organism_id': torch.stack(organism_ids), 'protein_ids': protein_ids}
    if 'go_terms_list' in batch[0]:
        result['go_terms_list'] = [item['go_terms_list'] for item in batch]
    if 'go_level_ids' in batch[0]:
        result['go_level_ids'] = pad_sequence([item['go_level_ids'] for item in batch], batch_first=True, padding_value=0)
    return result
