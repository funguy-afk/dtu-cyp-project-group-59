
"""Predict CYP endpoints from SMILES with a pretrained ChemBERTa encoder.

ChemBERTa learns from masked SMILES tokens during pretraining. Here we pool its
token embeddings into one vector per molecule and pass that vector to the
readout selected in the training config."""
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from models.readouts import build_readout


class Smiles(Dataset):
    """Tokenize one split up front and pad sequences when forming each batch."""

    def __init__(self, frame, tokenizer, targets, max_length):
        self.tokenizer = tokenizer
        # Keep missing labels as NaNs so the shared training loop can mask them.
        self.y = frame.reindex(columns=targets).to_numpy(dtype=np.float32)
        self.input_ids = tokenizer(list(frame.SMILES), truncation=True,
                                   max_length=max_length, padding=False,
                                   return_attention_mask=False)['input_ids']

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.input_ids[i], torch.from_numpy(self.y[i])

    def collate(self, samples):
        input_ids, labels = zip(*samples)
        batch = self.tokenizer.pad({'input_ids': list(input_ids)}, padding=True,
                                   return_attention_mask=True, return_tensors='pt')
        batch['y'] = torch.stack(labels)
        return batch


class ChemBERTAModel(nn.Module):
    def __init__(self, cfg, readout, n_targets, data_dir, device):
        super().__init__()
        # Only ChemBERTa needs Transformers.
        from transformers import AutoModel, AutoTokenizer

        self.cfg = cfg
        # Load the vocabulary and weights from the same pinned revision.
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.checkpoint, revision=cfg.revision)
        self.encoder = AutoModel.from_pretrained(cfg.checkpoint, revision=cfg.revision).to(device)
        self.encoder.requires_grad_(not cfg.freeze_encoder)
        self.readout = build_readout(readout, self.encoder.config.hidden_size, n_targets).to(device)
        if cfg.pooling not in ('mean', 'cls'):
            raise ValueError(f"Unknown pooling {cfg.pooling!r}; use 'mean' or 'cls'")
        if cfg.precision not in ('fp32', 'bf16'):
            raise ValueError(f"Unknown precision {cfg.precision!r}; use 'fp32' or 'bf16'")

    @property
    def device(self):
        return next(self.parameters()).device

    def train(self, mode=True):
        super().train(mode)
        if self.cfg.freeze_encoder:
            # Keep encoder dropout off while the readout trains on frozen features.
            self.encoder.eval()
        return self

    def fit_preprocessing(self, train):
        # The pretrained tokenizer already defines how to encode the inputs.
        pass

    def loader(self, frame, targets, batch_size, shuffle=False):
        dataset = Smiles(frame, self.tokenizer, targets, self.cfg.max_length)
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                          collate_fn=dataset.collate)

    def param_groups(self):
        # Give the pretrained encoder its own learning rate when fine-tuning it.
        groups = [{'params': list(self.readout.parameters()), 'lr': self.cfg.readout_lr}]
        if not self.cfg.freeze_encoder:
            groups.append({'params': list(self.encoder.parameters()), 'lr': self.cfg.encoder_lr})
        return groups

    def _embed(self, batch):
        ids = batch['input_ids'].to(self.device)
        mask = batch['attention_mask'].to(self.device)
        if self.cfg.precision == 'bf16' and self.device.type == 'cuda':
            # Autocast the encoder pass while keeping its weights in float32.
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                hidden = self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state
            hidden = hidden.float()
        else:
            hidden = self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state
        if self.cfg.pooling == 'cls':
            return hidden[:, 0]
        # Average only real tokens so extra padding cannot change the embedding.
        mask = mask.unsqueeze(-1).float()
        return (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)

    def forward(self, batch):
        return self.readout(self._embed(batch))
