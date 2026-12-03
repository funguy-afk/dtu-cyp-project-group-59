"""Predict CYP endpoints from 2D molecular graphs with a pretrained GROVER encoder.

GROVER is a graph transformer pretrained on 10M unlabelled molecules by predicting
masked atom/bond context and molecular motifs. Its message passing runs in two
views at once -- messages from atoms and messages from bonds -- so every molecule
comes out with two embeddings per node type. We mean-pool each view over the atoms
(or bonds) of a molecule, concatenate the views, and pass that vector to the
readout selected in the training config.

No 3D conformers needed: the model consumes the molecular graph built from SMILES.
The encoder is the original Tencent AI Lab implementation, vendored under
models/grover_src/. The released checkpoint stores the architecture it was
pretrained with, so we rebuild the encoder from those saved arguments and only
choose the fine-tuning settings here (dropout, learning rates, batch size)."""
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from models.grover_src.layers import GTransEncoder
from models.grover_src.molgraph import BatchMolGraph, MolGraph, get_atom_fdim, get_bond_fdim
from models.readouts import build_readout

# How many pooled views each fingerprint source concatenates, and whether those
# views are indexed by atom or by bond. See GTransEncoder.atom_emb_output.
SOURCES = {'atom': 2, 'bond': 2, 'both': 4}
# Keys the pretrained weights are stored under: the pretraining module wrapped
# the encoder as GroverTask.grover.encoders.
PREFIX = 'grover.encoders.'


class Graphs(Dataset):
    """Featurize molecules on demand; each batch becomes one big GROVER graph."""

    def __init__(self, frame, targets, bond_drop_rate):
        self.smiles = list(frame.SMILES)
        # Keep missing labels as NaNs so the shared training loop can mask them.
        self.y = frame.reindex(columns=targets).to_numpy(dtype=np.float32)
        # The upstream featurizer reads its settings off an argparse Namespace.
        self.args = Namespace(bond_drop_rate=bond_drop_rate)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        # Featurizing in collate (not here) keeps rdkit objects out of the queue
        # between dataloader workers; only tensors are sent back.
        return self.smiles[i], torch.from_numpy(self.y[i])

    def collate(self, samples):
        smiles, labels = zip(*samples)
        batch = BatchMolGraph([MolGraph(s, self.args) for s in smiles], self.args)
        f_atoms, f_bonds, a2b, b2a, b2revb, a_scope, b_scope, a2a = batch.get_components()
        # Index 0 of f_atoms/f_bonds is padding; the scopes say which rows belong
        # to which molecule, as (start, size) pairs.
        return {'graph': (f_atoms, f_bonds, a2b, b2a, b2revb, a2a),
                'a_scope': a_scope.tolist(), 'b_scope': b_scope.tolist(),
                'y': torch.stack(labels)}


def pool(embeddings, scope):
    """Mean-pool the rows of each molecule into one vector per molecule."""
    zero = embeddings.new_zeros(embeddings.shape[1])
    # A single-atom molecule has no bonds, so a bond view can be empty.
    return torch.stack([embeddings.narrow(0, start, size).mean(dim=0) if size > 0 else zero
                        for start, size in scope])


class GroverModel(nn.Module):
    def __init__(self, cfg, readout, n_targets, data_dir, device):
        super().__init__()
        if cfg.fingerprint_source not in SOURCES:
            raise ValueError(f'Unknown fingerprint_source {cfg.fingerprint_source!r}; '
                             f'use one of {sorted(SOURCES)}')
        if cfg.precision not in ('fp32', 'bf16'):
            raise ValueError(f"Unknown precision {cfg.precision!r}; use 'fp32' or 'bf16'")
        if not Path(cfg.checkpoint).exists():
            raise FileNotFoundError(
                f'No GROVER checkpoint at {cfg.checkpoint}. Download grover_base.pt or '
                'grover_large.pt from the links in https://github.com/tencent-ailab/grover '
                'and point model.checkpoint at it.')
        self.cfg = cfg
        # The released checkpoint pickles the pretraining argparse Namespace next
        # to the weights, so it cannot be read with weights_only=True.
        state = torch.load(cfg.checkpoint, map_location='cpu', weights_only=False)
        args, weights = state['args'], state['state_dict']
        # Dropout is not part of the saved architecture: it is a fine-tuning choice.
        args.dropout = cfg.dropout
        self.encoder = GTransEncoder(args,
                                     hidden_size=args.hidden_size,
                                     edge_fdim=get_bond_fdim() + get_atom_fdim(),
                                     node_fdim=get_atom_fdim(),
                                     dropout=cfg.dropout,
                                     activation=args.activation,
                                     num_mt_block=args.num_mt_block,
                                     num_attn_head=args.num_attn_head,
                                     atom_emb_output=cfg.fingerprint_source,
                                     bias=args.bias,
                                     cuda=False)  # We move the batch ourselves.
        # Load strictly: a silent mismatch would quietly train from scratch.
        self.encoder.load_state_dict({k[len(PREFIX):]: v for k, v in weights.items()
                                      if k.startswith(PREFIX)})
        self.encoder.requires_grad_(not cfg.freeze_encoder)
        embedding_dim = args.hidden_size * SOURCES[cfg.fingerprint_source]
        self.readout = build_readout(readout, embedding_dim, n_targets)
        self.to(device)

    @property
    def device(self):
        return next(self.parameters()).device

    def train(self, mode=True):
        super().train(mode)
        if self.cfg.freeze_encoder:
            # Keep encoder dropout and its stochastic message passing depth off
            # while the readout trains on frozen features.
            self.encoder.eval()
        return self

    def fit_preprocessing(self, train):
        # The featurization is fixed by the pretrained encoder; nothing to fit.
        pass

    def loader(self, frame, targets, batch_size, shuffle=False):
        # bond_drop_rate is a GROVER augmentation: only drop bonds while training.
        dataset = Graphs(frame, targets, self.cfg.bond_drop_rate if shuffle else 0)
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                          collate_fn=dataset.collate, num_workers=self.cfg.num_workers)

    def param_groups(self):
        # Give the pretrained encoder its own learning rate when fine-tuning it.
        groups = [{'params': list(self.readout.parameters()), 'lr': self.cfg.readout_lr}]
        if not self.cfg.freeze_encoder:
            groups.append({'params': list(self.encoder.parameters()), 'lr': self.cfg.encoder_lr})
        return groups

    def _views(self, output, batch):
        """Pair each encoder output with the scope that pools it per molecule."""
        source, atoms, bonds = self.cfg.fingerprint_source, batch['a_scope'], batch['b_scope']
        if source == 'atom':   # (atom view, bond view), both aggregated to atoms
            return [(output[0], atoms), (output[1], atoms)]
        if source == 'bond':   # both aggregated to bonds
            return [(output[0], bonds), (output[1], bonds)]
        (atom_from_atom, bond_from_atom), (atom_from_bond, bond_from_bond) = output
        return [(atom_from_atom, atoms), (atom_from_bond, atoms),
                (bond_from_atom, bonds), (bond_from_bond, bonds)]

    def _embed(self, batch):
        f_atoms, f_bonds, a2b, b2a, b2revb, a2a = (t.to(self.device) for t in batch['graph'])
        # The encoder expects the scopes in the tuple but does not read them.
        graph = (f_atoms, f_bonds, a2b, b2a, b2revb, batch['a_scope'], batch['b_scope'], a2a)
        bf16 = self.cfg.precision == 'bf16' and self.device.type == 'cuda'
        # Autocast the encoder pass while keeping its weights in float32.
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=bf16):
            output = self.encoder(graph)
        return torch.cat([pool(h.float(), scope) for h, scope in self._views(output, batch)], dim=1)

    def forward(self, batch):
        return self.readout(self._embed(batch))
