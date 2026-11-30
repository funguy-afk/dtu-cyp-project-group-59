"""Validation-only runs and selected-checkpoint evaluation for the notebooks."""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import random

import lightgbm as lgb
import numpy as np
from omegaconf import OmegaConf
import pandas as pd
import torch

from finetune import cfg_dict, metrics, predict, train_torch
from models import MODELS
from models.gbm import LightGBMModel
from prepare_data import CLS, REG


def split_hashes(data, task):
    return {name: hashlib.sha256((data / task / f'{name}.csv').read_bytes()).hexdigest()
            for name in ('train', 'val', 'test')}


def run_training(cfg, out):
    """Train and save a validation-only run in an explicit directory."""
    if cfg.task not in ('regression', 'classification'):
        raise ValueError(f'Unknown task {cfg.task!r}')
    out = Path(out)
    data = Path(cfg.data)
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.cuda.manual_seed_all(cfg.seed)
    task = cfg.task
    targets = REG if task == 'regression' else CLS
    train_all = pd.read_csv(data / task / 'train.csv')
    val_all = pd.read_csv(data / task / 'val.csv')
    frame = pd.concat([train_all, val_all], ignore_index=True)
    train = train_all[train_all[targets].notna().any(axis=1)].copy()
    val = val_all[val_all[targets].notna().any(axis=1)].copy()
    if not len(train) or not len(val):
        raise ValueError('Empty train or validation set')
    if set(train_all.canonical_smiles) & set(val_all.canonical_smiles):
        raise ValueError('Exact molecule leakage between train and validation')
    for t in targets:
        if not train[t].notna().any() or not val[t].notna().any():
            raise ValueError(f'Missing train/validation labels for {t}')
        if task == 'classification':
            if not set(frame[t].dropna()).issubset({0, 1}):
                raise ValueError(f'Nonbinary labels: {t}')
            if train[t].nunique() != 2 or val[t].nunique() != 2:
                raise ValueError(f'{t} needs both classes in train and validation; revise split')
    config = cfg_dict(cfg)
    packages = ['torch', 'atom-jepa', 'rdkit', 'numpy', 'pandas', 'scikit-learn', 'hydra-core',
                'descriptastorus', 'lightgbm']
    if cfg.model.type == 'chemberta':
        packages.append('transformers')
    out.mkdir(parents=True, exist_ok=True)
    config.update(targets=targets, output_dir=str(out), evaluate_test=False,
                  versions={k: importlib.metadata.version(k) for k in packages},
                  preparation=json.loads((data / 'manifest.json').read_text()),
                  split_sha256=split_hashes(data, task))
    (out / 'config.json').write_text(json.dumps(config, indent=2))
    frame[['Molecule_Name', 'key', 'split']].to_csv(out / 'split.csv', index=False)
    # Sanity baseline fitted on training labels only.
    baseline = np.tile(train[targets].mean().to_numpy(), (len(val), 1))
    (out / 'baseline_metrics.json').write_text(json.dumps(metrics(val, baseline, targets, task), indent=2))
    if cfg.model.type == 'lightgbm':
        model = LightGBMModel(cfg.model, data, cfg.seed)
        best = model.fit(train, val, targets, task, out)
        (out / 'best_iterations.json').write_text(json.dumps(best, indent=2))
        predict_frame = model.predict
    else:
        predict_frame = train_torch(cfg, train, val, targets, task, data, out)
    validation_predictions = predict_frame(val)
    (out / 'validation_metrics.json').write_text(json.dumps(metrics(val, validation_predictions, targets, task), indent=2))
    vp = val[['SMILES', 'Molecule_Name']].copy()
    vp[targets] = validation_predictions
    vp.to_csv(out / 'validation_predictions.csv', index=False)


def write_test_results(predict_frame, data, out, targets, task):
    test = pd.read_csv(data / task / 'test.csv')
    if not len(test):
        raise ValueError('Empty test set')
    seen = set()
    for split in ('train', 'val'):
        seen.update(pd.read_csv(data / task / f'{split}.csv', usecols=['canonical_smiles']).canonical_smiles)
    if seen & set(test.canonical_smiles):
        raise ValueError('Exact molecule leakage into the test split')
    predictions = predict_frame(test)
    if not np.isfinite(predictions).all():
        raise RuntimeError('Nonfinite predictions')
    test_scores = metrics(test, predictions, targets, task)
    (out / 'test_metrics.json').write_text(json.dumps(test_scores, indent=2))
    # Classification exports probabilities; metrics use a fixed 0.5 threshold.
    output = test[['SMILES', 'Molecule_Name']].copy()
    output[targets] = predictions
    output.to_csv(out / 'test_predictions.csv', index=False)
    print(f'Held-out test metrics: {test_scores}')
    return test_scores


def evaluate_saved_run(out, data, device='cpu'):
    """Restore a validation-selected run and evaluate it against the original splits."""
    out, data = Path(out), Path(data)
    cfg = OmegaConf.load(out / 'config.json')
    if cfg.split_sha256 != split_hashes(data, cfg.task):
        raise ValueError(f'Data split hashes differ for {out}')
    if not (out / 'validation_metrics.json').is_file():
        raise ValueError(f'Validation results missing for {out}')
    if (out / 'test_metrics.json').is_file() and (out / 'test_predictions.csv').is_file():
        return json.loads((out / 'test_metrics.json').read_text())

    targets = list(cfg.targets)
    if cfg.model.type == 'lightgbm':
        model = LightGBMModel(cfg.model, data, cfg.seed)
        boosters = [lgb.Booster(model_file=str(out / f'{target}.lgbm.txt')) for target in targets]

        def predict_frame(frame):
            features = model.features(frame)
            return np.column_stack([booster.predict(features, num_threads=cfg.model.params.n_jobs)
                                    for booster in boosters])
    else:
        model = MODELS[cfg.model.type](cfg.model, cfg.readout, len(targets), data, device)
        if cfg.model.type == 'features':
            train = pd.read_csv(data / cfg.task / 'train.csv').dropna(subset=targets, how='all')
            model.fit_preprocessing(train)
        saved = torch.load(out / 'best.pt', map_location=device, weights_only=True)
        model.load_state_dict(saved['model'])

        def predict_frame(frame):
            loader = model.loader(frame, targets, cfg.train.batch_size)
            return predict(model, loader, cfg.task, saved['mean'], saved['std'])

    return write_test_results(predict_frame, data, out, targets, cfg.task)
