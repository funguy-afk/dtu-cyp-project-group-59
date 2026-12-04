#!/usr/bin/env python3
import json
import random
from pathlib import Path

import hydra
import numpy as np
import optuna
import pandas as pd
import torch
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf

from finetune import metrics, train_torch
from prepare_data import CLS, REG


N_TRIALS = 6
EPOCHS = 20 
INITIAL_FREEZES = [0, 2, 5, 10, 20]


#sets rng to same starting value
def seeding(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@hydra.main(config_path='conf', config_name='config', version_base='1.3')
def main(cfg):
    task, directory = cfg.task, Path(cfg.data)
    regr = task == 'regression'
    targets = REG if regr else CLS

    if regr:
        metric = 'macro_ST-RAE'
    else:
        metric = 'macro_MCC'

    train = pd.read_csv(directory / task / 'train.csv')
    val = pd.read_csv(directory / task / 'val.csv')
    train = train.dropna(subset=targets, how='all')
    val = val.dropna(subset=targets, how='all')

    out = Path(HydraConfig.get().runtime.output_dir)
    base_cfg = OmegaConf.to_container(cfg, resolve=True)
    training_results = []

    study = optuna.create_study(direction='minimize' if regr else 'maximize')

    #we train a single configuration and return that ones validation score
    def train_single_configuration(name, encoder_lr, readout_lr, initial_freeze):
        seeding(cfg.seed)
        run_config = OmegaConf.create(base_cfg)
        run_config.model.type = 'atom_jepa_initial_freeze'
        run_config.model.freeze_encoder = False
        run_config.model.initial_freeze_epochs = initial_freeze
        run_config.model.encoder_lr = encoder_lr
        run_config.model.readout_lr = readout_lr
        run_config.train.epochs = EPOCHS

        training_directory = out / name
        training_directory.mkdir()

        predict_frame = train_torch(run_config, train, val, targets, task, directory, training_directory)
        validation_predictions = predict_frame(val)
        validation_metrics = metrics(val, validation_predictions, targets, task)
        return float(validation_metrics[metric])

    #here we make a function to use optuna to search the learning rates with no initial freeze set. 
    def run(trial):
        encoder_lr = trial.suggest_float('encoder_lr', 1.0e-6, 1.0e-4, log=True)
        readout_lr = trial.suggest_float('readout_lr', 1.0e-4, 1.0e-2, log=True)
        validation_score = train_single_configuration(f'trial_{trial.number:02d}', encoder_lr, readout_lr, 0)

        training_result = {
            'stage': 'lr_search',
            'trial': trial.number,
            'initial_freeze_epochs': 0,
            'epochs': EPOCHS,
            'encoder_lr': encoder_lr,
            'readout_lr': readout_lr,
            metric: validation_score,
        }
        training_results.append(training_result)
        print(training_result, flush=True)

        return validation_score

    study.optimize(run, n_trials=N_TRIALS, catch = (RuntimeError,))

    encoder_lr = base_cfg['model']['encoder_lr']
    readout_lr = base_cfg['model']['readout_lr']
    print(f'initial freeze at encoder_lr={encoder_lr}, readout_lr={readout_lr}', flush=True)

    freeze_results = []
    for initial_freeze in INITIAL_FREEZES:
        validation_score = train_single_configuration(f'initial_freeze_{initial_freeze}', encoder_lr, readout_lr, initial_freeze)
        training_result = {
            'stage': 'freeze_sweep',
            'initial_freeze_epochs': initial_freeze,
            'epochs': EPOCHS,
            'encoder_lr': encoder_lr,
            'readout_lr': readout_lr,
            metric: validation_score,
        }
        freeze_results.append(training_result)
        training_results.append(training_result)
        print(training_result, flush=True)

    if regr:
        best_training_results = min(freeze_results, key=lambda result: result[metric])
    else:
        best_training_results = max(freeze_results, key=lambda result: result[metric])

    tuning_summary = {
        'task': task,
        'model': cfg.model.name,
        'metric': metric,
        'optuna_trials': N_TRIALS,
        'training_results': training_results,
        'best_training_results': best_training_results,
    }

    (out / 'tuning_training_results.json').write_text(json.dumps(tuning_summary, indent=2))
    print(f'best_training_results validation training_result: {best_training_results}', flush=True)


if __name__ == '__main__':
    main()
