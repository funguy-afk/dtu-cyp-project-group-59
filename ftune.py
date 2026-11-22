#!/usr/bin/env python3
import json
import random
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
import torch
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf

from finetune import metrics, train_torch
from prepare_data import CLS, REG


#sets rng to same starting value
def seeding(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@hydra.main(config_path='conf', config_name='config', version_base='1.3')
def main(cfg):
    task, data_directory = cfg.task, Path(cfg.data)
    regr = task == 'regression'
    targets = REG if regr else CLS
    
    if regr:
        metric = 'macro_ST-RAE'
    else:
        metric = 'macro_MCC'

    train = pd.read_csv(data_directory / task / 'train.csv')
    val = pd.read_csv(data_directory / task / 'val.csv')
    train = train.dropna(subset=targets, how='all')
    val = val.dropna(subset=targets, how='all')

    #base is 0.00001, we are testing half of base and double base
    learning_rates = [0.000005, 0.00001, 0.00002]

    out = Path(HydraConfig.get().runtime.output_dir)
    base_cfg = OmegaConf.to_container(cfg, resolve=True)
    training_results = []

    #using grid search for hyperparameter optimization with encoder unfrozen
    for lr in learning_rates:
        seeding(cfg.seed)
        run_config = OmegaConf.create(base_cfg)
        run_config.model.freeze_encoder = False
        run_config.model.encoder_lr = lr

        training_directory = out / f'encoder_unfrozen_lr{lr}'
        training_directory.mkdir()

        predict_frame = train_torch(run_config, train, val, targets, task, data_directory, training_directory)
        validation_predictions = predict_frame(val)
        validation_metrics = metrics(val, validation_predictions, targets, task)
        validation_score = validation_metrics[metric]
        
        training_result = {
            'mode': 'encoder_unfrozen',
            'freeze_encoder': False,
            'encoder_lr': lr,
            metric: validation_score,
        }
        training_results.append(training_result)
        print(training_result, flush=True)

    #comparison with the encoder frozen
    seeding(cfg.seed)
    run_config = OmegaConf.create(base_cfg)
    run_config.model.freeze_encoder = True

    training_directory = out / 'encoder_frozen'
    training_directory.mkdir()

    predict_frame = train_torch(run_config, train, val, targets, task, data_directory, training_directory)
    validation_predictions = predict_frame(val)
    validation_metrics = metrics(val, validation_predictions, targets, task)
    validation_score = validation_metrics[metric]

    training_result = {
        'mode': 'encoder_frozen',
        'freeze_encoder': True,
        metric: validation_score,
    }
    training_results.append(training_result)
    print(training_result, flush=True)

    best_training_results = training_results[0]
    for result in training_results:
        if regr and result[metric] < best_training_results[metric]:
            best_training_results = result
        elif not regr and result[metric] > best_training_results[metric]:
            best_training_results = result

    tuning_summary = {
        'task': task,
        'model': cfg.model.name,
        'metric': metric,
        'training_results': training_results,
        'best_training_results': best_training_results,
    }
    
    (out / 'tuning_training_results.json').write_text(json.dumps(tuning_summary, indent=2))
    print(f'best_training_results validation training_result: {best_training_results}', flush=True)


if __name__ == '__main__':
    main()