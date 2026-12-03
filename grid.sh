set -euo pipefail

TASKS="${TASKS:-regression classification}"
BASE="model.checkpoint=grover_large.pt seed=42 train.epochs=30 train.batch_size=8"
BASE="$BASE keep_checkpoint=false" #to avoid filling the disk
DRY="${DRY:-0}"

LRS="2e-5 5e-5 1e-4"
SOURCES="atom both"
HIDDENS="512 1024"
DROPOUTS="0.1 0.3"

n=0
for task in $TASKS; do
    for lr in $LRS; do
        for src in $SOURCES; do
            for hid in $HIDDENS; do
                for drop in $DROPOUTS; do
                    n=$((n + 1))
                    tag="lr${lr}_src${src}_h${hid}_d${drop}"
                    out="runs/grid/$task/$tag"
                    overrides="$BASE model.encoder_lr=$lr model.fingerprint_source=$src"
                    overrides="$overrides readout.hidden_dim=$hid model.dropout=$drop"
                    overrides="$overrides hydra.run.dir=$out"
                    if [[ "$DRY" == "1" ]]; then
                        echo "$n  $task  $tag"
                    else
                        bsub -J "gg_${task:0:3}_$tag" \
                             -env "MODEL=grover, TASK=$task, OVERRIDES=$overrides" \
                             < finetune.sh
                    fi
                done
            done
        done
    done
done

echo
echo "$n combinations over: $TASKS ($([[ "$DRY" == "1" ]] && echo 'not submitted' || echo submitted))"
for task in $TASKS; do
    echo "results: runs/grid/$task/<tag>/validation_metrics.json"
done
echo "read them with: python collect.py --root runs/grid --task <task> --model grover"
