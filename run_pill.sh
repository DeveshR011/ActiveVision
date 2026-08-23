set -e
echo "=== train pill  $(date) ==="
py -3.14 -m activevision.experiments.train_baseline --config configs/mvtec_pill.yaml
echo "=== recalibrate all  $(date) ==="
py -3.14 scripts/recalibrate.py --config configs/mvtec.yaml
echo "=== oracle all  $(date) ==="
py -3.14 -m activevision.experiments.oracle_crop --config configs/mvtec.yaml
echo "=== done  $(date) ==="
