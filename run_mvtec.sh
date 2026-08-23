set -e
echo "=== train_baseline  $(date) ==="
py -3.14 -m activevision.experiments.train_baseline --config configs/mvtec.yaml
echo "=== oracle_crop  $(date) ==="
py -3.14 -m activevision.experiments.oracle_crop --config configs/mvtec.yaml
echo "=== done  $(date) ==="
