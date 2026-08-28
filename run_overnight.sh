#!/bin/bash
# Autonomous continuation of the Phase 3 MVTec run.
#
# Idempotent: a stage whose output already exists is skipped, so the script can
# be re-launched after an interruption without repeating hours of work. Set
# FORCE=1 to re-run everything regardless.
#
# Deliberately NOT `set -e`: a failed stage must not cancel the ones after it.
# Each stage records its own exit status for the morning report.

LOG=outputs/overnight
OUT=outputs/mvtec
mkdir -p "$LOG"
STATUS="$LOG/STATUS.txt"

say() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$STATUS"; }

# stage <name> <output-file-that-proves-it-ran> <command...>
stage() {
  local name="$1"; local marker="$2"; shift 2
  if [ -z "$FORCE" ] && [ -f "$marker" ]; then
    say "SKIP  $name (found $(basename "$marker"))"
    return
  fi
  say "START $name"
  if "$@" > "$LOG/$name.log" 2>&1; then
    say "OK    $name"
  else
    say "FAIL  $name (exit $?) -- see $LOG/$name.log"
  fi
}

say "=== chain start ==="

# --- cheap stages ----------------------------------------------------------
stage cascade "$OUT/cascade_calibration_v1.json" \
  py -3.14 -m activevision.experiments.cascade_baseline --config configs/mvtec.yaml

stage compare_baselines "$OUT/compare_baselines_calibration_v1.json" \
  py -3.14 -m activevision.experiments.compare_baselines --config configs/mvtec.yaml

if [ "${START_TRAINING:-0}" != "1" ]; then
  say "STOP  training requires explicit START_TRAINING=1"
  say "Use scripts/run_pretraining_protocol.ps1 for the inference-only readiness audit"
  exit 2
fi

stage ppo_pilot_pill "$OUT/ppo_tuning_pill_pilot.csv" \
  py -3.14 scripts/tune_ppo.py --config configs/mvtec_hard.yaml \
    --stage pilot --category pill --seed 0 --timesteps 20000 --n-envs 4

if ! py -3.14 -c "import json; raise SystemExit(0 if json.load(open(r'$OUT/ppo_best_params_pill.json'))['learning_gate'] else 1)"; then
  say "STOP  PPO pilot did not pass the sustained-learning gate"
  exit 2
fi

stage ppo_shortlist_all "$OUT/ppo_tuning_complete_s0.json" \
  py -3.14 scripts/tune_ppo.py --config configs/mvtec_hard.yaml \
    --stage shortlist --pilot-category pill --shortlist-size 2 --category all \
    --seed 0 --timesteps 20000 --n-envs 4

stage freeze_protocol "$OUT/pretraining_protocol_v1.json" \
  py -3.14 scripts/freeze_protocol.py --config configs/mvtec_hard.yaml

# --- the actual contribution (spec section 3) ------------------------------
# `--restorer diffusion` is explicit because it is load-bearing. The first run
# used the old stochastic default, a classical parameter-jitter stand-in, and
# therefore measured an ablation rather than the claim. The CLI now defaults to
# diffusion and writes kind-qualified artifacts so the ablation cannot overwrite
# the claim, but the flag remains here as visible provenance.
stage consistency_diffusion "$OUT/consistency_calibration_v1_diffusion.json" \
  py -3.14 -m activevision.experiments.consistency_experiment \
    --config configs/mvtec.yaml --restorer diffusion

# --- the expensive one -----------------------------------------------------
# Seeds on this sweep are RESULTS section 8's "first thing to fix": the
# single-seed run scored free Tier 3 BELOW costly Tier 3, which cannot be true
# in principle and showed the noise floor was comparable to the gaps being read.
#
# The grid is cut to afford three seeds rather than one. `swapped` pricing is
# dropped -- the load swap being 98% of its cost is already established, so it
# buys the least. `resident` and `counterfactual` are kept because theirs is the
# impossible ordering.
#
# Seeds run as separate invocations, each renamed on completion, so a night that
# finishes only two still yields two usable seeds.
for category in screw pill toothbrush zipper tile; do
  if ! py -3.14 -c "import json; p=json.load(open(r'$OUT/pretraining_protocol_v1.json')); raise SystemExit(0 if '$category' in p['eligible_categories'] else 1)"; then
    say "SKIP  pareto_$category (failed sustained-learning gate)"
    continue
  fi
  for seed in 0 1 2; do
    stage "pareto_${category}_s${seed}" \
      "$OUT/pareto_calibration_v1_${category}_s${seed}.json" \
      py -3.14 -m activevision.experiments.pareto_sweep \
        --config configs/mvtec_hard.yaml \
        --category "$category" \
        --seed "$seed" \
        --timesteps 30000 \
        --cost-weights 0.05 0.2 \
        --pricings resident counterfactual \
        --n-envs 4
  done
done

say "ALL DONE"
