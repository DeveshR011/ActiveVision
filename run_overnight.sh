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
stage cascade "$OUT/cascade_baseline.csv" \
  py -3.14 -m activevision.experiments.cascade_baseline --config configs/mvtec.yaml

stage compare_baselines "$OUT/compare_baselines.csv" \
  py -3.14 -m activevision.experiments.compare_baselines --config configs/mvtec.yaml

# --- the actual contribution (spec section 3) ------------------------------
# `--restorer diffusion` is load-bearing and was missing on the first run. The
# default is `stochastic`, a classical parameter-jitter stand-in, and the module
# says why that cannot test this claim: jitter cannot invent structure the way a
# generative prior can, which is the exact failure the consistency signal exists
# to detect. The first run therefore measured an ablation and reported it as
# SUPPORTED. Its output is kept as consistency_*_stochastic.* -- it is a real
# ablation, just not the claim.
stage consistency_diffusion "$OUT/consistency_summary_diffusion.json" \
  py -3.14 -m activevision.experiments.consistency_experiment \
    --config configs/mvtec.yaml --restorer diffusion

if [ -f "$OUT/consistency_summary.json" ] && \
   [ ! -f "$OUT/consistency_summary_diffusion.json" ]; then
  cp "$OUT/consistency_summary.json" "$OUT/consistency_summary_diffusion.json"
  cp "$OUT/consistency_raw.csv" "$OUT/consistency_raw_diffusion.csv" 2>/dev/null
  say "saved consistency_*_diffusion"
fi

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
for seed in 0 1 2; do
  stage "pareto_s${seed}" "$OUT/pareto_sweep_s${seed}.csv" \
    py -3.14 -m activevision.experiments.pareto_sweep \
      --config configs/mvtec.yaml \
      --seed "$seed" \
      --timesteps 30000 \
      --cost-weights 0.0 0.05 0.2 \
      --pricings resident counterfactual \
      --n-envs 4
  if [ -f "$OUT/pareto_sweep.csv" ] && [ ! -f "$OUT/pareto_sweep_s${seed}.csv" ]; then
    cp "$OUT/pareto_sweep.csv" "$OUT/pareto_sweep_s${seed}.csv"
    say "saved pareto_sweep_s${seed}.csv"
  fi
done

say "ALL DONE"
