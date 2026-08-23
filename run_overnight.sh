#!/bin/bash
# Autonomous continuation of the Phase 3 MVTec run.
#
# Waits for the in-flight pill/recalibrate/oracle job, then runs the remaining
# cheap stages, then the Pareto F-vs-G sweep across seeds overnight.
#
# Deliberately NOT `set -e`: a failed stage must not cancel the ones after it.
# The sweep is the expensive item and it runs last, so an early failure in, say,
# consistency should still leave the night productive. Each stage records its
# own exit status for the morning report.

LOG=outputs/overnight
mkdir -p "$LOG"
STATUS="$LOG/STATUS.txt"
: > "$STATUS"

say() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$STATUS"; }

stage() {
  local name="$1"; shift
  say "START $name"
  if "$@" > "$LOG/$name.log" 2>&1; then
    say "OK    $name"
  else
    say "FAIL  $name (exit $?) -- see $LOG/$name.log"
  fi
}

# --- wait for the in-flight job -------------------------------------------
# Bounded, so a crashed upstream job cannot hang this script until morning.
say "waiting for pill/recalibrate/oracle to finish"
waited=0
while ! grep -q "^=== done" outputs/mvtec_pill.log 2>/dev/null; do
  sleep 30
  waited=$((waited + 30))
  if [ "$waited" -gt 5400 ]; then
    say "ABORT upstream job did not finish within 90 min"
    exit 1
  fi
done
say "upstream finished after ${waited}s"

# --- cheap stages ----------------------------------------------------------
stage cascade py -3.14 -m activevision.experiments.cascade_baseline --config configs/mvtec.yaml
stage compare_baselines py -3.14 -m activevision.experiments.compare_baselines --config configs/mvtec.yaml
stage consistency py -3.14 -m activevision.experiments.consistency_experiment --config configs/mvtec.yaml

# --- the expensive one -----------------------------------------------------
# Seeds on this sweep are RESULTS section 8's "first thing to fix": the single
# seed run was internally inconsistent, scoring free Tier 3 BELOW costly Tier 3,
# which cannot be true in principle and showed the noise floor was comparable to
# the gaps being read.
#
# The grid is cut to afford three seeds rather than one. `swapped` pricing is
# dropped: the load swap is 98% of its cost and that is already established, so
# it buys the least. `resident` and `counterfactual` are kept because they are
# precisely the pair whose ordering was impossible.
#
# Seeds run as separate invocations, each renamed on completion, so a night that
# only gets through two still yields two usable seeds rather than nothing.
for seed in 0 1 2; do
  stage "pareto_s${seed}" py -3.14 -m activevision.experiments.pareto_sweep \
    --config configs/mvtec.yaml \
    --seed "$seed" \
    --timesteps 30000 \
    --cost-weights 0.0 0.05 0.2 \
    --pricings resident counterfactual \
    --n-envs 4
  if [ -f outputs/mvtec/pareto_sweep.csv ]; then
    cp outputs/mvtec/pareto_sweep.csv "outputs/mvtec/pareto_sweep_s${seed}.csv"
    say "saved pareto_sweep_s${seed}.csv"
  fi
done

say "ALL DONE"
