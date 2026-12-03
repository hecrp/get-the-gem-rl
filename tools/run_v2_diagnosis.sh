#!/bin/bash
# Stages can be restarted independently. A completed evaluation has a summary.
set -eu
cd "${GEM_PROJECT_ROOT:-$(dirname "$0")/..}"
out=${2:?expected experiment directory}
py=.venv/bin/python
panel=$out/development
base=runs/places_v2ft_v1/v2_win6
models=("$base" runs/places_v2lm_v1/v2_win6_lm runs/places_v2ft_v1/v2_gru runs/places_combo_v2/gru_win6_ks_s4)
play() {
  if [[ ! -f "$3/summary.json" ]]; then
    "$py" -u -m rl.v2_diagnosis play --panel "$1" --model "$2" --out "$3"
  fi
}
case "${1:?expected behavior, doors or evaluate}" in
  behavior)
    [[ -f "$panel/panel.json" ]] || "$py" -m rl.v2_diagnosis panel --balanced --out "$panel"
    for model in "${models[@]}"; do
      play "$panel" "$model" "$out/traces/${model##*/}"
    done
    "$py" -m rl.v2_diagnosis summary --episodes "$out/traces" --out "$out/behavior_summary.json"
    for model in "${models[@]}"; do
      dest="$out/returns/${model##*/}"
      [[ -f "$dest/summary.json" ]] || "$py" -u -m rl.v2_diagnosis branch --episodes "$out/traces/${model##*/}" --out "$dest"
    done
    ;;
  doors)
    [[ -f "$out/doors/attempts.json" ]] || "$py" -u -m rl.v2_diagnosis doors --panel "$panel" --out "$out/doors"
    for model in "${models[@]}"; do
      for placement in route spawn; do
        play "$out/doors/$placement" "$model" "$out/door_trials/$placement/${model##*/}"
      done
    done
    ;;
  evaluate)
    # Independent of the balanced diagnostic and of PPO's periodic test panel.
    for preset in v2_huge huge; do
      maps="$out/validation/$preset"
      [[ -f "$maps/panel.json" ]] || "$py" -m rl.v2_diagnosis panel --preset "$preset" --count 128 --start-seed 1730000 --out "$maps"
      play "$maps" "$base" "$out/comparison/$preset/parent"
    done
    for seed in 11 12 13; do
      for variant in control clock; do
        name=${variant}_s${seed}
        while ! "$py" -c 'import json,sys; from pathlib import Path; p=Path(sys.argv[1]); sys.exit(not p.exists() or json.loads(p.read_text())["state"]!="finished")' "$out/$name/status.json"; do
          if [[ -e "$out/$name/status.json" ]] && "$py" -c 'import json,sys; sys.exit(json.load(open(sys.argv[1]))["state"] not in ("failed","stopped","error"))' "$out/$name/status.json"; then exit 1; fi
          sleep 30
        done
        for preset in v2_huge huge; do
          play "$out/validation/$preset" "$out/$name" "$out/comparison/$preset/$name"
        done
      done
    done
    "$py" -m rl.v2_paired_results "$out"
    ;;
  memory|route75)
    variant=$1
    for seed in 11 12 13; do
      for preset in v2_huge huge; do
        name=${variant}_s${seed}
        play "$out/validation/$preset" "$out/$name" "$out/comparison/$preset/$name"
      done
    done
    while [[ ! -f "$out/comparison_clock.json" ]]; do sleep 30; done
    "$py" -m rl.v2_paired_results "$out" --variant "$variant"
    ;;
  *) exit 2 ;;
esac
