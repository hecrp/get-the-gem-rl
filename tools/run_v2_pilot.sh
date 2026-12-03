#!/bin/bash
# One lane per treatment. Completed fits are skipped on a restart.
set -eu
cd "${GEM_PROJECT_ROOT:-$(dirname "$0")/..}"
variant=${1:?expected control, clock, memory or route75}
out=${2:?expected output directory}
py=.venv/bin/python
parent=runs/places_v2ft_v1/v2_win6/model.pt
flags=(--preset v2_huge)
case "$variant" in
  control) ;;
  clock) flags+=(--terminal-clock) ;;
  memory) flags+=(--observed-goal-memory) ;;
  route75) flags+=(--train-route-fraction 0.75) ;;
  *) exit 2 ;;
esac
mkdir -p "$out"
for seed in 11 12 13; do
  name=${variant}_s${seed}
  dir=$out/$name
  if [[ -e "$dir/status.json" ]] && "$py" -c 'import json,sys; sys.exit(json.load(open(sys.argv[1]))["state"] != "finished")' "$dir/status.json"; then
    continue
  fi
  start=(--init-from "$parent")
  if [[ -d "$dir/ckpt" ]]; then start=(--resume); fi
  "$py" -u -m rl.ppo --name "$name" --runs-dir "$out" \
    --num-levels 0 --no-goal-vector --odometry --place-coef 0.02 --breadcrumbs \
    --lifelong-cap 5 --coarse-view --explore-map --gamma 0.999 --lr 0.00015 \
    --gem-reward 3 --win-reward 6 --value-warmup 25 --seed "$seed" \
    --device mps --threads 2 --log-every 10 --eval-every 128 --eval-episodes 32 \
    --total-steps 2097152 --ckpt-every 64 --ckpt-keep 2 \
    "${flags[@]}" "${start[@]}" >> "$out/$name.log" 2>&1
  "$py" -c 'import json,sys; sys.exit(json.load(open(sys.argv[1]))["state"] != "finished")' "$dir/status.json"
done
