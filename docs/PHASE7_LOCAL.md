# Phase 7 Local Classifiers

Set `TRAFFIC_DB_PATH` to the frozen corrected database, then run:

```bash
: "${TRAFFIC_DB_PATH:?TRAFFIC_DB_PATH is not set}"

python run_all.py --phase 7 --session-mode local \
  --session-split-mode source_balanced_5fold \
  --session-eval-mode balanced \
  --session-run-id phase7_local_balanced_v1
```

This command runs the full local grid: minimal, Mercury, and combined feature
families; session summaries, 1/5/30-second windows, and packet ablation; and RF,
XGBoost, LightGBM, CART, and KNN. The paper comparisons select the minimal and
Mercury session-summary cells. Phase 8 runs its own RF-only local control.
