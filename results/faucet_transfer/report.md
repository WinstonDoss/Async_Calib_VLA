# Faucet-open transfer from button-press

Both button-press heads, their training normalization, the matcher's calibration, the visual encoder, and SmolVLA were fixed. Seeds 11000–11029 were paired across nine conditions on faucet-open-v3. The simulator runs at 80 Hz and pauses during policy inference. The execution horizon is 16 actions.

| Delay | Shared MAE, position | Shared MAE, matcher | Naive | Position | Matcher | True-delay oracle |
|---|---:|---:|---:|---:|---:|---:|
| 200 ms | 166.3 ms | 140.6 ms | 12/30 | 15/30 | 22/30 | 23/30 |
| 400 ms | 62.7 ms | 153.7 ms | 0/30 | 19/30 | 23/30 | 24/30 |

Synchronized reference success was 25/30. The error columns score the same delayed frames and causal state/action histories from synchronized faucet trajectories. Startup is excluded (first eligible query at step 48). Each query receives equal weight. Success is measured in separate closed-loop episodes using each method's actions.

* At 200 ms, 7 seeds succeeded only with the matcher and 0 only with position matching. On the shared replay, the equal-seed MAEs were 109.4 ms for position and 191.0 ms for matcher. The paired difference was +81.7 ms (paired seed-bootstrap 95% interval +54.1 to +106.4 ms). During feedback control, the position and matcher MAEs were 184.3 and 131.5 ms respectively.
* At 400 ms, 4 seeds succeeded only with the matcher and 0 only with position matching. On the shared replay, the equal-seed MAEs were 43.4 ms for position and 50.9 ms for matcher. The paired difference was +7.4 ms (paired seed-bootstrap 95% interval -10.7 to +27.3 ms). During feedback control, the position and matcher MAEs were 80.8 and 193.2 ms respectively.

The run includes every first-attempt environment outcome. See summary.json for startup, signed errors, and seed-level success lists. Running the evaluator writes the estimates, source indices, action shifts and outcomes to the local episodes/ directory.

Reproduce from the repository root using the idl-vla-metaworld Python environment.

```bash
export PYTHONPATH=src
for i in 0 1 2; do python scripts/faucet_transfer.py --worker "$i"; done
python scripts/summarize_faucet_transfer.py
```
