# Rollout video review

All 20 selected videos from run `20261003Tsinglecam04` were reviewed at five evenly spaced frames, including the first and final frames. Generated contact sheets remain in the ignored raw run directory.

| Seed | Padded frames / outcome | No-padding frames / outcome | Visual review |
| ---: | --- | --- | --- |
| 1000 | 500 / fail | 500 / fail | Both make progress but fail to register success; final arm and puck poses differ. |
| 1001 | 500 / fail | 500 / fail | Both approach the target and stall short of a registered success. |
| 1002 | 70 / success | 69 / success | Similar direct pushes; termination differs by one frame. |
| 1003 | 53 / success | 53 / success | Similar direct pushes and success timing. |
| 1004 | 67 / success | 67 / success | Similar direct pushes and success timing. |
| 1005 | 67 / success | 67 / success | Similar direct pushes and success timing. |
| 1006 | 64 / success | 64 / success | Similar direct pushes and success timing. |
| 1007 | 65 / success | 65 / success | Similar direct pushes and success timing. |
| 1008 | 500 / fail | 57 / success | Clear divergence: no-padding pushes to the goal; padded runs to the horizon without success. |
| 1009 | 66 / success | 66 / success | Similar direct pushes and success timing. |

The seven shared-success pairs terminate within 0–1 frames of each other. Removing placeholders does not show an obvious systematic visual degradation. Seed 1008 is a real per-seed behavioral difference, but one discordant result in ten pairs is not enough to infer a general advantage.
