# Rollout video review

All 20 selected videos were reviewed from five evenly spaced frames per rollout, including the first and final frames. Generated contact sheets remain in the ignored raw run directory and are not committed.

| Seed | Padded frames / outcome | No-padding frames / outcome | Visual review |
| ---: | --- | --- | --- |
| 1000 | 500 / fail | 423 / success | Both make slow progress. No-padding eventually reaches the goal; padded stalls short of a registered success. |
| 1001 | 500 / fail | 500 / fail | Both move the puck near the target but fail to register success. Final puck and arm poses differ modestly. |
| 1002 | 70 / success | 69 / success | Near-identical direct pushes and final poses. |
| 1003 | 53 / success | 53 / success | Near-identical direct pushes and success timing. |
| 1004 | 67 / success | 67 / success | Near-identical direct pushes and success timing. |
| 1005 | 67 / success | 67 / success | Near-identical direct pushes and success timing. |
| 1006 | 64 / success | 64 / success | Near-identical direct pushes and success timing. |
| 1007 | 65 / success | 65 / success | Near-identical direct pushes and success timing. |
| 1008 | 500 / fail | 57 / success | Clear divergence: no-padding pushes directly to the goal; padded approaches but then remains off target for the full horizon. |
| 1009 | 66 / success | 66 / success | Near-identical direct pushes and success timing. |

The shared-success seeds (1002–1007 and 1009) show no obvious systematic behavioral change: their video lengths differ by at most one frame. The two discordant seeds both favor no-padding, but 10 paired episodes are too few to treat this as a reliable performance advantage. Seed 1000 also shows that nominal success can be brittle and much slower than the usual 53–70 frame completions.
