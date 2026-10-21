# Single-camera MetaWorld comparison

- **padded_2**: 7/10 success (70.0%; Wilson 95% CI 39.7%–89.2%), mean return 205.667, mean inference latency 311.009 ms (cold 644.425 ms, steady 212.945 ms)
- **no_padding**: 8/10 success (80.0%; Wilson 95% CI 49.0%–94.3%), mean return 200.054, mean inference latency 342.209 ms (cold 687.948 ms, steady 209.233 ms)
- Statistical significance claim: none (10 episodes per condition)

| Seed | Padded executed | Padded success | No-padding executed | No-padding success | Initial hashes match |
| ---: | :---: | :---: | :---: | :---: | :---: |
| 1000 | True | False | True | False | True |
| 1001 | True | False | True | False | True |
| 1002 | True | True | True | True | True |
| 1003 | True | True | True | True | True |
| 1004 | True | True | True | True | True |
| 1005 | True | True | True | True | True |
| 1006 | True | True | True | True | True |
| 1007 | True | True | True | True | True |
| 1008 | True | False | True | True | True |
| 1009 | True | True | True | True | True |
