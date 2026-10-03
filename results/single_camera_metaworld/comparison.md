# Single-camera MetaWorld comparison

- **padded_2**: 7/10 success (70.0%; Wilson 95% CI 39.7%–89.2%), mean return 201.746, mean inference latency 315.985 ms
- **no_padding**: 9/10 success (90.0%; Wilson 95% CI 59.6%–98.2%), mean return 200.028, mean inference latency 328.910 ms
- Statistical significance claim: none (10 episodes per condition)

| Seed | Padded executed | Padded success | No-padding executed | No-padding success | Initial hashes match |
| ---: | :---: | :---: | :---: | :---: | :---: |
| 1000 | True | False | True | True | True |
| 1001 | True | False | True | False | True |
| 1002 | True | True | True | True | True |
| 1003 | True | True | True | True | True |
| 1004 | True | True | True | True | True |
| 1005 | True | True | True | True | True |
| 1006 | True | True | True | True | True |
| 1007 | True | True | True | True | True |
| 1008 | True | False | True | True | True |
| 1009 | True | True | True | True | True |
