| Workload | Python (ms) | C++ 1 thread (ms) | C++ 4 threads (ms) | Speedup (1 thread) |
| --- | ---: | ---: | --- | ---: |
| Implied vol, 10k options | 54.98 | 3.55 | 1.50 | 15 |
| Heston COS, 10k options / 8 expiries | 67.13 | 6.74 | - | 10 |
| Heston COS, 10k options / 10k expiries | 4371.76 | 277.43 | - | 16 |
| SABR vol (Hagan + Obloj), 10k strikes | 2.08 | 0.34 | - | 6 |
| QE Monte Carlo, 50k paths x 60 steps | 289.32 | 188.67 | 51.83 | 2 |
| Heston calibration, 8 expiries (180 quotes) | 1432.15 | 97.14 | - | 15 |

Machine: x86_64, 4 logical cores, Python 3.13.18.
