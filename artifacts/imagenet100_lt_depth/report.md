# ImageNet-100-LT MGD Depth Study

## Uniform Baseline

| Run | Best epoch | Val bal acc | Test bal acc | Test many | Test medium | Test few |
|---|---:|---:|---:|---:|---:|---:|
| uniform | 103 | 0.2125 | 0.2060 | 0.3477 | 0.1514 | 0.0159 |

## Search Summary

Metagradient health is the headline: `grad@z0` is the L2 norm of dphi/dz at z=0, `max||grad||` the largest norm over meta-steps. The norm explodes with the inner unroll length and overflows to NaN at deep horizons; once NaN, the sign-based outer step freezes z, so that depth's curation collapses to the uniform baseline.

| Depth | Inner steps | grad@z0 norm | max \|\|grad\|\| | metagrad finite | Min CE step | Final CE | Final acc | ESS |
|---:|---:|---:|---:|:--:|---:|---:|---:|---:|
| 9 | 567 | 1.41e+04 | 1.41e+04 | yes | 2 | 4.7382 | 0.0675 | 99.4096 |
| 18 | 1134 | 2.62e+12 | 1.28e+18 | yes | 0 | 4.6021 | 0.1000 | 97.7675 |
| 32 | 2016 | NaN | NaN | NO | 0 | 5.1194 | 0.1065 | 100.2839 |

## Full Recipe Reeval

| Run | Best epoch | Val bal acc | Test bal acc | Test many | Test medium | Test few |
|---|---:|---:|---:|---:|---:|---:|
| uniform | 103 | 0.2125 | 0.2060 | 0.3477 | 0.1514 | 0.0159 |
| depth 9 | 50 | 0.2115 | 0.2010 | 0.3535 | 0.1329 | 0.0114 |
| depth 18 | 88 | 0.2155 | 0.1950 | 0.3291 | 0.1357 | 0.0273 |
| depth 32 | 103 | 0.2125 | 0.2060 | 0.3477 | 0.1514 | 0.0159 |

## Convergence To Deepest

Reference depth: 32

| Depth | Sym KL | TV | JS | Hellinger | z cosine | grad@z0 cosine |
|---:|---:|---:|---:|---:|---:|---:|
| 9 | 0.0102845 | 0.056687 | 0.00256484 | 0.0506752 | 0 | nan |
| 18 | 0.00749391 | 0.0483799 | 0.0018705 | 0.0432665 | 0 | nan |
| 32 | 0 | 0 | 0 | 0 | 1 | nan |

![Convergence](convergence.png)
