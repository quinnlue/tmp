## ImageNet-100-LT ViT-Tiny from scratch -- transfer of linear-probe MGD weights

Balanced final-test metrics, identical 128px ViT-Tiny recipe/seed/augmentation, differing only in the per-example loss weights learned by the frozen-linear-probe MGD.

| Weighting | Val bal acc | Test bal acc | dAcc vs unif | Test bal CE | Many | Medium | Few | Best ep | Min |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| uniform | 19.50 | **19.30** | +0.00 | 4.1583 | 35.00 | 11.86 | 0.45 | 41 | 12 |
| oracle | 13.25 | **13.65** | -5.65 | 4.0386 | 14.88 | 15.71 | 7.95 | 64 | 13 |
| per_class | 5.40 | **6.10** | -13.20 | 4.9975 | 5.47 | 7.71 | 4.77 | 56 | 13 |
| per_cluster | 7.90 | **7.75** | -11.55 | 4.8675 | 13.49 | 5.57 | 0.00 | 62 | 13 |
| per_example | 6.60 | **6.30** | -13.00 | 4.8522 | 12.09 | 3.00 | 0.23 | 65 | 13 |
