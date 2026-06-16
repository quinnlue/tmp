## ImageNet-100-LT-16k -- linear-probe MGD curation granularity

Frozen DINOv2-small (384-d) linear head on 16000 long-tail train images. Objective phi = 1000 val images (10/class); selection on a disjoint 1000-image meta-val set; report on 2000 test images. 384 inner steps.

| Method | Groups | Sel.step | Test bal CE | dCE vs unif | %oracle | Test bal acc | Many | Medium | Few | ESS | Entropy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| uniform (baseline) | 100 | 0 | 0.5474 | +0.0000 | 0.0% | 85.95 | 94.65 | 84.00 | 72.05 | 16000 | 4.010 |
| class-prior oracle | 100 | 0 | 0.4207 | +0.1267 | 100.0% | 89.00 | 94.07 | 87.57 | 81.36 | 3259 | 4.605 |
| per_class | 100 | 88 | 0.3907 | +0.1567 | 123.7% | 89.75 | 92.67 | 89.00 | 85.23 | 1306 | 3.930 |
| per_cluster | 128 | 97 | 0.5191 | +0.0283 | 22.3% | 85.75 | 93.72 | 84.29 | 72.50 | 3734 | 3.789 |
| per_example | 16000 | 89 | 0.4126 | +0.1348 | 106.4% | 89.40 | 93.49 | 89.00 | 82.05 | 1712 | 7.826 |

### MGD search summary (balanced meta-validation CE)

| Granularity | Groups | Selected step | Meta-val CE (start -> selected) | Final ESS | Within-class ESS |
|---|---:|---:|---:|---:|---:|
| per_class | 100 | 88/100 | 0.5548 -> 0.4176 | 1306 | 160.0 |
| per_cluster | 128 | 97/100 | 0.5548 -> 0.5377 | 3734 | 83.0 |
| per_example | 16000 | 89/100 | 0.5548 -> 0.4363 | 1712 | 22.4 |
