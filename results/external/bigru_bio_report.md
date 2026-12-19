# BiGRU-BIO 86K baseline report

- Device: NVIDIA GB10; params: 85,883; train loop: 19.73s; total: 37.07s; best step: 1200
- Training: same 16,000-doc poisoned mix (seed 23, augment_noise=True), 1800 steps, batch=48, lr=0.0015

| Suite | raw field / exact | +rule_demo field / exact | ECE (+rule) |
| --- | --- | --- | --- |
| clean | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 0.0000 |
| split | 0.9990 / 0.9950 | 0.9985 / 0.9925 | 0.0005 |
| dirty | 0.7255 / 0.0525 | 0.9245 / 0.6425 | 0.0753 |
| null | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 0.0005 |
| mixed | 0.9290 / 0.7650 | 0.9815 / 0.9125 | 0.0181 |
| ood_split | 0.9505 / 0.7975 | 0.9505 / 0.7975 | 0.0435 |
