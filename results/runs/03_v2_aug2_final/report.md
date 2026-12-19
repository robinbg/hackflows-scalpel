# Scalpel v2 training report (86,404 params)

- Device: NVIDIA RTX PRO 6000 Blackwell Server Edition | total wall time: 61.1s
- Parameters: v1=72,576; v2=86,404; delta=13,828 (q_keep+q_attn+router)
- Warm start: trained v1 on 6000 clean docs for 500 steps (best clean field success 1.000), then loaded 15 shared tensors into v2.
- Poisoned training: 16000 docs x 1800 steps, batch=48, lr=0.0015; mix 35% clean / 25% split / 25% dirty / 15% ghost-null; noise_aug=True.

## Field success across test suites

| Model | clean | split | dirty | null | mixed | ood_split |
| --- | --- | --- | --- | --- | --- | --- |
| v1 warmup (no keep/router) | 1.000 / 1.000 | 0.672 / 0.000 | 0.700 / 0.007 | 0.698 / 0.000 | 0.801 / 0.365 | 0.657 / 0.000 |
| v2 no-carve ablation | 1.000 / 1.000 | 0.672 / 0.000 | 1.000 / 1.000 | 1.000 / 1.000 | 0.916 / 0.755 | 0.657 / 0.000 |
| v2 full (Envelope+Carve+Router) | 1.000 / 1.000 | 1.000 / 0.998 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 0.930 / 0.680 |

Cells are `field_success / exact_all_fields`. v1 has no NULL head and cannot carve, so split/dirty/null failures are expected structural limits.

## Detailed v2 behavior

- Split suite: stitched exact success = 0.9985; fragmented (>=2 kept runs) rate = 1.0000; no-carve split success = 0.0000.
- OOD split-noise suite (unseen boilerplate markers): success = 0.9305; split exact = 0.7971; no-carve = 0.6575.
- Dirty suite: route recall (DIRTY_PATCH) = 1.0000; lesion localization success = 1.0000; mean IoU = 1.0000.
- Ghost-null suite: NULL accuracy = 1.0000; route accuracy = 1.0000. Decoys are left in the text.
- Clean suite: clean field success = 1.0000; exact all 5 fields = 1.0000.

## Calibration and selective prediction (mixed suite, v2 full)

- ECE = 0.0010, Brier = 0.0000, mean confidence = 0.9990
- Confidence >= 0.90: coverage = 1.0000, success = 1.0000
- Selective risk at 80% coverage = 0.0000; at 90% coverage = 0.0000
- OOD split-noise suite: ECE = 0.0684, mean confidence = 0.9989, field success = 0.9305 (confidence stays high on unseen split noise: a real OOD calibration gap).

## Latency (measured on the training node)

- CPU single-thread batch=1, 128 chars: 3.764 ms
- CPU single-thread batch=1, 256 chars: 6.996 ms
- CPU single-thread batch=1, 512 chars: 13.435 ms
- CPU single-thread batch=1, 1024 chars: 27.192 ms
- CPU single-thread throughput batch=32, len=512: 50.76 ms/batch = 630.4 docs/sec
- CUDA batch=1, 128 chars: 0.576 ms
- CUDA batch=1, 256 chars: 0.596 ms
- CUDA batch=1, 512 chars: 0.601 ms
- CUDA batch=1, 1024 chars: 0.991 ms
- CUDA throughput batch=64, len=512: 0.85 ms/batch = 75635.2 docs/sec

## Important scope notes

- Dirty fields are trained/evaluated on routing to DIRTY_PATCH and localizing the lesion span; no LLM micro-patch backend was called in this training run, so dirty normalized values are not claimed as extracted.
- Clean/split values are reconstructed purely by envelope slicing + keep-mask carving from raw text.
- The OOD split suite uses unseen exact boilerplate strings and wrappers, but its words can appear in the random augmented training noise; this is a generalization test, not a disjoint-vocabulary test.
- All data is synthetic; this validates the 86K architecture and poisoning pipeline, not real invoice accuracy.
