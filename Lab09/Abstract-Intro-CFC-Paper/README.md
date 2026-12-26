# Correction to the historical VisionEvac paper

**The spatial results in [the original coursework PDF](vision_evac_cpu_tracker_Paper%20%281%29.pdf) are withdrawn.** The PDF stays unchanged as a record of the early study. Do not cite its detector ranking, spatial metrics or conclusions about tracking suitability as current evidence.

The [original tracker](https://github.com/Osamsami/vision-evac-cpu-tracker/blob/75d6fc5/legacy/src/tracker.py) used x = (625 - pixel_y) / 272 and y = (2035 - pixel_x) / 272. At column 2035 the [corrected cubic projection](https://github.com/Osamsami/vision-evac-cpu-tracker/blob/75d6fc5/data/clips/legacy/mapping_v2.json) places the entrance near row 1090. The offset changes detection-to-reference matches and region membership. The initial cubic fit used all three recordings. The later [training-only fit](https://github.com/Osamsami/vision-evac-cpu-tracker/blob/75d6fc5/data/processed/cv/verified_dec20/mapping_train_only.json) used 4D010 and crosses near row 1092.

| Withdrawn measure | Small 416 | Small 640 |
|---|---:|---:|
| MOTA | -6.63% | 4.78% |
| IDF1 | 5.26% | 28.94% |
| MOTP, m | 0.449 | 0.513 |
| ID switches | 32 | 10 |
| False positives / misses | 268 / 2611 | 417 / 2342 |
| Density MAE, people/m² | 1.92 | 1.43 |
| Flow MAE, people/s | 4.50 | 0.80 |

[Original comparison CSV](https://github.com/Osamsami/vision-evac-cpu-tracker/blob/75d6fc5/legacy/results/audit/small_416_vs_640_comparison.csv). The detector timing remains a historical timing observation. It cannot establish live tracking throughput.

## Which results to use

The [unified evaluation](https://github.com/Osamsami/vision-evac-cpu-tracker/blob/75d6fc5/data/processed/cv/verified_dec20/baseline_0p5.csv) counts every frame at a 0.50 m gate. Full-frame 640 recorded zero approach recall on C01. The later [fine-tuned and CPU tables](https://github.com/Osamsami/vision-evac-cpu-tracker/blob/75d6fc5/docs/RESULTS.md) answer a different question and cannot replace the old 416/640 scores one for one.

The test video was partial and previously explored. Laptop real-time operation remains unproven. The width-only baseline beat the calibrated simulation on held-out entrance flow. Read the [study limitations](https://github.com/Osamsami/vision-evac-cpu-tracker/blob/75d6fc5/docs/LIMITATIONS.md) before using the tables.
