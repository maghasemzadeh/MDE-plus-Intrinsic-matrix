# Post-defense edits — working log

## D1 — 2026-12-03 — failure-analysis section (review R47)

**Feedback (author's words; source not stated):** "I want you to add a section for failure analysis. this part
should explain about places where our model didn't get any good data. for example the two dataset that we was
failing. explain and guess what maybe the cause."

**What it concerns.** The two unseen test sets where the K-aware ViT-L model is worse than its matched control:
DIODE indoor and Middlebury. They were removed from the whole thesis on 2026-11-17 (R21, author decision). This
request reverses that for one subsection; the eight-set tables, counts and summaries were left as they are.

**Evidence (recomputed from `results/multidomain/<run>/<set>.json`, runs md1_P / md1_C / released_hypersim_vitl):**
- DIODE indoor, 325 images, ≤10 m: AbsRel 0.268 / 0.240 / 0.235; δ1 0.431 / 0.509 / 0.507; RMSE 1.233 / 0.982 / 1.029;
  scale ratio 0.82 / 0.86 / 0.85. Wilcoxon P vs C on AbsRel p = 9.8e-6 (REPORT_md1_standard.md). P lower AbsRel on 142/325.
  By median reference depth: <2 m (106 images) AbsRel P 0.216 vs C 0.245; ≥5 m (58 images) scale 0.49 vs 0.72 / 0.72,
  AbsRel 0.491 vs 0.332. 90th percentile of per-image median depth: NYUv2 test 3.50 m, DIODE indoor 7.68 m.
  ViT-S (md2s_P1 vs md2s_C): 0.279 vs 0.299, not significant.
- Middlebury, 23 images, ≤20 m: AbsRel 0.677 / 0.235 / 0.384; δ1 0.270 / 0.527 / 0.142; RMSE 1.816 / 0.834 / 1.190;
  scale ratio 1.47 / 0.95 / 0.66; P over-predicts in 23/23 images; Wilcoxon p = 1.7e-3. Median of per-image median depth
  2.56 m (NYUv2 2.55 m). f_y/H 2.09 (NYUv2 1.08, Cityscapes 2.21). ViT-S 0.551 vs 0.301 (n.s.); with Hypersim added
  (md5s_P6a) still 0.608.

**Probable causes written (as hypotheses, not tested by a dedicated experiment):** one real indoor training set
(NYUv2, room-scale, one camera) → large DIODE spaces under-predicted, more strongly by the K-aware model, whose camera
description for DIODE is close to NYUv2's; for Middlebury, long focal length was seen in training only with far street
scenes (Cityscapes) or as zoom-crops of rooms, plus focal jitter teaching depth ∝ focal length.

**Places changed:** ch4 new `subsec:md_failure_analysis` + `tab:md_failure_cases`; ch4 `subsec:md_campaign` one clause;
ch5 limitations one sentence.

**Checked and left as is:** abstracts, ch4 intro/summary, ch5 answers and contributions, `tab:multidomain_all`,
`tab:md_encoder_protocol`, `tab:datasets_overview` (no Middlebury row: the horizontal field of view could not be
re-verified locally — raw calibration files are only on the server — so the text uses f_y/H only), the limitations
table. KITTI (released base better, 0.146 vs 0.156) not added: author decision of 2026-11-17; offered again.
Shape-error numbers not quoted: the per-image `silog` in the JSONs does not reproduce the values of the earlier text.

## D2 — 2026-12-03 — inference speed, minimum GPU, practical use, cost, lighter variant

**Feedback (author's words; source not stated):** "we should add a part that expalains how much is the fps and
speed of the model and what gpu it needs at least and how can we use it in some places in real world and how much
cost does it have. also if possible do something to avoid the accuracy and make it more usabe for example by using
the vits model."

**Findings.**
- The thesis has no inference-speed, memory or deployment statement (no FPS / latency wording in `thesis/tex/`).
  Hardware is named only for training: ch4 «چارچوب نرم‌افزاری و زیرساخت محاسباتی» (one RTX 4090, 24 GB) and the ch5
  limitations table. Practical use appears only as motivation (ch1) and in ch5 future work (noisy K).
- A ViT-S version of the multi-dataset model already exists and is in the thesis (`tab:md_encoder_protocol`); no new
  training is needed for a lighter variant. Missing: its speed and memory beside its accuracy.
- Only speed number on record: ViT-L, RTX 4090, KITTI frame 1242x375 (network 1722x518), FP16 58 ms network, 16 FPS
  end-to-end, FP32 195 ms (video demo, 2026-11-19). Not enough for a table.

**Author decisions (2026-12-03):** run the benchmark now; cost = hardware need only (memory, GPU class, time per
frame), no prices; other GPUs named by memory fit only, speed stated as measured on the RTX 4090 only; placement =
new subsection in ch4 after the multi-dataset results plus a short practical-use paragraph in ch5.

**Plan.** Inference-only benchmark on lingotube: K-aware metric ViT-S and ViT-L, FP32 and FP16, indoor 4:3 and KITTI
network sizes; parameters, ms per frame, FPS, peak GPU memory; check FP16 keeps ViT-S accuracy.
