# Submission 2: findings after ingesting LIBERO-Plus (2510.13626)

Team team-ai-01. Lake snapshot 190 (Submission 1) to 203 (Submission 2).
`okf-validate` 0 errors, 0 warnings. `okf-ground` 0 errors, 0 warnings.
`okf-diff --snapshots 190 203`: 0 errors, 18 warnings (every change below is
credited to a logged action).

## What the paper says

LIBERO-Plus perturbs LIBERO along seven dimensions (camera, robot initial
state, language, light, background, noise, layout) and reports that models that
score highly on LIBERO are brittle, and that several largely ignore the
language instruction.

## 1. Rows changed, and why

**Added by the single `kdb ingest` of 2510.13626 (snapshot 197).**

| Row | Why |
|---|---|
| papers/2510.13626, 2 media rows (PDF, annotated copy) | the new paper and its highlights |
| models/openvla-oft-m-pt | the paper's own model ("Ours (+PT)" in Table 2), fine-tuned from the official OpenVLA-OFT weights. Named so that its 79.6 is not attached to the baseline OpenVLA-OFT_m (67.9) |
| datasets/libero-plus-generalized-training | the paper's 20,000-trajectory training set, collection: programmatically-generated (p8) |
| trained_on: openvla-oft-m-pt to that dataset | fine-tuning, p8 |
| results: openvla-oft-m-pt, libero-plus, 79.6 overall | the only model number stated in a sentence (p8) |
| models/openvla (changed) | +2 evidence entries: p4 (performance drops under light changes), p16 (OpenX pretraining) |
| models/openvla-oft (changed) | +5 evidence entries from the paper (p5, p6, p8, p16, p20) |
| trained_on: openvla to open-x-embodiment (changed) | +1 evidence entry (p16) |

**Corrections to Submission 1 found while reading the paper (snapshot 200).**

| Row | Change | Reason |
|---|---|---|
| results: Dita 63.8 | removed | a real-robot result (2503.19757 p7), wrongly labelled LIBERO |
| results: SpatialVLA 72.7 | removed | a real-robot depth ablation (2501.15830 p16), wrongly labelled SIMPLER |
| results: NORA 87.9 | task changed to manipulation | it is the four-suite LIBERO average, not a long-horizon task. The row keeps its original IRI |
| models: vla, vlas, vla-models | removed | generic categories extracted as models; nothing referenced them |

**Evidence added to an existing row (snapshot 202).** A second `kdb ingest`, of
2502.19645 (not LIBERO-Plus), added one evidence entry to models/openvla-oft
(p23, claim about FiLM and language following) with its highlight in the
annotated PDF, so that a contested row could point at it.

**Pages in the kDB repo that changed:** annotated/2510.13626.pdf and
annotated/2502.19645.pdf only (kdb commit 466aac7). `git -C kdb diff --stat
9cafb8a 466aac7` also lists README.md, which a team member added in a separate
commit (151daf5); it is not a page of the kDB.

## 2. Claims the new paper contradicts or supersedes

**Contested (1 row).** `contested/openvla-oft-libero-language-following`

- Claim: OpenVLA-OFT, 2502.19645 p23: FiLM has little effect on LIBERO task
  performance because the model already follows language well.
- Disputed by LIBERO-Plus (OpenVLA-OFT row): p5, performance on the object
  suite stays largely unchanged even with no valid language input; p6,
  success drops nearly to zero when the target object is replaced.
- Why it is a contest: same model, same benchmark, same property (language
  following), opposite findings.

**Considered and not recorded as contested.**
- Every number LIBERO-Plus reports under original conditions agrees with ours
  (OpenVLA-OFT 97.1, NORA 87.9; its OpenVLA 76.5 and UniVLA 95.2 match their
  own papers). There is no numeric conflict.
- Perturbed scores (for example OpenVLA-OFT 59.7 under camera shifts against
  97.1) are different conditions, so they are not a contest.
- OpenVLA's strong-performance claims (2406.09246 p7, p11, p37) against the
  paper's p4 sentence on light-change drops: different conditions and a ranking
  the paper does not test. Not recorded.
- The paper's general claim that high benchmark scores do not show real
  competence names no paper's number. Not recorded.
- The paper is inconsistent with itself on its own model: 79.6 in the text
  (p8), 79.5 in Table 2.

## 3. Limits

- All LIBERO-Plus numbers for existing models are table-only, and a table row
  cannot be grounded by a single quote, so they are not rows. The camera
  (92.8), noise (89.3) and layout (77.6) values for the paper's own model sit in
  sentences that do not name the model, so they were not recorded.
- WorldVLA and RIPT-VLA, which the paper tests, are not in the 30-paper corpus.
