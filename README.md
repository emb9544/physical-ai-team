# Physical AI kDB: a grounded knowledge base for Vision-Language-Action papers

Team: Elina Mangal, Edilia Bueno

Google Drive Folder with Exports 1, 2 and Video: https://drive.google.com/drive/folders/1T9XxP1wcR9eJO0pwrPZHRB0VDPGxbtC1?usp=drive_link

Video: https://drive.google.com/file/d/1YXBuIvvHGWNvEKZZEa1AUZqJsa8ipCB_/view?usp=drive_link

- Program repository: https://github.com/emb9544/physical-ai-team
- kDB repository (the `kdb/` git submodule): https://github.com/emb9544/physical-ai-team-kdb


* passes `okf-validate` and `okf-ground` with 0 errors and 0 warnings.

## Submission 1
- Lake snapshot: **190**
- Export: a manifest with the sha256 of each of its 61 files, and the 60 media files. 
- Final counts at snapshot 190: papers 30, models 69, datasets 24,
  trained_on 46, results 14, analyses 0, computations 0, contested 0;
  media 60.

## Submission 2 (LIBERO-Plus)

Findings report: [findings-report.md](findings-report.md).

- Lake snapshot: **203** (from 190)
- Final counts at snapshot 203: papers 31, models 67, datasets 25,
  trained_on 47, results 13, analyses 0, computations 0, contested 1; media 63.

**How the lake changed, in order.**

1. **One `kdb ingest` of LIBERO-Plus** (snapshot 197): the paper, its model
   OpenVLA-OFT_m+PT (Table 2 "Ours (+PT)") and its generalized training dataset
   with the trained_on link, the one result stated in a sentence (79.6 overall
   on LIBERO-Plus), and new evidence on OpenVLA and OpenVLA-OFT.
2. **Corrections to Submission 1** (snapshot 200), found while reading the
   paper, as logged actions (`scripts/sub2_corrections.py corrections`):
   DeleteObjects on two real-robot results mislabelled as LIBERO/SIMPLER
   (Dita 63.8, SpatialVLA 72.7) and on three generic category rows extracted as
   models (`vla`, `vlas`, `vla-models`); UpsertObjects setting NORA 87.9's task
   to manipulation (it is the four-suite average). The facts cache and
   `DROP_FACTS`/`RESULT_FIXES` in `kdbagent/ingest.py` carry the same
   corrections, so a rebuild does not bring the rows back.
3. **A second `kdb ingest`, of the OpenVLA-OFT paper 2502.19645** (snapshot
   202), not of LIBERO-Plus: it adds one reviewed evidence entry
   (`scripts/manual_evidence.json`, p23, FiLM and language following) and its
   highlight, so a contested row can point at it. LIBERO-Plus itself was
   ingested once.
4. **One contested row** (snapshot 203,
   `scripts/sub2_corrections.py contested`): the OpenVLA-OFT p23 claim,
   disputed by LIBERO-Plus p5 (success unchanged without valid language) and p6
   (near zero with replaced targets), all on `models/openvla-oft`.

**No numeric contest.** Every number LIBERO-Plus reports under the original
LIBERO conditions agrees with the lake. Its perturbed scores are different
conditions, so they are not recorded as contested.
