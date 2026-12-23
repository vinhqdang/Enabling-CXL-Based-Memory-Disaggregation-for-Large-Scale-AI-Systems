# Submission status

Manuscript: "Streaming LLM Weights from CXL Memory: Regimes, Placement and Pipeline-Aware Pinning"
(first submitted as "CAMP: Content-Aware Memory Prefetching for High-Performance CXL-Based Inference").

| Date | Venue | Outcome |
|------|-------|---------|
| 2026-01-26 | Array (Elsevier), ARRAY-D-26-00328 | Submitted as "CAMP: Content-Aware Memory Prefetching for High-Performance CXL-Based Inference"; revised once (R1); rejected 2026-08-23. |
| 2026-08-25 | Journal of Systems Architecture (Elsevier), JSA-D-26-01708 | Rejected (decision 2026-10). Two reviewers; the points were addressed by rebuilding the study, not by a rebuttal. |
| 2026-10-06 | Journal of Parallel and Distributed Computing (Elsevier) | Submitted as a new manuscript (title: "Streaming LLM Weights from CXL Memory: Regimes, Placement and Pipeline-Aware Pinning"). Classifications chosen: Heterogeneous Computing System, Resource Allocation, Scheduling In Computing, Optimization, Scalability. Package: `submission/`. Backup venue if rejected: Microprocessors and Microsystems. |
| 2026-10-21 | JPDC, JPDC-D-26-01936 | Rejected without review (Associate Editor in Chief). Reason: results premature; the work is about CXL but no CXL was used. Editor encourages improving the evaluation to represent the actual setup and resubmitting. |
| 2026-10-21 | Venue choice | Array is excluded: it already rejected an earlier version (ARRAY-D-26-00328R1) although Elsevier's transfer list offers it. Remaining transfer options: Machine Learning with Applications (scope is ML applications, weak fit). Backup: Microprocessors and Microsystems. Not yet submitted anywhere. |
| 2026-10-22 | Microprocessors and Microsystems | Package prepared with three authors (Dang, Le, Dinh), then dropped by the authors: scope is embedded hardware, high desk-rejection risk. Not submitted. |
| 2026-10-22 | Simulation Modelling Practice and Theory | Considered, not used. |
| 2026-10-22 | Performance Evaluation (Elsevier) | Chosen by the authors (scope: modelling, sizing, simulation, AI-based services). Related-work paragraph added citing Sun et al., Performance Evaluation 170 (2025) 102527. Cover letter and README updated. Submitted by the authors (Dang, Le, Dinh) as a new manuscript; title "Streaming LLM Weights from CXL Memory: A Simulation Study of Regimes, Placement and Pipeline-Aware Pinning". Awaiting editorial decision. Package: `submission/`. |
| 2026-10-24 | PEVA-D-26-00536 (Performance Evaluation) | Returned without review (EiC Michela Meo): fit marginal, the journal expects a more formalized performance analysis; transfer to Parallel Computing offered (accept by 2027-03-03). Transfer accepted by the authors on 2026-10-24. |
| 2026-10-24 | Parallel Computing (Elsevier, via transfer from PEVA-D-26-00536) | Transferred and submitted by the authors (Dang, Le, Dinh) with the same title; cover letter in `submission/` addressed to Parallel Computing. Rejected (reported by the authors 2026-11-08). |
| 2026-11-08 | Decision | After five rejections (Array, JSA, JPDC, PEVA, Parallel Computing) the authors decided to rebuild the paper from scratch rather than revise this version again. |

## What changed after the JSA reviews

* The simulator was rebuilt (`camp_sim/`): host-mediated CXL path with explicit initiator,
  bandwidth bound, per-copy and synchronisation costs and a staged variant; roofline compute
  model for prefill, decode and mixed batches; measurement noise; real model configurations from
  7B to 405B parameters.
* The link and overlap logic was checked on a real GPU (`results/hw/`, `validation/hw_validate.py`); the check is mixed and reported as such.
* The pinning algorithm was reformulated and its relation to the 0-1 knapsack stated exactly;
  baselines were strengthened (equal budget, tuned lookahead, tuned FlexGen-style split) and an attribution study and exhaustive-optimum comparison added. The stronger baselines removed the claim of a large gain over FlexGen-style placement on dense models; the paper now reports this.
* The compute-time estimate is obtained at runtime and its sensitivity is quantified.
* Related work was cut to the directly relevant material.
* After the JPDC desk rejection the manuscript was reframed as a simulation study and extended with a pool-sizing rule for several GPUs per expander (E12) and a consistency check against ITME's published weight-streaming result (E13).

## Version 3 (rebuilt from scratch)

| Date | Venue | Outcome |
|------|-------|---------|
| 2026-11-09 | Future Generation Computer Systems (Elsevier) | New manuscript "Where Should Resident Layers Go? Optimal Placement for Weight Streaming in Offloaded LLM Inference" (Dang, Le, Dinh): max-plus model with proofs plus 605 measured configurations on a Tesla T4. Package in `submission_fgcs/`. Submitted by the authors on 2026-11-09 (anonymised manuscript, 14 pages double column, single-file LaTeX source with 12 PNG figures, separate title page). Awaiting editorial decision. |
| 2026-11-14 | FGCS-D-26-06197 (Future Generation Computer Systems) | Rejected without review (EiC Michela Taufer): outside the scope of the journal; no reconsideration. |
| 2026-11-14 | IEEE Access | Package prepared (ieeeaccess template, 3 authors, not anonymised; corresponding author Minh Ngoc Dinh) in `submission_ieee/` (build: `python3 paper/make_ieee.py`). |
| 2026-12 | Access-2026-59576 (IEEE Access) | Rejected with encouragement to resubmit (AE Hongli Dong; one resubmission allowed). Revision with a complete LLM, a second GPU (RTX 5000 Ada), repeated sessions and a response to all comments in `submission_ieee_r1/`. |
| 2026-12-23 | IEEE Access (resubmission of Access-2026-59576) | Resubmitted by the authors (Dang, Le, Dinh; corresponding author Minh Ngoc Dinh), title "Where Should Resident Layers Go? Optimal Placement for Weight Streaming in Offloaded Large Language Model Inference", 21 pages. The final package also adds three T4 sessions (648 runs) that compare whole-layer placement with a split of every layer. Package: `submission_ieee_r1/` at commit `5d861ce`. New manuscript number not yet recorded. This was the only resubmission allowed. Awaiting editorial decision. |
