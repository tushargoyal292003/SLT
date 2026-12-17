# Conference paper: who does what

Updated 2026-12-15. The E-numbers are used in commits, asks and replies. Numbers marked *projected* are calculated from stored runs and not measured.

**Atisri:** translator, training, scoring, token lists, second-dataset models.
**Tushar:** pipeline code, engines, board timing and energy, pose extraction.

## What the paper has to show

- **A.** Recorded clips and live input rank the optimizations differently.
- **B.** On a board with dynamic clocks, the schedule changes the clock, so stage costs don't add up.
- **C.** Real time at 15 W in both modes, with settings chosen on OpenASL and tested unchanged on How2Sign.

## Must have

| Task | Atisri | Tushar | Needs |
|---|---|---|---|
| **E11** Narrower beam on short sentences | Score the fine-tuned model at beam 1, 2 and 4 on dev and test. Pick the length threshold on dev. **Done `5352d57`: 3 s, beam 1 below it, −0.02 [−0.10, +0.08] on test** | Add the option to `unisign/e2e_translate.py`. Time it recorded and live | Nothing |
| **E18** Token list not built from the test dataset | Build the lists, measure coverage, score BLEU-4 for each. **Done `3965a46`: all-ASCII list, 22.73 vs 22.69** | Time one board run per list | Nothing |
| **E2** Strong baseline, one stage removed at a time | Build the checkpoint for `final_noS1`: full vocabulary plus the seed 42 pose weights. **Done `cbfc5b0` (file on Drive pending)** | Add and run the five rows below | `final_noS1` needs the checkpoint |
| **E12** Which stages matter live | - | Add and run the four rows below | Nothing |
| **E3** Clocks, without root | - | Log GPU and CPU clocks per stage. Sweep idle gaps of 0 to 20 ms between pose inferences | Nothing |
| **E4** Time all 931 clips | Clip-level intervals and the analysis script | Run each clip once in random order: baseline, final, final live | Frozen settings |
| **E5** How2Sign, no retuning | Reproduce the authors' score on their keypoints. Score our rows | Extract our keypoints for the test split. Time 100 clips | Frozen settings |
| **Paper fixes** | Fine-tuning and accuracy text, translator text | Latency, clock, input and hardware text | See below |

### Rows for E2

| Row | Configuration |
|---|---|
| `base_sched` | Baseline + `--cap-before-pose --prefetch 2` |
| `base_sched_paced` | Same, with `--paced-capture` |
| `final_noS1` | Final with the full vocabulary |
| `final_noS3` | Final without `--keep-fps 24` |
| `final_noS4` | Final with the un-adapted pruned checkpoint |

### Rows for E12

| Row | Configuration |
|---|---|
| `baseline_paced` | Baseline, live |
| `lf_s1_paced` | Pruned translator only, source rate, live |
| `final_paced_causal` | Final live without `--cap-before-pose`, which needs the clip's length in advance |
| `final_paced_nopf` | Final live without `--prefetch` |

## Only if needed

| Task | Atisri | Tushar | When |
|---|---|---|---|
| **E1** TensorRT decoder with beam 4 | Export the 26,025-token and full-vocabulary models. Port the beam search from `task3_mt5_onnx/05_beam_onnx.py` into `unisign/trt_decode.py` | Build the engines, check memory, time it | E11 measures above 1.00x, or the full vocabulary has to meet the target |
| **E15** Decoder profile | Read the profile and write it up | Run `torch.profiler` on about ten sentences on the board | With E1 |

## Should have

| Task | Atisri | Tushar |
|---|---|---|
| **E6** Why fine-tuning helps | Score the source-rate control on test (**done `9a911a8`: +0.97 [+0.17, +1.51]**). Fine-tune the unpruned model with the same recipe | - |
| **E7** More accuracy metrics | BLEU-1 to 3, BLEURT, and a test with the hand keypoints masked. **BLEU-1 to 3 and masked done `9a911a8`; BLEURT open** | - |
| **E14** Input path | - | Time serial and prefetch with frames already in memory, and with normalization inside the engine |
| **E19** CSL-Daily, translator only | Chinese token list, accuracy on the authors' keypoints | Time the translator from stored keypoints. Request the video |

## If there is time

| Task | Owner |
|---|---|
| **E8** Real camera with a person detector and end-of-signing detection | Tushar |
| **E9** Second device or power mode | Atisri: phone. Tushar: 7 W and 25 W modes, which need root |
| **E10** Larger pose model, already measured (RESULTS.md, L35) | Tushar |
| **E13** Back-to-back sentences | Tushar |
| **E16** Pose batching check with `trtexec` | Tushar |
| **E17** Pose on the board, translator on a laptop | Both |
| **E20** WLASL isolated signs | Atisri: model. Tushar: timing |

## Paper fixes

**Atisri**
- Report the three-seed mean for fine-tuning: +0.59 [-0.03, +1.22] BLEU-4 over the baseline, +0.89 [+0.34, +1.42] over pruning plus 24 fps.
- Drop the 24 fps and vocabulary explanation for the gain, or back it with E6.
- Mention the TensorRT decoder that was already tried (RESULTS.md, L8.2).
- RTMW-l-m is the default extractor in Uni-Sign's demo, not a confirmed match to their training data.
- Back the host-loop and roofline statements with E15, or soften them.
- Say which split each setting was chosen on.

**Tushar**
- Replace session ranges with clip-level intervals (E4).
- Say the input is OpenASL's annotated box, with no person detector running.
- Give the real reasons for the 45 missing clips: 43 dead links and 2 exclusions.
- Report the live row without `--cap-before-pose` (E12).
- Remove "passively cooled". The fan ran in every run.
- Say the JPEG decode comes from the test harness (E14).
- Report the CPU clock next to the GPU clock (E3).

**Both:** read the related work on live translation and Jetson clock control, then rewrite around A, B and C.

## Order

1. **Now, in parallel.** Atisri: E11 scoring, E18, the `final_noS1` checkpoint, then E6 and E7. Tushar: the code and rows for E11, E2, E12 and E3.
2. **First board sessions.** Tushar: E2, E11, E12, then E3 and E14.
3. **Decide on E1** from the E11 timing.
4. **Freeze the settings.** Write them in this file and change nothing afterward.
5. **E4**, then **E5**, the E18 timing and E19.
6. **Rewrite.**

## Rules

- **Hardware numbers come from a real board run.** Every row in one table comes from the same board, with the baseline repeated in the same session.
- **Settings are chosen on dev, never on test.**
- **Freeze before How2Sign.** Otherwise it stops being a held-out test.
- **This repo is public.** No frames or photos of signers, no passwords, no large weights.

## How we use this repo

- Requests go in `asks/` as `ASK-<name>-<date>.md`. Answer in `asks/REPLY-<name>-<date>.md`.
- Pull before you start, and commit results under `results/conf/<task>/`.
- When a task is finished, mark it here with the commit that has the result.
