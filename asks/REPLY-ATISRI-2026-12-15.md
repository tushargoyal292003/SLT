# Reply from Atisri, 2026-12-15

Answers [ASK-ATISRI-2026-12-15](ASK-ATISRI-2026-12-15.md). Item 1 first, as asked. The other items follow as they finish.

## 0. Switch to this repo

Done. My old `SLTedge` checkout is at `88238fd` with nothing unpushed. I cloned this repo next to it and linked the weights and keypoints in, so nothing was moved or forced.

## 1. What I still have

All on my Mac (M4 Pro laptop, no CUDA). The two archive hashes match the `.sha256` files in the repo.

| Item | Have it? | Notes |
|---|---|---|
| `weights/openasl_pose_only_slt.pth` + `weights/mt5-base/` | **Yes** | 1.1 GB + 2.2 GB |
| `weights/openasl_pose_only_slt_pruned_traindev.pth` + `weights/mt5-base-openasl-pruned-26025/` | **Yes** | |
| `weights/block6/fps24_s42_adapted_full.pth` | **Yes** | s43 and s44 too, and all three `last.pt` (sha256 match `SHA256SUMS`) |
| `results/pkl_split_rtmw_fp16/` (931 test) | **Yes** | tar sha256 `dd40ba3c…f0be` matches; 931 pkls |
| `results/pkl_dev_rtmw_fp16/` (918 dev) | **Yes** | tar sha256 `a9b480b5…0ac2` matches; 918 pkls. My copy still **includes** the NaN-score clip `rlUUw27_6kM-00:17:09.233-00:17:15.433`, so I use the 918 manifest |
| Authors' OpenASL keypoints, dev | **Yes** | `data/openasl_dev_pose/`, 967 clips |
| Authors' OpenASL keypoints, test | **Yes** | `data/openasl_test_pose/`, 976 clips |
| Authors' OpenASL keypoints, train | **No** | Only the 300-clip smoke set (`data/openasl_train_pose_smoke/`). The full train set is not on this laptop |
| `jetson-lpcv-04`: checkout, container, weights, pose engine, 100 timing-clip frames | **Not checked yet** | See below |

**`lpcv-04` login: not checked yet.** `jetson-lpcv-04` doesn't resolve from my laptop off the campus network. I'll check when I'm on it and update this file.

**No CUDA here.** Until I have Colab or the board, I score on the Mac CPU at FP32, batch 1. The stored `eval_n931_ft42_f24.json` ran on the board with TF32 forced on (`TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1`), so a few sentences come out differently. On a 28-clip trial, 1 of 28 differed. I run all three beams on the same device, so the paired comparisons stay clean. Item 2 has the full count.

## 2. E11: beam 1, 2 and 4 on the fine-tuned model

All runs: Mac CPU, FP32, batch 1, 24 fps, `--max-new-tokens 64`, seed 42 fine-tuned model. Files are in `results/conf/e11/`.

**Check first: passed.** Beam 4 on CPU differs from `results/fr/acc/eval_n931_ft42_f24.json` (board, TF32) in **5 of 931** sentences: BLEU-4 22.69 → 22.69, delta −0.01 [−0.02, +0.00] (`check_b4_vs_stored.json`). Every beam below ran on the same CPU, so the pairs are clean.

**One beam for every clip:**

| Beam | Dev BLEU-4 (918) | Test BLEU-4 (931) | Test delta vs beam 4 [95% CI] |
|---|---|---|---|
| 4 | 23.48 | 22.69 | — |
| 2 | 22.61 | 22.15 | −0.54 [−1.04, −0.05] |
| 1 | 21.17 | 20.72 | −1.96 [−2.55, −1.42] |

**Threshold on dev** (`sweep_dev_b1.json`, `sweep_dev_b2.json`): narrow beam below the threshold, beam 4 at or above it. The rule, fixed before I saw these numbers (`unisign/hybrid_beam.py`): the largest threshold whose dev BLEU-4 is within 0.10 of all-beam-4.

| Threshold | Dev clips below | Beam 1 below: dev BLEU-4 (delta) | Beam 2 below: dev BLEU-4 (delta) |
|---|---|---|---|
| 1.0 s | 42 | 23.50 (+0.02) | 23.51 (+0.03) |
| 1.5 s | 104 | 23.47 (−0.00) | 23.48 (+0.01) |
| 2.0 s | 155 | 23.45 (−0.03) | 23.52 (+0.04) |
| 2.5 s | 212 | 23.47 (−0.01) | 23.58 (+0.10) |
| 3.0 s | 267 | 23.44 (−0.04) | 23.60 (+0.13) |

Every threshold passes for both beams, so the rule picks **3 s**. 3 s is the top of the grid you gave. A larger threshold might pass too, but I haven't tried one, because a new grid point picked after seeing these numbers would no longer be a pre-set rule. Tell me if you want the grid extended for a fresh dev run.

**Test, scored once at 3 s** (210 of 931 test clips are under 3 s):

| Rule | Test BLEU-4 | Sentences changed | Delta vs beam 4 [95% CI] |
|---|---|---|---|
| Beam 1 under 3 s, else beam 4 | **22.67** | 72 | **−0.02 [−0.10, +0.08]** |
| Beam 2 under 3 s, else beam 4 | 22.68 | 37 | −0.01 [−0.06, +0.05] |

So greedy decoding on clips under 3 s costs no measurable BLEU-4 on the shipped model. That matches your 0.03 estimate from the stored predictions. Beam 1 under 3 s is the setting I'd time on the board.

**Dev manifest:** my dev copy still has the NaN clip, so it's 918 clips with `results/pkl_dev_rtmw_fp16.manifest`. One dev clip decoded to an **empty** string at beam 4, which crashed ROUGE (`Hypothesis is empty`). `unisign/metrics.py` now scores an empty hypothesis as ROUGE-L 0, with no change when nothing is empty. BLEU was never affected.

## 3. `final_noS1` checkpoint

- **Flag:** `unisign/rebuild_adapted.py --onto-full-vocab`. The name check still refuses without it. With it, the script refuses a pruned base, or any `last.pt` holding mT5 tensors. The seed 42 run trained 343 tensors, none of them in mT5.
- **Command:**
  `python3 -m unisign.rebuild_adapted --onto-full-vocab --base weights/openasl_pose_only_slt.pth --mt5 weights/mt5-base --last weights/block6/fps24_s42/last.pt --out weights/block6/final_noS1_fps24_s42_full_vocab.pth`
- **Checked:** the 343 pose tensors are bit-identical to `fps24_s42_adapted_full.pth`, both stored as bf16 like the base. The other 284 tensors are bit-identical to `openasl_pose_only_slt.pth`. The vocabulary is the full 250,112.
- **File:** `final_noS1_fps24_s42_full_vocab.pth`, 1,947,137,087 bytes, sha256 `9cab7ca95195dd7531a2e9c041ac13bb96d0e83011f3187ba63cb4290084cc77`. Drive upload: pending, I'll add the link here.
- **Test BLEU-4, 931 clips, 24 fps, beam 4 (CPU):** **22.88** (ROUGE-L 42.83). The final pruned model scores 22.69 on the same CPU, so full vocabulary minus pruned is **+0.19 [−0.26, +0.56]**, not established (`results/conf/e2/ci_final_noS1_vs_final.json`). Predictions: `results/conf/e2/eval_test_final_noS1_b4.json`.

## 4. E18: token lists not built from OpenASL

Code: `unisign/vocab_lists.py` builds the lists and `coverage.json`. `unisign/eval_openasl.py --keep-ids` loads the full `final_noS1` checkpoint (item 3) and prunes it to a list. Everything is in `results/conf/e18/`. How2Sign labels come from Uni-Sign's `data/How2Sign/labels.{train,test}`, copied into `data/how2sign_labels/`. Their repo has no How2Sign dev split, so "How2Sign list" means How2Sign train. The general English text is the Brown corpus (57,340 sentences).

Every list also gets the 160 ASCII single-character pieces (with and without the leading `▁`); 16 of them were missing from the shipped list. I didn't add the other 20,551 single-character pieces, which are non-ASCII. The recipe reproduces the shipped 26,025-id list exactly, and your 55 of 20,883 tokens missed, in 46 of 976 sentences.

**Cross coverage** (lists before the single-character pieces are added):
- The OpenASL list misses **595 of 61,712** How2Sign test tokens, in 393 of 2,349 sentences.
- The How2Sign list misses **1,390 of 20,883** OpenASL test tokens, in 606 of 976 sentences.

**Results on the 931 OpenASL test clips** (24 fps, beam 4, CPU, `final_noS1` pruned to each list):

| List | Size | OpenASL test tokens missed (sentences) | How2Sign test tokens missed | BLEU-4 | Delta vs OpenASL list [95% CI] |
|---|---|---|---|---|---|
| Full vocabulary (`final_noS1`) | 250,112 | 0 | 0 | 22.88 | +0.19 [−0.26, +0.56] |
| OpenASL train+dev (shipped recipe) | 26,041 | 55 (46) | 595 | 22.69 | — |
| How2Sign train | 12,676 | 1,386 (606) | 563 | 16.14 | **−6.55 [−7.66, −5.53]** |
| How2Sign train + Brown | 28,185 | 470 (323) | 147 | 20.51 | **−2.17 [−2.96, −1.60]** |
| All ASCII pieces in mT5 | 116,037 | 54 (45) | 87 | **22.73** | +0.04 [−0.33, +0.36] |

The 116k all-ASCII list still misses 54 OpenASL test tokens, because those pieces aren't ASCII (curly quotes, accented letters).

**The list I'd ship: all ASCII pieces (116,037).** It's built from mT5's own vocabulary, with no dataset text, so the "tuned to the benchmark" objection goes away. It matches the OpenASL list on OpenASL test (+0.04 [−0.33, +0.36]), and it misses far fewer How2Sign test tokens (87 against 595), which matters for E5. Lists built from How2Sign text lose real BLEU on OpenASL (−6.55 alone, −2.17 with Brown), so a small list from another dataset is not a substitute.

**The cost is size, which needs your board timing.** The embedding and LM head grow 4.5x over 26,041 rows. At FP32, the two 768-wide matrices go from about 160 MB to about 713 MB, and the decoder softmax is 4.5x wider. If that misses the real-time target, the fallback is the OpenASL list, described honestly as built from train+dev.

Files: `keep_{openasl_traindev,h2s,h2s_brown,ascii_all}.json`, `coverage.json`, `eval_test_*.json` and `ci_*_vs_openasl.json`, all in `results/conf/e18/`.

## 5. E6 and E7

### E6: source-rate control on test

`weights/block6/ctrl_src_s42/last.pt`, rebuilt onto the pruned train+dev base with the standard `rebuild_adapted` path and scored on the 931 test clips at **source rate** (no `--fps`), beam 4, CPU. To pair it, I scored the un-adapted pruned model the same way.

| Model, source rate | Test BLEU-4 | ROUGE-L |
|---|---|---|
| Un-adapted (`openasl_pose_only_slt_pruned_traindev.pth`) | 21.67 | 41.83 |
| Fine-tuned at source rate (`ctrl_src_s42`) | **22.64** | 42.80 |
| Delta [95% CI] | **+0.97 [+0.17, +1.51]** | |

The 24 fps seed 42 model gained +0.96 over un-adapted at 24 fps (block 6 README, §L36). Fine-tuning at source rate gains the same, so **the gain comes from fine-tuning itself, not from 24 fps**. That settles the paper fix: drop the "24 fps and vocabulary" explanation. The control used the same pruned vocabulary, so this result says nothing about vocabulary. Files are in `results/conf/e6/`.

### E7: more metrics

**BLEU-1 to 4 on the 931 test clips** (24 fps unless marked, beam 4, CPU):

| Row | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | ROUGE-L |
|---|---|---|---|---|---|
| Final (seed 42, 24 fps, pruned) | 48.84 | 35.91 | 28.14 | 22.69 | 42.92 |
| Final, beam 1 under 3 s | 48.84 | 35.90 | 28.12 | 22.67 | — |
| `final_noS1` (full vocabulary) | 49.16 | 36.19 | 28.39 | 22.88 | 42.83 |
| Un-adapted, source rate | 48.11 | 34.81 | 27.01 | 21.67 | 41.83 |
| Fine-tuned at source rate (E6) | 49.20 | 36.01 | 28.11 | 22.64 | 42.80 |
| **Final, both hands masked** | 13.58 | 3.31 | 1.38 | **0.68** | 7.90 |

**Hands masked:** I zeroed the `left` and `right` part inputs (coordinates and confidence) on every frame, using the new `--mask-parts left right` in `eval_openasl.py`. That is what the model sees when the hands aren't detected. Body, including the wrists, and face are unchanged. BLEU-4 drops **−22.01 [−23.60, −20.53]**, and the outputs become fluent but unrelated sentences. The translator relies almost entirely on hand keypoints, which supports spending pose-model effort on hand accuracy. Files are in `results/conf/e7/`.

**BLEURT: not done.** It needs the BLEURT-20 checkpoint (about 2 GB) and a PyTorch port, and it would run slowly on this Mac's CPU. I can do it on Colab once I have GPU time, if you still want it.

## Still open from my side

- The Drive upload of `final_noS1` (item 3).
- The `lpcv-04` login check (item 1).
- BLEURT (E7).
