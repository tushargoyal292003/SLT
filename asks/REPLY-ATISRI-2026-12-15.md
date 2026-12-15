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

## 2. E11: beam 1, 2 and 4 on the fine-tuned model (in progress)

All runs: Mac CPU, FP32, batch 1, 24 fps, `--max-new-tokens 64`, seed 42 fine-tuned model.

**Check first: passed.** Beam 4 on CPU differs from `results/fr/acc/eval_n931_ft42_f24.json` (board, TF32) in **5 of 931** sentences: BLEU-4 22.69 → 22.69, delta −0.01 [−0.02, +0.00]. The names are in `results/conf/e11/check_b4_vs_stored.json`. I treat that as a match and continue, with every beam run on the same CPU so the pairs stay clean.

Beams 2 and 1 on test, all three beams on dev, and the threshold sweep are still running. I'll add them here.

**Dev manifest:** my dev copy still has the NaN clip, so it's 918 clips with `results/pkl_dev_rtmw_fp16.manifest`. One dev clip decoded to an **empty** string at beam 4, which crashed ROUGE (`Hypothesis is empty`). `unisign/metrics.py` now scores an empty hypothesis as ROUGE-L 0, with no change when nothing is empty. BLEU was never affected.

**Threshold rule**, fixed before I saw any dev numbers (`unisign/hybrid_beam.py`): the largest threshold whose dev BLEU-4 is within 0.10 of all-beam-4. It's applied to test once, with a paired interval from `unisign/bootstrap_ci.py`.

## 3. `final_noS1` checkpoint

- **Flag:** `unisign/rebuild_adapted.py --onto-full-vocab`. The name check still refuses without it. With it, the script refuses a pruned base, or any `last.pt` holding mT5 tensors. The seed 42 run trained 343 tensors, none of them in mT5.
- **Command:**
  `python3 -m unisign.rebuild_adapted --onto-full-vocab --base weights/openasl_pose_only_slt.pth --mt5 weights/mt5-base --last weights/block6/fps24_s42/last.pt --out weights/block6/final_noS1_fps24_s42_full_vocab.pth`
- **Checked:** the 343 pose tensors are bit-identical to `fps24_s42_adapted_full.pth`, both stored as bf16 like the base. The other 284 tensors are bit-identical to `openasl_pose_only_slt.pth`. The vocabulary is the full 250,112.
- **File:** `final_noS1_fps24_s42_full_vocab.pth`, 1,947,137,087 bytes, sha256 `9cab7ca95195dd7531a2e9c041ac13bb96d0e83011f3187ba63cb4290084cc77`. Drive upload: pending, I'll add the link here.
- **Test BLEU-4, 931 clips, 24 fps, beam 4 (CPU):** **22.88** (ROUGE-L 42.83). The final pruned model scores 22.69 on the same CPU, so full vocabulary minus pruned is **+0.19 [−0.26, +0.56]**, not established (`results/conf/e2/ci_final_noS1_vs_final.json`). Predictions: `results/conf/e2/eval_test_final_noS1_b4.json`.
