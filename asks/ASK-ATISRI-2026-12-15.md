# Ask for Atisri's laptop, 2026-12-15

From Tushar. The full split is in [TASKS.md](../TASKS.md). Nothing here needs the board, and items 1 to 3 unblock my board sessions.

Reply in `asks/REPLY-ATISRI-<date>.md`, and put results in `results/conf/`.

## 0. Switch to this repo

This repo has the full history of `SLTedge`, up to your "mobile results" commit (`88238fd`). In your existing checkout, which keeps your weights and keypoints in place:

```bash
git remote rename origin sltedge
git remote add origin https://github.com/tushargoyal292003/SLT.git
git fetch origin && git checkout main && git merge --ff-only origin/main
git branch -u origin/main
```

If the merge refuses, you have local commits that were never pushed. Tell me before forcing anything.

## 1. Tell me what you still have

Say yes or no for each, with the machine it is on:

- `weights/openasl_pose_only_slt.pth` and `weights/mt5-base/` (full model)
- `weights/openasl_pose_only_slt_pruned_traindev.pth` and `weights/mt5-base-openasl-pruned-26025/`
- `weights/block6/fps24_s42_adapted_full.pth`
- `results/pkl_split_rtmw_fp16/` (931 test clips)
- `results/pkl_dev_rtmw_fp16/` (918 dev clips)
- The authors' OpenASL keypoints, for dev and train
- On `jetson-lpcv-04`: your checkout, container, weights, the pose engine, and the frames for the 100 timing clips

Also tell me whether you can still log in to `lpcv-04`. The report's rows were timed there, so I need to know which board to use for the new ones.

## 2. E11: score the fine-tuned model at beam 1, 2 and 4

**Why:** every recorded miss is a clip under 2 s. On the stored predictions without fine-tuning, greedy decoding under 2 s and beam 4 above it costs 0.03 BLEU-4 [-0.06, -0.00]. The P99 RTF should drop from 1.16x to about 0.99x (*projected*). We need the same check on the model we ship.

**Test split.** Run on CUDA (board or Colab), batch 1, FP32:

```bash
for b in 4 2 1; do
  python3 -m unisign.eval_openasl \
    --ckpt weights/block6/fps24_s42_adapted_full.pth --mt5 weights/mt5-base-openasl-pruned-26025 \
    --poses results/pkl_split_rtmw_fp16 --labels data/openasl_labels/labels.test \
    --manifest results/pkl_split_rtmw_fp16.manifest --expect-n 931 \
    --fps 24 --num-beams $b --max-new-tokens 64 --max-length 256 --batch-size 1 \
    --device cuda --dtype fp32 --out results/conf/e11/eval_test_ft42_b$b.json
done
```

**Check first:** beam 4 must match the predictions in `results/fr/acc/eval_n931_ft42_f24.json`. If it doesn't, report how many sentences differ before going on.

**Dev split.** Same three beams on `results/pkl_dev_rtmw_fp16`, with `labels.dev`. Use `results/pkl_dev_rtmw_fp16_minus_nan_scores.manifest` and `--expect-n 917` if your copy still has the clip with NaN scores removed; otherwise `results/pkl_dev_rtmw_fp16.manifest` and 918.

**Then, on dev only,** try thresholds of 1, 1.5, 2, 2.5 and 3 s: beam 1 (and beam 2) below the threshold, beam 4 above it. Clip lengths are in each clip's `meta.json`. Pick one threshold, then report its test score once, with a paired interval against beam 4.

## 3. The checkpoint for `final_noS1`

I need the final model with the full vocabulary: the seed 42 pose weights from `weights/block6/fps24_s42/last.pt` placed into `weights/openasl_pose_only_slt.pth`. mT5 was frozen, so no training is needed.

`unisign/rebuild_adapted.py` refuses any base except the pruned one, on purpose. Add an explicit flag for this case instead of removing the check.

**Send:** the file through Drive, its sha256, and the BLEU-4 on the 931 test clips at 24 fps, beam 4.

## 4. E18: a token list that isn't built from OpenASL

**Why:** our list is OpenASL's own train+dev text, so it looks tuned to the benchmark. It misses 55 of 20,883 test tokens, in 46 of 976 test sentences.

**Do:**
1. Get `labels.train` and `labels.test` for How2Sign from `data/How2Sign/` in Uni-Sign's GitHub repo.
2. Report how many How2Sign test tokens the OpenASL list misses, and how many OpenASL test tokens a How2Sign list misses. `unisign/vocab_census.py` already builds these lists.
3. Build three lists: How2Sign text only (for OpenASL), every ASCII piece in mT5 (about 116,000), and the How2Sign list plus a general English text of your choice.
4. Add every single-character piece to each list. 16 of the 160 ASCII ones are missing today.
5. Score BLEU-4 for each list on the 931 test clips. `load_model(keep_ids=...)` in `unisign/model.py` accepts any list when it starts from the full checkpoint, but `unisign/eval_openasl.py` has no option for it yet, so add one. Use the `final_noS1` checkpoint from item 3 as the starting point.

**Send:** the list files, a table of size against missed tokens and BLEU-4, and the list you would ship.

## 5. After that: E6 and E7

- **E6:** score `weights/block6/ctrl_src_s42` on the 931 test clips at source rate. It has only a dev score today (23.28).
- **E7:** add BLEU-1 to 3 and BLEURT to the stored predictions. Then re-score with both hands' keypoints masked.

## What I am doing meanwhile

- The short-sentence beam option, clock logging, and the new E2 and E12 rows
- Asking the professor about keeping the board
- Getting access to How2Sign and CSL-Daily

Reply with item 1 first. It takes a few minutes and decides which board I use.
