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
