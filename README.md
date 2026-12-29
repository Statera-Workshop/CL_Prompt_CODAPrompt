# CL_Prompt_CODAPrompt

**PAI-SG Phase 11 `CODA-Prompt` - first-pass (S) check passed: it runs and does better than a simple reference on simple data**

Part of the Physical AI Spider Grid (PAI-SG) of the Statera Working Group. **S level**: one fixed setting, no tuning, judged on seed 777, small controlled data. It is not a benchmark and not evidence for a robot, a Jetson or a driving stack.

## Status

| item | function (Taxonomy) | learning paradigm | evidence_level | S verdict (seed 777) | value (seed 777) | seeds passed |
|---|---|---|---|---|---|---|
| CODA-Prompt | no function code (learning algorithm); trained model: `perception.observed_attribute` | supervised (continual) on a frozen public ViT-B/16 | adapted, S budget | pass | 0.532 | 5 / 5 |

## Method

Attention-weighted prompt components (10 new per task) as key/value prefixes, orthogonality loss. Frozen backbone: timm `vit_base_patch16_224.augreg_in21k` (not redistributed). Reference: a linear head trained task by task on the same frozen features; minimum = reference + 0.01. A linear head with the same masked loss is reported as `ref_seq_linear_masked`.

This is a **light re-implementation of the core idea** written for this check (small network, short schedule), not the authors' code and not a reproduction of the paper's numbers.

Paper: Smith et al., CODA-Prompt: Continual decomposed attention-based prompting for rehearsal-free continual learning, CVPR 2023

## Results

Data: FashionLetters36 object crops (36 classes, 14,400 train / 3,600 test), 6 tasks of 6 classes, class order = seed permutation.

Value: final average accuracy over the 6 tasks, all 36 classes compete (class-incremental).

| seed | run | value | reference | minimum | loss first 10 % -> last 10 % | S verdict |
|---|---|---|---|---|---|---|
| 777 | `cl_codaprompt_v2` | 0.532 | 0.182 | 0.192 | 0.846 -> 0.170 | pass |
| 778 | `cl_codaprompt_v2_s778` | 0.543 | 0.161 | 0.171 | 0.865 -> 0.176 | pass |
| 779 | `cl_codaprompt_v2_s779` | 0.545 | 0.161 | 0.171 | 0.892 -> 0.161 | pass |
| 780 | `cl_codaprompt_v2_s780` | 0.583 | 0.156 | 0.166 | 0.949 -> 0.179 | pass |
| 781 | `cl_codaprompt_v2_s781` | 0.566 | 0.165 | 0.175 | 0.962 -> 0.196 | pass |

All 5 finished seeds: mean 0.554, range 0.532 - 0.583 (failed runs included).

![training loss](curve.png)

<details><summary>Details of the seed-777 run</summary>

| key | value |
|---|---|
| vit | vit_base_patch16_224.augreg_in21k |
| timm | 1.0.32 |
| ref_seq_linear | 0.1818 |
| ref_seq_linear_masked | 0.3844 |
| til | [0.9247, 0.9665, 0.9583, 0.9659, 0.9582, 0.9789] |
| cil | [0.2993, 0.4338, 0.4653, 0.625, 0.6171, 0.7512] |
| prox | 0 |
| scenario | CIL |
| ref_sequential | 0.1818 |
| epochs | 2 |
| train_min | 2.3 |
| peak_vram_gb | 2.09 |

</details>

S rule: completed; mean training loss of the last 10 % of the steps <= 0.8 x the first 10 %; value >= minimum. All limits were fixed before the runs. For the task sequence the loss curve is averaged over the 6 tasks position by position, because every new task starts with a high loss.

## Weights

Release v1.0: `cl_codaprompt_v2_model.pth` (7.9 MB), SHA-256 `3f68c3e4ee2bcd5170fe9232b0a667c09dc5768535b7bcc299b2510d09fe3b13`.

## Reproduce

```bash
export P2_ROOT=$PWD/work && mkdir -p $P2_ROOT/datasets   # put the data named above in $P2_ROOT/datasets
cd code
P2_SEED=777 python p11_cl.py --model codaprompt --name cl_codaprompt_v2
python s_table.py
```

Environment: RTX 4070 Laptop 8 GB, Ubuntu, PyTorch 2.5.1 + CUDA 12.4. Code license: MIT.
