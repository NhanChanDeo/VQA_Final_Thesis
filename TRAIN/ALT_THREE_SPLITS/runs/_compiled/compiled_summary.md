# CrossVQA Compiled Training & Evaluation Results

## 1. Completed Runs

| Model | Namespace | Split | Exp | Pct | Seed | DocVQA ANLS | DocVQA VQA-Acc | TextVQA ANLS | TextVQA VQA-Acc | Harmonic Mean | TG (TextVQA vs B1) | FR (DocVQA vs B2) | Runtime (hr) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| smolvlm_500m | default | test | Z0 | 100% | 42 | - | - | - | - | - | - | - | - |
| smolvlm_500m | ebs64_v2 | test | B1 | 1% | 42 | - | - | - | - | - | - | - | 0.00 |
| smolvlm_500m | ebs64_v2 | test | B4 | 1% | 42 | - | - | - | - | - | - | - | 0.00 |
| smolvlm_500m | ebs64_v2 | test | B1 | 5% | 42 | - | - | - | - | - | - | - | 0.00 |
| smolvlm_500m | ebs64_v2 | test | B4 | 5% | 42 | - | - | - | - | - | - | - | 0.00 |
| smolvlm_500m | ebs64_v2 | test | B1 | 10% | 42 | - | - | - | - | - | - | - | 0.00 |
| smolvlm_500m | ebs64_v2 | test | B4 | 10% | 42 | - | - | - | - | - | - | - | 0.00 |
| smolvlm_500m | ebs64_v2 | test | B1 | 25% | 42 | - | - | - | - | - | - | - | 0.00 |
| smolvlm_500m | ebs64_v2 | test | B4 | 25% | 42 | - | - | - | - | - | - | - | 5.42 |
| smolvlm_500m | ebs64_v2 | test | B1 | 100% | 42 | - | - | - | - | - | - | - | 18.39 |
| smolvlm_500m | ebs64_v2 | test | B2 | 100% | 42 | - | - | - | - | - | - | - | 4.08 |
| smolvlm_500m | ebs64_v2 | test | B3 | 100% | 42 | - | - | - | - | - | - | - | 21.85 |
| smolvlm_500m | ebs64_v2 | test | B4 | 100% | 42 | - | - | - | - | - | - | - | 10.54 |
| smolvlm_500m | ebs64_v2 | test | B5 | 100% | 42 | - | - | - | - | - | - | - | 13.42 |
| smolvlm_500m | ebs64_v2 | test | B6 | 100% | 42 | - | - | - | - | - | - | - | 0.60 |
| smolvlm_500m | ebs64_v2 | test | B6_soft | 100% | 42 | - | - | - | - | - | - | - | - |
| smolvlm_500m | ebs64_v2 | test | M1 | 100% | 42 | - | - | - | - | - | - | - | 9.87 |
| smolvlm_500m | ebs64_v2 | test | M1_hard | 100% | 42 | - | - | - | - | - | - | - | - |
| smolvlm_500m | ebs64_v2_b3_2ep | test | B3_2ep | 100% | 42 | - | - | - | - | - | - | - | 0.79 |
| smolvlm_500m | default | validation | Z0 | 100% | 42 | 0.0068 | 0.0016 | 0.3055 | 0.2370 | 0.0132 | - | - | - |
| smolvlm_500m | ebs64_v2 | validation | B1 | 1% | 42 | 0.0126 | 0.0019 | 0.5987 | 0.4465 | 0.0245 | -0.0919 | 0.6459 | 0.00 |
| smolvlm_500m | ebs64_v2 | validation | B4 | 1% | 42 | 0.5870 | 0.1800 | 0.5913 | 0.4407 | 0.5034 | -0.0978 | 0.0715 | 0.00 |
| smolvlm_500m | ebs64_v2 | validation | B1 | 5% | 42 | 0.1156 | 0.0327 | 0.6346 | 0.4781 | 0.1861 | -0.0603 | 0.5429 | 0.00 |
| smolvlm_500m | ebs64_v2 | validation | B4 | 5% | 42 | 0.5709 | 0.1741 | 0.6394 | 0.4794 | 0.5211 | -0.0591 | 0.0876 | 0.00 |
| smolvlm_500m | ebs64_v2 | validation | B1 | 10% | 42 | 0.2521 | 0.0746 | 0.6582 | 0.5075 | 0.3369 | -0.0310 | 0.4064 | 0.00 |
| smolvlm_500m | ebs64_v2 | validation | B4 | 10% | 42 | 0.5911 | 0.1763 | 0.6540 | 0.5037 | 0.5439 | -0.0347 | 0.0674 | 0.00 |
| smolvlm_500m | ebs64_v2 | validation | B1 | 25% | 42 | 0.4352 | 0.1246 | 0.6797 | 0.5256 | 0.4762 | -0.0128 | 0.2233 | 0.00 |
| smolvlm_500m | ebs64_v2 | validation | B4 | 25% | 42 | 0.5447 | 0.1739 | 0.6669 | 0.5077 | 0.5256 | -0.0307 | 0.1138 | 5.42 |
| smolvlm_500m | ebs64_v2 | validation | B1 | 100% | 42 | 0.4419 | 0.1331 | 0.7024 | 0.5384 | 0.4854 | 0.0000 | 0.2166 | 18.39 |
| smolvlm_500m | ebs64_v2 | validation | B2 | 100% | 42 | 0.6585 | 0.2263 | 0.5459 | 0.3844 | 0.4854 | -0.1540 | 0.0000 | 4.08 |
| smolvlm_500m | ebs64_v2 | validation | B3 | 100% | 42 | 0.6187 | 0.2060 | 0.6894 | 0.5309 | 0.5715 | -0.0075 | 0.0398 | 21.85 |
| smolvlm_500m | ebs64_v2 | validation | B4 | 100% | 42 | 0.5726 | 0.1869 | 0.7387 | 0.5854 | 0.5789 | 0.0470 | 0.0859 | 10.54 |
| smolvlm_500m | ebs64_v2 | validation | B5 | 100% | 42 | 0.7110 | 0.2539 | 0.6465 | 0.4786 | 0.5721 | -0.0598 | -0.0525 | 13.42 |
| smolvlm_500m | ebs64_v2 | validation | B6 | 100% | 42 | 0.6400 | 0.2195 | 0.6838 | 0.5256 | 0.5772 | -0.0128 | 0.0185 | 0.60 |
| smolvlm_500m | ebs64_v2 | validation | M1 | 100% | 42 | 0.6643 | 0.2340 | 0.7135 | 0.5550 | 0.6048 | 0.0166 | -0.0059 | 9.87 |
| smolvlm_500m | ebs64_v2_b3_2ep | validation | B3_2ep | 100% | 42 | 0.7134 | 0.2578 | 0.7385 | 0.5808 | 0.6403 | - | - | 0.79 |

## 2. Domain Gap Diagnostics (Phase A8/A9)

| Model | n_doc | n_scene | RKHS MMD | Proxy A-Distance | Classifier Acc |
|---|---|---|---|---|---|
| smolvlm_500m | 794 | 794 | 0.9168 | 1.9824 | 0.9956 |
