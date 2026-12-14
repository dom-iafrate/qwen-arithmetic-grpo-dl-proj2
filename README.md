# Qwen Arithmetic Reasoning with SFT and GRPO

Deep Learning Project 2 — Fall 2026

This repository contains our PyTorch code for improving **Qwen2.5-0.5B-Instruct** on the course's arithmetic reasoning Kaggle competition using **Low-Rank Adaptation (LoRA)**, **Supervised Fine-Tuning (SFT)**, and **Group Relative Policy Optimization (GRPO)**. The requirement was to stay below **1 million trainable parameters** and use only the competition-provided training data.

The final reported Kaggle public score was **99.44%**, achieved using SFT followed by GRPO with **964,608 trainable parameters**. We use a single model with greedy decoding, without ensembling or test-time reranking.

## Results

| **Model** | **Best recorded validation accuracy** | **Kaggle public accuracy** | **Training** |
|---|---|---|---|
| Original GRPO baseline | 47.33% | 47.22% | 150 GRPO steps |
| Initial SFT + GRPO | 54.67% | 54.44% | 2 SFT epochs + 150 GRPO steps |
| Structured SFT | 99.00% | 99.44% | 60 SFT epochs |
| **Final SFT + GRPO** | Approximately 99% | **99.44%** | SFT warm start + GRPO |

These are **historical scores observed in our competition runs**, not outputs recreated in this repository. Kaggle scores cannot be recomputed locally because the competition's test labels are hidden. The public leaderboard evaluates only 30% of the test set, so the private score may differ. Rerunning training may produce somewhat different results. The training scripts print and enforce the one-million-parameter limit.

## Project structure

```text
qwen-arithmetic-grpo/
├── README.md
├── requirements.txt
├── .gitignore
├── src/
│   ├── baseline.py           # Original GRPO baseline and inference
│   ├── sft.py                # Structured supervised fine-tuning
│   ├── grpo.py               # GRPO initialized from SFT adapter
│   ├── reward.py             # Answer parsing and reward functions
│   ├── sft_aggressive.py     # Earlier SFT experiment
│   └── grpo_after_sft.py     # Earlier GRPO experiment
├── notebooks/
│   └── README.md             # Experiment notebooks and outputs
├── data/
│   ├── train.csv
│   ├── validation.csv
│   ├── test.csv
│   └── sample_submission.csv
├── checkpoints/
│   ├── README.md
│   ├── sft_adapter/
│   └── grpo_adapter/
├── submissions/
│   └── submission_grpo.csv
└── figures/
    └── README.md             # Training loss and reward plots
```

## Setup

This project was developed on NYU HPC using an NVIDIA A100 GPU, PyTorch, Hugging Face Transformers, PEFT, and TRL. A CUDA-capable GPU is required for training.

1. Clone or download the repository.
2. Create a Python environment with a compatible CUDA-enabled version of PyTorch.
3. Install the remaining dependencies using `pip install -r requirements.txt`.
4. Launch JupyterLab from the repository root and open the notebooks in `notebooks/`.
5. Run the training and evaluation scripts to reproduce the experiments.

On NYU HPC, make sure JupyterLab is using the correct Python kernel with PyTorch and the required Hugging Face libraries installed.

## Dataset setup

The dataset contains **1,800 training questions, 300 validation questions, and 600 test questions**, with equal numbers of easy, medium, and hard problems in each split.

The original competition dataset is available from the course's [Kaggle competition](https://www.kaggle.com/t/3afa028b4e6b494c874544786590cb1e).

The provided CSV files are organized as follows:

```text
data/
├── train.csv
├── validation.csv
├── test.csv
└── sample_submission.csv
```

Only the official training questions and answers were used during fine-tuning. Validation data was reserved for evaluation and checkpoint selection, and hidden test labels were not used during training.

## Models and methods

**V1 — Original GRPO baseline.** The professor-provided baseline used LoRA rank 8 on the query and value projection layers, with 540,672 trainable parameters. GRPO generated groups of candidate answers and assigned rewards based on whether the final answer was correct and properly formatted. This model achieved 47.22% public Kaggle accuracy.

**V2 — Initial SFT + GRPO.** We introduced a supervised fine-tuning warm start before running GRPO. SFT trained the model on the provided arithmetic questions and answers before reinforcement learning. This improved Kaggle accuracy to 54.44%, but the performance was still significantly below the strongest leaderboard submissions.

**V3 — Structured SFT + GRPO.** The final approach introduced structured arithmetic reasoning steps during SFT, including breaking multiplication into smaller operations. We trained for 60 epochs using LoRA rank 2 on the query, value, and MLP projection layers. This configuration contained 964,608 trainable parameters. The SFT model achieved 99% best recorded validation accuracy and 99.44% public Kaggle accuracy.

We then continued training the SFT adapter with GRPO. The final model maintained **99.44% Kaggle accuracy**, matching the SFT-only result.

All experiments used **Qwen2.5-0.5B-Instruct** as the pretrained base model. Its original weights remained frozen, and only the LoRA adapter parameters were updated.

### GRPO reward

The original GRPO reward function assigned:

- 1.0 for a correct final answer.
- 0.1 for an incorrectly answered but properly formatted response.
- 0.0 for an invalid response.

GRPO computes relative advantages within each sampled group and encourages higher-reward completions.

After structured SFT reached approximately 99% validation accuracy, GRPO provided relatively little additional improvement. One possible explanation is that most sampled answers were already correct, leaving limited variation in rewards within each group.

### Inference

The final model generates **one greedy completion per question**, with a maximum of 128 new tokens. The answer parser extracts the integer from a separate final line formatted as:

```text
FINAL: 156
```

No calculator, external language model, multiple inference samples, reranking, or ensemble is used to generate Kaggle test predictions.

## Checkpoints and reproducibility

The repository includes the final LoRA adapters in `checkpoints/sft_adapter/` and `checkpoints/grpo_adapter/`. Both are loaded on top of the original Qwen2.5-0.5B-Instruct model.

The final submission uses `checkpoints/grpo_adapter/`. The SFT checkpoint is also retained to reproduce the comparison between supervised fine-tuning and reinforcement learning.

To evaluate the final model on the validation set, run from the repository root:

```bash
python src/baseline.py predict \
    --adapter checkpoints/grpo_adapter \
    --data data/validation.csv \
    --output grpo_validation.csv
```

To generate a Kaggle submission:

```bash
python src/baseline.py predict \
    --adapter checkpoints/grpo_adapter \
    --data data/test.csv \
    --output submission_grpo.csv
```

The scripts use a fixed prompt template and answer parser for every problem. Validation results are reported overall and separately for easy, medium, and hard questions.

Training logs and figures are retained to document model performance. The successful SFT run selected its adapter using validation accuracy, so the saved checkpoint may not correspond to the final training epoch.

## Limitations

- The model was evaluated on a restricted set of arithmetic expressions, so its performance may not generalize to more complicated mathematical reasoning.
- Kaggle test labels are hidden, and only Kaggle can report competition test accuracy.
- The public leaderboard uses 30% of the hidden test set, so the private leaderboard score may differ.
- GRPO did not produce a measurable public-score improvement over the strongest structured SFT checkpoint.
- Repeated validation-based checkpoint selection may lead to optimistic estimates of generalization.
- The SFT procedure constructed intermediate arithmetic traces for the supplied training questions; this should be disclosed and its permissibility confirmed under the assignment's training-data rules.

## References

- Qwen Team, *Qwen2.5 Technical Report* (2024/2025).
- Edward J. Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models* (2021/2022).
- Zhihong Shao et al., *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models* (2024).
- Hugging Face Transformers, PEFT, and TRL documentation.
- NYU Deep Learning Project 2 assignment and starter code.

Claude was used to help develop the structured SFT and GRPO training scripts. ChatGPT was used for debugging, experiment organization, and documentation assistance. All reported scores were obtained from our own training runs and Kaggle submissions.
