# Model Checkpoints

This folder contains the LoRA adapters from our final experiments.

- `sft_adapter/`: Adapter obtained after supervised fine-tuning.
- `grpo_adapter/`: Final adapter obtained after continuing training with GRPO.

Both adapters use the pretrained `Qwen/Qwen2.5-0.5B-Instruct` model as their foundation.

The final GRPO adapter achieved **99.44% accuracy on the Kaggle public leaderboard**.

Only the LoRA adapters are stored here; the original pretrained model weights can be loaded from Hugging Face.
