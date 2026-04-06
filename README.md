# Profiling-Driven Optimization of a Multimodal SLM for Efficient Vision Language Inference

## Team Members

- **Dhanvanth** (dy2530)
- **Vaishnavi** (sd3971)
- **Alexander** (as7629)
- **Rajvardhan** (rp3316)

---

## Project Overview

This project extends the nanochat framework to support multimodal vision-language capabilities. Building on the foundation of the minimal full-stack LLM training harness, we aim to:

- Integrate vision encoders with the existing GPT architecture
- Develop efficient vision-language alignment techniques
- Profile and optimize inference for multimodal Small Language Models (SLMs)
- Enable practical Vision-Language Inference (VLI) on constrained hardware

## Repository Structure

```
nanochat-multimodal/
├── nanochat/           # Main source code
│   ├── gpt.py         # GPT Transformer model
│   ├── engine.py      # Inference engine
│   ├── dataloader.py  # Data loading utilities
│   └── ...
├── scripts/           # Training and evaluation scripts
│   ├── base_train.py  # Pretraining
│   ├── chat_*.py      # Chat/inference scripts
│   └── ...
├── tasks/             # Evaluation tasks
├── dev/               # Development utilities
└── tests/             # Test suite
```

## Installation

```bash
pip install -r requirements.txt
```

## Acknowledgements

This project is based on [nanochat](https://github.com/karpathy/nanochat) by Andrej Karpathy.