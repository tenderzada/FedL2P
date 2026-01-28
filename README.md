# FedL2P: Federated Learning with Learning to Prompt

This project implements federated continual learning by combining FedAvg with L2P (Learning to Prompt).

## Methods Compared

1. **FedL2P (top-k=1)**: Federated L2P selecting 1 prompt per sample
2. **FedL2P (top-k=3)**: Federated L2P selecting 3 prompts per sample
3. **FedAvg Baseline**: Naive FedAvg without prompts (frozen ViT backbone, trainable classifier head)

## Experimental Setup

- **Dataset**: CIFAR-100 (resized to 224x224)
- **Incremental stages**: 10 tasks (10 classes per task)
- **Clients**: 5 total, 2 active per round
- **Task order**: Shuffled (each client has different class order)
- **Backbone**: ViT-B/16 (pretrained on ImageNet-21K)
- **GPUs**: Dual RTX 4090 (clients distributed across GPUs)

## Project Structure

```
FedL2P/
├── main.py                 # Entry point
├── trainer.py              # FedL2P trainer
├── trainer_baseline.py     # FedAvg baseline trainer
├── configs/
│   ├── fed_l2p_top1.json   # FedL2P top-k=1 config
│   ├── fed_l2p_top3.json   # FedL2P top-k=3 config
│   └── fedavg_baseline.json # Baseline config
├── models/
│   ├── base.py             # Base learner class
│   ├── fed_l2p.py          # FedL2P model
│   └── fed_baseline.py     # Baseline model
├── backbone/
│   ├── vit_l2p.py          # ViT with L2P
│   └── prompt.py           # Prompt module
├── utils/
│   ├── data_manager.py     # Data management
│   ├── data.py             # Dataset classes
│   ├── inc_net.py          # Network architectures
│   └── toolkit.py          # Utilities
├── run_experiments.sh      # Run all experiments
├── visualize_comparison.py # Generate comparison plots
├── logs/                   # Training logs
└── results/                # Visualization outputs
```

## Quick Start

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Run all experiments:
```bash
bash run_experiments.sh
```

Or run individually:
```bash
# FedL2P with top-k=1
python main.py --config ./configs/fed_l2p_top1.json

# FedL2P with top-k=3
python main.py --config ./configs/fed_l2p_top3.json

# FedAvg Baseline
python main.py --config ./configs/fedavg_baseline.json
```

3. Generate comparison visualization:
```bash
python visualize_comparison.py
```

## Results

Results are saved in:
- `logs/`: Training logs and statistics (JSON)
- `results/`: Comparison visualizations (PNG, PDF)

## Key Findings

- FedL2P outperforms naive FedAvg by leveraging prompt-based learning
- The prompt pool allows clients to specialize on different tasks while sharing knowledge through FedAvg aggregation
- Top-k selection affects prompt utilization diversity

## References

- L2P: Learning to Prompt for Continual Learning (CVPR 2022)
- FedAvg: Communication-Efficient Learning of Deep Networks from Decentralized Data (AISTATS 2017)
