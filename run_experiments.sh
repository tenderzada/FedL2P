#!/bin/bash
# FedL2P Experiments
# Compare: FedL2P (top-k=1), FedL2P (top-k=3), FedAvg Baseline
# Using dual RTX 4090 GPUs

echo "========================================"
echo "FedL2P Experiment Suite"
echo "========================================"
echo "CIFAR-100 (224x224), 10 incremental stages"
echo "5 clients, 2 active per round"
echo "Dual GPU (0, 1)"
echo "========================================"

# Create logs directory
mkdir -p logs

# Experiment 1: FedL2P with top-k=1
echo ""
echo "[1/3] Running FedL2P (top-k=1)..."
echo "========================================"
python main.py --config ./configs/fed_l2p_top1.json 2>&1 | tee logs/exp_fed_l2p_top1.log

# Experiment 2: FedL2P with top-k=3
echo ""
echo "[2/3] Running FedL2P (top-k=3)..."
echo "========================================"
python main.py --config ./configs/fed_l2p_top3.json 2>&1 | tee logs/exp_fed_l2p_top3.log

# Experiment 3: FedAvg Baseline (no prompts)
echo ""
echo "[3/3] Running FedAvg Baseline..."
echo "========================================"
python main.py --config ./configs/fedavg_baseline.json 2>&1 | tee logs/exp_fedavg_baseline.log

# Run visualization
echo ""
echo "========================================"
echo "Generating comparison visualization..."
echo "========================================"
python visualize_comparison.py

echo ""
echo "========================================"
echo "All experiments completed!"
echo "Results saved in: results/"
echo "Logs saved in: logs/"
echo "========================================"
