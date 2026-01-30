#!/bin/bash
# Run only FedAvg Baseline and regenerate visualization

echo "========================================"
echo "Running FedAvg Baseline..."
echo "========================================"
python main.py --config ./configs/bearing_fedavg_baseline.json 2>&1 | tee logs/bearing_fedavg_baseline.log

echo ""
echo "========================================"
echo "Generating comparison visualization..."
echo "========================================"
python visualize_bearing_comparison.py

echo ""
echo "========================================"
echo "FedAvg experiment completed!"
echo "========================================"
