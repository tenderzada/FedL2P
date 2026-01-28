"""
FedL2P: Federated Learning with Learning to Prompt
Main entry point for experiments
"""
import os
import sys
import json
import argparse
import torch

def main():
    parser = argparse.ArgumentParser(description='FedL2P Experiments')
    parser.add_argument('--config', type=str, required=True, help='Path to config file')
    args = parser.parse_args()

    # Load config
    with open(args.config, 'r') as f:
        config = json.load(f)

    # Set CUDA devices
    os.environ['CUDA_VISIBLE_DEVICES'] = ','.join(config.get('device', ['0', '1']))

    # Import trainer based on model type
    model_name = config['model_name']

    if model_name == 'fedavg_baseline':
        from trainer_baseline import train
    elif model_name in ['fed_l2p_bearing', 'fedavg_bearing_baseline']:
        from trainer_bearing import train
    else:
        from trainer import train

    # Run training
    train(config)


if __name__ == '__main__':
    main()
