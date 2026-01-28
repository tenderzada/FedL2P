"""
Federated Learning Trainer for Naive FedAvg Baseline
Standard FedAvg without prompt learning - only aggregates classifier head
"""
import sys
import logging
import copy
import torch
import numpy as np
import os
import json
from utils.data_manager import DataManager
from models.fed_baseline import BaselineLearner, FederatedServerBaseline


class FederatedClientBaseline:
    """
    Federated learning client for baseline (no prompts).
    """
    def __init__(self, client_id, args, seed_offset=0, gpu_id=0):
        self.client_id = client_id
        self.args = copy.deepcopy(args)
        self.gpu_id = gpu_id

        self.args["device"] = [torch.device(f"cuda:{gpu_id}")]
        self.client_seed = args["seed"] + client_id * 100 + seed_offset

        self.data_manager = DataManager(
            args["dataset"],
            args["shuffle"],
            self.client_seed,
            args["init_cls"],
            args["increment"],
            self.args,
        )

        self.args["nb_classes"] = self.data_manager.nb_classes
        self.args["nb_tasks"] = self.data_manager.nb_tasks

        self.model = BaselineLearner(self.args)

        self.current_task = 0
        self.total_tasks = self.data_manager.nb_tasks

        logging.info(f"Client {client_id} (Baseline) initialized on GPU {gpu_id} with seed {self.client_seed}")
        logging.info(f"Client {client_id} class order: {self.data_manager._class_order}")

    def has_remaining_tasks(self):
        return self.current_task < self.total_tasks

    def train_one_task(self):
        if not self.has_remaining_tasks():
            return None

        logging.info(f"Client {self.client_id} (GPU {self.gpu_id}) training on task {self.current_task}/{self.total_tasks}")

        self.model.incremental_train(self.data_manager)
        cnn_accy, nme_accy = self.model.eval_task()
        self.model.after_task()

        self.current_task += 1
        return cnn_accy

    def get_backbone_parameters(self):
        return self.model.get_backbone_parameters()

    def set_backbone_parameters(self, params):
        self.model.set_backbone_parameters(params)

    def get_head_parameters(self):
        return self.model.get_head_parameters()

    def set_head_parameters(self, params):
        self.model.set_head_parameters(params)

    def get_class_order(self):
        return self.data_manager._class_order


def train(args):
    """Main training function for federated baseline."""
    seed_list = copy.deepcopy(args["seed"])
    device = copy.deepcopy(args["device"])

    if not isinstance(seed_list, list):
        seed_list = [seed_list]

    for seed in seed_list:
        args["seed"] = seed
        args["device"] = device
        _train_federated(args)


def _train_federated(args):
    """Federated learning training loop for baseline."""
    init_cls = 0 if args["init_cls"] == args["increment"] else args["init_cls"]
    logs_name = "logs/{}/{}/{}/{}".format(
        args["model_name"], args["dataset"], init_cls, args['increment']
    )

    if not os.path.exists(logs_name):
        os.makedirs(logs_name)

    logfilename = "logs/{}/{}/{}/{}/{}_{}_{}_baseline".format(
        args["model_name"],
        args["dataset"],
        init_cls,
        args["increment"],
        args["prefix"],
        args["seed"],
        args["backbone_type"],
    )
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(filename)s] => %(message)s",
        handlers=[
            logging.FileHandler(filename=logfilename + ".log"),
            logging.StreamHandler(sys.stdout),
        ],
    )

    _set_random(args["seed"])
    print_args(args)

    num_clients = args["num_clients"]
    clients_per_round = args["clients_per_round"]

    gpu_ids = args.get("device", ["0", "1"])
    if isinstance(gpu_ids[0], str):
        gpu_ids = [int(g) for g in gpu_ids]
    elif isinstance(gpu_ids[0], torch.device):
        gpu_ids = [0]

    num_gpus = len(gpu_ids)

    logging.info("=" * 60)
    logging.info("Federated Baseline Training (No Prompts)")
    logging.info(f"Number of clients: {num_clients}")
    logging.info(f"Clients per round: {clients_per_round}")
    logging.info(f"Available GPUs: {gpu_ids}")
    logging.info("=" * 60)

    clients = []
    for i in range(num_clients):
        gpu_id = gpu_ids[i % num_gpus]
        client = FederatedClientBaseline(i, args, gpu_id=gpu_id)
        clients.append(client)

    server = FederatedServerBaseline(args)
    server.initialize_global_model(clients[0].model)

    all_client_curves = {i: {"top1": [], "top5": []} for i in range(num_clients)}
    global_rounds = 0
    max_rounds = args.get("fed_rounds", 100)

    while True:
        active_clients = [c for c in clients if c.has_remaining_tasks()]
        if len(active_clients) == 0:
            logging.info("All clients have completed all tasks!")
            break

        if global_rounds >= max_rounds:
            logging.info(f"Reached maximum rounds ({max_rounds})")
            break

        global_rounds += 1
        logging.info("=" * 60)
        logging.info(f"Federated Round {global_rounds}")
        logging.info("=" * 60)

        available_client_ids = [c.client_id for c in active_clients]
        selected_ids = server.select_clients(global_rounds, available_client_ids)
        logging.info(f"Selected clients: {selected_ids}")

        client_head_params = []
        client_weights = []

        for client_id in selected_ids:
            client = clients[client_id]

            # Distribute global head params
            global_params = server.get_global_params()
            if global_params['head']:
                client.set_head_parameters(global_params['head'])

            cnn_accy = client.train_one_task()

            if cnn_accy is not None:
                all_client_curves[client_id]["top1"].append(cnn_accy["top1"])
                all_client_curves[client_id]["top5"].append(cnn_accy["top5"])

                logging.info(f"Client {client_id} (GPU {client.gpu_id}) Task {client.current_task - 1}: "
                           f"CNN Acc = {cnn_accy['top1']:.2f}%")

                client_head_params.append(client.get_head_parameters())
                client_weights.append(1.0)

        if len(client_head_params) > 0:
            total_weight = sum(client_weights)
            normalized_weights = [w / total_weight for w in client_weights]
            server.aggregate_head_params(client_head_params, normalized_weights)
            logging.info(f"Aggregated updates from {len(client_head_params)} clients")

        logging.info("-" * 40)
        for client_id, curves in all_client_curves.items():
            if len(curves["top1"]) > 0:
                avg_acc = sum(curves["top1"]) / len(curves["top1"])
                logging.info(f"Client {client_id} progress: {len(curves['top1'])} tasks, "
                           f"Avg Acc = {avg_acc:.2f}%")

    # Final summary
    logging.info("=" * 60)
    logging.info("Final Results Summary")
    logging.info("=" * 60)

    for client_id, curves in all_client_curves.items():
        if len(curves["top1"]) > 0:
            avg_acc = sum(curves["top1"]) / len(curves["top1"])
            final_acc = curves["top1"][-1] if curves["top1"] else 0
            logging.info(f"Client {client_id}: "
                       f"Tasks completed = {len(curves['top1'])}, "
                       f"Average Acc = {avg_acc:.2f}%, "
                       f"Final Acc = {final_acc:.2f}%")
            logging.info(f"  Top1 curve: {curves['top1']}")

    all_accuracies = []
    for curves in all_client_curves.values():
        all_accuracies.extend(curves["top1"])

    global_avg = sum(all_accuracies) / len(all_accuracies) if all_accuracies else 0
    if all_accuracies:
        logging.info(f"\nGlobal Average Accuracy: {global_avg:.2f}%")

    # Save stats
    stats = {
        'config': {
            'num_clients': num_clients,
            'clients_per_round': clients_per_round,
            'seed': args['seed'],
            'model_name': args['model_name'],
        },
        'global_avg_accuracy': global_avg,
        'clients': {}
    }

    for client in clients:
        client_stats = {
            'class_order': client.get_class_order(),
            'accuracy_curve': all_client_curves[client.client_id]['top1'],
        }
        stats['clients'][client.client_id] = client_stats

    stats_file = logfilename + "_stats.json"
    with open(stats_file, 'w') as f:
        json.dump(stats, f, indent=2)
    logging.info(f"\nSaved detailed statistics to: {stats_file}")


def _set_random(seed=1):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    np.random.seed(seed)


def print_args(args):
    for key, value in args.items():
        logging.info("{}: {}".format(key, value))
