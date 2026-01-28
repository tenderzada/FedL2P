"""
Federated Learning Trainer for L2P
Implements FedAvg + L2P with shared prompt pool across clients
Supports multi-GPU: different clients can train on different GPUs
"""
import sys
import logging
import copy
import torch
import numpy as np
import os
import json
from utils.data_manager import DataManager
from models.fed_l2p import Learner, FederatedServer


class FederatedClient:
    """
    Wrapper for a federated learning client.
    Each client has its own data manager with potentially different task order.
    """
    def __init__(self, client_id, args, seed_offset=0, gpu_id=0):
        self.client_id = client_id
        self.args = copy.deepcopy(args)
        self.gpu_id = gpu_id

        # Set device for this client
        self.args["device"] = [torch.device(f"cuda:{gpu_id}")]

        # Each client uses a different seed for task shuffling
        self.client_seed = args["seed"] + client_id * 100 + seed_offset

        # Initialize data manager with client-specific seed for different task order
        self.data_manager = DataManager(
            args["dataset"],
            args["shuffle"],
            self.client_seed,
            args["init_cls"],
            args["increment"],
            self.args,
        )

        # Update args with data info
        self.args["nb_classes"] = self.data_manager.nb_classes
        self.args["nb_tasks"] = self.data_manager.nb_tasks

        # Create client model
        self.model = Learner(self.args)

        # Track task progress
        self.current_task = 0
        self.total_tasks = self.data_manager.nb_tasks

        logging.info(f"Client {client_id} initialized on GPU {gpu_id} with seed {self.client_seed}")
        logging.info(f"Client {client_id} class order: {self.data_manager._class_order}")

    def has_remaining_tasks(self):
        """Check if client has more tasks to learn."""
        return self.current_task < self.total_tasks

    def train_one_task(self):
        """Train on the current task and advance to next."""
        if not self.has_remaining_tasks():
            return None

        logging.info(f"Client {self.client_id} (GPU {self.gpu_id}) training on task {self.current_task}/{self.total_tasks}")

        # Train on current task
        self.model.incremental_train(self.data_manager)
        cnn_accy, nme_accy = self.model.eval_task()
        self.model.after_task()

        self.current_task += 1

        return cnn_accy

    def get_prompt_parameters(self):
        """Get prompt parameters for aggregation."""
        return self.model.get_prompt_parameters()

    def set_prompt_parameters(self, params):
        """Set prompt parameters from global model."""
        self.model.set_prompt_parameters(params)

    def get_head_parameters(self):
        """Get head parameters for aggregation."""
        return self.model.get_head_parameters()

    def set_head_parameters(self, params):
        """Set head parameters from global model."""
        self.model.set_head_parameters(params)

    def get_prompt_selection_history(self):
        """Get prompt selection history."""
        return self.model.prompt_selection_history

    def get_class_order(self):
        """Get the class order for this client."""
        return self.data_manager._class_order


def train(args):
    """Main training function for federated L2P."""
    seed_list = copy.deepcopy(args["seed"])
    device = copy.deepcopy(args["device"])

    if not isinstance(seed_list, list):
        seed_list = [seed_list]

    for seed in seed_list:
        args["seed"] = seed
        args["device"] = device
        _train_federated(args)


def _train_federated(args):
    """Federated learning training loop with multi-GPU support."""
    init_cls = 0 if args["init_cls"] == args["increment"] else args["init_cls"]
    logs_name = "logs/{}/{}/{}/{}".format(
        args["model_name"], args["dataset"], init_cls, args['increment']
    )

    if not os.path.exists(logs_name):
        os.makedirs(logs_name)

    logfilename = "logs/{}/{}/{}/{}/{}_{}_{}_topk{}".format(
        args["model_name"],
        args["dataset"],
        init_cls,
        args["increment"],
        args["prefix"],
        args["seed"],
        args["backbone_type"],
        args.get("top_k", 5),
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

    # Get available GPUs
    gpu_ids = args.get("device", ["0", "1"])
    if isinstance(gpu_ids[0], str):
        gpu_ids = [int(g) for g in gpu_ids]
    elif isinstance(gpu_ids[0], torch.device):
        gpu_ids = [0]

    num_gpus = len(gpu_ids)

    logging.info("=" * 60)
    logging.info("Federated L2P Training")
    logging.info(f"Number of clients: {num_clients}")
    logging.info(f"Clients per round: {clients_per_round}")
    logging.info(f"Top-K prompts: {args.get('top_k', 5)}")
    logging.info(f"Available GPUs: {gpu_ids}")
    logging.info("=" * 60)

    # Initialize clients with round-robin GPU assignment
    clients = []
    for i in range(num_clients):
        gpu_id = gpu_ids[i % num_gpus]
        client = FederatedClient(i, args, gpu_id=gpu_id)
        clients.append(client)

    # Initialize federated server
    server = FederatedServer(args)

    # Initialize global model from first client
    server.initialize_global_model(clients[0].model)

    # Distribute initial global params to all clients
    global_params = server.get_global_params()
    for client in clients:
        if global_params['prompt']:
            client.set_prompt_parameters(global_params['prompt'])

    # Track metrics
    all_client_curves = {i: {"top1": [], "top5": []} for i in range(num_clients)}
    global_rounds = 0
    max_rounds = args.get("fed_rounds", 100)

    # Federated learning loop
    while True:
        # Check if all clients have finished all tasks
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

        # Select clients for this round
        available_client_ids = [c.client_id for c in active_clients]
        selected_ids = server.select_clients(global_rounds, available_client_ids)

        logging.info(f"Selected clients: {selected_ids}")

        # Local training on selected clients
        client_prompt_params = []
        client_head_params = []
        client_weights = []

        for client_id in selected_ids:
            client = clients[client_id]

            # Distribute global prompt params
            global_params = server.get_global_params()
            if global_params['prompt']:
                client.set_prompt_parameters(global_params['prompt'])

            # Local training
            cnn_accy = client.train_one_task()

            if cnn_accy is not None:
                all_client_curves[client_id]["top1"].append(cnn_accy["top1"])
                all_client_curves[client_id]["top5"].append(cnn_accy["top5"])

                logging.info(f"Client {client_id} (GPU {client.gpu_id}) Task {client.current_task - 1}: "
                           f"CNN Acc = {cnn_accy['top1']:.2f}%")

                # Collect local updates
                client_prompt_params.append(client.get_prompt_parameters())
                client_head_params.append(client.get_head_parameters())
                client_weights.append(1.0)

        # Aggregate updates
        if len(client_prompt_params) > 0:
            # Normalize weights
            total_weight = sum(client_weights)
            normalized_weights = [w / total_weight for w in client_weights]

            # FedAvg aggregation
            server.aggregate_prompt_params(client_prompt_params, normalized_weights)
            server.aggregate_head_params(client_head_params, normalized_weights)

            logging.info(f"Aggregated updates from {len(client_prompt_params)} clients")

        # Log current progress
        logging.info("-" * 40)
        for client_id, curves in all_client_curves.items():
            if len(curves["top1"]) > 0:
                avg_acc = sum(curves["top1"]) / len(curves["top1"])
                logging.info(f"Client {client_id} progress: {len(curves['top1'])} tasks, "
                           f"Avg Acc = {avg_acc:.2f}%")

    # Final evaluation and summary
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

    # Compute global average accuracy
    all_accuracies = []
    for curves in all_client_curves.values():
        all_accuracies.extend(curves["top1"])

    if all_accuracies:
        global_avg = sum(all_accuracies) / len(all_accuracies)
        logging.info(f"\nGlobal Average Accuracy: {global_avg:.2f}%")

    # Save detailed statistics for analysis
    stats = {
        'config': {
            'num_clients': num_clients,
            'clients_per_round': clients_per_round,
            'seed': args['seed'],
            'top_k': args.get('top_k', 5),
            'model_name': args['model_name'],
        },
        'global_avg_accuracy': global_avg if all_accuracies else 0,
        'clients': {}
    }

    for client in clients:
        client_stats = {
            'class_order': client.get_class_order(),
            'accuracy_curve': all_client_curves[client.client_id]['top1'],
            'prompt_selection': client.get_prompt_selection_history(),
        }
        stats['clients'][client.client_id] = client_stats

    # Save to JSON file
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
