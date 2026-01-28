"""
Federated Learning Trainer for Bearing Fault Diagnosis
轴承故障诊断的联邦增量学习训练器
"""
import sys
import logging
import copy
import torch
import numpy as np
import os
import json
from utils.bearing_data import BearingDataManager
from models.fed_l2p_bearing import BearingLearner, BearingBaselineLearner, FederatedServerBearing


class FederatedBearingClient:
    """轴承数据联邦客户端"""

    def __init__(self, client_id, args, seed_offset=0, gpu_id=0, use_prompt=True):
        self.client_id = client_id
        self.args = copy.deepcopy(args)
        self.gpu_id = gpu_id
        self.use_prompt = use_prompt

        self.args['device'] = [torch.device(f'cuda:{gpu_id}')]
        self.client_seed = args['seed'] + client_id * 100 + seed_offset

        self.data_manager = BearingDataManager(
            data_file=args['data_file'],
            shuffle=args['shuffle'],
            seed=self.client_seed,
            init_cls=args['init_cls'],
            increment=args['increment'],
            args=self.args,
        )

        self.args['nb_classes'] = self.data_manager.nb_classes
        self.args['nb_tasks'] = self.data_manager.nb_tasks

        if use_prompt:
            self.model = BearingLearner(self.args)
        else:
            self.model = BearingBaselineLearner(self.args)

        self.current_task = 0
        self.total_tasks = self.data_manager.nb_tasks

        logging.info(f"Client {client_id} initialized on GPU {gpu_id} with seed {self.client_seed}")

    def has_remaining_tasks(self):
        return self.current_task < self.total_tasks

    def train_one_task(self):
        if not self.has_remaining_tasks():
            return None

        logging.info(f"Client {self.client_id} training on task {self.current_task}/{self.total_tasks}")

        self.model.incremental_train(self.data_manager)
        cnn_accy, nme_accy = self.model.eval_task()
        self.model.after_task()

        self.current_task += 1
        return cnn_accy

    def get_prompt_parameters(self):
        if self.use_prompt:
            return self.model.get_prompt_parameters()
        return {}

    def set_prompt_parameters(self, params):
        if self.use_prompt and params:
            self.model.set_prompt_parameters(params)

    def get_head_parameters(self):
        return self.model.get_head_parameters()

    def set_head_parameters(self, params):
        self.model.set_head_parameters(params)

    def get_prompt_selection_history(self):
        if self.use_prompt:
            return self.model.prompt_selection_history
        return []

    def get_class_order(self):
        return self.data_manager._class_order


def train(args):
    """主训练函数"""
    seed_list = args.get('seed', [1993])
    if not isinstance(seed_list, list):
        seed_list = [seed_list]

    device = copy.deepcopy(args.get('device', ['0', '1']))

    for seed in seed_list:
        args['seed'] = seed
        args['device'] = device
        _train_federated(args)


def _train_federated(args):
    """联邦学习训练循环"""
    init_cls = 0 if args['init_cls'] == args['increment'] else args['init_cls']
    logs_name = f"logs/{args['model_name']}/bearing/{init_cls}/{args['increment']}"

    os.makedirs(logs_name, exist_ok=True)

    logfilename = f"{logs_name}/{args['prefix']}_{args['seed']}_topk{args.get('top_k', 'NA')}"

    # Reset logging
    for handler in logging.root.handlers[:]:
        logging.root.removeHandler(handler)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(filename)s] => %(message)s",
        handlers=[
            logging.FileHandler(filename=logfilename + ".log"),
            logging.StreamHandler(sys.stdout),
        ],
    )

    _set_random(args['seed'])
    print_args(args)

    num_clients = args['num_clients']
    clients_per_round = args['clients_per_round']
    use_prompt = args.get('prompt_pool', True)

    gpu_ids = args.get('device', ['0', '1'])
    if isinstance(gpu_ids[0], str):
        gpu_ids = [int(g) for g in gpu_ids]
    num_gpus = len(gpu_ids)

    logging.info("=" * 60)
    logging.info(f"Federated {'L2P' if use_prompt else 'Baseline'} for Bearing Fault Diagnosis")
    logging.info(f"Clients: {num_clients}, Per round: {clients_per_round}")
    logging.info(f"Top-K: {args.get('top_k', 'N/A')}, GPUs: {gpu_ids}")
    logging.info("=" * 60)

    # Initialize clients
    clients = []
    for i in range(num_clients):
        gpu_id = gpu_ids[i % num_gpus]
        client = FederatedBearingClient(i, args, gpu_id=gpu_id, use_prompt=use_prompt)
        clients.append(client)

    # Initialize server
    server = FederatedServerBearing(args)
    server.initialize_global_model(clients[0].model)

    # Distribute initial params
    if use_prompt:
        global_params = server.get_global_params()
        for client in clients:
            if global_params['prompt']:
                client.set_prompt_parameters(global_params['prompt'])

    # Training loop
    all_client_curves = {i: {'top1': [], 'top5': []} for i in range(num_clients)}
    global_rounds = 0
    max_rounds = args.get('fed_rounds', 50)

    while True:
        active_clients = [c for c in clients if c.has_remaining_tasks()]
        if not active_clients:
            logging.info("All clients completed!")
            break

        if global_rounds >= max_rounds:
            logging.info(f"Reached max rounds ({max_rounds})")
            break

        global_rounds += 1
        logging.info("=" * 60)
        logging.info(f"Federated Round {global_rounds}")

        available_ids = [c.client_id for c in active_clients]
        selected_ids = server.select_clients(global_rounds, available_ids)
        logging.info(f"Selected clients: {selected_ids}")

        client_prompt_params = []
        client_head_params = []
        client_weights = []

        for cid in selected_ids:
            client = clients[cid]

            if use_prompt:
                global_params = server.get_global_params()
                if global_params['prompt']:
                    client.set_prompt_parameters(global_params['prompt'])

            cnn_accy = client.train_one_task()

            if cnn_accy is not None:
                all_client_curves[cid]['top1'].append(cnn_accy['top1'])
                all_client_curves[cid]['top5'].append(cnn_accy['top5'])

                logging.info(f"Client {cid} Task {client.current_task-1}: Acc = {cnn_accy['top1']:.2f}%")

                if use_prompt:
                    client_prompt_params.append(client.get_prompt_parameters())
                client_head_params.append(client.get_head_parameters())
                client_weights.append(1.0)

        # Aggregate
        if client_head_params:
            total_w = sum(client_weights)
            norm_weights = [w / total_w for w in client_weights]

            if use_prompt and client_prompt_params:
                server.aggregate_prompt_params(client_prompt_params, norm_weights)
            server.aggregate_head_params(client_head_params, norm_weights)

            logging.info(f"Aggregated from {len(client_head_params)} clients")

    # Final summary
    logging.info("=" * 60)
    logging.info("Final Results")
    logging.info("=" * 60)

    all_accs = []
    for cid, curves in all_client_curves.items():
        if curves['top1']:
            avg = sum(curves['top1']) / len(curves['top1'])
            final = curves['top1'][-1]
            all_accs.extend(curves['top1'])
            logging.info(f"Client {cid}: Tasks={len(curves['top1'])}, Avg={avg:.2f}%, Final={final:.2f}%")

    global_avg = sum(all_accs) / len(all_accs) if all_accs else 0
    logging.info(f"\nGlobal Average: {global_avg:.2f}%")

    # Save stats
    stats = {
        'config': {
            'num_clients': num_clients,
            'clients_per_round': clients_per_round,
            'seed': args['seed'],
            'top_k': args.get('top_k', 'NA'),
            'model_name': args['model_name'],
        },
        'global_avg_accuracy': global_avg,
        'clients': {}
    }

    for client in clients:
        stats['clients'][client.client_id] = {
            'class_order': client.get_class_order(),
            'accuracy_curve': all_client_curves[client.client_id]['top1'],
            'prompt_selection': client.get_prompt_selection_history(),
        }

    with open(logfilename + "_stats.json", 'w') as f:
        json.dump(stats, f, indent=2)
    logging.info(f"Saved stats to: {logfilename}_stats.json")


def _set_random(seed=1):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    np.random.seed(seed)


def print_args(args):
    for k, v in args.items():
        logging.info(f"{k}: {v}")
