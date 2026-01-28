"""
Federated Learning with L2P (Learning to Prompt)
FedAvg + L2P with shared prompt pool across all clients
"""
import logging
import copy
import numpy as np
import torch
from torch import nn
from tqdm import tqdm
from torch import optim
from torch.nn import functional as F
from torch.utils.data import DataLoader
from models.base import BaseLearner
from utils.toolkit import tensor2numpy
from utils.inc_net import PromptVitNet

num_workers = 8


class Learner(BaseLearner):
    """
    Federated L2P Learner for a single client.
    Supports receiving global prompt pool and returning local updates.
    """
    def __init__(self, args):
        super().__init__(args)

        self._network = PromptVitNet(args, True)

        self.batch_size = args["batch_size"]
        self.init_lr = args["init_lr"]
        self.weight_decay = args["weight_decay"] if args["weight_decay"] is not None else 0.0005
        self.min_lr = args["min_lr"] if args["min_lr"] is not None else 1e-8
        self.args = args
        self.local_epochs = args.get("local_epochs", 1)

        # Track prompt selection statistics
        self.prompt_selection_history = []

        # Freeze the parameters for ViT
        if self.args["freeze"]:
            for p in self._network.original_backbone.parameters():
                p.requires_grad = False

            for n, p in self._network.backbone.named_parameters():
                if n.startswith(tuple(self.args["freeze"])):
                    p.requires_grad = False

        total_params = sum(p.numel() for p in self._network.backbone.parameters())
        logging.info(f'{total_params:,} model total parameters.')
        total_trainable_params = sum(p.numel() for p in self._network.backbone.parameters() if p.requires_grad)
        logging.info(f'{total_trainable_params:,} model training parameters.')

        if total_params != total_trainable_params:
            for name, param in self._network.backbone.named_parameters():
                if param.requires_grad:
                    logging.info("{}: {}".format(name, param.numel()))

    def get_prompt_parameters(self):
        """Get the current prompt pool and prompt key parameters (on CPU for aggregation)."""
        model = self._network.backbone
        prompt_params = {}

        if hasattr(model, 'prompt') and model.prompt is not None:
            prompt_params['prompt'] = model.prompt.prompt.data.cpu().clone()
            if hasattr(model.prompt, 'prompt_key') and model.prompt.prompt_key is not None:
                prompt_params['prompt_key'] = model.prompt.prompt_key.data.cpu().clone()

        return prompt_params

    def set_prompt_parameters(self, prompt_params):
        """Set the prompt pool and prompt key parameters from global model."""
        model = self._network.backbone

        if hasattr(model, 'prompt') and model.prompt is not None:
            if 'prompt' in prompt_params:
                model.prompt.prompt.data.copy_(prompt_params['prompt'].to(model.prompt.prompt.device))
            if 'prompt_key' in prompt_params and hasattr(model.prompt, 'prompt_key'):
                if model.prompt.prompt_key is not None:
                    model.prompt.prompt_key.data.copy_(prompt_params['prompt_key'].to(model.prompt.prompt_key.device))

    def get_head_parameters(self):
        """Get the classification head parameters (on CPU for aggregation)."""
        model = self._network.backbone
        head_params = {}

        if hasattr(model, 'head') and model.head is not None:
            head_params['head_weight'] = model.head.weight.data.cpu().clone()
            if model.head.bias is not None:
                head_params['head_bias'] = model.head.bias.data.cpu().clone()

        return head_params

    def set_head_parameters(self, head_params):
        """Set the classification head parameters."""
        model = self._network.backbone

        if hasattr(model, 'head') and model.head is not None:
            if 'head_weight' in head_params:
                min_classes = min(model.head.weight.shape[0], head_params['head_weight'].shape[0])
                weight_to_copy = head_params['head_weight'][:min_classes].to(model.head.weight.device)
                model.head.weight.data[:min_classes].copy_(weight_to_copy)
            if 'head_bias' in head_params and model.head.bias is not None:
                min_classes = min(model.head.bias.shape[0], head_params['head_bias'].shape[0])
                bias_to_copy = head_params['head_bias'][:min_classes].to(model.head.bias.device)
                model.head.bias.data[:min_classes].copy_(bias_to_copy)

    def after_task(self):
        self._known_classes = self._total_classes

    def incremental_train(self, data_manager):
        self._cur_task += 1
        self._total_classes = self._known_classes + data_manager.get_task_size(self._cur_task)
        logging.info("Learning on {}-{}".format(self._known_classes, self._total_classes))

        train_dataset = data_manager.get_dataset(
            np.arange(self._known_classes, self._total_classes),
            source="train", mode="train"
        )
        self.train_dataset = train_dataset
        self.data_manager = data_manager
        self.train_loader = DataLoader(
            train_dataset, batch_size=self.batch_size,
            shuffle=True, num_workers=num_workers
        )
        test_dataset = data_manager.get_dataset(
            np.arange(0, self._total_classes), source="test", mode="test"
        )
        self.test_loader = DataLoader(
            test_dataset, batch_size=self.batch_size,
            shuffle=False, num_workers=num_workers
        )

        self._train(self.train_loader, self.test_loader)

    def _train(self, train_loader, test_loader):
        self._network.to(self._device)

        optimizer = self.get_optimizer()
        scheduler = self.get_scheduler(optimizer)

        if self._cur_task > 0 and self.args["reinit_optimizer"]:
            optimizer = self.get_optimizer()

        self._init_train(train_loader, test_loader, optimizer, scheduler)

    def get_optimizer(self):
        if self.args['optimizer'] == 'sgd':
            optimizer = optim.SGD(
                filter(lambda p: p.requires_grad, self._network.parameters()),
                momentum=0.9,
                lr=self.init_lr,
                weight_decay=self.weight_decay
            )
        elif self.args['optimizer'] == 'adam':
            optimizer = optim.Adam(
                filter(lambda p: p.requires_grad, self._network.parameters()),
                lr=self.init_lr,
                weight_decay=self.weight_decay
            )
        elif self.args['optimizer'] == 'adamw':
            optimizer = optim.AdamW(
                filter(lambda p: p.requires_grad, self._network.parameters()),
                lr=self.init_lr,
                weight_decay=self.weight_decay
            )
        return optimizer

    def get_scheduler(self, optimizer):
        if self.args["scheduler"] == 'cosine':
            scheduler = optim.lr_scheduler.CosineAnnealingLR(
                optimizer=optimizer, T_max=self.args['tuned_epoch'], eta_min=self.min_lr
            )
        elif self.args["scheduler"] == 'steplr':
            scheduler = optim.lr_scheduler.MultiStepLR(
                optimizer=optimizer, milestones=self.args["init_milestones"],
                gamma=self.args["init_lr_decay"]
            )
        elif self.args["scheduler"] == 'constant':
            scheduler = None
        return scheduler

    def _init_train(self, train_loader, test_loader, optimizer, scheduler):
        total_epochs = self.args.get('tuned_epoch', 5) * self.local_epochs
        prog_bar = tqdm(range(total_epochs))

        # Track prompt selection for this task
        pool_size = self.args.get('size', 10)
        task_prompt_counts = torch.zeros(pool_size)

        for _, epoch in enumerate(prog_bar):
            self._network.backbone.train()
            self._network.original_backbone.eval()

            losses = 0.0
            correct, total = 0, 0
            for i, (_, inputs, targets) in enumerate(train_loader):
                inputs, targets = inputs.to(self._device), targets.to(self._device)

                output = self._network(inputs, task_id=self._cur_task, train=True)
                logits = output["logits"][:, :self._total_classes]
                logits[:, :self._known_classes] = float('-inf')

                # Record prompt selection
                if 'prompt_idx' in output:
                    prompt_idx = output['prompt_idx'].cpu()
                    for idx in prompt_idx.flatten():
                        task_prompt_counts[idx.item()] += 1

                loss = F.cross_entropy(logits, targets.long())
                if self.args["pull_constraint"] and 'reduce_sim' in output:
                    loss = loss - self.args["pull_constraint_coeff"] * output['reduce_sim']

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                losses += loss.item()

                _, preds = torch.max(logits, dim=1)
                correct += preds.eq(targets.expand_as(preds)).cpu().sum()
                total += len(targets)

            if scheduler:
                scheduler.step()
            train_acc = np.around(tensor2numpy(correct) * 100 / total, decimals=2)

            if (epoch + 1) % 5 == 0:
                test_acc = self._compute_accuracy(self._network, test_loader)
                info = "Task {}, Epoch {}/{} => Loss {:.3f}, Train_accy {:.2f}, Test_accy {:.2f}".format(
                    self._cur_task,
                    epoch + 1,
                    total_epochs,
                    losses / len(train_loader),
                    train_acc,
                    test_acc,
                )
            else:
                info = "Task {}, Epoch {}/{} => Loss {:.3f}, Train_accy {:.2f}".format(
                    self._cur_task,
                    epoch + 1,
                    total_epochs,
                    losses / len(train_loader),
                    train_acc,
                )
            prog_bar.set_description(info)

        logging.info(info)

        # Save prompt selection statistics for this task
        self.prompt_selection_history.append({
            'task_id': self._cur_task,
            'prompt_counts': task_prompt_counts.numpy().tolist(),
            'top_k_prompts': torch.topk(task_prompt_counts, k=min(5, pool_size))[1].tolist()
        })
        logging.info(f"Task {self._cur_task} prompt selection: {task_prompt_counts.numpy().astype(int).tolist()}")
        logging.info(f"Task {self._cur_task} top-5 prompts: {torch.topk(task_prompt_counts, k=min(5, pool_size))[1].tolist()}")

    def _eval_cnn(self, loader):
        self._network.eval()
        y_pred, y_true = [], []
        for _, (_, inputs, targets) in enumerate(loader):
            inputs = inputs.to(self._device)
            with torch.no_grad():
                outputs = self._network(inputs, task_id=self._cur_task)["logits"][:, :self._total_classes]
            predicts = torch.topk(
                outputs, k=self.topk, dim=1, largest=True, sorted=True
            )[1]
            y_pred.append(predicts.cpu().numpy())
            y_true.append(targets.cpu().numpy())

        return np.concatenate(y_pred), np.concatenate(y_true)

    def _compute_accuracy(self, model, loader):
        model.eval()
        correct, total = 0, 0
        for i, (_, inputs, targets) in enumerate(loader):
            inputs = inputs.to(self._device)
            with torch.no_grad():
                outputs = model(inputs, task_id=self._cur_task)["logits"][:, :self._total_classes]
            predicts = torch.max(outputs, dim=1)[1]
            correct += (predicts.cpu() == targets).sum()
            total += len(targets)

        return np.around(tensor2numpy(correct) * 100 / total, decimals=2)


class FederatedServer:
    """
    Federated Learning Server for L2P.
    Manages global prompt pool and coordinates client training.
    All aggregation happens on CPU to avoid device mismatch.
    """
    def __init__(self, args):
        self.args = args
        self.num_clients = args["num_clients"]
        self.clients_per_round = args["clients_per_round"]
        self.fed_rounds = args["fed_rounds"]

        self.global_prompt_params = None
        self.global_head_params = None

    def initialize_global_model(self, client):
        """Initialize global model from a client."""
        self.global_prompt_params = client.get_prompt_parameters()
        self.global_head_params = client.get_head_parameters()

    def select_clients(self, round_idx, available_clients):
        """Select clients for this round."""
        np.random.seed(round_idx)
        selected = np.random.choice(
            available_clients,
            size=min(self.clients_per_round, len(available_clients)),
            replace=False
        )
        return selected.tolist()

    def aggregate_prompt_params(self, client_params_list, weights=None):
        """Aggregate prompt parameters using FedAvg."""
        if len(client_params_list) == 0:
            return

        if weights is None:
            weights = [1.0 / len(client_params_list)] * len(client_params_list)

        aggregated_params = {}

        for key in client_params_list[0].keys():
            tensors = [params[key].cpu() for params in client_params_list]
            aggregated_params[key] = sum(w * t for w, t in zip(weights, tensors))

        self.global_prompt_params = aggregated_params

    def aggregate_head_params(self, client_head_params_list, weights=None):
        """Aggregate head parameters using FedAvg."""
        if len(client_head_params_list) == 0:
            return

        if weights is None:
            weights = [1.0 / len(client_head_params_list)] * len(client_head_params_list)

        max_classes = max(
            params['head_weight'].shape[0]
            for params in client_head_params_list
        )

        sample_weight = client_head_params_list[0]['head_weight'].cpu()

        aggregated_weight = torch.zeros(max_classes, sample_weight.shape[1], device='cpu')
        weight_counts = torch.zeros(max_classes, device='cpu')

        if 'head_bias' in client_head_params_list[0]:
            aggregated_bias = torch.zeros(max_classes, device='cpu')
        else:
            aggregated_bias = None

        for w, params in zip(weights, client_head_params_list):
            head_weight = params['head_weight'].cpu()
            num_classes = head_weight.shape[0]
            aggregated_weight[:num_classes] += w * head_weight
            weight_counts[:num_classes] += w

            if aggregated_bias is not None and 'head_bias' in params:
                head_bias = params['head_bias'].cpu()
                aggregated_bias[:num_classes] += w * head_bias

        mask = weight_counts > 0
        aggregated_weight[mask] = aggregated_weight[mask] / weight_counts[mask].unsqueeze(1)

        if aggregated_bias is not None:
            aggregated_bias[mask] = aggregated_bias[mask] / weight_counts[mask]

        self.global_head_params = {
            'head_weight': aggregated_weight,
        }
        if aggregated_bias is not None:
            self.global_head_params['head_bias'] = aggregated_bias

    def get_global_params(self):
        """Get the current global parameters."""
        return {
            'prompt': self.global_prompt_params,
            'head': self.global_head_params
        }
