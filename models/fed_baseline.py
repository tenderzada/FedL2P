"""
Federated Learning Baseline (No Prompts)
Standard FedAvg with frozen ViT backbone, only trains classifier head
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
import timm

num_workers = 8


class SimpleVitNet(nn.Module):
    """Simple ViT network without prompts for baseline."""
    def __init__(self, args):
        super().__init__()
        self.backbone = timm.create_model(
            "vit_base_patch16_224",
            pretrained=True,
            num_classes=0,
        )
        self.backbone.out_dim = 768
        self.head = nn.Linear(768, args["nb_classes"])
        self._device = args["device"][0]

        # Freeze backbone
        for p in self.backbone.parameters():
            p.requires_grad = False

    def forward(self, x):
        with torch.no_grad():
            features = self.backbone(x)
        logits = self.head(features)
        return {"logits": logits, "features": features}

    def extract_vector(self, x):
        with torch.no_grad():
            return self.backbone(x)


class BaselineLearner(BaseLearner):
    """
    Baseline learner for federated learning without prompts.
    Uses frozen ViT backbone and only trains classifier head.
    """
    def __init__(self, args):
        super().__init__(args)

        self._network = SimpleVitNet(args)

        self.batch_size = args["batch_size"]
        self.init_lr = args["init_lr"]
        self.weight_decay = args["weight_decay"] if args["weight_decay"] is not None else 0.0005
        self.min_lr = args["min_lr"] if args["min_lr"] is not None else 1e-8
        self.args = args
        self.local_epochs = args.get("local_epochs", 1)

        total_params = sum(p.numel() for p in self._network.parameters())
        logging.info(f'{total_params:,} model total parameters.')
        total_trainable_params = sum(p.numel() for p in self._network.parameters() if p.requires_grad)
        logging.info(f'{total_trainable_params:,} model training parameters (head only).')

    def get_backbone_parameters(self):
        """Get backbone parameters (frozen, not used in aggregation)."""
        return None

    def set_backbone_parameters(self, params):
        """Set backbone parameters (frozen, not used)."""
        pass

    def get_head_parameters(self):
        """Get the classification head parameters."""
        head_params = {}
        head_params['head_weight'] = self._network.head.weight.data.cpu().clone()
        if self._network.head.bias is not None:
            head_params['head_bias'] = self._network.head.bias.data.cpu().clone()
        return head_params

    def set_head_parameters(self, head_params):
        """Set the classification head parameters."""
        if 'head_weight' in head_params:
            min_classes = min(self._network.head.weight.shape[0], head_params['head_weight'].shape[0])
            weight_to_copy = head_params['head_weight'][:min_classes].to(self._network.head.weight.device)
            self._network.head.weight.data[:min_classes].copy_(weight_to_copy)
        if 'head_bias' in head_params and self._network.head.bias is not None:
            min_classes = min(self._network.head.bias.shape[0], head_params['head_bias'].shape[0])
            bias_to_copy = head_params['head_bias'][:min_classes].to(self._network.head.bias.device)
            self._network.head.bias.data[:min_classes].copy_(bias_to_copy)

    def after_task(self):
        self._known_classes = self._total_classes

    def incremental_train(self, data_manager):
        self._cur_task += 1
        self._total_classes = self._known_classes + data_manager.get_task_size(self._cur_task)
        logging.info("Learning on {}-{}".format(self._known_classes, self._total_classes))

        # Expand head if needed
        if self._network.head.out_features < self._total_classes:
            old_head = self._network.head
            new_head = nn.Linear(768, self._total_classes).to(self._device)
            # Copy old weights
            new_head.weight.data[:old_head.out_features] = old_head.weight.data
            new_head.bias.data[:old_head.out_features] = old_head.bias.data
            self._network.head = new_head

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

        # Only optimize head
        optimizer = optim.Adam(
            self._network.head.parameters(),
            lr=self.init_lr,
            weight_decay=self.weight_decay
        )

        total_epochs = self.args.get('tuned_epoch', 5) * self.local_epochs
        prog_bar = tqdm(range(total_epochs))

        for _, epoch in enumerate(prog_bar):
            self._network.head.train()

            losses = 0.0
            correct, total = 0, 0
            for i, (_, inputs, targets) in enumerate(train_loader):
                inputs, targets = inputs.to(self._device), targets.to(self._device)

                output = self._network(inputs)
                logits = output["logits"][:, :self._total_classes]
                logits[:, :self._known_classes] = float('-inf')

                loss = F.cross_entropy(logits, targets.long())

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                losses += loss.item()

                _, preds = torch.max(logits, dim=1)
                correct += preds.eq(targets.expand_as(preds)).cpu().sum()
                total += len(targets)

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

    def _eval_cnn(self, loader):
        self._network.eval()
        y_pred, y_true = [], []
        for _, (_, inputs, targets) in enumerate(loader):
            inputs = inputs.to(self._device)
            with torch.no_grad():
                outputs = self._network(inputs)["logits"][:, :self._total_classes]
            predicts = torch.topk(outputs, k=self.topk, dim=1, largest=True, sorted=True)[1]
            y_pred.append(predicts.cpu().numpy())
            y_true.append(targets.cpu().numpy())

        return np.concatenate(y_pred), np.concatenate(y_true)

    def _compute_accuracy(self, model, loader):
        model.eval()
        correct, total = 0, 0
        for i, (_, inputs, targets) in enumerate(loader):
            inputs = inputs.to(self._device)
            with torch.no_grad():
                outputs = model(inputs)["logits"][:, :self._total_classes]
            predicts = torch.max(outputs, dim=1)[1]
            correct += (predicts.cpu() == targets).sum()
            total += len(targets)

        return np.around(tensor2numpy(correct) * 100 / total, decimals=2)


class FederatedServerBaseline:
    """
    Federated Learning Server for baseline (no prompts).
    Only aggregates classifier head parameters.
    """
    def __init__(self, args):
        self.args = args
        self.num_clients = args["num_clients"]
        self.clients_per_round = args["clients_per_round"]
        self.fed_rounds = args["fed_rounds"]

        self.global_head_params = None

    def initialize_global_model(self, client):
        """Initialize global model from a client."""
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
            'head': self.global_head_params
        }
