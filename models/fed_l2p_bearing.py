"""
Federated L2P for Bearing Fault Diagnosis (1D Time Series)
使用Conv1D + Prompt Pool进行轴承故障诊断的联邦增量学习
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
from backbone.conv1d_prompt import Conv1DPromptNet

num_workers = 4


class BearingLearner(BaseLearner):
    """
    轴承故障诊断的L2P学习器
    使用Conv1D作为骨干网络
    """

    def __init__(self, args):
        super().__init__(args)

        self._network = Conv1DPromptNet(
            in_channels=args.get('in_channels', 9),
            hidden_dim=args.get('hidden_dim', 64),
            num_classes=args['nb_classes'],
            prompt_pool=args.get('prompt_pool', True),
            pool_size=args.get('size', 10),
            prompt_length=args.get('length', 5),
            top_k=args.get('top_k', 3),
            batchwise_prompt=args.get('batchwise_prompt', True),
            prompt_key_init=args.get('prompt_key_init', 'uniform'),
            freeze_backbone=args.get('freeze_backbone', False),
        )

        self.batch_size = args['batch_size']
        self.init_lr = args['init_lr']
        self.weight_decay = args.get('weight_decay', 0.0005)
        self.min_lr = args.get('min_lr', 1e-8)
        self.args = args
        self.local_epochs = args.get('local_epochs', 1)
        self.pull_constraint = args.get('pull_constraint', True)
        self.pull_constraint_coeff = args.get('pull_constraint_coeff', 0.1)

        # Track prompt selection
        self.prompt_selection_history = []

        # Log parameters
        total_params = sum(p.numel() for p in self._network.parameters())
        trainable_params = sum(p.numel() for p in self._network.parameters() if p.requires_grad)
        logging.info(f'{total_params:,} total parameters, {trainable_params:,} trainable')

    def get_prompt_parameters(self):
        """获取prompt参数用于聚合"""
        params = {}
        if self._network.prompt is not None:
            params['prompt'] = self._network.prompt.prompt.data.cpu().clone()
            params['prompt_key'] = self._network.prompt.prompt_key.data.cpu().clone()
        return params

    def set_prompt_parameters(self, params):
        """设置prompt参数"""
        if self._network.prompt is not None:
            if 'prompt' in params:
                self._network.prompt.prompt.data.copy_(
                    params['prompt'].to(self._network.prompt.prompt.device)
                )
            if 'prompt_key' in params:
                self._network.prompt.prompt_key.data.copy_(
                    params['prompt_key'].to(self._network.prompt.prompt_key.device)
                )

    def get_head_parameters(self):
        """获取分类头参数"""
        return {
            'head_weight': self._network.head.weight.data.cpu().clone(),
            'head_bias': self._network.head.bias.data.cpu().clone(),
        }

    def set_head_parameters(self, params):
        """设置分类头参数"""
        if 'head_weight' in params:
            min_cls = min(self._network.head.weight.shape[0], params['head_weight'].shape[0])
            self._network.head.weight.data[:min_cls].copy_(
                params['head_weight'][:min_cls].to(self._network.head.weight.device)
            )
        if 'head_bias' in params:
            min_cls = min(self._network.head.bias.shape[0], params['head_bias'].shape[0])
            self._network.head.bias.data[:min_cls].copy_(
                params['head_bias'][:min_cls].to(self._network.head.bias.device)
            )

    def after_task(self):
        self._known_classes = self._total_classes

    def incremental_train(self, data_manager):
        self._cur_task += 1
        self._total_classes = self._known_classes + data_manager.get_task_size(self._cur_task)
        logging.info(f"Learning on {self._known_classes}-{self._total_classes}")

        train_dataset = data_manager.get_dataset(
            np.arange(self._known_classes, self._total_classes),
            source='train', mode='train'
        )
        self.train_loader = DataLoader(
            train_dataset, batch_size=self.batch_size,
            shuffle=True, num_workers=num_workers
        )

        test_dataset = data_manager.get_dataset(
            np.arange(0, self._total_classes), source='test', mode='test'
        )
        self.test_loader = DataLoader(
            test_dataset, batch_size=self.batch_size,
            shuffle=False, num_workers=num_workers
        )

        self._train(self.train_loader, self.test_loader)

    def _train(self, train_loader, test_loader):
        self._network.to(self._device)

        optimizer = optim.Adam(
            filter(lambda p: p.requires_grad, self._network.parameters()),
            lr=self.init_lr,
            weight_decay=self.weight_decay
        )

        total_epochs = self.args.get('tuned_epoch', 5) * self.local_epochs
        prog_bar = tqdm(range(total_epochs))

        # Track prompt selection
        pool_size = self.args.get('size', 10)
        task_prompt_counts = torch.zeros(pool_size)

        for epoch in prog_bar:
            self._network.train()
            losses = 0.0
            correct, total = 0, 0

            for i, (_, inputs, targets) in enumerate(train_loader):
                inputs, targets = inputs.to(self._device), targets.to(self._device)

                output = self._network(inputs, task_id=self._cur_task, train=True)
                logits = output['logits'][:, :self._total_classes]
                logits[:, :self._known_classes] = float('-inf')

                # Record prompt selection
                if 'prompt_idx' in output:
                    for idx in output['prompt_idx'].cpu().flatten():
                        task_prompt_counts[idx.item()] += 1

                loss = F.cross_entropy(logits, targets.long())

                if self.pull_constraint and 'reduce_sim' in output:
                    loss = loss - self.pull_constraint_coeff * output['reduce_sim']

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                losses += loss.item()
                _, preds = torch.max(logits, dim=1)
                correct += preds.eq(targets).cpu().sum()
                total += len(targets)

            train_acc = np.around(tensor2numpy(correct) * 100 / total, decimals=2)

            if (epoch + 1) % 5 == 0:
                test_acc = self._compute_accuracy(self._network, test_loader)
                info = f"Task {self._cur_task}, Epoch {epoch+1}/{total_epochs} => Loss {losses/len(train_loader):.3f}, Train {train_acc:.2f}%, Test {test_acc:.2f}%"
            else:
                info = f"Task {self._cur_task}, Epoch {epoch+1}/{total_epochs} => Loss {losses/len(train_loader):.3f}, Train {train_acc:.2f}%"

            prog_bar.set_description(info)

        logging.info(info)

        # Save prompt stats
        self.prompt_selection_history.append({
            'task_id': self._cur_task,
            'prompt_counts': task_prompt_counts.numpy().tolist(),
            'top_k_prompts': torch.topk(task_prompt_counts, k=min(5, pool_size))[1].tolist()
        })

    def _eval_cnn(self, loader):
        self._network.eval()
        y_pred, y_true = [], []

        for _, (_, inputs, targets) in enumerate(loader):
            inputs = inputs.to(self._device)
            with torch.no_grad():
                outputs = self._network(inputs)['logits'][:, :self._total_classes]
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
                outputs = model(inputs)['logits'][:, :self._total_classes]
            predicts = torch.max(outputs, dim=1)[1]
            correct += (predicts.cpu() == targets).sum()
            total += len(targets)

        return np.around(tensor2numpy(correct) * 100 / total, decimals=2)


class BearingBaselineLearner(BaseLearner):
    """
    轴承故障诊断基线学习器 (无Prompt)
    """

    def __init__(self, args):
        super().__init__(args)

        self._network = Conv1DPromptNet(
            in_channels=args.get('in_channels', 9),
            hidden_dim=args.get('hidden_dim', 64),
            num_classes=args['nb_classes'],
            prompt_pool=False,  # No prompts
            freeze_backbone=args.get('freeze_backbone', False),
        )

        self.batch_size = args['batch_size']
        self.init_lr = args['init_lr']
        self.weight_decay = args.get('weight_decay', 0.0005)
        self.args = args
        self.local_epochs = args.get('local_epochs', 1)

    def get_head_parameters(self):
        return {
            'head_weight': self._network.head.weight.data.cpu().clone(),
            'head_bias': self._network.head.bias.data.cpu().clone(),
        }

    def set_head_parameters(self, params):
        if 'head_weight' in params:
            min_cls = min(self._network.head.weight.shape[0], params['head_weight'].shape[0])
            self._network.head.weight.data[:min_cls].copy_(
                params['head_weight'][:min_cls].to(self._network.head.weight.device)
            )
        if 'head_bias' in params:
            min_cls = min(self._network.head.bias.shape[0], params['head_bias'].shape[0])
            self._network.head.bias.data[:min_cls].copy_(
                params['head_bias'][:min_cls].to(self._network.head.bias.device)
            )

    def after_task(self):
        self._known_classes = self._total_classes

    def incremental_train(self, data_manager):
        self._cur_task += 1
        self._total_classes = self._known_classes + data_manager.get_task_size(self._cur_task)
        logging.info(f"Learning on {self._known_classes}-{self._total_classes}")

        train_dataset = data_manager.get_dataset(
            np.arange(self._known_classes, self._total_classes),
            source='train', mode='train'
        )
        self.train_loader = DataLoader(
            train_dataset, batch_size=self.batch_size,
            shuffle=True, num_workers=num_workers
        )

        test_dataset = data_manager.get_dataset(
            np.arange(0, self._total_classes), source='test', mode='test'
        )
        self.test_loader = DataLoader(
            test_dataset, batch_size=self.batch_size,
            shuffle=False, num_workers=num_workers
        )

        self._train(self.train_loader, self.test_loader)

    def _train(self, train_loader, test_loader):
        self._network.to(self._device)

        optimizer = optim.Adam(
            self._network.parameters(),
            lr=self.init_lr,
            weight_decay=self.weight_decay
        )

        total_epochs = self.args.get('tuned_epoch', 5) * self.local_epochs
        prog_bar = tqdm(range(total_epochs))

        for epoch in prog_bar:
            self._network.train()
            losses = 0.0
            correct, total = 0, 0

            for i, (_, inputs, targets) in enumerate(train_loader):
                inputs, targets = inputs.to(self._device), targets.to(self._device)

                output = self._network(inputs)
                logits = output['logits'][:, :self._total_classes]
                logits[:, :self._known_classes] = float('-inf')

                loss = F.cross_entropy(logits, targets.long())

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                losses += loss.item()
                _, preds = torch.max(logits, dim=1)
                correct += preds.eq(targets).cpu().sum()
                total += len(targets)

            train_acc = np.around(tensor2numpy(correct) * 100 / total, decimals=2)
            info = f"Task {self._cur_task}, Epoch {epoch+1}/{total_epochs} => Loss {losses/len(train_loader):.3f}, Train {train_acc:.2f}%"
            prog_bar.set_description(info)

        logging.info(info)

    def _eval_cnn(self, loader):
        self._network.eval()
        y_pred, y_true = [], []

        for _, (_, inputs, targets) in enumerate(loader):
            inputs = inputs.to(self._device)
            with torch.no_grad():
                outputs = self._network(inputs)['logits'][:, :self._total_classes]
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
                outputs = model(inputs)['logits'][:, :self._total_classes]
            predicts = torch.max(outputs, dim=1)[1]
            correct += (predicts.cpu() == targets).sum()
            total += len(targets)

        return np.around(tensor2numpy(correct) * 100 / total, decimals=2)


class FederatedServerBearing:
    """轴承数据联邦服务器"""

    def __init__(self, args):
        self.args = args
        self.num_clients = args['num_clients']
        self.clients_per_round = args['clients_per_round']

        self.global_prompt_params = None
        self.global_head_params = None

    def initialize_global_model(self, client):
        # Only get prompt parameters if the client supports them (not baseline)
        if hasattr(client, 'get_prompt_parameters'):
            self.global_prompt_params = client.get_prompt_parameters()
        self.global_head_params = client.get_head_parameters()

    def select_clients(self, round_idx, available_clients):
        np.random.seed(round_idx)
        selected = np.random.choice(
            available_clients,
            size=min(self.clients_per_round, len(available_clients)),
            replace=False
        )
        return selected.tolist()

    def aggregate_prompt_params(self, client_params_list, weights=None):
        if len(client_params_list) == 0:
            return

        if weights is None:
            weights = [1.0 / len(client_params_list)] * len(client_params_list)

        aggregated = {}
        for key in client_params_list[0].keys():
            tensors = [p[key].cpu() for p in client_params_list]
            aggregated[key] = sum(w * t for w, t in zip(weights, tensors))

        self.global_prompt_params = aggregated

    def aggregate_head_params(self, client_params_list, weights=None):
        if len(client_params_list) == 0:
            return

        if weights is None:
            weights = [1.0 / len(client_params_list)] * len(client_params_list)

        max_cls = max(p['head_weight'].shape[0] for p in client_params_list)
        sample = client_params_list[0]['head_weight'].cpu()

        agg_weight = torch.zeros(max_cls, sample.shape[1])
        agg_bias = torch.zeros(max_cls)
        counts = torch.zeros(max_cls)

        for w, p in zip(weights, client_params_list):
            n = p['head_weight'].shape[0]
            agg_weight[:n] += w * p['head_weight'].cpu()
            agg_bias[:n] += w * p['head_bias'].cpu()
            counts[:n] += w

        mask = counts > 0
        agg_weight[mask] /= counts[mask].unsqueeze(1)
        agg_bias[mask] /= counts[mask]

        self.global_head_params = {
            'head_weight': agg_weight,
            'head_bias': agg_bias,
        }

    def get_global_params(self):
        return {
            'prompt': self.global_prompt_params,
            'head': self.global_head_params,
        }
