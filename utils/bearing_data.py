"""
SCUTFD Bearing Dataset for Federated Incremental Learning
轴承故障诊断数据集 - 联邦增量学习版本

数据格式: [N, 9, 2048] (9通道振动信号，2048时间步)
64个类别: 不同故障类型 × 不同转速
"""

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
import pickle
import logging
from typing import Tuple, List, Optional, Dict


# 服务器上的默认数据路径
DEFAULT_DATA_FILE = '/mnt/data/scutfd/bearing_data.pkl'


class RandomJitter:
    """随机抖动数据增强"""
    def __init__(self, sigma=0.03):
        self.sigma = sigma

    def __call__(self, x):
        return x + torch.randn_like(x) * self.sigma


class SCUTFDBearingDataset(Dataset):
    """
    SCUTFD轴承数据集基类

    用于增量学习的数据管理
    """

    def __init__(
        self,
        data_file: str = DEFAULT_DATA_FILE,
        train: bool = True,
        transform=None,
    ):
        self.train = train
        self.transform = transform
        self.data_file = Path(data_file)

        if not self.data_file.exists():
            raise FileNotFoundError(
                f"数据文件未找到: {self.data_file}\n"
                f"请确保数据文件存在于: {DEFAULT_DATA_FILE}"
            )

        self._load_dataset()

    def _load_dataset(self):
        """加载数据集"""
        with open(self.data_file, 'rb') as f:
            data = pickle.load(f)

        self.num_classes = data['num_classes']
        self.class_to_idx = data['class_to_idx']
        self.idx_to_class = data['idx_to_class']
        self.window_size = data['window_size']
        self.num_channels = data['num_channels']

        if self.train:
            self.data = data['train_data']
            self.labels = data['train_labels']
        else:
            self.data = data['test_data']
            self.labels = data['test_labels']

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        # [window_size, channels] -> [channels, window_size]
        data = self.data[idx].T.astype(np.float32)  # [9, 2048]
        label = int(self.labels[idx])

        data = torch.from_numpy(data)

        if self.transform is not None:
            data = self.transform(data)

        return idx, data, label


class BearingDataManager:
    """
    轴承数据管理器 - 支持增量学习

    将64个类别按顺序划分为多个任务
    """

    def __init__(
        self,
        data_file: str,
        shuffle: bool,
        seed: int,
        init_cls: int,
        increment: int,
        args: dict,
    ):
        self.args = args
        self.data_file = data_file
        self.shuffle = shuffle
        self.seed = seed
        self.init_cls = init_cls
        self.increment = increment

        # 加载数据
        self._load_data()

        # 设置类别顺序
        self._setup_class_order()

        # 计算增量设置
        self._setup_increments()

    def _load_data(self):
        """加载原始数据"""
        with open(self.data_file, 'rb') as f:
            data = pickle.load(f)

        self._num_classes = data['num_classes']
        self.class_to_idx = data['class_to_idx']
        self.idx_to_class = data['idx_to_class']
        self.window_size = data['window_size']
        self.num_channels = data['num_channels']

        self._train_data = data['train_data']
        self._train_labels = data['train_labels']
        self._test_data = data['test_data']
        self._test_labels = data['test_labels']

    def _setup_class_order(self):
        """设置类别顺序（可打乱）"""
        order = list(range(self._num_classes))

        if self.shuffle:
            np.random.seed(self.seed)
            order = np.random.permutation(self._num_classes).tolist()

        self._class_order = order
        logging.info(f"Class order: {self._class_order}")

        # 重映射标签
        self._train_labels = self._map_labels(self._train_labels)
        self._test_labels = self._map_labels(self._test_labels)

    def _map_labels(self, labels):
        """将原始标签映射到新顺序"""
        return np.array([self._class_order.index(label) for label in labels])

    def _setup_increments(self):
        """设置增量任务"""
        self._increments = [self.init_cls]
        remaining = self._num_classes - self.init_cls

        while remaining > 0:
            inc = min(self.increment, remaining)
            self._increments.append(inc)
            remaining -= inc

        logging.info(f"Increments: {self._increments}")

    @property
    def nb_tasks(self):
        return len(self._increments)

    @property
    def nb_classes(self):
        return self._num_classes

    def get_task_size(self, task):
        return self._increments[task]

    def get_dataset(
        self,
        indices,
        source: str,
        mode: str,
        appendent=None,
        ret_data=False,
    ):
        """
        获取指定类别范围的数据集

        Args:
            indices: 类别索引数组
            source: 'train' 或 'test'
            mode: 'train' 或 'test' (用于数据增强)
            appendent: 额外附加的数据
            ret_data: 是否返回原始数据

        Returns:
            Dataset 或 (data, labels, Dataset)
        """
        if source == 'train':
            x, y = self._train_data, self._train_labels
        else:
            x, y = self._test_data, self._test_labels

        # 选择指定类别的数据
        data_list = []
        label_list = []
        for idx in indices:
            mask = y == idx
            data_list.append(x[mask])
            label_list.append(y[mask])

        if len(data_list) > 0:
            data = np.concatenate(data_list, axis=0)
            labels = np.concatenate(label_list, axis=0)
        else:
            data = np.array([])
            labels = np.array([])

        # 附加额外数据
        if appendent is not None and len(appendent[0]) > 0:
            app_data, app_labels = appendent
            if len(data) > 0:
                data = np.concatenate([data, app_data], axis=0)
                labels = np.concatenate([labels, app_labels], axis=0)
            else:
                data = app_data
                labels = app_labels

        # 设置transform
        if mode == 'train':
            transform = RandomJitter(sigma=0.03)
        else:
            transform = None

        dataset = BearingSubset(data, labels, transform)

        if ret_data:
            return data, labels, dataset
        return dataset


class BearingSubset(Dataset):
    """轴承数据子集"""

    def __init__(self, data, labels, transform=None):
        self.data = data
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        # [window_size, channels] -> [channels, window_size]
        data = self.data[idx].T.astype(np.float32)
        label = int(self.labels[idx])

        data = torch.from_numpy(data)

        if self.transform is not None:
            data = self.transform(data)

        return idx, data, label


def get_bearing_dataloaders(
    data_file: str = DEFAULT_DATA_FILE,
    batch_size: int = 32,
    num_workers: int = 4,
) -> Tuple[DataLoader, DataLoader]:
    """
    获取轴承数据的训练集和测试集DataLoader
    """
    train_dataset = SCUTFDBearingDataset(
        data_file=data_file,
        train=True,
        transform=RandomJitter(sigma=0.03),
    )

    test_dataset = SCUTFDBearingDataset(
        data_file=data_file,
        train=False,
        transform=None,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    return train_loader, test_loader


if __name__ == '__main__':
    # 测试
    print("Testing BearingDataManager...")

    try:
        manager = BearingDataManager(
            data_file=DEFAULT_DATA_FILE,
            shuffle=True,
            seed=1993,
            init_cls=8,
            increment=8,
            args={},
        )

        print(f"Total classes: {manager.nb_classes}")
        print(f"Total tasks: {manager.nb_tasks}")

        # 获取第一个任务的数据
        dataset = manager.get_dataset(
            indices=np.arange(0, 8),
            source='train',
            mode='train'
        )
        print(f"Task 0 dataset size: {len(dataset)}")

        # 测试一个样本
        idx, data, label = dataset[0]
        print(f"Sample shape: {data.shape}, label: {label}")

    except FileNotFoundError as e:
        print(f"Data file not found: {e}")
        print("This is expected if running on local machine without data.")
