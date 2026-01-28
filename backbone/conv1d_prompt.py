"""
1D Convolutional Network with Prompt Pool for Time-Series Data
用于轴承故障诊断的联邦学习L2P

输入: [batch, 9, 2048] (9通道，2048时间步)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class Prompt1D(nn.Module):
    """
    1D时序数据的Prompt Pool

    与图像L2P类似，但适配1D卷积特征
    """

    def __init__(
        self,
        pool_size=10,
        prompt_length=5,
        embed_dim=64,
        top_k=3,
        batchwise_prompt=True,
        prompt_key_init='uniform',
    ):
        super().__init__()

        self.pool_size = pool_size
        self.prompt_length = prompt_length
        self.embed_dim = embed_dim
        self.top_k = top_k
        self.batchwise_prompt = batchwise_prompt

        # Prompt pool: [pool_size, prompt_length, embed_dim]
        self.prompt = nn.Parameter(torch.zeros(pool_size, prompt_length, embed_dim))

        # Prompt keys for selection: [pool_size, embed_dim]
        self.prompt_key = nn.Parameter(torch.zeros(pool_size, embed_dim))

        # Initialize
        if prompt_key_init == 'uniform':
            nn.init.uniform_(self.prompt, -1, 1)
            nn.init.uniform_(self.prompt_key, -1, 1)
        else:
            nn.init.xavier_uniform_(self.prompt)
            nn.init.xavier_uniform_(self.prompt_key)

    def forward(self, x_features, prompt_mask=None):
        """
        Args:
            x_features: 输入特征 [batch, embed_dim] (来自Conv1D的全局池化特征)
            prompt_mask: 可选的prompt掩码

        Returns:
            selected_prompts: [batch, top_k * prompt_length, embed_dim]
            prompt_idx: 选中的prompt索引
            reduce_sim: 用于pull constraint的相似度
        """
        batch_size = x_features.shape[0]

        # Normalize features and keys
        x_norm = F.normalize(x_features, dim=-1)  # [batch, embed_dim]
        key_norm = F.normalize(self.prompt_key, dim=-1)  # [pool_size, embed_dim]

        # Compute similarity
        similarity = torch.matmul(x_norm, key_norm.T)  # [batch, pool_size]

        if prompt_mask is not None:
            # Mask out certain prompts
            similarity = similarity.masked_fill(~prompt_mask, float('-inf'))

        if self.batchwise_prompt:
            # Use the same prompts for all samples in batch
            # Average similarity across batch
            batch_similarity = similarity.mean(dim=0)  # [pool_size]
            _, idx = torch.topk(batch_similarity, k=self.top_k)  # [top_k]
            prompt_idx = idx.unsqueeze(0).expand(batch_size, -1)  # [batch, top_k]
        else:
            # Each sample selects its own prompts
            _, prompt_idx = torch.topk(similarity, k=self.top_k, dim=-1)  # [batch, top_k]

        # Gather selected prompts
        # prompt: [pool_size, prompt_length, embed_dim]
        # prompt_idx: [batch, top_k]
        batched_prompt = self.prompt[prompt_idx]  # [batch, top_k, prompt_length, embed_dim]
        batched_prompt = batched_prompt.reshape(batch_size, -1, self.embed_dim)  # [batch, top_k*prompt_length, embed_dim]

        # Compute reduce_sim for pull constraint
        # Encourage selected keys to be similar to input features
        selected_keys = self.prompt_key[prompt_idx]  # [batch, top_k, embed_dim]
        reduce_sim = torch.mean(torch.sum(x_norm.unsqueeze(1) * F.normalize(selected_keys, dim=-1), dim=-1))

        return {
            'prompted_features': batched_prompt,
            'prompt_idx': prompt_idx,
            'reduce_sim': reduce_sim,
            'total_prompt_len': self.top_k * self.prompt_length,
        }


class Conv1DBlock(nn.Module):
    """1D卷积块: Conv1D -> BN -> ReLU -> MaxPool"""

    def __init__(self, in_channels, out_channels, kernel_size=7,
                 stride=1, padding=3, pool_size=2):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels,
                              kernel_size=kernel_size,
                              stride=stride, padding=padding)
        self.bn = nn.BatchNorm1d(out_channels)
        self.pool_size = pool_size

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = F.relu(x, inplace=True)
        if self.pool_size > 1:
            x = F.max_pool1d(x, self.pool_size)
        return x


class Conv1DPromptNet(nn.Module):
    """
    带Prompt Pool的1D卷积网络

    结构:
    1. 4层Conv1D提取特征 (frozen or trainable)
    2. Prompt selection based on features
    3. Prompt-enhanced classification head
    """

    def __init__(
        self,
        in_channels=9,
        hidden_dim=64,
        num_classes=64,
        # Prompt settings
        prompt_pool=True,
        pool_size=10,
        prompt_length=5,
        top_k=3,
        batchwise_prompt=True,
        prompt_key_init='uniform',
        pull_constraint=True,
        # Training settings
        freeze_backbone=True,
    ):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.prompt_pool = prompt_pool
        self.pull_constraint = pull_constraint
        self.freeze_backbone = freeze_backbone

        # Backbone: 4-layer Conv1D
        self.layer1 = Conv1DBlock(in_channels, hidden_dim, kernel_size=7, padding=3, pool_size=4)
        self.layer2 = Conv1DBlock(hidden_dim, hidden_dim, kernel_size=5, padding=2, pool_size=4)
        self.layer3 = Conv1DBlock(hidden_dim, hidden_dim, kernel_size=5, padding=2, pool_size=4)
        self.layer4 = Conv1DBlock(hidden_dim, hidden_dim, kernel_size=3, padding=1, pool_size=4)

        # Feature dimension after backbone: 2048 -> 512 -> 128 -> 32 -> 8
        # Final: [batch, hidden_dim, 8]
        self.feature_dim = hidden_dim * 8  # 512 for hidden_dim=64

        # Prompt module
        if prompt_pool:
            self.prompt = Prompt1D(
                pool_size=pool_size,
                prompt_length=prompt_length,
                embed_dim=hidden_dim,
                top_k=top_k,
                batchwise_prompt=batchwise_prompt,
                prompt_key_init=prompt_key_init,
            )
            # Head input: original features + prompt features
            head_input_dim = self.feature_dim + top_k * prompt_length * hidden_dim
        else:
            self.prompt = None
            head_input_dim = self.feature_dim

        # Classification head
        self.head = nn.Linear(head_input_dim, num_classes)

        # Freeze backbone if needed
        if freeze_backbone:
            for param in self.layer1.parameters():
                param.requires_grad = False
            for param in self.layer2.parameters():
                param.requires_grad = False
            for param in self.layer3.parameters():
                param.requires_grad = False
            for param in self.layer4.parameters():
                param.requires_grad = False

    def extract_features(self, x):
        """Extract features from backbone"""
        x = self.layer1(x)  # [batch, hidden_dim, 512]
        x = self.layer2(x)  # [batch, hidden_dim, 128]
        x = self.layer3(x)  # [batch, hidden_dim, 32]
        x = self.layer4(x)  # [batch, hidden_dim, 8]
        return x

    def forward(self, x, task_id=-1, train=False):
        """
        Args:
            x: [batch, 9, 2048]
            task_id: current task id (for potential task-specific prompts)
            train: whether in training mode

        Returns:
            dict with 'logits', 'prompt_idx', 'reduce_sim'
        """
        # Extract backbone features
        if self.freeze_backbone:
            with torch.no_grad():
                features = self.extract_features(x)  # [batch, hidden_dim, 8]
        else:
            features = self.extract_features(x)

        batch_size = features.shape[0]
        flat_features = features.view(batch_size, -1)  # [batch, hidden_dim * 8]

        result = {'features': flat_features}

        if self.prompt_pool and self.prompt is not None:
            # Global pooled features for prompt selection
            pooled_features = features.mean(dim=-1)  # [batch, hidden_dim]

            # Get prompts
            prompt_result = self.prompt(pooled_features)
            prompted_features = prompt_result['prompted_features']  # [batch, top_k*prompt_length, hidden_dim]

            # Flatten prompted features
            prompted_flat = prompted_features.view(batch_size, -1)  # [batch, top_k*prompt_length*hidden_dim]

            # Concatenate original features and prompted features
            combined_features = torch.cat([flat_features, prompted_flat], dim=-1)

            result['prompt_idx'] = prompt_result['prompt_idx']
            result['reduce_sim'] = prompt_result['reduce_sim']
        else:
            combined_features = flat_features

        # Classification
        logits = self.head(combined_features)
        result['logits'] = logits

        return result


class Conv1DPromptNetV2(nn.Module):
    """
    带Prompt Pool的1D卷积网络 V2

    Prompt注入到中间层特征，类似于原始L2P
    """

    def __init__(
        self,
        in_channels=9,
        hidden_dim=64,
        num_classes=64,
        # Prompt settings
        prompt_pool=True,
        pool_size=10,
        prompt_length=5,
        top_k=3,
        batchwise_prompt=True,
        prompt_key_init='uniform',
        # Training settings
        freeze_backbone=False,
    ):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.prompt_pool = prompt_pool
        self.freeze_backbone = freeze_backbone
        self.top_k = top_k
        self.prompt_length = prompt_length

        # Backbone layers
        self.layer1 = Conv1DBlock(in_channels, hidden_dim, kernel_size=7, padding=3, pool_size=4)
        self.layer2 = Conv1DBlock(hidden_dim, hidden_dim, kernel_size=5, padding=2, pool_size=4)
        self.layer3 = Conv1DBlock(hidden_dim, hidden_dim, kernel_size=5, padding=2, pool_size=4)
        self.layer4 = Conv1DBlock(hidden_dim, hidden_dim, kernel_size=3, padding=1, pool_size=4)

        # Prompt module
        if prompt_pool:
            self.prompt = Prompt1D(
                pool_size=pool_size,
                prompt_length=prompt_length,
                embed_dim=hidden_dim,
                top_k=top_k,
                batchwise_prompt=batchwise_prompt,
                prompt_key_init=prompt_key_init,
            )
        else:
            self.prompt = None

        # Feature dimension: hidden_dim * 8 (from 2048->8 after 4 pooling layers)
        self.feature_dim = hidden_dim * 8

        # Classification head
        self.head = nn.Linear(self.feature_dim, num_classes)

    def forward(self, x, task_id=-1, train=False):
        batch_size = x.shape[0]

        # Layer 1 & 2
        x = self.layer1(x)  # [batch, hidden_dim, 512]
        x = self.layer2(x)  # [batch, hidden_dim, 128]

        result = {}

        if self.prompt_pool and self.prompt is not None:
            # Use features after layer2 for prompt selection
            pooled = x.mean(dim=-1)  # [batch, hidden_dim]
            prompt_result = self.prompt(pooled)

            # Reshape prompts to match feature map
            prompted = prompt_result['prompted_features']  # [batch, top_k*prompt_length, hidden_dim]
            prompted = prompted.transpose(1, 2)  # [batch, hidden_dim, top_k*prompt_length]

            # Concatenate prompts with features along sequence dimension
            x = torch.cat([x, prompted], dim=-1)  # [batch, hidden_dim, 128 + top_k*prompt_length]

            result['prompt_idx'] = prompt_result['prompt_idx']
            result['reduce_sim'] = prompt_result['reduce_sim']

        # Layer 3 & 4 with adaptive pooling to handle variable length
        x = self.layer3(x)
        x = F.adaptive_max_pool1d(x, 8)  # Ensure fixed output size
        x = self.layer4(x)
        x = F.adaptive_max_pool1d(x, 8)

        # Flatten and classify
        x = x.view(batch_size, -1)
        result['features'] = x
        result['logits'] = self.head(x)

        return result


if __name__ == '__main__':
    # Test
    x = torch.randn(4, 9, 2048)

    # Test Conv1DPromptNet
    model = Conv1DPromptNet(
        in_channels=9,
        hidden_dim=64,
        num_classes=64,
        prompt_pool=True,
        pool_size=10,
        top_k=3,
        freeze_backbone=False,
    )

    out = model(x)
    print(f"Conv1DPromptNet output logits: {out['logits'].shape}")
    print(f"Prompt indices: {out['prompt_idx'].shape}")
    print(f"Reduce sim: {out['reduce_sim']:.4f}")

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total params: {total_params:,}, Trainable: {trainable_params:,}")
