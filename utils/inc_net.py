"""
Network architectures for incremental learning
"""
import torch
from torch import nn
import timm


def get_backbone(args, pretrained=False):
    """Get the L2P backbone."""
    from backbone import vit_l2p
    model = timm.create_model(
        args["backbone_type"],
        pretrained=args["pretrained"],
        num_classes=args["nb_classes"],
        drop_rate=args["drop"],
        drop_path_rate=args["drop_path"],
        drop_block_rate=None,
        prompt_length=args["length"],
        embedding_key=args["embedding_key"],
        prompt_init=args["prompt_key_init"],
        prompt_pool=args["prompt_pool"],
        prompt_key=args["prompt_key"],
        pool_size=args["size"],
        top_k=args["top_k"],
        batchwise_prompt=args["batchwise_prompt"],
        prompt_key_init=args["prompt_key_init"],
        head_type=args["head_type"],
        use_prompt_mask=args["use_prompt_mask"],
    )
    return model


class PromptVitNet(nn.Module):
    """ViT network with L2P prompts."""
    def __init__(self, args, pretrained):
        super(PromptVitNet, self).__init__()
        self.backbone = get_backbone(args, pretrained)
        if args["get_original_backbone"]:
            self.original_backbone = self.get_original_backbone(args)
        else:
            self.original_backbone = None

    def get_original_backbone(self, args):
        from backbone import vit_l2p
        return timm.create_model(
            args["backbone_type"],
            pretrained=args["pretrained"],
            num_classes=args["nb_classes"],
            drop_rate=args["drop"],
            drop_path_rate=args["drop_path"],
            drop_block_rate=None,
        ).eval()

    def forward(self, x, task_id=-1, train=False):
        with torch.no_grad():
            if self.original_backbone is not None:
                cls_features = self.original_backbone(x)['pre_logits']
            else:
                cls_features = None

        x = self.backbone(x, task_id=task_id, cls_features=cls_features, train=train)
        return x
