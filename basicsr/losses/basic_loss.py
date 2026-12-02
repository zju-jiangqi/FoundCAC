from torch import nn

from basicsr.utils.registry import LOSS_REGISTRY


@LOSS_REGISTRY.register()
class L1Loss(nn.L1Loss):
    def __init__(self, loss_weight=1.0, reduction='mean'):
        super().__init__(reduction=reduction)
        self.loss_weight = loss_weight

    def forward(self, pred, target):
        return self.loss_weight * super().forward(pred, target)


@LOSS_REGISTRY.register()
class LPIPSLoss(nn.Module):
    def __init__(self, loss_weight=1.0, device='cpu'):
        super().__init__()
        import pyiqa

        self.metric = pyiqa.create_metric('lpips-vgg', as_loss=True, device=device).requires_grad_(False)
        self.loss_weight = loss_weight

    def forward(self, pred, target):
        return self.loss_weight * self.metric(pred, target)
