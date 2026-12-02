from copy import deepcopy

from basicsr.utils.registry import LOSS_REGISTRY
from . import basic_loss


def build_loss(opt):
    opt = deepcopy(opt)
    name = opt.pop('type')
    return LOSS_REGISTRY.get(name)(**opt)
