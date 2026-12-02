from collections import OrderedDict
from pathlib import Path

import torch

from basicsr.archs import build_network
from basicsr.losses import build_loss
from basicsr.utils.img_util import imwrite, tensor2img
from basicsr.utils.registry import MODEL_REGISTRY
from .base_model import BaseModel


def read_params(checkpoint, param_key='params'):
    return torch.load(checkpoint, map_location='cpu', weights_only=True)[param_key]


def load_params(network, params, new_prefix=()):
    state = network.state_dict()
    for key in state:
        if key not in params and key.startswith(new_prefix):
            continue
        state[key] = params[key]
    network.load_state_dict(state)


@MODEL_REGISTRY.register()
class UniCACVQModel(BaseModel):
    def __init__(self, opt):
        super().__init__(opt)
        network_opt, path = opt['network_g'].copy(), opt['path']
        lq_stage = network_opt.pop('LQ_stage', False)
        frozen_modules = network_opt.pop('frozen_module_keywords', ())
        self.LQ_stage = self.is_train and lq_stage
        net_g = build_network(network_opt)
        if self.LQ_stage:
            params = read_params(path['pretrain_network_hq'])
            self.net_hq = build_network(opt['network_hq'])
            load_params(self.net_hq, params)
            self.net_hq.eval().requires_grad_(False).to(self.device)
            load_params(net_g, params, new_prefix=('predict_encoder.',))
            for name, module in net_g.named_modules():
                if name in frozen_modules:
                    module.requires_grad_(False)

        if path.get('pretrain_network_g'):
            params = read_params(path['pretrain_network_g'], path.get('param_key_g', 'params'))
            load_params(net_g, params)
        self.net_g = self.model_to_device(net_g)
        if self.is_train:
            self.init_training_settings()

    def init_training_settings(self):
        self.net_g.train()
        train = self.opt['train']
        self.cri_pix = build_loss(train['pixel_opt']).to(self.device)
        perceptual = train.get('perceptual_opt')
        self.cri_perceptual = None
        if perceptual and perceptual['loss_weight']:
            self.cri_perceptual = build_loss(dict(perceptual, device=self.device)).to(self.device)
        self.codebook_weight = train['codebook_opt']['loss_weight']
        optim = train['optim_g'].copy()
        optimizer_type = optim.pop('type')
        params = (p for p in self.net_g.parameters() if p.requires_grad)
        self.optimizer_g = self.get_optimizer(optimizer_type, params, **optim)
        self.optimizers.append(self.optimizer_g)
        self.setup_schedulers()

    def feed_data(self, data):
        self.lq = data['lq'].to(self.device)
        self.gt = data['gt'].to(self.device)
        self.abd = data['abd'].to(self.device)

    def optimize_parameters(self, current_iter):
        self.optimizer_g.zero_grad()
        gt_indices = self.net_hq(self.abd) if self.LQ_stage else None
        output, codebook_loss = self.net_g(self.lq, self.abd, gt_indices)
        losses = OrderedDict(l_pix=self.cri_pix(output, self.gt),
                             l_codebook=self.codebook_weight * codebook_loss.mean())
        if self.cri_perceptual is not None:
            losses['l_percep'] = self.cri_perceptual(output, self.gt).mean()
        sum(losses.values()).backward()
        self.optimizer_g.step()
        self.log_dict = self.reduce_loss_dict(losses)

    def dist_validation(self, *args):
        if self.opt['rank'] == 0:
            self.nondist_validation(*args)

    @torch.inference_mode()
    def nondist_validation(self, dataloader, current_iter, tb_logger, save_img):
        network = self.get_bare_model(self.net_g)
        network.eval()
        folder = Path(self.opt['path']['visualization']) / dataloader.dataset.opt['name']
        if self.is_train:
            folder = folder / str(current_iter)
        for data in dataloader:
            psf = data['abd'].to(self.device) if network.psf_source == 'gt' else None
            output = network.test(data['lq'].to(self.device), psf)
            if save_img:
                name = Path(data['lq_path'][0]).stem
                suffix = self.opt['val'].get('suffix')
                filename = f'{name}_{suffix}.png' if suffix else f'{name}.png'
                imwrite(tensor2img(output), folder / filename)
        network.train(self.is_train)

    def save(self, epoch, current_iter):
        self.save_network(self.net_g, 'net_g', current_iter)
        self.save_training_state(epoch, current_iter)
