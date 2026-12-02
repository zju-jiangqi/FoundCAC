import csv
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from basicsr.utils.img_util import img2tensor, read_rgb
from basicsr.utils.registry import DATASET_REGISTRY


def lookup_psfmap_patch(table, top, left, patch_h, patch_w, height, width):
    n_field, n_angle, _ = table.shape
    center = np.array([height // 2, width // 2])
    yy, xx = np.meshgrid(np.arange(top, top + patch_h), np.arange(left, left + patch_w), indexing='ij')
    relative = np.stack((yy - center[0], xx - center[1]), axis=-1)
    radius = np.linalg.norm(relative, axis=-1)
    fields = (radius / max(np.linalg.norm(center), 1) * (n_field - 1)).astype(int)
    angles = (np.degrees(np.arctan2(relative[..., 1], relative[..., 0])) + 360) % 360
    angles = (angles / 360 * n_angle).astype(int) % n_angle
    return torch.from_numpy(table[fields, angles]).permute(2, 0, 1).contiguous()


@DATASET_REGISTRY.register()
class PairedImageDataset_psfabd_readcsv(Dataset):
    def __init__(self, opt):
        self.opt = opt
        self.lq_root = Path(opt['dataroot_lq']).expanduser()
        self.gt_root = Path(opt['dataroot_gt']).expanduser()
        self.label_root = Path(opt['dataroot_label']).expanduser()
        self.abd_root = Path(opt['dataroot_abd']).expanduser()
        with Path(opt['csv_path']).expanduser().open(newline='', encoding='utf-8-sig') as file:
            self.paths = [(self.lq_root / row['lq_path'], self.gt_root / row['gt_path'])
                          for row in csv.DictReader(file)]
        if not self.paths:
            raise ValueError(f"No training pairs in {opt['csv_path']}")

    def __getitem__(self, index):
        lq_path, gt_path = self.paths[index]
        lq, gt = read_rgb(lq_path), read_rgb(gt_path)
        height, width = lq.shape[:2]
        if lq.shape != gt.shape:
            raise ValueError(f"RGB pair size mismatch: {lq_path} and {gt_path}")

        label = (self.label_root / f'{lq_path.stem}.txt').read_text().splitlines()[0].strip()
        table = torch.load(self.abd_root / label, map_location='cpu', weights_only=True)
        if table.ndim != 3 or table.shape[-1] != 67:
            raise ValueError(f"Expected a [field, angle, 67] PSF table: {label}")
        top, left, patch_h, patch_w = 0, 0, height, width
        if self.opt['phase'] == 'train':
            patch_h = patch_w = self.opt['gt_size']
            if min(height, width) < patch_h:
                raise ValueError(f"Input smaller than gt_size ({patch_h}): {lq_path}")
            top = random.randint(0, height - patch_h)
            left = random.randint(0, width - patch_w)
            crop = np.s_[top:top + patch_h, left:left + patch_w]
            lq, gt = lq[crop], gt[crop]
            if self.opt['use_flip'] and random.random() < 0.5:
                lq, gt = lq[:, ::-1], gt[:, ::-1]
            if self.opt['use_rot'] and random.random() < 0.5:
                lq, gt = lq[::-1], gt[::-1]
            if self.opt['use_rot'] and random.random() < 0.5:
                lq, gt = lq.transpose(1, 0, 2), gt.transpose(1, 0, 2)

        # Historical training queries the PSF table in the source image coordinates.
        psf = lookup_psfmap_patch(table.float().numpy(), top, left, patch_h, patch_w, height, width)
        return {'lq': img2tensor(lq), 'gt': img2tensor(gt), 'abd': psf,
                'lq_path': str(lq_path), 'gt_path': str(gt_path)}

    def __len__(self):
        return len(self.paths)
