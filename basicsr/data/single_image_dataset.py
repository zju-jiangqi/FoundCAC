from pathlib import Path

from torch.utils.data import Dataset

from basicsr.utils.img_util import img2tensor, read_rgb
from basicsr.utils.registry import DATASET_REGISTRY


IMAGE_SUFFIXES = {'.png', '.jpg', '.jpeg', '.bmp', '.webp', '.tif', '.tiff'}


@DATASET_REGISTRY.register()
class SingleImageDataset(Dataset):
    def __init__(self, opt):
        self.opt = opt
        root = Path(opt['dataroot_lq'])
        self.paths = [root] if root.is_file() else sorted(
            path for path in root.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
        if not self.paths:
            raise ValueError(f"No input images in {root}")
        if len({path.stem for path in self.paths}) != len(self.paths):
            raise ValueError(f"Input filenames in {root} must have distinct stems")

    def __getitem__(self, index):
        path = self.paths[index]
        return {'lq': img2tensor(read_rgb(path)), 'lq_path': str(path)}

    def __len__(self):
        return len(self.paths)
