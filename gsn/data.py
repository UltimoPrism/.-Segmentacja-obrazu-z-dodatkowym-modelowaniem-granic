import torch
import lightning as L
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from torchvision.transforms import InterpolationMode
class OxfordIITPetsDataModule(L.LightningDataModule):
    classes = datasets.OxfordIIITPet.classes
    def __init__(self, data_dir="data", batch_size=16, num_workers=2, val_size=700, seed=1234567890):
        super().__init__()
        self.save_hyperparameters()            # argumenty konstruktora -> self.hparams (i do loggera)
        self.image_transform = transforms.Compose([transforms.Resize((256, 256)),transforms.ToTensor(),transforms.Normalize(mean=(0.485, 0.456, 0.406),std=(0.229, 0.224, 0.225))])
        mask_transform = transforms.Compose([transforms.Resize((256, 256),interpolation=InterpolationMode.NEAREST),transforms.PILToTensor()])
    def prepare_data(self):                    # jeden proces: tylko pobranie plików
        datasets.OxfordIIITPet(self.hparams.data_dir, split="trainval",target_types="segmentation", download=True)
        datasets.OxfordIIITPet(self.hparams.data_dir, split="test",target_types="segmentation", download=True)
    def setup(self, stage=None):               # każdy proces: zbiory, podział, transformacje
        full = datasets.OxfordIIITPet(self.hparams.data_dir, split="trainval",target_types="segmentation", transform=self.image_transform, target_transform=self.mask_transform)
        generator = torch.Generator().manual_seed(self.hparams.seed)
        idx = torch.randperm(len(full), generator=generator).tolist()
        n_val = self.hparams.val_size
        self.train_set, self.val_set = Subset(full, idx[n_val:]), Subset(full, idx[:n_val])
        self.test_set = datasets.OxfordIIITPet(self.hparams.data_dir, split="test",target_types="segmentation", transform=self.image_transform, target_transform=self.mask_transform)
    def _loader(self, dataset, shuffle=False):
        return DataLoader(dataset, batch_size=self.hparams.batch_size, shuffle=shuffle, num_workers=self.hparams.num_workers)
    def train_dataloader(self):
        return self._loader(self.train_set, shuffle=True)
    def val_dataloader(self):
        return self._loader(self.val_set)
    def test_dataloader(self):
        return self._loader(self.test_set)
    def predict_dataloader(self):
        return self._loader(self.test_set)