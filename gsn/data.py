import torch
import lightning as L
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


class OxfordIITPetsDataModule(L.LightningDataModule):
    classes = datasets.OxfordIIITPet.classes   # nazwy 10 klas

    def __init__(self, data_dir="data", batch_size=128, num_workers=2, val_size=10_000, seed=42):
        super().__init__()
        self.save_hyperparameters()            # argumenty konstruktora -> self.hparams (i do loggera)
        self.transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.2860,), (0.3530,))])

    def prepare_data(self):                    # jeden proces: tylko pobranie plików
        datasets.OxfordIIITPet(self.hparams.data_dir, train=True, download=True)
        datasets.OxfordIIITPet(self.hparams.data_dir, train=False, download=True)

    def setup(self, stage=None):               # każdy proces: zbiory, podział, transformacje
        full = datasets.OxfordIIITPet(self.hparams.data_dir, train=True, transform=self.transform)
        generator = torch.Generator().manual_seed(self.hparams.seed)
        idx = torch.randperm(len(full), generator=generator).tolist()
        n_val = self.hparams.val_size
        self.train_set, self.val_set = Subset(full, idx[n_val:]), Subset(full, idx[:n_val])
        self.test_set = datasets.OxfordIIITPet(self.hparams.data_dir, train=False, transform=self.transform)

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