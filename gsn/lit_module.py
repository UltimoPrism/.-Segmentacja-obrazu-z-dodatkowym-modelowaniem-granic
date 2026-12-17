import torch
import torch.nn as nn
import torch.nn.functional as F
import torchmetrics
import lightning as L

def dice_bce_loss(pred, target, valid):
    target = target.float()
    valid = valid.float()
    bce_map = F.binary_cross_entropy_with_logits(pred, target, reduction="none")
    bce = (bce_map * valid).sum() / valid.sum().clamp_min(1)
    prob = torch.sigmoid(pred)
    smooth = 1e-6
    intersection = (prob * target * valid).sum(dim=(2, 3))
    denominator = ((prob * valid).sum(dim=(2, 3))+(target * valid).sum(dim=(2, 3)))
    dice = (2 * intersection + smooth) / (denominator + smooth)
    return bce + (1 - dice.mean())
def make_edge_target(mask):
    dilated = F.max_pool2d(mask, 3, stride=1, padding=1)
    eroded = -F.max_pool2d(-mask, 3, stride=1, padding=1)
    return ((dilated - eroded) > 0).float()
class LitClassifier(L.LightningModule):
    def __init__(self, net: nn.Module, lr: float = 1e-3, edge_weight: float = 0.3):
        super().__init__()
        self.save_hyperparameters(ignore=["net"])
        self.net = net
        self.train_dice = torchmetrics.classification.BinaryF1Score()
        self.val_dice = torchmetrics.classification.BinaryF1Score()
        self.test_dice = torchmetrics.classification.BinaryF1Score()
    def forward(self, x):
        mask_logits, edge_logits = self.net(x)
        return mask_logits, edge_logits
    def _shared_step(self, batch):
        image, trimap = batch
        mask_gt = (trimap == 1).float()
        edge_gt = (trimap == 3).float()
        valid = (trimap != 3).float()
        mask_pred, edge_pred = self(image)
        mask_loss = dice_bce_loss(mask_pred, mask_gt, valid)
        edge_loss = F.binary_cross_entropy_with_logits(edge_pred, edge_gt)
        loss = mask_loss + self.hparams.edge_weight * edge_loss
        return loss, mask_loss, edge_loss, mask_pred, mask_gt, valid                                          
    def training_step(self, batch, batch_idx):
        loss, mask_loss, edge_loss, mask_pred, mask_gt, valid = self._shared_step(batch)
        mask_prob = torch.sigmoid(mask_pred)
        self.train_dice(mask_prob[valid.bool()], mask_gt[valid.bool()].int())
        self.log("train_loss", loss, prog_bar=True) # wartość z każdego kroku
        self.log("train_mask_loss", mask_loss)
        self.log("train_edge_loss", edge_loss)
        self.log("train_dice", self.train_dice, on_step=False, on_epoch=True)
        return loss # Lightning zrobi backward() i krok optymalizatora
    def validation_step(self, batch, batch_idx):
        loss, mask_loss, edge_loss, mask_pred, mask_gt, valid = self._shared_step(batch)
        mask_prob = torch.sigmoid(mask_pred)
        self.val_dice(mask_prob[valid.bool()], mask_gt[valid.bool()].int())
        self.log("val_loss", loss, prog_bar=True) # średnia z epoki
        self.log("val_mask_loss", mask_loss)
        self.log("val_edge_loss", edge_loss)
        self.log("val_dice", self.val_dice, prog_bar=True)
        return loss
    def test_step(self, batch, batch_idx):
        loss, mask_loss, edge_loss, mask_pred, mask_gt, valid = self._shared_step(batch)
        mask_prob = torch.sigmoid(mask_pred)
        self.test_dice(mask_prob[valid.bool()], mask_gt[valid.bool()].int())
        self.log("test_loss", loss)
        self.log("test_dice", self.test_dice)
    def predict_step(self, batch, batch_idx):
        image, _ = batch
        mask_pred, edge_pred = self(image)
        mask_prob = torch.sigmoid(mask_pred)
        edge_prob = torch.sigmoid(edge_pred)
        return mask_prob, edge_prob
    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(),lr=self.hparams.lr)    
