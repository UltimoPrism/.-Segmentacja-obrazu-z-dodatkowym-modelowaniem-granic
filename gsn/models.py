import torch
import torch.nn as nn
import torch.nn.functional as F


def dice_bce_loss(pred, target):

    bce = F.binary_cross_entropy_with_logits(
        pred, target.float()
    )

    prob = torch.sigmoid(pred)

    smooth = 1e-6

    intersection = (prob * target).sum(dim=(2, 3))
    denominator = (
        prob.sum(dim=(2, 3)) +
        target.sum(dim=(2, 3))
    )

    dice = (2 * intersection + smooth) / (
        denominator + smooth
    )

    dice_loss = 1 - dice.mean()

    return bce + dice_loss

class BoundaryUNet(nn.Module):
    def __init__(self, unet_body, feature_channels):
        super().__init__()

        self.unet_body = unet_body

        self.mask_head = nn.Conv2d(
            feature_channels, 1, kernel_size=1
        )

        self.edge_head = nn.Conv2d(
            feature_channels, 1, kernel_size=1
        )   
    def forward(self, x):
        features = self.unet_body(x)
        mask_logits = self.mask_head(features)
        edge_logits = self.edge_head(features)
        return mask_logits, edge_logits
    def make_edge_target(mask):
        dilated = F.max_pool2d(mask, 3, stride=1, padding=1)
        eroded = F.max_pool2d(-mask, 3, stride=1, padding=1)
        return ((dilated - eroded) > 0).float()
    mask_pred, edge_pred = model(image)
    edge_gt = make_edge_target(mask_gt)
    
    loss = (
        dice_bce_loss(mask_pred, mask_gt)+ 0.3 * F.binary_cross_entropy_with_logits(edge_pred, edge_gt)
    )
