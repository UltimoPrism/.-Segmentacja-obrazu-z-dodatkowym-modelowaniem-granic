import torch
import torch.nn as nn
import torch.nn.functional as F

class BoundaryUNet(nn.Module):
    def __init__(self, unet_body, feature_channels):
        super().__init__()
        self.unet_body = unet_body
        self.mask_head = nn.Conv2d(feature_channels, 1, kernel_size=1)
        self.edge_head = nn.Conv2d(feature_channels, 1, kernel_size=1)   
    def forward(self, x):
        features = self.unet_body(x)
        mask_logits = self.mask_head(features)
        edge_logits = self.edge_head(features)
        return mask_logits, edge_logits

    
