import torch
import numpy as np
import pandas as pd
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.optim as optim
from torchvision import datasets, models
import cv2
import args

# Moje pomocne źródła
'''
https://medium.com/data-science/cook-your-first-u-net-in-pytorch-b3297a844cf3
https://debuggercafe.com/wp-content/uploads/2023/02/unet-from-scratc-using-pytorch-architecture.png
'''

if not args.disable_cuda and torch.cuda.is_available():
    args.device = torch.device('cuda')                      
else:                                                      
    args.device = torch.device('cpu')

seed=42
np.random.seed(seed)
torch.manual_seed(seed)


class UNet(nn.Module):
    def __init__(self, n_classes):
        super.__init__()
        
        
        
    

def main():
    pass