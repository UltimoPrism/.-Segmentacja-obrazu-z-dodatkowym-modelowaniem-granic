import torch
import numpy as np
import torch.nn as nn
from dataset import load_img_pair, load_values
import torch.nn.functional as F


# Moje pomocne źródła
'''
https://medium.com/data-science/cook-your-first-u-net-in-pytorch-b3297a844cf3
https://debuggercafe.com/wp-content/uploads/2023/02/unet-from-scratc-using-pytorch-architecture.png
https://www.geeksforgeeks.org/machine-learning/u-net-architecture-explained/
'''

device = "cuda" if torch.cuda.is_available() else "cpu"

seed=42
np.random.seed(seed)
torch.manual_seed(seed)


class UNET(nn.Module):
    def __init__(self, n=3):
        super().__init__()
        self.down1 = self.double_convolution_down(self, 3, 32) # jak za mała to wejście wyjście x2 ale może odpalić na gpu a nie cpu małym laptopiku
        self.pool1 = nn.MaxPool2d(2)
        self.down2 = self.double_convolution_down(self, 32, 64)
        self.pool2 = nn.MaxPool2d(2)
        self.down3 = self.double_convolution_down(self, 64, 128)
        self.pool3 = nn.MaxPool2d(2)
        self.down4 = self.double_convolution_down(self, 128, 256)
        self.pool4 = nn.MaxPool2d(2)

        self.bottom = self.double_convolution_down(256, 512)

        self.up1 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2) # stride 2 żeby upsample jakby
        self.pool5 = self.double_convolution_down(self,512,256)

        self.up2 = nn.ConvTranspose2d(256,128, kernel_size=2, stride=2)
        self.pool5 = self.double_convolution_down(self, 256,128)

        self.up3 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.pool6 = self.double_convolution_down(self, 128, 64)
        self.up4 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.pool7 = self.double_convolution_down(self, 64, 32)

        self.out = nn.Conv2d(32, n, kernel_size=1)

    def forward(self, input):
        warstwa1 = self.down1(input)
        warstwa2 = self.down2(self.pool1(warstwa1))
        warstwa3 = self.down3(self.pool2(warstwa2))
        warstwa4 = self.down4(self.pool3(warstwa3))

        input = self.bottom(self.pool4(warstwa4))

        input = self.down4(torch.cat([warstwa4, self.up1]), dim=1) # połączenie wejścia z bloku naprzeciwko down i up i robi sie U
        input = self.down3(torch.cat([warstwa3, self.up2]), dim=1)
        input = self.down2(torch.cat([warstwa2, self.up3]), dim=1)
        input = self.down1(torch.cat([warstwa1, self.up4]), dim=1)
        return self.out(input)

    @staticmethod
    def double_convolution_down(self, inchannel, outchannel):
        return nn.Sequential(
            nn.Conv2d(kernel_size=3, in_channels=inchannel, out_channels=outchannel, padding=1),
            # z 3x3 zmieniałobysie na 2x2 bez padding 1
            nn.ReLU(),
            nn.Conv2d(kernel_size=3, in_channels=inchannel, out_channels=outchannel, padding=1),
            # z 3x3 zmieniałobysie na 2x2 bez padding 1
            nn.ReLU(),
            # nn.MaxPool2d(2)
        )


def train_epoch(model, X,y, lossf, optimizer):
    model.train()
    permutation = torch.randperm(len(X))
    total_loss = 0.0
    for i in range(0, len(X), 16):
        idx = permutation[i:i+16]
        xb,yb=X[idx].to(device), y[idx].to(device)
        logits = model(xb)
        loss=lossf(logits, yb)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss+= loss.item()* len(idx)
    return total_loss/len(X)


def main():
    X_train, y_train, X_val, y_val, X_test, y_test = load_values(limit=10)
    print(len(X_train))


