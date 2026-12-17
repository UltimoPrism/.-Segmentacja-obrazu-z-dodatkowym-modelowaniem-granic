import torch
import numpy as np
import torch.nn as nn
import time
import matplotlib.pyplot as plt
from dataset import load_img_pair, load_values
import torch.nn.functional as F


# Moje pomocne źródła
'''
https://medium.com/data-science/cook-your-first-u-net-in-pytorch-b3297a844cf3
https://debuggercafe.com/wp-content/uploads/2023/02/unet-from-scratc-using-pytorch-architecture.png
https://www.geeksforgeeks.org/machine-learning/u-net-architecture-explained/
'''

device = "cuda" if torch.cuda.is_available() else "cpu"

BATCH = 16
EPOCHS = 1
LR = 1e-3
seed=42
np.random.seed(seed)
torch.manual_seed(seed)


class UNET(nn.Module):
    def __init__(self, n=3):
        super().__init__()
        self.down1 = self.double_convolution_down( 3, 32) # jak za mała to wejście wyjście x2 ale może odpalić na gpu a nie cpu małym laptopiku
        self.pool1 = nn.MaxPool2d(2)
        self.down2 = self.double_convolution_down(32, 64)
        self.pool2 = nn.MaxPool2d(2)
        self.down3 = self.double_convolution_down( 64, 128)
        self.pool3 = nn.MaxPool2d(2)
        self.down4 = self.double_convolution_down(128, 256)
        self.pool4 = nn.MaxPool2d(2)

        self.bottom = self.double_convolution_down(256, 512)

        self.up1 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2) # stride 2 żeby upsample jakby
        self.pool5 = self.double_convolution_down(512,256)

        self.up2 = nn.ConvTranspose2d(256,128, kernel_size=2, stride=2)
        self.pool6 = self.double_convolution_down( 256,128)

        self.up3 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.pool7 = self.double_convolution_down( 128, 64)
        self.up4 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.pool8 = self.double_convolution_down(64, 32)

        self.out = nn.Conv2d(32, n, kernel_size=1)

    def forward(self, input):
        warstwa1 = self.down1(input)
        warstwa2 = self.down2(self.pool1(warstwa1))
        warstwa3 = self.down3(self.pool2(warstwa2))
        warstwa4 = self.down4(self.pool3(warstwa3))

        input = self.bottom(self.pool4(warstwa4))

        input = self.pool5(torch.cat([warstwa4, self.up1(input)], dim=1) )# połączenie wejścia z bloku naprzeciwko down i up i robi sie U
        input = self.pool6(torch.cat([warstwa3, self.up2(input)], dim=1))
        input = self.pool7(torch.cat([warstwa2, self.up3(input)], dim=1))
        input = self.pool8(torch.cat([warstwa1, self.up4(input)], dim=1))
        return self.out(input)

    @staticmethod
    def double_convolution_down( inchannel, outchannel):
        return nn.Sequential(
            nn.Conv2d(kernel_size=3, in_channels=inchannel, out_channels=outchannel, padding=1),
            # z 3x3 zmieniałobysie na 2x2 bez padding 1
            nn.ReLU(),
            nn.Conv2d(kernel_size=3, in_channels=outchannel, out_channels=outchannel, padding=1),
            # z 3x3 zmieniałobysie na 2x2 bez padding 1
            nn.ReLU(),
            # nn.MaxPool2d(2)
        )


def train_epoch(model, X,y, lossf, optimizer):
    model.train()
    permutation = torch.randperm(len(X))
    total_loss = 0.0
    for i in range(0, len(X), BATCH):
        idx = permutation[i:i+BATCH]
        xb,yb=X[idx].to(device), y[idx].to(device)
        logits = model(xb)
        loss=lossf(logits, yb)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss+= loss.item()* len(idx)
    return total_loss/len(X)

@torch.no_grad()
def evaluate(model, X, y, lossf, n=3):
    model.eval()
    total_loss = 0.0
    inter, union, pred_sum, true_sum = torch.zeros(n), torch.zeros(n), torch.zeros(n), torch.zeros(n)
    correct = 0
    for i in range(0, len(X), BATCH):
        xb,yb=X[i:i+BATCH].to(device), y[i:i+BATCH].to(device)
        logits = model(xb)
        total_loss+= lossf(logits, yb).item()* len(xb)
        pred = logits.argmax(dim=1)
        correct += (pred==yb).sum().item()
        for c in range(n): # liczone po calym secie a nie srednia z batchy
            p, t = pred == c, yb == c
            inter[c] += (p & t).sum().item()
            union[c] += (p | t).sum().item()
            pred_sum[c] += p.sum().item()
            true_sum[c] += t.sum().item()
    iou = inter / union.clamp(min=1)
    dice = 2*inter / (pred_sum + true_sum).clamp(min=1)
    return {
        'loss': total_loss/len(X),
        'pixel_acc': correct / y.numel(),
        'mIoU': iou.mean().item(),
        'Dice': dice.mean().item(),
        'IoU_per_class': iou.tolist(),
    }

def show_predictions(model, X, y, k=4, path='predykcje.png'):
    model.eval()
    with torch.no_grad():
        pred = model(X[:k].to(device)).argmax(dim=1).cpu()
    fig, ax = plt.subplots(k, 3, figsize=(9, 3*k))
    for i in range(k):
        ax[i,0].imshow(X[i].permute(1,2,0)) # z powrotem kanały na koniec dla matplotliba
        ax[i,1].imshow(y[i], vmin=0, vmax=2)
        ax[i,2].imshow(pred[i], vmin=0, vmax=2)
        for a in ax[i]: a.axis('off')
    ax[0,0].set_title('obraz'), ax[0,1].set_title('trimap'), ax[0,2].set_title('predykcja')
    plt.tight_layout()
    plt.savefig(path)
    plt.show()

def main():
    X_train, y_train, X_val, y_val, X_test, y_test = load_values(limit=10)

    model = UNET().to(device)
    param =0
    for p in model.parameters():
        if p.requires_grad:
            param+= p.numel()
    print(f"Liczba parametrów modelu UNet:{param}")
    best_miou=0.0
    bez_poprawy=0

    lossf = nn.CrossEntropyLoss()
    optimizer=torch.optim.Adam(model.parameters(), lr=LR)

    for epoch in range(EPOCHS):
        start_time = time.time()
        train_loss = train_epoch(model,X_train,y_train,lossf,optimizer)
        val = evaluate(model,X_val,y_val, lossf,3)
        end_time=round(time.time()-start_time, 1)

        print(f"Epoka:{epoch+1}/{EPOCHS} | train loss {round(train_loss, 8)} | val loss {round(val['loss'],4)} | "
              f"pixel acc {round(val['pixel_acc'],4)} | mIoU {round(val['mIoU'],4)} | dice {round(val['Dice'],4)} | {end_time}s")
        if val["mIoU"] >best_miou:
            best_miou=val["mIoU"]
            torch.save(model.state_dict(), 'UNet_best.pt')
            bez_poprawy=0
        else:
            bez_poprawy+=1
            print(f"Bez poprawy: {bez_poprawy}/5")

        if bez_poprawy>=5:
            print(f"--- Early stopping Epoka:{epoch}")
            break

if __name__=='__main__':
    main()
