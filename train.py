import torch
import yaml
import numpy as np

from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split

from utils.dataset import EEGLoader,EEGDataset,contaminate
from utils.band_decomposition import BandDecomposition
from models.band2cleanformer import Band2CleanFormer


with open("MainCode/config.yaml") as f:
    cfg = yaml.safe_load(f)


device = "cuda" if torch.cuda.is_available() else "cpu"


loader = EEGLoader(
    cfg["data"]["clean"],
    cfg["data"]["eog"],
    cfg["data"]["emg"]
)

clean, eog, emg = loader.load()


noisy = []

for i in range(len(clean)):

    art = eog[i % len(eog)]

    noisy.append(contaminate(clean[i],art,-5))


noisy = np.array(noisy)


Xtrain,Xtest,Ytrain,Ytest = train_test_split(
    noisy,
    clean,
    test_size=0.2
)


decomposer = BandDecomposition(cfg["sampling_rate"])


trainset = EEGDataset(Ytrain,Xtrain,decomposer)

trainloader = DataLoader(trainset,batch_size=cfg["batch_size"],shuffle=True)


model = Band2CleanFormer().to(device)

optim = torch.optim.Adam(model.parameters(),lr=cfg["learning_rate"])

loss_fn = torch.nn.MSELoss()


for epoch in range(cfg["epochs"]):

    model.train()

    total = 0

    for x,y in trainloader:

        x = x.to(device)
        y = y.to(device)

        optim.zero_grad()

        out = model(x)

        loss = loss_fn(out,y)

        loss.backward()

        optim.step()

        total += loss.item()

    print("Epoch",epoch,"Loss",total/len(trainloader))


torch.save(model.state_dict(),"model.pth")