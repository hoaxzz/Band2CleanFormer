import torch.nn as nn


class CNNEncoder(nn.Module):

    def __init__(self,in_channels=6,hidden=64):

        super().__init__()

        self.net = nn.Sequential(

            nn.Conv1d(in_channels,hidden,3,padding=1),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),

            nn.Conv1d(hidden,hidden,3,padding=1),
            nn.BatchNorm1d(hidden),
            nn.ReLU()

        )

    def forward(self,x):

        return self.net(x)