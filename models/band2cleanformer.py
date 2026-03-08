import torch
import torch.nn as nn

from .cnn_encoder import CNNEncoder


class PositionalEncoding(nn.Module):

    def __init__(self,d_model,max_len=5000):

        super().__init__()

        pe = torch.zeros(max_len,d_model)

        position = torch.arange(0,max_len).unsqueeze(1).float()

        div = torch.exp(torch.arange(0,d_model,2).float() * -(torch.log(torch.tensor(10000.0))/d_model))

        pe[:,0::2] = torch.sin(position*div)
        pe[:,1::2] = torch.cos(position*div)

        self.register_buffer("pe",pe.unsqueeze(0))

    def forward(self,x):

        return x + self.pe[:,:x.size(1),:]


class Band2CleanFormer(nn.Module):

    def __init__(self,hidden=64,nhead=8,layers=4):

        super().__init__()

        self.encoder = CNNEncoder(6,hidden)

        self.pos = PositionalEncoding(hidden)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=nhead,
            batch_first=True
        )

        self.transformer = nn.TransformerEncoder(enc_layer,layers)

        self.head = nn.Conv1d(hidden,1,1)

    def forward(self,x):

        x = self.encoder(x)

        x = x.transpose(1,2)

        x = self.pos(x)

        x = self.transformer(x)

        x = x.transpose(1,2)

        x = self.head(x)

        return x.squeeze(1)