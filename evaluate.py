import torch
import numpy as np

from utils.metrics import rrmse_t,rrmse_s,correlation


def evaluate(model,loader):

    model.eval()

    rrmset=[]
    rrmess=[]
    cc=[]

    with torch.no_grad():

        for x,y in loader:

            pred = model(x).cpu().numpy()
            y = y.numpy()

            for i in range(len(pred)):

                rrmset.append(rrmse_t(pred[i],y[i]))
                rrmess.append(rrmse_s(pred[i],y[i]))
                cc.append(correlation(pred[i],y[i]))

    print("RRMSEt:",np.mean(rrmset))
    print("RRMSEs:",np.mean(rrmess))
    print("CC:",np.mean(cc))