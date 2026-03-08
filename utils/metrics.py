import numpy as np
from scipy.fft import fft


def rrmse_t(pred,clean):

    return np.sqrt(np.mean((pred-clean)**2)) / np.sqrt(np.mean(clean**2))


def rrmse_s(pred,clean):

    p1 = np.abs(fft(pred))
    p2 = np.abs(fft(clean))

    return np.sqrt(np.mean((p1-p2)**2)) / np.sqrt(np.mean(p2**2))


def correlation(pred,clean):

    return np.corrcoef(pred,clean)[0,1]