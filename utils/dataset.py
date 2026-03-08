import torch
from torch.utils.data import Dataset
import numpy as np
import scipy.io as sio


class EEGDataset(Dataset):

    def __init__(self, clean, noisy, decomposer):

        self.clean = clean
        self.noisy = noisy
        self.decomposer = decomposer

    def __len__(self):

        return len(self.clean)

    def __getitem__(self, idx):

        clean = self.clean[idx]

        noisy = self.noisy[idx]

        bands = self.decomposer.decompose(noisy)

        bands = torch.FloatTensor(bands)

        clean = torch.FloatTensor(clean)

        return bands , clean


class EEGLoader:

    def __init__(self, clean_path, eog_path, emg_path):

        self.clean_path = clean_path
        self.eog_path = eog_path
        self.emg_path = emg_path

    def load(self):

        print("Loading dataset...")

        clean = np.load(self.clean_path)
        eog = np.load(self.eog_path)
        emg = np.load(self.emg_path)

        print("Clean shape:", clean.shape)
        print("EOG shape:", eog.shape)
        print("EMG shape:", emg.shape)

        return clean, eog, emg


def contaminate(clean,artifact,snr_db):

    Ps = np.mean(clean**2)
    Pn = np.mean(artifact**2)

    lam = np.sqrt(Ps/(Pn * 10**(snr_db/10)))

    noisy = clean + lam*artifact

    return noisy