import numpy as np
from scipy.fft import fft, ifft


class BandDecomposition:

    def __init__(self, fs=512):

        self.fs = fs

        self.bands = {
            "delta": (0,4),
            "theta": (4,8),
            "alpha": (8,13),
            "beta": (13,30),
            "gamma": (30,50),
            "high": (50,fs//2)
        }

    def decompose(self, signal):

        n = len(signal)

        X = fft(signal)

        freqs = np.fft.fftfreq(n,1/self.fs)

        outputs = []

        for band in self.bands.values():

            low,high = band

            mask = (np.abs(freqs)>=low) & (np.abs(freqs)<=high)

            X_band = X.copy()

            X_band[~mask] = 0

            band_signal = np.real(ifft(X_band))

            outputs.append(band_signal)

        return np.array(outputs)