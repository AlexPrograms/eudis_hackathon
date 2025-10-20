# noise_iq.py
import numpy as np
fs = 2_000_000
N = fs*1
s = (np.random.randn(N) + 1j*np.random.randn(N)) / np.sqrt(2)
I = np.uint8(np.clip(np.real(s)*60+128, 0, 255))
Q = np.uint8(np.clip(np.imag(s)*60+128, 0, 255))
inter = np.empty(I.size+Q.size, np.uint8); inter[0::2]=I; inter[1::2]=Q
inter.tofile("captures/noise_01.iq")
