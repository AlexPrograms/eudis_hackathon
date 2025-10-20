# synth_iq.py
import numpy as np
def write_iq(filename, s, scale=0.6):
    # expects complex64 samples - convert to uint8 interleaved (0..255)
    I = np.clip(np.real(s)*scale, -1,1)
    Q = np.clip(np.imag(s)*scale, -1,1)
    Iu = np.uint8((I*127.0)+128)
    Qu = np.uint8((Q*127.0)+128)
    interleaved = np.empty((Iu.size+Qu.size,), dtype=np.uint8)
    interleaved[0::2] = Iu
    interleaved[1::2] = Qu
    interleaved.tofile(filename)

fs = 2_000_000
t = np.arange(0,1.0,1/fs)
# create a short OFDM-like burst: sum of sinusoids at two frequencies
s = 0.7*np.exp(1j*2*np.pi*10000*t) * (np.sin(2*np.pi*5*t)>0)  # gated tone
write_iq("captures/synth_burst.iq", s)
