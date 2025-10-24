import mne
import numpy as np
import matplotlib.pyplot as plt
import antropy as ant 
from scipy.stats import skew, kurtosis
file_path = "chb01_01.edf"
raw = mne.io.read_raw_edf(file_path, preload=True)
raw.filter(1., 50.)
data, times = raw[:, :]
channel_index = 0
sfreq = raw.info['sfreq']

start_time = 4.3
end_time = 4.7
start_sample = int(start_time * sfreq)
end_sample = int(end_time * sfreq)

signal = data[channel_index, start_sample:end_sample] * 1e6
mean_val = np.mean(signal)
std_val = np.std(signal)
var_val = np.var(signal)
rms_val = np.sqrt(np.mean(signal**2))
peak_to_peak = np.ptp(signal)
skewness = skew(signal)
kurtosis_val = kurtosis(signal)
approx_entropy = ant.app_entropy(signal)
sample_entropy = ant.sample_entropy(signal)
spectral_entropy = ant.spectral_entropy(signal, sfreq, method='welch')
permutation_entropy = ant.perm_entropy(signal, normalize=True)

print("\n===== Extracted Features (4.3–4.7 s) =====")
print(f"Mean: {mean_val:.4f}")
print(f"Std Dev: {std_val:.4f}")
print(f"Variance: {var_val:.4f}")
print(f"RMS: {rms_val:.4f}")
print(f"Peak-to-Peak: {peak_to_peak:.4f}")
print(f"Skewness: {skewness:.4f}")
print(f"Kurtosis: {kurtosis_val:.4f}")
print(f"Approx Entropy: {approx_entropy:.4f}")
print(f"Sample Entropy: {sample_entropy:.4f}")
print(f"Spectral Entropy: {spectral_entropy:.4f}")
print(f"Permutation Entropy: {permutation_entropy:.4f}")

plt.figure(figsize=(10,5))
plt.plot(np.linspace(start_time, end_time, len(signal)), signal)
plt.xlabel("Time (s)")
plt.ylabel("Amplitude (µV)")
plt.title(f"EEG Segment ({raw.ch_names[channel_index]}) – {start_time}s to {end_time}s")
plt.grid(True)
plt.show()
