import mne
import numpy as np
import pandas as pd
from scipy.stats import skew, kurtosis
import os
files = [
    r"C:\Users\WorkSpace\OneDrive\Desktop\EEG_DATA\chb01_01.edf",
    r"C:\Users\WorkSpace\OneDrive\Desktop\EEG_DATA\S001R01.edf",
    r"C:\Users\WorkSpace\OneDrive\Desktop\EEG_DATA\S001R05.edf",
    r"C:\Users\WorkSpace\OneDrive\Desktop\EEG_DATA\chb01_03.edf"
]
def compute_features(signal, sampling_rate=256):

    signal = signal - np.mean(signal)
    signal = signal / (np.std(signal) + 1e-8)

    
    hist, _ = np.histogram(signal, bins=50, density=True)
    hist = hist[hist > 0]
    shannon = -np.sum(hist * np.log2(hist))

     
    sk = skew(signal)
    kur = kurtosis(signal)

     
    if shannon < 2:
        quality = "Poor"
        reason = "Low entropy — likely flat signal or regular pattern (e.g., eye blink or electrode disconnected)"
    elif shannon > 8:
         
        freq_content = np.fft.rfft(signal)
        freqs = np.fft.rfftfreq(len(signal), d=1.0/sampling_rate)
        high_freq_power = np.sum(np.abs(freq_content[freqs > 30])**2)
        total_power = np.sum(np.abs(freq_content)**2)
        high_freq_ratio = high_freq_power / (total_power + 1e-8)

        if high_freq_ratio > 0.5:
            reason = "High entropy — likely muscle artifacts (EMG) or sharp spikes"
        else:
            reason = "High entropy — possible movement artifacts or environmental noise"
        quality = "Poor"
    else:
        quality = "Good"
        reason = "Normal brain signal"

    return shannon, sk, kur, quality, reason
 
all_records = []

for file_path in files:
    if not os.path.exists(file_path):
        print(f" File not found: {file_path}")
        continue

    
    base_name = os.path.basename(file_path).replace(".edf", "")
    patient_name = base_name
    patient_id = base_name.split("_")[0]   

   
    raw = mne.io.read_raw_edf(file_path, preload=True)
    raw.filter(1., 50.)  

   
    data, times = raw[:, :]
    channel_names = raw.ch_names

     
    def standardize_channel_name(ch_name):
        if "-" in ch_name:
            return ch_name   
        else:
            return f"{ch_name}_ref"   
    channel_names = [standardize_channel_name(ch) for ch in channel_names]

    
    for i, ch in enumerate(channel_names):
        sig = data[i]
        sh, sk, kur, quality, reason = compute_features(sig, sampling_rate=int(raw.info['sfreq']))
        all_records.append([patient_name, patient_id, ch, sh, sk, kur, quality, reason])

 
df = pd.DataFrame(all_records, columns=[
    "Patient_Name", "Patient_ID", "Channel", "Entropy", "Skewness", "Kurtosis", "Signal_Quality", "Reason"
])
 
print(df)
df.to_excel(r"C:\Users\WorkSpace\OneDrive\Desktop\EEG_DATA\EEG_Feature_Report_AllPatients.xlsx", index=False)
print("\n Combined report saved as 'EEG_Feature_Report_AllPatients.xlsx'")
