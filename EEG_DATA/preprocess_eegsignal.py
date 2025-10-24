import mne
import matplotlib.pyplot as plt
import numpy as np
files = ["chb01_01.edf", "S001R01.edf", "chb01_03.edf", "S001R05.edf"]
channel_index = 0
start_time = 5
end_time = 6
fig, axes = plt.subplots(len(files), 1, figsize=(10, 12), sharex=True)
if len(files) == 1:
    axes = [axes]
for i, file_path in enumerate(files):
    print(f"\nProcessing file: {file_path}")
    raw = mne.io.read_raw_edf(file_path, preload=True, verbose=False)
    raw.filter(1., 50.)
    data, times = raw[:, :]
    sfreq = raw.info['sfreq']
    start_sample = int(start_time * sfreq)
    end_sample = int(end_time * sfreq)
    data_segment = data[channel_index, start_sample:end_sample] * 1e6 
    time_segment = times[start_sample:end_sample]
    axes[i].plot(time_segment, data_segment, color='b')
    axes[i].set_ylabel("Amplitude (µV)")
    axes[i].set_title(f"{file_path} ({raw.ch_names[channel_index]}) – {start_time}s to {end_time}s")
    axes[i].grid(True)
axes[-1].set_xlabel("Time (s)")
plt.suptitle("EEG Comparison of 4 Files (Channel 1)", fontsize=14)
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.show()
