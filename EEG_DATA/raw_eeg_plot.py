import mne
import matplotlib.pyplot as plt

# ===== Step 1: Load EEG file =====
file_path = "chb01_01.edf"   # <-- Replace with your EDF file path
raw = mne.io.read_raw_edf(file_path, preload=True)

print("EEG Info:")
print(raw.info)  # Displays channel info, sampling rate, etc.

# ===== Step 2: Preprocess =====
raw.filter(1., 50.)  # Band-pass filter between 1–50 Hz

# ===== Step 3: Plot interactive EEG signals =====
raw.plot(duration=10, n_channels=5, scalings='auto', title='EEG Signals')

# ===== Step 4: Extract data =====
data, times = raw[:, :]  
print("Data shape:", data.shape)
print("Time shape:", times.shape)

# ===== Step 5: Plot single channel =====
channel_index = 0  # Example: first channel
plt.figure(figsize=(12, 6))
plt.plot(times, data[channel_index], color='blue')
plt.xlabel("Time (s)")
plt.ylabel("Amplitude (µV)")
plt.title(f"EEG Signal - {raw.ch_names[channel_index]}", fontsize=14, weight='bold')

# ===== Step 6: Add Patient Info INSIDE the Graph =====
patient_name = "Patient: John"
patient_age = "Age: 16"
patient_gender = "Gender: Male"

# Combine text line
patient_info = f"{patient_name}   |   {patient_age}   |   {patient_gender}"

# Add the text below the x-axis *inside* the graph
plt.text(
    x=times[len(times)//2],  # position roughly at middle of x-axis
    y=min(data[channel_index]) * 1.1,  # slightly below the minimum amplitude
    s=patient_info,
    fontsize=12,
    color='darkred',
    ha='center'
)

plt.tight_layout()
plt.show()
