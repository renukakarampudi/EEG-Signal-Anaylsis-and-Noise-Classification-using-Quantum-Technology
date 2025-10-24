import os
import mne
import numpy as np
import pandas as pd
from scipy.stats import entropy
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# ---------- Helper function ----------
def compute_features_per_channel(raw):
    """
    Compute features per channel: mean, variance, Shannon entropy.
    Each channel becomes a separate sample.
    """
    data = raw.get_data()  # shape: (n_channels, n_samples)
    features_list = []

    for channel_data in data:
        mean_val = np.mean(channel_data)
        var_val = np.var(channel_data)
        hist, _ = np.histogram(channel_data, bins=50, density=True)
        hist += 1e-6  # avoid zeros
        entropy_val = entropy(hist)
        features_list.append([mean_val, var_val, entropy_val])
    return features_list

# ---------- File paths and labels ----------
files = [
    r"C:\Users\WorkSpace\OneDrive\Desktop\EEG_DATA\chb01_01.edf",
    r"C:\Users\WorkSpace\OneDrive\Desktop\EEG_DATA\S001R01.edf",
    r"C:\Users\WorkSpace\OneDrive\Desktop\EEG_DATA\chb01_03.edf",
    r"C:\Users\WorkSpace\OneDrive\Desktop\EEG_DATA\S001R05.edf"
]

# Assign class labels for each file
labels_list = [0, 1, 0, 1]  # 0 = chb01, 1 = S001

all_features = []
all_labels = []
all_files = []
all_channels = []

# ---------- Process each file ----------
for file_path, file_label in zip(files, labels_list):
    if not os.path.exists(file_path):
        print(f"❌ File not found: {file_path}")
        continue

    print(f"🔹 Processing: {file_path}")
    raw = mne.io.read_raw_edf(file_path, preload=True, verbose=False)
    raw.filter(1., 50.)

    # Compute features for all channels
    features_per_channel = compute_features_per_channel(raw)

    for ch_idx, feats in enumerate(features_per_channel):
        all_features.append(feats)
        all_labels.append(file_label)
        all_files.append(os.path.basename(file_path))
        all_channels.append(raw.ch_names[ch_idx])

# ---------- Convert to DataFrame ----------
df = pd.DataFrame(all_features, columns=["Mean", "Variance", "Entropy"])
df["Label"] = all_labels
df["File"] = all_files
df["Channel"] = all_channels

print("\n✅ DataFrame created successfully:")
print(df.head())
print(f"\nTotal samples: {len(df)}")

# ---------- Train/Test Split ----------
X = df[["Mean", "Variance", "Entropy"]]
y = df["Label"]

if len(df) < 2:
    raise ValueError("❌ Not enough samples to split for training/testing!")

# Split data (50% test if dataset is small)
test_size = 0.3 if len(df) >= 10 else 0.5
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=test_size, random_state=42, stratify=y if len(df) >= 4 else None
)

# ---------- Train Random Forest ----------
clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X_train, y_train)

# ---------- Evaluate ----------
y_pred = clf.predict(X_test)
print("\n✅ Model Evaluation Results:")
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# ---------- Save features to Excel ----------
excel_path = r"C:\Users\WorkSpace\OneDrive\Desktop\EEG_DATA\EEG_Feature_Report.xlsx"
os.makedirs(os.path.dirname(excel_path), exist_ok=True)
df.to_excel(excel_path, index=False)
print(f"\n✅ Features per channel saved to Excel:\n{excel_path}")
