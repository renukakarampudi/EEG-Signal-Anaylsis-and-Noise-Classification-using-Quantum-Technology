
# --- Imports ---
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from qiskit import QuantumCircuit
import matplotlib.pyplot as plt

# --- EEG feature data (from your table) ---
data = {
    'Channel': ['chb01_01','chb01_02','chb01_03','chb01_04','chb01_05','chb01_06','chb01_07'],
    'Skewness': [0.46, 0.71, -0.03, 0.17, 0.78, -0.03, 0.45],
    'Kurtosis': [0.57, 1.13, 0.67, 1.47, 1.24, -0.49, 0.13],
    'Entropy':  [2.01, 2.10, 1.83, 3.69, 3.53, 4.12, 1.83],
}
df = pd.DataFrame(data)

# --- Normalize feature values to [0, π] for rotation angles ---
scaler = MinMaxScaler(feature_range=(0, np.pi))
X_scaled = scaler.fit_transform(df[['Skewness', 'Kurtosis', 'Entropy']])

# --- Display mapped qubit angles ---
mapped_df = pd.DataFrame(X_scaled, columns=['θ1 (Skew)', 'θ2 (Kurt)', 'θ3 (Entropy)'])
mapped_df.insert(0, 'Channel', df['Channel'])
print("EEG Features Mapped into Qubit Rotation Angles (radians):\n")
print(mapped_df.round(4))

# --- Optional: visualize the encoding ---
plt.figure(figsize=(7,4))
plt.plot(mapped_df[['θ1 (Skew)', 'θ2 (Kurt)', 'θ3 (Entropy)']])
plt.title("EEG Features Encoded as Qubit Rotation Angles")
plt.xlabel("EEG Channel Index")
plt.ylabel("Rotation Angle (radians)")
plt.legend(['Skewness','Kurtosis','Entropy'])
plt.show()

# --- Optional: create and show 3-qubit circuits for each sample ---
for i, row in mapped_df.iterrows():
    qc = QuantumCircuit(3)
    qc.ry(row['θ1 (Skew)'], 0)
    qc.ry(row['θ2 (Kurt)'], 1)
    qc.ry(row['θ3 (Entropy)'], 2)
    print(f"\nQuantum circuit for {row['Channel']}:")
    print(qc.draw(fold=60))