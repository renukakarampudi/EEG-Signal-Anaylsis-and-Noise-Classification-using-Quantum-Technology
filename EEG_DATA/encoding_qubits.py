 # ---------------------------------------------------------
# Quantum EEG Noise Detection (Simplified)
# Shows only normalized angles θx, θy, θz, probabilities, and classification
# ---------------------------------------------------------

import numpy as np
import pandas as pd

# EEG channel data
channels = ["FP1–F7", "F7–T7", "T7–P7", "P7–O1", "FP1–F3", "F3–C3", "C3–P3"]
skewness = [0.46, 0.71, -0.03, 0.17, 0.78, -0.03, 0.45]
kurtosis = [0.57, 1.13, 0.67, 1.47, 1.24, 0.49, 0.13]
entropy  = [2.01, 2.10, 1.83, 3.69, 3.53, 4.12, 1.83]

# Step 1: Normalize feature values into rotation angles [0, π]
def normalize(values):
    vmin, vmax = min(values), max(values)
    return [np.pi * (v - vmin) / (vmax - vmin) for v in values]

theta_x = normalize(skewness)
theta_y = normalize(kurtosis)
theta_z = normalize(entropy)

results = []

# Step 2: Analytical calculation of final qubit state
for i in range(len(channels)):
    state = np.array([1, 0], dtype=complex)

    # Rotation matrices
    Rx = np.array([
        [np.cos(theta_x[i]/2), -1j*np.sin(theta_x[i]/2)],
        [-1j*np.sin(theta_x[i]/2), np.cos(theta_x[i]/2)]
    ])
    Ry = np.array([
        [np.cos(theta_y[i]/2), -np.sin(theta_y[i]/2)],
        [np.sin(theta_y[i]/2),  np.cos(theta_y[i]/2)]
    ])
    Rz = np.array([
        [np.exp(-1j*theta_z[i]/2), 0],
        [0, np.exp(1j*theta_z[i]/2)]
    ])

    # Apply Rz * Ry * Rx
    final_state = Rz @ Ry @ Rx @ state

    # Compute probabilities
    p0 = np.abs(final_state[0])**2
    p1 = np.abs(final_state[1])**2

    # Classification rule
    classification = "Noisy" if p1 >= 0.5 else "Noise-free"

    # Store results
    results.append({
        "Channel": channels[i],
        "θx": round(theta_x[i], 3),
        "θy": round(theta_y[i], 3),
        "θz": round(theta_z[i], 3),
        "|0> Prob": round(float(p0), 3),
        "|1> Prob": round(float(p1), 3),
        "Classification": classification
    })

# Step 3: Display results neatly
df = pd.DataFrame(results)
print("\nQuantum EEG Noise Detection (Simplified Output)\n")
print(df.to_string(index=False))