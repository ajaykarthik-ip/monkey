import pandas as pd
import numpy as np
import random

# Parameters
num_monkeys = 5
sessions_per_monkey = 3
frames_per_session = 200  # Number of time points per session
fps = 25  # frames per second
time_interval = 1 / fps

# Function to classify heart rate
def classify_activity(hr):
    if hr < 140:
        return "Resting"
    elif 140 <= hr < 180:
        return "Alert"
    else:
        return "Stressed"

# Generate dataset
data = []
for m in range(1, num_monkeys + 1):
    monkey_id = f"RM{m:02d}"
    for s in range(1, sessions_per_monkey + 1):
        base_hr = random.randint(110, 180)  # baseline HR for this session
        for f in range(frames_per_session):
            time_sec = round(f * time_interval, 2)

            # Simulate RGB intensities
            red_intensity = round(random.uniform(110, 140), 2)
            green_intensity = round(random.uniform(120, 150), 2)
            blue_intensity = round(random.uniform(100, 130), 2)

            # Simulate iPPG signal as a small fluctuating value
            ippg_signal = round(np.sin(f / 10) * 0.002 + random.uniform(0.003, 0.007), 6)

            # Simulate reference HR with small variation
            hr_ref = base_hr + random.randint(-5, 5)

            # Predicted HR (simulate slight noise)
            hr_pred = hr_ref + random.randint(-3, 3)

            # Classification label
            activity = classify_activity(hr_ref)

            data.append([
                monkey_id, s, time_sec,
                red_intensity, green_intensity, blue_intensity,
                ippg_signal, hr_pred, hr_ref,
                round(hr_pred - hr_ref, 2), activity
            ])

# Create DataFrame
columns = [
    "Monkey_ID", "Session", "Frame_Time(s)",
    "Red_Intensity", "Green_Intensity", "Blue_Intensity",
    "iPPG_Signal", "PulseRate_iPPG(BPM)", "PulseRate_Ref(BPM)",
    "Error(BPM)", "Activity_Level"
]
df = pd.DataFrame(data, columns=columns)

# Save to CSV
df.to_csv("monkey_heart_rate_dataset.csv", index=False)

print("✅ Dataset created: monkey_heart_rate_dataset.csv")
print(df.head(10))
