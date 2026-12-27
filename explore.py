import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from geometry import get_angle

df = pd.read_csv("data/raw/lean_01.csv")

angles = []
for _, row in df.iterrows():
    hip = np.array([row["hip_x"], row["hip_y"]])
    knee = np.array([row["knee_x"], row["knee_y"]])
    ankle = np.array([row["ankle_x"], row["ankle_y"]])
    angles.append(get_angle(hip, knee, ankle))
    

df["angle"] = angles

# график: по горизонтали df["time"], по вертикали df["angle"]
plt.plot(df["time"], df["angle"])
plt.xlabel("Время, с")
plt.ylabel("Угол в колене")
plt.show()