import numpy as np


def get_angle(hip, knee, ankle):
    u = hip - knee
    v = ankle - knee
    cos = np.dot(u, v)/(np.linalg.norm(u)*np.linalg.norm(v))
    cos = np.clip(cos, -1, 1)  # защита от погрешности округления
    return np.degrees(np.arccos(cos))