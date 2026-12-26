"""Логика без камеры и нейросети: угол в колене и подсчёт повторов."""

import math
from dataclasses import dataclass

STANDING_ANGLE = 160.0  # колено почти прямое: человек стоит
SHALLOW_ANGLE = 140.0  # согнулся заметно: это уже попытка приседа
DEEP_ANGLE = 100.0  # достаточно глубокий присед
SMOOTHING = 0.5  # доля нового кадра при сглаживании, от 0 до 1

Point = tuple[float, float]


def joint_angle(a: Point, b: Point, c: Point) -> float:
    """Угол в точке b между отрезками ba и bc, в градусах от 0 до 180."""
    first = math.atan2(a[1] - b[1], a[0] - b[0])
    second = math.atan2(c[1] - b[1], c[0] - b[0])
    angle = abs(math.degrees(first - second))
    return 360 - angle if angle > 180 else angle


@dataclass
class SquatCounter:
    """Получает угол в колене кадр за кадром и считает приседания."""

    good: int = 0
    shallow: int = 0
    message: str = "Встаньте боком к камере"
    angle: float | None = None
    lowest: float = 180.0

    def update(self, raw_angle: float) -> None:
        # Точки немного дрожат от кадра к кадру, поэтому сглаживаем угол
        if self.angle is None:
            self.angle = raw_angle
        else:
            self.angle += SMOOTHING * (raw_angle - self.angle)

        if self.angle < STANDING_ANGLE:
            self.lowest = min(self.lowest, self.angle)
            if self.lowest <= DEEP_ANGLE:
                self.message = "Отлично, вставайте"
            elif self.lowest <= SHALLOW_ANGLE:
                self.message = "Ниже"
            return

        # Человек выпрямился: решаем, каким был повтор
        if self.lowest <= DEEP_ANGLE:
            self.good += 1
            self.message = "Засчитано!"
        elif self.lowest <= SHALLOW_ANGLE:
            self.shallow += 1
            self.message = "Недосед, не засчитано"
        self.lowest = 180.0
