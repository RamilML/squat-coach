"""Демо: камера -> точки тела -> угол в колене -> счётчик приседаний.

Запуск: python -m squat_coach.app
"""

import argparse
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision
from PIL import Image, ImageDraw, ImageFont

from squat_coach.counter import SquatCounter, joint_angle

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "models" / "pose_landmarker_full.task"
FONT = "/System/Library/Fonts/Supplemental/Arial Unicode.ttf"
WINDOW = "Squat Coach"

# Номера точек MediaPipe: бедро, колено, щиколотка
LEGS = {"left": (23, 25, 27), "right": (24, 26, 28)}
MIN_VISIBILITY = 0.5


def find_leg(landmarks, width: int, height: int):
    """Возвращает три точки лучше видимой ноги в пикселях или None."""

    def visibility(leg):
        return min(landmarks[i].visibility or 0.0 for i in leg)

    leg = max(LEGS.values(), key=visibility)
    if visibility(leg) < MIN_VISIBILITY:
        return None
    return [(landmarks[i].x * width, landmarks[i].y * height) for i in leg]


def draw(frame, leg, counter: SquatCounter, message: str, fonts):
    """Рисует ногу и подписи. Pillow нужен, чтобы писать по-русски."""
    if leg:
        points = [(round(x), round(y)) for x, y in leg]
        cv2.polylines(frame, [np.array(points, np.int32)], False, (80, 220, 80), 6)
        for point in points:
            cv2.circle(frame, point, 9, (255, 255, 255), -1)

    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    canvas = ImageDraw.Draw(image)
    big, small = fonts
    canvas.rectangle((0, 0, image.width, 120), fill=(20, 20, 20))
    canvas.text((20, 10), f"Приседания: {counter.good}", font=big, fill="white")
    canvas.text((20, 72), message, font=small, fill=(120, 230, 120))
    if leg and counter.angle is not None:
        side = f"Угол: {counter.angle:.0f}°   Недоседы: {counter.shallow}"
        canvas.text((image.width - 20, 72), side, font=small, fill="white", anchor="ra")
    return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)


def main() -> None:
    parser = argparse.ArgumentParser(description="Считает приседания")
    parser.add_argument("--video", help="видеофайл вместо камеры")
    parser.add_argument("--save", help="записать результат в этот mp4-файл")
    parser.add_argument("--no-window", action="store_true", help="не показывать окно")
    args = parser.parse_args()

    if not MODEL.exists():
        raise SystemExit(f"Нет файла модели {MODEL}. Как скачать, написано в README.md")
    source = cv2.VideoCapture(args.video if args.video else 0)
    if not source.isOpened():
        raise SystemExit("Не удалось открыть видео или камеру. Проверьте доступ к камере.")

    fonts = ImageFont.truetype(FONT, 48), ImageFont.truetype(FONT, 28)
    fps = (source.get(cv2.CAP_PROP_FPS) or 30) if args.video else 30
    options = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL)),
        running_mode=vision.RunningMode.VIDEO,
    )
    counter = SquatCounter()
    writer = None
    frames = 0
    last_ms = -1
    start = time.monotonic()

    with vision.PoseLandmarker.create_from_options(options) as model:
        while True:
            ok, frame = source.read()
            if not ok:
                break
            if not args.video:
                frame = cv2.flip(frame, 1)  # как в зеркале
            height, width = frame.shape[:2]

            # Модели нужно время каждого кадра, и оно должно только расти
            seconds = frames / fps if args.video else time.monotonic() - start
            last_ms = max(last_ms + 1, round(seconds * 1000))
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = model.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), last_ms
            )

            leg = None
            message = "Никого не вижу"
            if result.pose_landmarks:
                leg = find_leg(result.pose_landmarks[0], width, height)
                message = "Отойдите, чтобы ноги были видны"
            if leg:
                counter.update(joint_angle(*leg))
                message = counter.message

            frame = draw(frame, leg, counter, message, fonts)
            frames += 1
            if args.save:
                if writer is None:
                    codec = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(args.save, codec, fps, (width, height))
                writer.write(frame)
            if not args.no_window:
                cv2.imshow(WINDOW, frame)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break

    source.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()
    print(f"Кадров: {frames}. Приседаний: {counter.good}, недоседов: {counter.shallow}")


if __name__ == "__main__":
    main()
