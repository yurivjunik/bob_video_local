#!/usr/bin/env python3
"""Фрагмент 1: перетворює зображення на відео з майже нерухомою позою.

90 кадрів, 30 кадр/с; кожен кадр зсунуто на випадкове ціле число пікселів від −4 до 4 по осях x і y
(генератор numpy з фіксованим seed, тому результат відтворюваний); ширину обрізано до парного числа
(359 → 358 пікселів); кодек FFV1 (без втрат). Зсуви записуються в CSV поруч із відео.
"""
import argparse, csv, os
import cv2
import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('image'); ap.add_argument('out')
    ap.add_argument('--frames', type=int, default=90)
    ap.add_argument('--fps', type=float, default=30.0)
    ap.add_argument('--max-shift', type=int, default=4)
    ap.add_argument('--seed', type=int, default=2026)
    a = ap.parse_args()
    img = cv2.imread(a.image)
    if img is None:
        raise SystemExit(f'Не вдалося прочитати {a.image}')
    h, w = img.shape[:2]
    w -= w % 2; h -= h % 2
    img = img[:h, :w]
    rng = np.random.default_rng(a.seed)
    shifts = rng.integers(-a.max_shift, a.max_shift + 1, size=(a.frames, 2))
    vw = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*'FFV1'), a.fps, (w, h))
    if not vw.isOpened():
        raise SystemExit('OpenCV не може записати FFV1; оновіть opencv-python-headless')
    for dx, dy in shifts:
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        vw.write(cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE))
    vw.release()
    with open(os.path.splitext(a.out)[0] + '_shifts.csv', 'w', newline='') as f:
        wr = csv.writer(f); wr.writerow(['frame', 'dx_px', 'dy_px'])
        for i, (dx, dy) in enumerate(shifts):
            wr.writerow([i, int(dx), int(dy)])
    print(f'{a.out}: {a.frames} кадрів, {a.fps:g} кадр/с, {w} × {h}, seed={a.seed}')


if __name__ == '__main__':
    main()
