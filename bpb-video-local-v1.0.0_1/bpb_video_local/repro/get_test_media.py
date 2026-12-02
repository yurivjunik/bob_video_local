#!/usr/bin/env python3
"""Завантажує два тестові файли з репозиторію OpenPose (зафіксований коміт) і перевіряє SHA-256.

Файли НЕ входять до цього репозиторію: їх поширює CMU разом з OpenPose на умовах ліцензії
для некомерційного дослідницького використання (див. DATA_SOURCES.md).
"""
import argparse, hashlib, os, sys, urllib.request

COMMIT = '5c5d96523ef917bd30301245fdc8343937cae48d'  # CMU-Perceptual-Computing-Lab/openpose, 2 серпня 2024 р.
BASE = f'https://raw.githubusercontent.com/CMU-Perceptual-Computing-Lab/openpose/{COMMIT}/examples/media/'
FILES = {
    'COCO_val2014_000000000415.jpg': '018bcbe9298485075ba53142a3822a5676cc7be7e09018d9e54c8eaeffcfa85b',
    'video.avi': 'b73a09ea84c950383e0c354efcca019c33fdc0019850a12cdf00bc1ea827a30b',
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dest', default='test_media')
    a = ap.parse_args()
    os.makedirs(a.dest, exist_ok=True)
    for name, digest in FILES.items():
        path = os.path.join(a.dest, name)
        if not os.path.exists(path):
            print('завантаження', BASE + name)
            urllib.request.urlretrieve(BASE + name, path)
        got = sha256(path)
        if got != digest:
            sys.exit(f'SHA-256 не збігається для {name}: {got}')
        print(f'OK  {name}  sha256={got}')


if __name__ == '__main__':
    main()
