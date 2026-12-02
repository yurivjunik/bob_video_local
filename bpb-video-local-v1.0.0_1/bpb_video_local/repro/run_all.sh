#!/usr/bin/env bash
# Повне відтворення результатів статті (табл. 3 і рис. 2). Запуск із каталогу bpb_video_local:
#   bash repro/run_all.sh
# Потрібне активоване середовище Python 3.11 із пакетами з requirements.txt.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results test_media
python -c "import bpb_video_local as m; print('bpb_video_local', m.__version__)"
# 1) тестові файли OpenPose (зафіксований коміт, перевірка SHA-256)
python repro/get_test_media.py --dest test_media
# 2) фрагмент 1: зображення -> 90 кадрів зі зсувами до 4 px (seed 2026, FFV1 без втрат)
python repro/make_static_clip.py test_media/COCO_val2014_000000000415.jpg test_media/fragment1_static.avi
# 3) модульні тести
python -m pytest -q | tee results/unit_tests.txt
# 4) повторне тестування: кожен фрагмент 5 разів, покадрові CSV і зведення
python repro/bench.py --runs 5 --out results test_media/fragment1_static.avi test_media/video.avi > results/bench_log.txt
# 5) рис. 2 з покадрового CSV першого запуску фрагмента 1
python repro/make_figure2.py results/fragment1_run1_frames.csv results/figure2
echo "Готово: результати в каталозі results/ (summary.csv, summary.json, *_frames.csv, figure2.*)"
