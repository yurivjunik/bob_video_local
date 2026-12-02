#!/usr/bin/env python3
"""Рис. 2 статті: покадрові значення кутів на майже нерухомій позі (фрагмент 1, перший запуск).

Вхід – покадровий CSV, створений repro/bench.py; вихід – PNG, JPG і TIFF з роздільністю 300 dpi.
σ – вибіркове стандартне відхилення за кадрами з надійними точками; пунктир – середнє;
розриви ліній (якщо є) – кадри з видимістю точок нижче порога.
"""
import argparse, csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

PANELS = [('elbow_R', 'Правий лікоть'), ('knee_L', 'Ліве коліно'), ('knee_R', 'Праве коліно'),
          ('hip_L', 'Лівий кульшовий суглоб'), ('hip_R', 'Правий кульшовий суглоб'), ('trunk_tilt', 'Нахил тулуба')]


def comma(x, nd=1):
    return f'{x:.{nd}f}'.replace('.', ',')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('csv'); ap.add_argument('out_stem')
    a = ap.parse_args()
    with open(a.csv, encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    frames = np.array([int(r['frame']) for r in rows])
    plt.rcParams.update({'font.family': 'serif',
                         'font.serif': ['Times New Roman', 'Liberation Serif', 'DejaVu Serif'],
                         'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(2, 3, figsize=(16 / 2.54, 9 / 2.54), sharex=True)
    for ax, (key, title) in zip(axes.flat, PANELS):
        y = np.array([np.nan if r.get(key, '') == '' else float(r[key]) for r in rows])
        ok = ~np.isnan(y)
        sd = np.std(y[ok], ddof=1) if ok.sum() > 1 else float('nan')
        share = ok.mean()
        sub = f'σ = {comma(sd)}°' + ('' if share == 1 else f'; надійних кадрів {comma(100 * share)} %')
        ax.plot(frames, y, color='black', lw=1.0)
        if ok.any():
            ax.axhline(np.nanmean(y), color='grey', lw=0.8, ls='--')
            mid = np.nanmean(y)  # шкала не менше ±20° від середнього, усі значення в межах осі
            ax.set_ylim(min(np.nanmin(y), mid - 20) - 3, max(np.nanmax(y), mid + 20) + 3)
        ax.set_title(f'{title}\n{sub}', fontsize=9)
        ax.grid(axis='y', color='0.9', lw=0.5)
    for ax in axes[:, 0]:
        ax.set_ylabel('Кут, °')
    for ax in axes[-1, :]:
        ax.set_xlabel('Номер кадру')
    fig.tight_layout()
    for ext, kw in (('png', {}), ('jpg', {'pil_kwargs': {'quality': 95}}), ('tif', {'pil_kwargs': {'compression': 'tiff_lzw'}})):
        fig.savefig(f'{a.out_stem}.{ext}', dpi=300, facecolor='white', **kw)
    print('збережено', a.out_stem + '.{png,jpg,tif}')


if __name__ == '__main__':
    main()
