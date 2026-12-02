#!/usr/bin/env python3
"""Повторне функціональне тестування прототипу: кожен фрагмент обробляється N разів (типово 5).

Для кожного запуску зберігається покадровий CSV (кути, видимість, час декодування й інференсу),
для всіх запусків – зведення (CSV і JSON) з параметрами середовища.

Кути обчислюються тими самими функціями, що й у bpb_video_local.py (angle_deg, trunk_tilt_deg),
з тими самими налаштуваннями MediaPipe Pose (складність 1, впевненість виявлення й відстеження 0,5).

Як рахуються показники:
  * стандартне відхилення кута – за кадрами одного запуску з надійними точками (видимість ≥ порога),
    вибіркове (ddof = 1); між запусками кути порівнюються окремо (max_abs_diff_between_runs_deg);
  * час створення моделі та інференсу першого кадру – по одному значенню на запуск, M ± SD за запусками;
  * інференс у сталому режимі – за всіма кадрами всіх запусків без першого кадру кожного запуску;
  * декодування – за всіма кадрами всіх запусків (окремо від перетворення кольору BGR → RGB).
"""
import argparse, csv, hashlib, json, math, os, platform, sys, time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import bpb_video_local as bvl  # noqa: E402

JOINT_ORDER = [*bvl.JOINTS.keys(), 'trunk_tilt']


def cpu_name():
    try:
        if sys.platform == 'darwin':
            import subprocess
            return subprocess.run(['sysctl', '-n', 'machdep.cpu.brand_string'],
                                  capture_output=True, text=True).stdout.strip()
        with open('/proc/cpuinfo') as f:
            for line in f:
                if line.startswith('model name'):
                    return line.split(':', 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or 'unknown'


def ram_gb():
    try:
        return round(os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / 2 ** 30, 1)
    except (ValueError, OSError, AttributeError):
        return None


def one_run(path, min_vis, switch_thr):
    import cv2
    import mediapipe as mp
    rows, frame_hash = [], hashlib.sha256()
    with bvl.no_network():
        t0 = time.perf_counter()
        pose = mp.solutions.pose.Pose(static_image_mode=False, model_complexity=1,
                                      min_detection_confidence=0.5, min_tracking_confidence=0.5)
        create_ms = 1000 * (time.perf_counter() - t0)
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            raise SystemExit(f'Не вдалося відкрити {path}')
        fps = cap.get(cv2.CAP_PROP_FPS)
        prev_hip, i = None, 0
        while True:
            t0 = time.perf_counter(); ok, frame = cap.read(); dec_ms = 1000 * (time.perf_counter() - t0)
            if not ok:
                break
            frame_hash.update(frame.tobytes())
            H, W = frame.shape[:2]
            t0 = time.perf_counter(); rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB); col_ms = 1000 * (time.perf_counter() - t0)
            t0 = time.perf_counter(); res = pose.process(rgb); inf_ms = 1000 * (time.perf_counter() - t0)
            row = {'frame': i, 'decode_ms': round(dec_ms, 3), 'color_ms': round(col_ms, 3),
                   'inference_ms': round(inf_ms, 3), 'detected': 0, 'skeletons': 0,
                   'mean_visibility': '', 'possible_switch': 0}
            if res.pose_landmarks:
                L = res.pose_landmarks.landmark
                P = {k: (L[v].x * W, L[v].y * H) for k, v in bvl.LM.items()}
                V = {k: L[v].visibility for k, v in bvl.LM.items()}
                row.update(detected=1, skeletons=1,
                           mean_visibility=round(float(np.mean([L[j].visibility for j in range(33)])), 4))
                for name, (a, b, c) in bvl.JOINTS.items():
                    v = min(V[a], V[b], V[c])
                    row[f'{name}_minvis'] = round(v, 4)
                    row[name] = bvl.fmt_deg(bvl.angle_deg(P[a], P[b], P[c])) if v >= min_vis else ''
                sh = ((P['l_sh'][0] + P['r_sh'][0]) / 2, (P['l_sh'][1] + P['r_sh'][1]) / 2)
                hp = ((P['l_hip'][0] + P['r_hip'][0]) / 2, (P['l_hip'][1] + P['r_hip'][1]) / 2)
                v = min(V['l_sh'], V['r_sh'], V['l_hip'], V['r_hip'])
                row['trunk_tilt_minvis'] = round(v, 4)
                row['trunk_tilt'] = bvl.fmt_deg(bvl.trunk_tilt_deg(sh, hp)) if v >= min_vis else ''
                hip_n = (hp[0] / W, hp[1] / H)
                if prev_hip is not None and math.dist(hip_n, prev_hip) > switch_thr:
                    row['possible_switch'] = 1
                prev_hip = hip_n
            rows.append(row); i += 1
        cap.release(); pose.close()
    return {'rows': rows, 'create_ms': create_ms, 'fps': fps, 'size': (W, H) if rows else None,
            'frames_sha256': frame_hash.hexdigest()}


def angles(rows, name):
    return np.array([np.nan if r.get(name, '') == '' else float(r[name]) for r in rows])


def msd(x):
    x = np.asarray(x, float)
    return float(np.mean(x)), float(np.std(x, ddof=1)) if len(x) > 1 else 0.0


def summarize(label, path, runs):
    r1 = runs[0]['rows']; n = len(r1)
    s = {'fragment': label, 'file': os.path.basename(path), 'file_sha256': bvl.sha256(path),
         'decoded_frames_sha256': runs[0]['frames_sha256'], 'frames': n,
         'fps': round(runs[0]['fps'], 2), 'width': runs[0]['size'][0], 'height': runs[0]['size'][1],
         'runs': len(runs)}
    s['detection_share'] = round(sum(r['detected'] for r in r1) / n, 4)
    s['max_skeletons_per_frame'] = max(r['skeletons'] for r in r1)
    s['mean_visibility'] = round(float(np.mean([r['mean_visibility'] for r in r1 if r['detected']])), 3)
    s['possible_switches'] = sum(r['possible_switch'] for r in r1)
    s['reliable_share'] = {j: round(float(np.mean(~np.isnan(angles(r1, j)))), 4) for j in JOINT_ORDER}
    sd = {}
    for j in JOINT_ORDER:
        a = angles(r1, j); a = a[~np.isnan(a)]
        sd[j] = round(float(np.std(a, ddof=1)), 2) if len(a) > 1 else None
    s['angle_sd_deg'] = sd
    diffs = []
    for run in runs[1:]:
        for j in JOINT_ORDER:
            d = np.abs(angles(r1, j) - angles(run['rows'], j))
            if np.any(np.isfinite(d)):
                diffs.append(float(np.nanmax(d)))
    s['max_abs_diff_between_runs_deg'] = round(max(diffs), 3) if diffs else 0.0
    s['identical_decoded_frames_all_runs'] = len({r['frames_sha256'] for r in runs}) == 1
    m, sdv = msd([r['create_ms'] for r in runs]); s['model_create_ms'] = {'mean': round(m, 1), 'sd': round(sdv, 1),
                                                                          'per_run': [round(r['create_ms'], 1) for r in runs]}
    first = [r['rows'][0]['inference_ms'] for r in runs]
    m, sdv = msd(first); s['first_frame_inference_ms'] = {'mean': round(m, 1), 'sd': round(sdv, 1),
                                                          'per_run': [round(x, 1) for x in first]}
    steady = np.array([row['inference_ms'] for r in runs for row in r['rows'][1:]])
    s['steady_inference_ms'] = {'mean': round(float(steady.mean()), 1), 'sd': round(float(steady.std(ddof=1)), 1),
                                'median': round(float(np.median(steady)), 1),
                                'p95': round(float(np.percentile(steady, 95)), 1), 'n_frames': int(len(steady))}
    dec = np.array([row['decode_ms'] for r in runs for row in r['rows']])
    s['decode_ms'] = {'mean': round(float(dec.mean()), 2), 'sd': round(float(dec.std(ddof=1)), 2)}
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('videos', nargs='+', help='фрагменти у порядку: 1, 2, …')
    ap.add_argument('--runs', type=int, default=5)
    ap.add_argument('--out', default='results')
    ap.add_argument('--min-visibility', type=float, default=0.5)
    ap.add_argument('--switch-threshold', type=float, default=0.15)
    a = ap.parse_args()
    import cv2, mediapipe as mp
    os.makedirs(a.out, exist_ok=True)
    env = {'code_version': bvl.__version__, 'utc_time': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
           'cpu': cpu_name(), 'logical_cpus': os.cpu_count(), 'ram_gb': ram_gb(),
           'os': platform.platform(), 'python': platform.python_version(),
           'mediapipe': mp.__version__, 'opencv': cv2.__version__, 'numpy': np.__version__,
           'model_complexity': 1, 'min_visibility': a.min_visibility, 'switch_threshold': a.switch_threshold}
    summaries = []
    for k, path in enumerate(a.videos, 1):
        label = f'fragment{k}'
        runs = []
        for r in range(1, a.runs + 1):
            res = one_run(path, a.min_visibility, a.switch_threshold)
            runs.append(res)
            cols = list(res['rows'][0].keys())
            for row in res['rows']:
                for c in row:
                    if c not in cols:
                        cols.append(c)
            with open(os.path.join(a.out, f'{label}_run{r}_frames.csv'), 'w', newline='', encoding='utf-8') as f:
                w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
                for row in res['rows']:
                    w.writerow({c: row.get(c, '') for c in cols})
            print(f'{label} запуск {r}/{a.runs}: {len(res["rows"])} кадрів', flush=True)
        summaries.append(summarize(label, path, runs))
    with open(os.path.join(a.out, 'summary.json'), 'w', encoding='utf-8') as f:
        json.dump({'environment': env, 'fragments': summaries}, f, ensure_ascii=False, indent=2, allow_nan=False)
    with open(os.path.join(a.out, 'summary.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f); w.writerow(['fragment', 'metric', 'value'])
        for s in summaries:
            for key, val in s.items():
                if isinstance(val, dict):
                    for k2, v2 in val.items():
                        w.writerow([s['fragment'], f'{key}.{k2}', json.dumps(v2) if isinstance(v2, list) else v2])
                elif key != 'fragment':
                    w.writerow([s['fragment'], key, val])
    print(json.dumps({'environment': env, 'fragments': summaries}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
