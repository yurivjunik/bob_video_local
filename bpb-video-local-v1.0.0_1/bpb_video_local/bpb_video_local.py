#!/usr/bin/env python3
"""
bpb_video_local.py — прототип локального відеоаналізу техніки бойових прийомів боротьби (БПБ).

Що робить:
  * обробляє відеозапис ЛИШЕ локально (мережеві з'єднання заблоковано на час роботи);
  * визначає 33 ключові точки тіла моделлю BlazePose (MediaPipe Pose, вбудована модель);
  * обчислює кути в ліктьових, колінних і кульшових суглобах та нахил тулуба;
  * позначає кадри, де точки визначено ненадійно (visibility < порога);
  * виявляє можливі «перескоки» скелета на іншу людину (актуально для парних вправ);
  * за потреби порівнює виконання з еталоном викладача (нормалізація часу до 101 точки);
  * зберігає тільки числові показники під псевдонімом; відео з розмитим обличчям — за окремим прапорцем;
  * за прапорцем --delete-source видаляє вихідне відео й записує подію в журнал (SHA-256, без вмісту);
  * команда purge видаляє файли, старші за N діб (строк зберігання).

Приклади:
  python bpb_video_local.py process vid.mp4 --out res --subject-id K-017 --blur-face --save-annotated
  python bpb_video_local.py process vid.mp4 --out res --subject-id K-017 --reference ref/angles.csv
  python bpb_video_local.py purge res --days 14

Залежності: Python 3.9–3.11, mediapipe==0.10.14 (містить вбудовану модель пози), opencv-python-headless, numpy<2.
"""
import argparse, csv, datetime as dt, hashlib, json, math, os, re, socket, sys, time
from contextlib import contextmanager

import numpy as np

__version__ = '1.0.0'

# Індекси ключових точок BlazePose (33 точки)
LM = dict(nose=0, l_eye=2, r_eye=5, l_ear=7, r_ear=8, mouth_l=9, mouth_r=10,
          l_sh=11, r_sh=12, l_el=13, r_el=14, l_wr=15, r_wr=16,
          l_hip=23, r_hip=24, l_kn=25, r_kn=26, l_an=27, r_an=28)
JOINTS = {  # кут у вершині (середня точка)
    'elbow_L': ('l_sh', 'l_el', 'l_wr'), 'elbow_R': ('r_sh', 'r_el', 'r_wr'),
    'knee_L': ('l_hip', 'l_kn', 'l_an'), 'knee_R': ('r_hip', 'r_kn', 'r_an'),
    'hip_L': ('l_sh', 'l_hip', 'l_kn'), 'hip_R': ('r_sh', 'r_hip', 'r_kn'),
}
FACE = ['nose', 'l_eye', 'r_eye', 'l_ear', 'r_ear', 'mouth_l', 'mouth_r']


# ---------------------------------------------------------------- захист від мережі
@contextmanager
def no_network():
    """Блокує створення мережевих сокетів у межах процесу (обробка лише локальна)."""
    real_socket, real_conn = socket.socket, socket.create_connection

    def _blocked(*a, **k):
        raise RuntimeError('Мережеві з’єднання заборонено: обробка має бути локальною')
    socket.socket = _blocked
    socket.create_connection = _blocked
    try:
        yield
    finally:
        socket.socket, socket.create_connection = real_socket, real_conn


# ---------------------------------------------------------------- геометрія
def angle_deg(a, b, c):
    """Кут ABC у градусах за трьома точками (x, y).

    arccos повертає кут у радіанах; його переводять у градуси (× 180/π).
    Косинус обмежують інтервалом [-1; 1], щоб похибки округлення не давали помилку arccos.
    NaN, якщо відрізок має нульову довжину або координати не є скінченними числами.
    """
    pts = np.asarray([a, b, c], float)
    if pts.shape != (3, 2) or not np.all(np.isfinite(pts)):
        return float('nan')
    ba, bc = pts[0] - pts[1], pts[2] - pts[1]
    n1, n2 = np.linalg.norm(ba), np.linalg.norm(bc)
    if n1 < 1e-9 or n2 < 1e-9:
        return float('nan')
    cosv = float(np.clip(np.dot(ba, bc) / (n1 * n2), -1.0, 1.0))
    return math.degrees(math.acos(cosv))


def trunk_tilt_deg(sh_mid, hip_mid):
    """Нахил тулуба від вертикалі (0° — вертикально). Вісь y зображення спрямована вниз."""
    dx, dy = sh_mid[0] - hip_mid[0], hip_mid[1] - sh_mid[1]
    if not (math.isfinite(dx) and math.isfinite(dy)) or (abs(dx) < 1e-9 and abs(dy) < 1e-9):
        return float('nan')
    return abs(math.degrees(math.atan2(dx, dy)))


def time_normalize(series, n=101):
    """Лінійна нормалізація часу ряду до n точок (0–100 % тривалості з кроком 1 % при n = 101).

    Внутрішні пропуски (NaN) заповнюються лінійною інтерполяцією, пропуски на початку й у кінці –
    найближчим відомим значенням. Якщо відомих значень менше двох, повертається ряд із NaN.
    """
    y = np.asarray(series, float)
    idx = np.where(np.isfinite(y))[0]
    if len(idx) < 2:
        return np.full(n, np.nan)
    y = np.interp(np.arange(len(y)), idx, y[idx])
    return np.interp(np.linspace(0, len(y) - 1, n), np.arange(len(y)), y)


def fmt_deg(x):
    """Кут для CSV: округлення до 0,1°; нескінченні значення та NaN записуються як порожня клітинка."""
    return round(float(x), 1) if x is not None and math.isfinite(x) else ''


def joint_stats(rows, name, n):
    """Зведені показники суглоба лише за скінченними значеннями (без NaN у JSON)."""
    vals = np.array([float(r[name]) for r in rows if r.get(name, '') != ''], float)
    vals = vals[np.isfinite(vals)]
    return {
        'reliable_share': round(len(vals) / n, 3) if n else 0,
        'min': round(float(vals.min()), 1) if len(vals) else None,
        'max': round(float(vals.max()), 1) if len(vals) else None,
        'mean': round(float(vals.mean()), 1) if len(vals) else None,
    }


SUBJECT_ID_RE = re.compile(r'^[A-Za-z0-9_-]{1,32}$')


def validate_args(a):
    """Перевірка параметрів командного рядка; некоректне значення зупиняє роботу з поясненням."""
    if a.cmd == 'process':
        if not SUBJECT_ID_RE.match(a.subject_id):
            sys.exit('--subject-id: лише латинські літери, цифри, «-» і «_» (до 32 символів), без ПІБ і шляхів')
        if not (0.0 <= a.min_visibility <= 1.0):
            sys.exit('--min-visibility має бути в межах від 0 до 1')
        if not (0.0 < a.switch_threshold <= 1.0):
            sys.exit('--switch-threshold має бути більшим за 0 і не більшим за 1')
    elif a.days < 1:
        sys.exit('--days має бути цілим числом не менше 1')


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(chunk), b''):
            h.update(b)
    return h.hexdigest()


def log_event(out_dir, event, **kw):
    path = os.path.join(out_dir, 'journal.csv')
    new = not os.path.exists(path)
    with open(path, 'a', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        if new:
            w.writerow(['utc_time', 'event', 'details'])
        w.writerow([dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds'), event,
                    json.dumps(kw, ensure_ascii=False)])


# ---------------------------------------------------------------- обробка відео
def process(args):
    import cv2
    import mediapipe as mp
    os.makedirs(args.out, exist_ok=True)
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        sys.exit(f'Не вдалося відкрити відео: {args.video}')
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not (isinstance(fps, float) and math.isfinite(fps) and fps > 0):
        fps = 30.0
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = None
    if args.save_annotated:
        writer = cv2.VideoWriter(os.path.join(args.out, f'{args.subject_id}_annotated.mp4'),
                                 cv2.VideoWriter_fourcc(*'mp4v'), fps, (W, H))
    rows, vis_all, detected, switches, prev_hip, t_proc = [], [], 0, 0, None, 0.0
    with no_network(), mp.solutions.pose.Pose(static_image_mode=False,
                                              model_complexity=args.model_complexity,
                                              min_detection_confidence=0.5,
                                              min_tracking_confidence=0.5) as pose:
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t0 = time.perf_counter()
            res = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            t_proc += time.perf_counter() - t0
            row = {'frame': i, 't_s': round(i / fps, 3), 'detected': 0}
            if res.pose_landmarks:
                detected += 1
                L = res.pose_landmarks.landmark
                P = {k: (L[v].x * W, L[v].y * H) for k, v in LM.items()}
                V = {k: L[v].visibility for k, v in LM.items()}
                vis_all.append(np.mean([L[j].visibility for j in range(33)]))
                row['detected'] = 1
                for name, (a, b, c) in JOINTS.items():
                    reliable = min(V[a], V[b], V[c]) >= args.min_visibility
                    row[name] = fmt_deg(angle_deg(P[a], P[b], P[c])) if reliable else ''
                sh = ((P['l_sh'][0] + P['r_sh'][0]) / 2, (P['l_sh'][1] + P['r_sh'][1]) / 2)
                hp = ((P['l_hip'][0] + P['r_hip'][0]) / 2, (P['l_hip'][1] + P['r_hip'][1]) / 2)
                ok_trunk = min(V['l_sh'], V['r_sh'], V['l_hip'], V['r_hip']) >= args.min_visibility
                row['trunk_tilt'] = fmt_deg(trunk_tilt_deg(sh, hp)) if ok_trunk else ''
                # можливий перескок скелета на іншу людину: стрибок центру таза > 15 % ширини кадру
                hip_n = (hp[0] / W, hp[1] / H)
                if prev_hip is not None and math.dist(hip_n, prev_hip) > args.switch_threshold:
                    switches += 1
                    row['possible_switch'] = 1
                prev_hip = hip_n
                if writer is not None:
                    out = frame.copy()
                    if args.blur_face:
                        pts = np.array([P[k] for k in FACE])
                        x0, y0 = pts.min(0); x1, y1 = pts.max(0)
                        pad = max(x1 - x0, y1 - y0) * 0.9 + 10
                        xa, ya = int(max(0, x0 - pad)), int(max(0, y0 - pad))
                        xb, yb = int(min(W, x1 + pad)), int(min(H, y1 + pad))
                        if xb > xa and yb > ya:
                            out[ya:yb, xa:xb] = cv2.GaussianBlur(out[ya:yb, xa:xb], (51, 51), 0)
                    mp.solutions.drawing_utils.draw_landmarks(out, res.pose_landmarks,
                                                              mp.solutions.pose.POSE_CONNECTIONS)
                    writer.write(out)
            elif writer is not None:
                writer.write(frame)
            rows.append(row)
            i += 1
    cap.release()
    if writer is not None:
        writer.release()

    cols = ['frame', 't_s', 'detected', *JOINTS.keys(), 'trunk_tilt', 'possible_switch']
    with open(os.path.join(args.out, f'{args.subject_id}_angles.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore')
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, '') for c in cols})

    n = len(rows)
    summary = {
        'version': __version__,
        'subject_id': args.subject_id, 'frames': n, 'fps': round(fps, 2),
        'detection_rate': round(detected / n, 3) if n else 0,
        'mean_visibility': round(float(np.mean(vis_all)), 3) if vis_all else None,
        'possible_switches': switches,
        'ms_per_frame_cpu': round(1000 * t_proc / n, 1) if n else None,
        'joints': {},
    }
    for name in [*JOINTS.keys(), 'trunk_tilt']:
        summary['joints'][name] = joint_stats(rows, name, n)
    if args.reference:
        summary['comparison_with_reference_MAE_deg'] = compare(rows, args.reference)
    with open(os.path.join(args.out, f'{args.subject_id}_summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, allow_nan=False)
    log_event(args.out, 'processed', subject=args.subject_id, frames=n)

    if args.delete_source and n == 0:
        log_event(args.out, 'source_kept', reason='no frames processed')
        print('Вихідне відео НЕ видалено: не оброблено жодного кадру', file=sys.stderr)
    elif args.delete_source:
        digest = sha256(args.video)
        os.remove(args.video)
        log_event(args.out, 'source_deleted', sha256=digest)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def _to_float(v):
    """Значення з CSV у число; порожні, нечислові й нескінченні значення стають NaN."""
    try:
        x = float(v)
    except (TypeError, ValueError):
        return np.nan
    return x if math.isfinite(x) else np.nan


def compare(rows, ref_csv):
    """Середня абсолютна різниця кутів (°) з еталоном після нормалізації часу до 101 точки."""
    with open(ref_csv, encoding='utf-8') as f:
        ref = list(csv.DictReader(f))
    out = {}
    for name in [*JOINTS.keys(), 'trunk_tilt']:
        a = time_normalize([_to_float(r.get(name, '')) for r in rows])
        b = time_normalize([_to_float(r.get(name, '')) for r in ref])
        d = np.abs(a - b)
        out[name] = None if not np.any(np.isfinite(d)) else round(float(np.nanmean(d)), 1)
    return out


# ---------------------------------------------------------------- строк зберігання
def purge(args):
    now = time.time()
    removed = []
    for fn in os.listdir(args.dir):
        p = os.path.join(args.dir, fn)
        if fn == 'journal.csv' or not os.path.isfile(p):
            continue
        if now - os.path.getmtime(p) > args.days * 86400:
            os.remove(p)
            removed.append(fn)
    log_event(args.dir, 'purge', days=args.days, removed=len(removed))
    print(f'Видалено файлів: {len(removed)}')
    return removed


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--version', action='version', version=f'bpb_video_local {__version__}')
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('process', help='обробити відео')
    p.add_argument('video'); p.add_argument('--out', required=True)
    p.add_argument('--subject-id', required=True, help='псевдонім курсанта, не ПІБ')
    p.add_argument('--model-complexity', type=int, default=1, choices=[0, 1, 2])
    p.add_argument('--min-visibility', type=float, default=0.5)
    p.add_argument('--switch-threshold', type=float, default=0.15)
    p.add_argument('--save-annotated', action='store_true')
    p.add_argument('--blur-face', action='store_true')
    p.add_argument('--reference', help='CSV кутів еталонного виконання')
    p.add_argument('--delete-source', action='store_true')
    q = sub.add_parser('purge', help='видалити файли, старші за N діб')
    q.add_argument('dir'); q.add_argument('--days', type=int, required=True)
    a = ap.parse_args(argv)
    validate_args(a)
    return process(a) if a.cmd == 'process' else purge(a)


if __name__ == '__main__':
    main()
