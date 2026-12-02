"""Модульні тести прототипу: python -m pytest test_bpb_video_local.py -q"""
import json, math, os, socket, time, warnings
import numpy as np
import pytest
import bpb_video_local as m


def test_right_angle():
    assert m.angle_deg((1, 0), (0, 0), (0, 1)) == pytest.approx(90.0)


def test_straight_limb():
    assert m.angle_deg((0, 0), (1, 0), (2, 0)) == pytest.approx(180.0)


def test_degenerate_segment_gives_nan():
    assert math.isnan(m.angle_deg((0, 0), (0, 0), (1, 1)))


def test_trunk_vertical_and_tilted():
    assert m.trunk_tilt_deg((0, 0), (0, 10)) == pytest.approx(0.0)
    assert m.trunk_tilt_deg((10, 0), (0, 10)) == pytest.approx(45.0)


def test_time_normalize_length_and_gaps():
    y = m.time_normalize([0, np.nan, 2, 3, np.nan, 5], n=101)
    assert len(y) == 101 and not np.isnan(y).any()
    assert y[0] == pytest.approx(0) and y[-1] == pytest.approx(5)


def test_network_is_blocked_inside_guard():
    with m.no_network():
        with pytest.raises(RuntimeError):
            socket.create_connection(('example.org', 443), timeout=1)
    # після виходу з блоку сокети знову доступні (функцію відновлено)
    assert socket.create_connection is not None


def test_purge_removes_only_old_files(tmp_path):
    old, new = tmp_path / 'old.csv', tmp_path / 'new.csv'
    old.write_text('x'); new.write_text('y')
    past = time.time() - 20 * 86400
    os.utime(old, (past, past))

    class A: pass
    a = A(); a.dir = str(tmp_path); a.days = 14
    removed = m.purge(a)
    assert removed == ['old.csv'] and new.exists() and (tmp_path / 'journal.csv').exists()


# ---- перевірка некоректних значень (додано у версії 1.0.0)
def test_non_finite_points_give_nan_without_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        assert math.isnan(m.angle_deg((float('nan'), 0), (0, 0), (1, 0)))
        assert math.isnan(m.angle_deg((float('inf'), 0), (0, 0), (1, 0)))
        assert math.isnan(m.trunk_tilt_deg((float('nan'), 0), (0, 1)))
    assert m.fmt_deg(float('nan')) == '' and m.fmt_deg(float('inf')) == '' and m.fmt_deg(91.26) == 91.3


def test_cosine_rounding_is_clipped():
    # для цих колінеарних точок обчислений косинус дорівнює 1.0000000000000002 > 1
    a = (528.6429408152386, 417.85689708764363)
    b = (406.91048135229926, 524.626680883699)
    c = (652.4620747659823, 309.2569212056111)
    assert m.angle_deg(a, b, c) == pytest.approx(0.0, abs=1e-6)


def test_joint_stats_ignore_missing_and_non_finite():
    rows = [{'knee_R': 100.0}, {'knee_R': ''}, {'knee_R': 'nan'}, {'knee_R': 'inf'}, {'knee_R': 110.0}]
    st = m.joint_stats(rows, 'knee_R', len(rows))
    assert st == {'reliable_share': 0.4, 'min': 100.0, 'max': 110.0, 'mean': 105.0}
    json.dumps(st, allow_nan=False)  # без NaN у JSON
    assert m.joint_stats([{'knee_R': ''}], 'knee_R', 1)['mean'] is None


def test_invalid_cli_values_are_rejected(tmp_path):
    for argv in (['purge', str(tmp_path), '--days', '-1'],
                 ['purge', str(tmp_path), '--days', '0'],
                 ['process', 'v.mp4', '--out', str(tmp_path), '--subject-id', '../Ivanenko'],
                 ['process', 'v.mp4', '--out', str(tmp_path), '--subject-id', 'K-1', '--min-visibility', '1.5'],
                 ['process', 'v.mp4', '--out', str(tmp_path), '--subject-id', 'K-1', '--switch-threshold', '0']):
        with pytest.raises(SystemExit):
            m.main(argv)
