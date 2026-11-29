from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import struct
import sys

import numpy as np
from PIL import Image
from scipy.linalg import null_space
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull


LENGTH = 467.72
LOAD_BREAKS = np.array([0, 21.38, 57.08, 92.08, 139.78, 140.60,
                        408.58, 421.48, 438.58, LENGTH], dtype=float)
BMD_BREAKS = np.delete(LOAD_BREAKS, 4)
ROOT = Path(__file__).resolve().parent


def save_csv(path, rows):
    if not rows:
        return
    with Path(path).open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def find_input(explicit, name, pattern):
    if explicit:
        p = Path(explicit).resolve()
        if not p.is_file():
            raise FileNotFoundError(p)
        return p
    roots = list(dict.fromkeys([ROOT, Path.cwd(), ROOT / 'upload',
                               ROOT.parent / 'upload', Path.cwd() / 'upload']))
    for root in roots:
        p = root / name
        if p.is_file():
            return p
    matches = list(dict.fromkeys(p.resolve() for root in roots
                                for p in root.glob(pattern) if p.is_file()))
    if len(matches) == 1:
        return matches[0]
    raise FileNotFoundError(f'{name}: 파일 경로를 옵션으로 지정하세요. 후보={matches}')


def read_stl(path, scale=1.0):

    data = Path(path).read_bytes()
    count = struct.unpack('<I', data[80:84])[0] if len(data) >= 84 else 0
    if len(data) == 84 + 50 * count:
        dtype = np.dtype([('normal', '<f4', 3), ('v', '<f4', (3, 3)), ('attr', '<u2')])
        triangles = np.frombuffer(data, dtype=dtype, offset=84)['v'].astype(float)
    else:
        vertices = [list(map(float, line.split()[1:4]))
                    for line in data.decode('ascii').splitlines()
                    if line.lstrip().startswith('vertex ')]
        triangles = np.asarray(vertices, dtype=float).reshape(-1, 3, 3)
    triangles = triangles * scale
    if not len(triangles) or not np.isfinite(triangles).all():
        raise ValueError('STL에 유효한 삼각형이 없습니다.')
    return triangles


def surface_patches(triangles):

    _, inverse = np.unique(np.round(triangles.reshape(-1, 3), 5), axis=0,
                           return_inverse=True)
    faces = inverse.reshape(-1, 3)
    edges = np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    _, edge_id, counts = np.unique(edges, axis=0, return_inverse=True, return_counts=True)
    order = np.argsort(edge_id, kind='stable')
    start = np.r_[0, np.cumsum(counts)[:-1]][counts == 2]
    a, b = order[start] // 3, order[start + 1] // 3
    graph = coo_matrix((np.ones(len(a)), (a, b)), shape=(len(faces), len(faces)))
    n, labels = connected_components(graph, directed=False)
    records = []
    for i in range(n):
        t = triangles[labels == i]
        low, high = t.min((0, 1)), t.max((0, 1))
        span = high - low

        selected = (len(t) >= 200 and span[0] >= 30 and
                    20 <= span[1] <= 110 and high[2] <= 12)
        records.append(dict(patch_id=i, triangles=len(t), selected=bool(selected),
                            x_min=low[0], x_max=high[0], y_min=low[1], y_max=high[1],
                            z_min=low[2], z_max=high[2]))
    return labels, records


def slice_segments(triangles, x, side='right'):

    lo, hi = triangles[:, :, 0].min(), triangles[:, :, 0].max()
    eps = 1e-7
    evaluated = float(np.clip(x, lo + eps, hi - eps))
    if np.any(np.abs(triangles[:, :, 0] - evaluated) < eps / 2):
        evaluated += eps if side != 'left' else -eps
        evaluated = float(np.clip(evaluated, lo + eps, hi - eps))
    tx = triangles[:, :, 0]
    t = triangles[(tx.min(1) < evaluated) & (tx.max(1) > evaluated)]
    if not len(t):
        raise ValueError(f'X={x:.8f}: 단면과 교차하는 동체 표면이 없습니다.')
    d = t[:, :, 0] - evaluated
    points, face_ids = [], []
    for a, b in [(0, 1), (1, 2), (2, 0)]:
        mask = d[:, a] * d[:, b] < 0
        hits = t[mask, a] + (d[mask, a] / (d[mask, a] - d[mask, b]))[:, None] * (t[mask, b] - t[mask, a])
        points.append(hits[:, 1:])
        face_ids.append(np.flatnonzero(mask))
    ids = np.concatenate(face_ids)
    p = np.concatenate(points)[np.argsort(ids, kind='stable')]
    _, counts = np.unique(ids, return_counts=True)
    if np.any(counts != 2):
        raise ValueError(f'X={x}: 퇴화한 삼각형 교차입니다.')
    return p.reshape(-1, 2, 2), evaluated


def polygon_properties(p):
    q = np.roll(p, -1, axis=0)
    perimeter = float(np.linalg.norm(q - p, axis=1).sum())
    area = float(abs(np.sum(p[:, 0] * q[:, 1] - q[:, 0] * p[:, 1])) / 2)
    return perimeter, area


def contour_polygon(segments):

    points, inverse = np.unique(np.round(segments.reshape(-1, 2), 8), axis=0,
                               return_inverse=True)
    edges = np.unique(np.sort(inverse.reshape(-1, 2), axis=1), axis=0)
    edges = edges[edges[:, 0] != edges[:, 1]]
    adjacency = [[] for _ in points]
    for a, b in edges:
        adjacency[a].append(b)
        adjacency[b].append(a)
    remaining = set(np.unique(edges).tolist())
    loops = []
    while remaining:
        seed = min(remaining)
        component, stack = set(), [seed]
        while stack:
            i = stack.pop()
            if i not in component:
                component.add(i)
                stack.extend(adjacency[i])
        remaining -= component
        if any(len(adjacency[i]) != 2 for i in component):
            raise ValueError('실제 윤곽에 열린 선분/분기가 있습니다. 자동으로 메우지 않습니다.')
        order, previous, current = [], -1, seed
        while current not in order:
            order.append(current)
            candidates = adjacency[current]
            nxt = candidates[0] if candidates[0] != previous else candidates[1]
            previous, current = current, nxt
        if current != seed or len(order) != len(component):
            raise ValueError('단면 루프 연결이 모호합니다.')
        loops.append(points[order])
    if not loops:
        raise ValueError('닫힌 동체 단면을 찾지 못했습니다.')
    return max(loops, key=lambda p: polygon_properties(p)[1])


def section_polygon(segments, mode):
    if mode == 'contour':
        return contour_polygon(segments)

    points = np.unique(segments.reshape(-1, 2), axis=0)
    hull = ConvexHull(points)
    return points[hull.vertices]


def robust_polyfit(x, y, degree, fixed=None):
    a = np.vander(x, degree + 1, increasing=True)
    if fixed is None:
        particular = np.zeros(degree + 1)
        basis = np.eye(degree + 1)
    else:
        fx, fy = fixed
        constraints = np.vander(np.asarray(fx), degree + 1, increasing=True)
        particular = np.linalg.lstsq(constraints, fy, rcond=None)[0]
        basis = null_space(constraints)
    keep = np.ones(len(x), dtype=bool)
    if len(x) < degree + 3:
        raise ValueError('영상에서 곡선을 식별할 충분한 픽셀이 없습니다.')
    for _ in range(8):
        coef = particular + basis @ np.linalg.lstsq(a[keep] @ basis,
                                                    (y - a @ particular)[keep], rcond=None)[0]
        residual = y - a @ coef
        med = np.median(residual[keep])
        mad = np.median(abs(residual[keep] - med))
        new_keep = abs(residual - med) < max(1.5, 4 * 1.4826 * mad)
        if np.array_equal(new_keep, keep):
            break
        keep = new_keep
    return coef, float(np.sqrt(np.mean(residual[keep] ** 2))), keep


def curve_pixels(rgb, kind, a, b):

    if kind == 'shear':
        color, r0, r1 = np.array([25, 87, 129]), 124, 448
    else:
        color, r0, r1 = np.array([157, 69, 47]), 763, 1081
    distance = np.linalg.norm(rgb.astype(float) - color, axis=2)
    mask = distance < 45
    x0, x1 = 195.5, 1965.0
    xa, xb = x0 + a / LENGTH * (x1 - x0), x0 + b / LENGTH * (x1 - x0)
    xs, ys = [], []
    for c in range(int(math.ceil(xa + 4)), int(math.floor(xb - 4)) + 1):
        rr = np.flatnonzero(mask[r0:r1, c]) + r0
        if len(rr):
            xs.append((c - x0) / (x1 - x0) * LENGTH)
            ys.append(float(np.median(rr)))
    return np.asarray(xs), np.asarray(ys)


def extract_loads(image_path, out):
    rgb = np.asarray(Image.open(image_path).convert('RGB'))
    if rgb.shape[:2] != (1276, 2048):
        raise ValueError('영상 보정은 첨부된 2048 x 1276 PNG 전용입니다. 원본 PNG 또는 --loads-csv를 사용하세요.')


    sfd = []
    bmd = []
    fit_records = []
    for i, (a, b) in enumerate(zip(LOAD_BREAKS[:-1], LOAD_BREAKS[1:])):
        if i == 4:

            slope = (sfd[-1][1] - sfd[-1][0]) / (LOAD_BREAKS[4] - LOAD_BREAKS[3])
            ends = [-2.842 - slope * (b - a), -2.842]
            rms = None
            npx = 0
        else:
            xx, yy = curve_pixels(rgb, 'shear', a, b)
            u = (xx - a) / (b - a)
            fixed = None
            if i == 0:
                fixed = ([0.0], [269.0])
            elif i == 5:
                fixed = ([0.0], [269.0 - 60.8 * 2.222])
            elif i == 8:
                fixed = ([1.0], [269.0])
            coef, rms, used = robust_polyfit(u, yy, 1, fixed)
            ends = ((269.0 - np.polynomial.polynomial.polyval([0., 1.], coef)) / 60.8).tolist()
            npx = int(used.sum())
        sfd.append(ends)
        fit_records.append(dict(curve='SFD', x_start_mm=a, x_end_mm=b,
                                rms_pixel=rms, used_columns=npx))
    for i, (a, b) in enumerate(zip(BMD_BREAKS[:-1], BMD_BREAKS[1:])):
        xx, yy = curve_pixels(rgb, 'moment', a, b)
        u = (xx - a) / (b - a)
        fixed = None
        if i == 3:
            fixed = ([1.], [769.5 - .672 * (-194.302)])
        elif i == 4:
            fixed = ([0.], [769.5 - .672 * (-453.027)])
        if i == 0:

            cc, rms, used = robust_polyfit(u ** 2, yy, 1, ([0.], [769.5]))
            coef = np.array([cc[0], 0., cc[1]])
        elif i == 7:

            cc, rms, used = robust_polyfit((1 - u) ** 2, yy, 1, ([0.], [769.5]))
            coef = np.array([cc[0] + cc[1], -2 * cc[1], cc[1]])
        else:
            coef, rms, used = robust_polyfit(u, yy, 2, fixed)
        mcoef = -coef / .672
        mcoef[0] += 769.5 / .672
        bmd.append(mcoef)
        fit_records.append(dict(curve='BMD', x_start_mm=a, x_end_mm=b,
                                rms_pixel=rms, used_columns=int(used.sum())))

    bmd = np.asarray(bmd)
    endpoints = np.array([[c[0], c.sum()] for c in bmd])
    for i in range(len(bmd) - 1):
        if abs(BMD_BREAKS[i + 1] - 140.6) > 1e-9:
            avg = .5 * (endpoints[i, 1] + endpoints[i + 1, 0])
            endpoints[i, 1] = endpoints[i + 1, 0] = avg
    for i, c in enumerate(bmd):
        d0, d1 = endpoints[i] - [c[0], c.sum()]
        if i == 0:
            c[2] += d1
        elif i == len(bmd) - 1:
            c += d0 * np.array([1., -2., 1.])
        else:
            c[0] += d0
            c[1] += d1 - d0
    model = dict(sfd=np.asarray(sfd), bmd=bmd)
    save_csv(out / 'digitization_quality.csv', fit_records)
    rows = []
    for i, (a, b) in enumerate(zip(LOAD_BREAKS[:-1], LOAD_BREAKS[1:])):
        rows.append(dict(x_start_mm=a, x_end_mm=b, V_start_N=sfd[i][0], V_end_N=sfd[i][1]))
    save_csv(out / 'sfd_segments.csv', rows)
    save_csv(out / 'bmd_segments.csv', [dict(x_start_mm=a, x_end_mm=b,
             M_c0_Nmm=c[0], M_c1_Nmm=c[1], M_c2_Nmm=c[2])
             for a, b, c in zip(BMD_BREAKS[:-1], BMD_BREAKS[1:], bmd)])
    return model


def interpolate_loads(model, x, side='right'):
    x = np.asarray(x, dtype=float)
    if np.any((x < 0) | (x > LENGTH)):
        raise ValueError('하중 그래프 범위 밖의 좌표입니다.')
    i = np.clip(np.searchsorted(LOAD_BREAKS, x, side=side) - 1, 0, len(LOAD_BREAKS) - 2)
    u = (x - LOAD_BREAKS[i]) / (LOAD_BREAKS[i + 1] - LOAD_BREAKS[i])
    v = (1 - u) * model['sfd'][i, 0] + u * model['sfd'][i, 1]
    j = np.clip(np.searchsorted(BMD_BREAKS, x, side=side) - 1, 0, len(BMD_BREAKS) - 2)
    w = (x - BMD_BREAKS[j]) / (BMD_BREAKS[j + 1] - BMD_BREAKS[j])
    c = model['bmd'][j]
    m = c[..., 0] + w * c[..., 1] + w ** 2 * c[..., 2]
    return v, m


def read_load_table(path):

    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    data = np.array([[float(r[k]) for k in ['x_mm', 'V_N', 'M_Nmm']] for r in rows])
    if len(data) < 2 or not np.isfinite(data).all() or np.any(np.diff(data[:, 0]) < 0):
        raise ValueError('하중 CSV는 유한한 값, 오름차순 x_mm,V_N,M_Nmm이어야 합니다.')
    if abs(data[0, 0]) > 1e-9 or abs(data[-1, 0] - LENGTH) > 1e-9:
        raise ValueError(f'하중 CSV는 0~{LENGTH} mm를 포함해야 합니다.')
    if np.unique(data[:, 0], return_counts=True)[1].max() > 2:
        raise ValueError('동일 위치의 하중은 최대 두 행(left, right)이어야 합니다.')
    return data


def table_load(data, x, side):
    exact = np.flatnonzero(abs(data[:, 0] - x) < 1e-9)
    if len(exact):
        return data[exact[0] if side == 'left' else exact[-1], 1:]
    j = np.searchsorted(data[:, 0], x, side='right')
    a, b = data[j - 1], data[j]
    return a[1:] + (x - a[0]) / (b[0] - a[0]) * (b[1:] - a[1:])


def circular_coefficients(n, perimeter, thickness):

    radius = np.asarray(perimeter, dtype=float) / (2 * np.pi)
    theta = np.arange(n) * (2 * np.pi / n)
    yy = np.cos(theta)

    skin_I = thickness * np.asarray(perimeter) * radius ** 2 * (2 + np.cos(2 * np.pi / n)) / 6
    area_I = n * radius ** 2 / 2

    qb_unit = -2 / n * np.cumsum(yy)
    closed_unit = qb_unit - qb_unit.mean()
    return radius, skin_I, area_I, closed_unit


def fuselage_stringer_design(stringer_num, stringer_area,
                            fuselage_cross_section_circumference,
                            skin_thickness, M, Torque, Sy):

    if not isinstance(stringer_num, (int, np.integer)) or stringer_num < 3:
        raise ValueError('스트링거 개수는 3 이상의 정수여야 합니다.')
    if stringer_area < 0 or fuselage_cross_section_circumference <= 0 or skin_thickness <= 0:
        raise ValueError('단면적 >= 0, 둘레 > 0, 두께 > 0 이어야 합니다.')
    r, skin_i, area_i, closed = circular_coefficients(
        stringer_num, fuselage_cross_section_circumference, skin_thickness)
    sigma = abs(M) * r / (skin_i + stringer_area * area_i)
    q = Sy / r * closed + Torque / (2 * np.pi * r ** 2)
    return float(sigma), float(np.max(abs(q)))


def load_original_module(path):
    spec = importlib.util.spec_from_file_location('user_fuselage_module', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    fun = getattr(module, 'fuselage_stringer_design', None)
    if not callable(fun):
        raise ValueError('원본 모듈에 fuselage_stringer_design 함수가 없습니다.')

    for n in (8, 12, 16, 20):
        for area in (0., .1, 10.):
            for moment, shear in ((-453.027, 2.842), (150., -2.0)):
                args = (n, area, 100., .4, moment, 0., shear)
                if not np.allclose(fun(*args), fuselage_stringer_design(*args), rtol=1e-10, atol=1e-11):
                    raise ValueError('원본 모듈이 검증한 버전과 다릅니다. 자동 보정식을 적용하지 않습니다.')
    return fun


def solve_sizes(records, counts, thickness, limit, margin, min_area, original):
    target = limit - margin
    c = np.array([r['perimeter_mm'] for r in records])
    m = np.array([r['M_Nmm'] for r in records])
    v = np.array([r['V_N'] for r in records])
    results, stress_rows = [], []
    for n in counts:
        radius, skin_i, area_i, unit_q = circular_coefficients(n, c, thickness)

        required = (abs(m) * radius / target - skin_i) / area_i
        area = max(float(np.max(required)), min_area, 0.)
        if area > min_area:
            area = float(np.nextafter(area, np.inf))
        sigma = abs(m) * radius / (skin_i + area * area_i)
        tau = abs(v) / radius * np.max(abs(unit_q)) / thickness
        if n % 4 == 0:

            computed = np.array([original(n, area, cc, thickness, mm, 0., vv)
                                 for cc, mm, vv in zip(c, m, v)])
            if not np.allclose(computed[:, 0], sigma, rtol=1e-9, atol=1e-10):
                raise ValueError(f'N={n}: 원본 직접응력 검증 실패')
            if not np.allclose(computed[:, 1] / thickness, tau, rtol=1e-9, atol=1e-10):
                raise ValueError(f'N={n}: 원본 전단응력 검증 실패')
            sigma, tau = computed[:, 0], computed[:, 1] / thickness
            engine = 'attached_module'
        else:
            engine = 'generalized_same_boom_model'
        feasible = bool(np.all(sigma < limit) and np.all(tau < limit) and np.all(tau <= target))
        si, ti = int(np.argmax(sigma)), int(np.argmax(tau))
        status = ('infeasible_shear' if not feasible else
                  'zero_area_feasible' if area == 0 else
                  'minimum_area_floor' if area == min_area else 'stress_limited')

        results.append(dict(stringer_count=n, area_each_mm2=area if feasible else None,
                            total_stringer_area_mm2=n * area if feasible else None,
                            max_direct_MPa=float(sigma[si]), max_shear_MPa=float(tau[ti]),
                            direct_at_x_mm=records[si]['x_mm'], direct_side=records[si]['side'],
                            shear_at_x_mm=records[ti]['x_mm'], shear_side=records[ti]['side'],
                            feasible=feasible, status=status, engine=engine))
        for r, s, t in zip(records, sigma, tau):
            stress_rows.append(dict(stringer_count=n, area_each_mm2=area,
                                    x_mm=r['x_mm'], side=r['side'], direct_MPa=float(s),
                                    shear_MPa=float(t), shear_flow_N_per_mm=float(t * thickness)))
    return results, stress_rows


def make_figures(out, records, selected, sections, model, load_data):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    x = np.array([r['x_mm'] for r in records])
    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
    for ax, key, label in zip(axes, ['V_N', 'M_Nmm', 'perimeter_mm'],
                              ['Vertical shear [N]', 'Bending moment [N mm]', 'Skin perimeter [mm]']):
        ax.plot(x, [r[key] for r in records], lw=1.5)
        ax.set_ylabel(label)
        ax.grid(alpha=.25)
    axes[-1].set_xlabel('Distance from fuselage nose [mm]')
    fig.tight_layout()
    fig.savefig(out / 'extracted_geometry_loads.png', dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(2, 4, figsize=(13, 7))
    for ax, (xx, segments, polygon) in zip(axes.flat, sections):
        from matplotlib.collections import LineCollection
        ax.add_collection(LineCollection(segments, colors='.7', linewidths=.6))
        p = np.vstack([polygon, polygon[0]])
        ax.plot(p[:, 0], p[:, 1], color='#007c91', lw=1.5)
        ax.autoscale()
        ax.set_aspect('equal')
        ax.set_title(f'x = {xx:.2f} mm')
        ax.set_xlabel('STL Y [mm]')
        ax.set_ylabel('STL Z [mm]')
        ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(out / 'section_selection.png', dpi=150)
    plt.close(fig)
    if model is not None:
        rgb = np.asarray(Image.open(selected['image']))
        fig, ax = plt.subplots(figsize=(14, 9))
        ax.imshow(rgb)
        px = 195.5 + x / LENGTH * (1965.0 - 195.5)
        ax.plot(px, 269.0 - 60.8 * np.array([r['V_N'] for r in records]),
                color='#db17cb', lw=1, label='Digitized SFD')
        ax.plot(px, 769.5 - .672 * np.array([r['M_Nmm'] for r in records]),
                color='#00a18c', lw=1, label='Digitized BMD')
        ax.set_xlim(175, 1980)
        ax.set_ylim(1140, 80)
        ax.legend(loc='center')
        ax.axis('off')
        fig.tight_layout()
        fig.savefig(out / 'digitization_overlay.png', dpi=150)
        plt.close(fig)


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--stl')
    p.add_argument('--image')
    p.add_argument('--module', help='원본 Python 모듈 경로')
    p.add_argument('--loads-csv', help='PNG 대체: x_mm,V_N,M_Nmm; 동일 x의 left/right는 두 행')
    p.add_argument('--out', type=Path, default=ROOT / 'results')
    p.add_argument('--step', type=float, default=.1, help='mm; 기본 0.1')
    p.add_argument('--skin', type=float, default=.4, help='mm; 기본 0.4')
    p.add_argument('--limit', type=float, default=35., help='MPa; 기본 35')
    p.add_argument('--margin', type=float, default=1e-6, help='strict 부등식용 MPa 여유')
    p.add_argument('--min-area', type=float, default=0., help='제조상 개별 스트링거 최소면적 mm^2')
    p.add_argument('--n-min', type=int, default=8, help='4의 배수; 개수는 4개씩 증가')
    p.add_argument('--n-max', type=int, default=20, help='4의 배수; 기본 20')
    p.add_argument('--x-origin', type=float, default=-92.08, help='하중 x=0에 대응하는 STL X [mm]')
    p.add_argument('--stl-scale', type=float, default=1., help='STL 좌표 -> mm 배율')
    p.add_argument('--section-mode', choices=['skin-envelope', 'contour'], default='skin-envelope')
    p.add_argument('--body-patches', help='자동 선택 대체: 쉼표로 구분한 patch ID')
    p.add_argument('--no-plots', action='store_true')
    return p.parse_args(argv)


def main(argv=None):
    args = arguments(argv)
    if not (0 < args.step <= LENGTH and args.skin > 0 and 0 < args.margin < args.limit
            and args.min_area >= 0 and 4 <= args.n_min <= args.n_max and args.stl_scale > 0
            and args.n_min % 4 == 0 and args.n_max % 4 == 0):
        raise ValueError('간격/두께/개수/허용응력/최소면적 인수를 확인하세요.')
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    paths = dict(stl=find_input(args.stl, 'Fuselage_stl.stl', '*.stl'),
                 module=find_input(args.module, 'module.py', 'module*.py'))
    if not args.loads_csv:
        paths['image'] = find_input(args.image, 'SFD_and_BMD.png', 'SFD*.png')
    original = load_original_module(paths['module'])
    triangles = read_stl(paths['stl'], args.stl_scale)
    labels, patches = surface_patches(triangles)
    selected = [int(x) for x in args.body_patches.split(',')] if args.body_patches else [p['patch_id'] for p in patches if p['selected']]
    if not selected or not set(selected).issubset(set(labels.tolist())):
        raise ValueError('동체 패치 선택이 비어 있거나 ID가 없습니다.')
    for p in patches:
        p['selected'] = p['patch_id'] in selected
    save_csv(out / 'stl_surface_patches.csv', patches)
    body = triangles[np.isin(labels, selected)]
    body_lo, body_hi = body[:, :, 0].min(), body[:, :, 0].max()
    if args.x_origin < body_lo - .01 or args.x_origin + LENGTH > body_hi + .01:
        raise ValueError(f'좌표 정렬 불일치: 동체 X=[{body_lo},{body_hi}], 하중 범위=[{args.x_origin},{args.x_origin+LENGTH}]')
    model = extract_loads(paths['image'], out) if not args.loads_csv else None
    load_data = read_load_table(args.loads_csv) if args.loads_csv else None
    extra_breaks = load_data[:, 0] if load_data is not None else LOAD_BREAKS
    patch_breaks = [p[k] - args.x_origin for p in patches if p['selected']
                    for k in ['x_min', 'x_max'] if 0 < p[k] - args.x_origin < LENGTH]
    regular = np.arange(int(np.floor(LENGTH / args.step)) + 1) * args.step
    grid = np.unique(np.round(np.r_[regular, extra_breaks, patch_breaks, LENGTH], 8))

    two_sided = set(np.round(np.r_[extra_breaks[1:-1], patch_breaks], 8).tolist())
    records, sections = [], []
    sample_x = [12.08, 52.08, 140.60, 242.08, 292.08, 372.08, 432.08, 467.68]
    for x in grid:
        for side in (['left', 'right'] if x in two_sided else ['right']):
            segments, evaluated = slice_segments(body, args.x_origin + x, side)
            try:
                polygon = section_polygon(segments, args.section_mode)
            except ValueError as e:
                raise ValueError(f'x={x} mm ({side}): {e}') from e
            circumference, enclosed = polygon_properties(polygon)
            if circumference <= 0 or enclosed <= 0:
                raise ValueError(f'x={x}: 0 또는 음수인 단면입니다.')
            v, m = (table_load(load_data, x, side) if load_data is not None
                    else interpolate_loads(model, x, side))
            records.append(dict(x_mm=float(x), side=side, stl_x_requested_mm=float(args.x_origin + x),
                                stl_x_evaluated_mm=evaluated, perimeter_mm=circumference,
                                enclosed_area_mm2=enclosed, equivalent_radius_mm=circumference / (2 * np.pi),
                                circularity=4 * np.pi * enclosed / circumference ** 2,
                                V_N=float(v), M_Nmm=float(m), Torque_Nmm=0.))
    for xx in sample_x:
        sg, _ = slice_segments(body, args.x_origin + xx)
        sections.append((xx, sg, section_polygon(sg, args.section_mode)))
    save_csv(out / 'sections_loads_0p1mm.csv', records)
    result, stresses = solve_sizes(records, range(args.n_min, args.n_max + 1, 4), args.skin,
                                    args.limit, args.margin, args.min_area, original)
    save_csv(out / 'optimization_summary.csv', result)
    save_csv(out / 'stresses_all_counts.csv', stresses)
    feasible = [r for r in result if r['feasible']]
    best_area = min((r['area_each_mm2'] for r in feasible), default=None)
    ties = [r['stringer_count'] for r in feasible if abs(r['area_each_mm2'] - best_area) < 1e-12]
    metadata = dict(units=dict(length='mm', force='N', moment='N mm', area='mm^2', stress='MPa'),
                    inputs={k:dict(filename=v.name, sha256=sha256(v)) for k, v in paths.items()},
                    parameters={k:str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                    body_patch_ids=selected, body_x_extent_mm=[float(body_lo), float(body_hi)],
                    graph_extent_mm=[0, LENGTH], regular_grid_count=len(regular),
                    unique_stations=len(grid), load_cases=len(records),
                    best_area_each_mm2=best_area, tied_stringer_counts=ties,
                    zero_area_meaning='If A>0 is required, 0 is an infimum; specify --min-area for a physical positive bound.',
                    assumptions=[
                        'STL X=-92.08 maps to load x=0; +X aft; STL units mm (user confirmed).',
                        'Uniform stringer area along the complete fuselage; counts 8,12,16,20 by default (step 4).',
                        'Skin envelope uses the convex hull of selected fuselage slice points; mounting recesses are bridged.' if args.section_mode == 'skin-envelope' else 'Largest closed material contour; mounting recesses are followed; inner loops are excluded.',
                        'Perimeter is converted to an equivalent circular section, following the supplied module.',
                        'Skin is treated as the thin-wall reference line; no outer-to-mid-surface offset.',
                        'Skin carries bending via equivalent boom areas. Stringers carry direct stress; skin carries shear.',
                        'Vertical shear acts through the circular shear center; torque is zero.',
                        'No axial force, buckling, local stress concentration, joint sizing or manufacturing constraints are included.',
                        'Stress constraints are separate abs(direct)<35 and abs(shear)<35 MPa by default, not a von Mises criterion.',
                        'Image digitization is approximate: 0.2643 mm/pixel, 0.01645 N/pixel, 1.488 N mm/pixel.',
                        '0.1 mm station spacing is interpolation resolution, not input-image accuracy.',
                        'At 139.78..140.60 mm the SFD uses the annotated -2.842 N at 140.60-left and preceding slope; this short segment is unresolved in the PNG.',
                        'BMD jump at 140.60 mm retains both -194.302 and -453.027 N mm; SFD retains -2.842 and +2.222 N.',
                        'Last 0.005 mm difference between STL end and graph is clamped to the STL end one-sided limit.'
                    ])
    if load_data is not None:
        metadata['inputs']['loads_csv'] = dict(filename=Path(args.loads_csv).name, sha256=sha256(args.loads_csv))
    (out / 'run_metadata.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
    if not args.no_plots:
        make_figures(out, records, paths, sections, model, load_data)
    for r in result:
        value = '해 없음' if r['area_each_mm2'] is None else f"{r['area_each_mm2']:.9g} mm²"
        print(f"{r['stringer_count']}개: {value}")
    return 0 if feasible else 2


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (ValueError, FileNotFoundError) as exc:
        print(f'오류: {exc}', file=sys.stderr)
        sys.exit(1)
