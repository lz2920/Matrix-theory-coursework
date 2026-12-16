"""Run the numerical study from the nine existing PAW surface snapshots."""

import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
SOURCE = (ROOT.parent / '20261204-Feng2018三维熔池复现' / 'runs'
          / 'paper-figures-13s' / 'paper_surfaces.csv')
EXPECTED_HASH = 'cbfbc4e9f0770f6ddf31eb23d3f77532abe433f23fdc268726e2bde0068aa100'
TIMES = (0.6, 1, 2, 3, 5, 7, 9, 11, 13)
LAYOUTS = ('uniform', 'seam')
BUDGETS = (24, 48, 96)
METRICS = ('rmse_K', 'peak_abs_K', 'width_abs_mm')
SOLIDUS = 1663.0
SEED = 20261216
REPEATS = 30


def load_snapshots(path):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != EXPECTED_HASH:
        raise ValueError(f'Unexpected source SHA-256: {digest}')
    data = np.loadtxt(path, delimiter=',', skiprows=1, usecols=(0, 1, 2, 3))
    time, x, y = (np.unique(data[:, column]) for column in range(3))
    if tuple(time) != TIMES or (len(x), len(y)) != (108, 48) or not np.isfinite(data).all():
        raise ValueError('Input does not match the planned time and spatial grid.')
    xx, yy = np.meshgrid(x, y, indexing='ij')
    xy = np.column_stack((xx.ravel(), yy.ravel()))
    frames = []
    for stamp in time:
        frame = data[data[:, 0] == stamp]
        frame = frame[np.lexsort((frame[:, 2], frame[:, 1]))]
        if not np.array_equal(frame[:, 1:3], xy):
            raise ValueError(f'Missing, duplicate or different coordinates at {stamp} s.')
        frames.append(frame[:, 3])
    return x, y, xy, np.column_stack(frames), digest


def sensor_rows(layout, budget, nx, ny):
    def centers(size, count):
        return np.floor((np.arange(count) + 0.5) * size / count).astype(int)

    count = budget // 8
    i = centers(nx, 8)
    if layout == 'uniform':
        j = centers(ny, count)
    else:
        j = np.r_[centers(16, 2 * count // 3), 16 + centers(ny - 16, count // 3)]
    return (i[:, None] * ny + j).ravel()


def interpolation_weights(xy, sensors):
    distance_squared = np.sum((xy[:, None] - xy[sensors]) ** 2, axis=2)
    weights = np.divide(1, distance_squared, out=np.zeros_like(distance_squared),
                        where=distance_squared > 0)
    weights /= weights.sum(axis=1, keepdims=True)
    weights[sensors] = np.eye(len(sensors))
    return weights


def sampled_inverse(basis, sensors):
    matrix = basis[sensors]
    left, singular, right_t = np.linalg.svd(matrix, full_matrices=False)
    keep = singular > max(matrix.shape) * np.finfo(float).eps * singular[0]
    inverse = (right_t[keep].T / singular[keep]) @ left[:, keep].T
    rank = int(np.count_nonzero(keep))
    condition = singular[0] / singular[-1] if rank == basis.shape[1] else np.inf
    return inverse, singular, rank, condition


def width_profiles(fields, y):
    """Return half-width by x, outside hot patches, and censored crossings."""
    hot = fields >= SOLIDUS
    first_cold = np.argmax(~hot, axis=-1)
    clipped = hot.all(axis=-1)
    isolated = ((np.arange(len(y)) > first_cold[..., None]) & hot).any(axis=-1) & ~clipped
    # A hot cell beyond the first cold cell is disconnected along this profile.
    right = np.maximum(first_cold, 1)
    left = right - 1
    t0 = np.take_along_axis(fields, left[..., None], axis=-1)[..., 0]
    t1 = np.take_along_axis(fields, right[..., None], axis=-1)[..., 0]
    crossing = (first_cold > 0) & ~clipped
    fraction = np.divide(t0 - SOLIDUS, t0 - t1, out=np.zeros_like(t0), where=crossing)
    half = np.where(crossing, y[left] + (y[right] - y[left]) * fraction, 0.0)
    half[clipped] = y[-1] + (y[-1] - y[-2]) / 2
    return half, isolated, clipped


def evaluate(fields, reference, y):
    fields = np.atleast_2d(fields)
    half, isolated, clipped = width_profiles(fields.reshape(len(fields), -1, len(y)), y)
    ref_half, ref_isolated, ref_clipped = width_profiles(reference.reshape(-1, len(y)), y)
    reference_width = 2 * float(ref_half.max())
    results = []
    for field, profile, islands, boundary in zip(fields, half, isolated, clipped, strict=True):
        max_i = int(np.argmax(profile))
        width = 2 * float(profile[max_i])
        peak = float(field.max())
        peak_delta = peak - float(reference.max())
        width_delta = width - reference_width
        valid = not bool(boundary.any() or ref_clipped.any())
        results.append(dict(
            rmse_K=float(np.sqrt(np.mean((field - reference) ** 2))),
            reference_peak_K=float(reference.max()), peak_K=peak,
            peak_bias_K=peak_delta, peak_abs_K=abs(peak_delta),
            reference_width_mm=reference_width, width_mm=width,
            width_bias_mm=width_delta if valid else np.nan,
            width_abs_mm=abs(width_delta) if valid else np.nan,
            reference_max_x_index=int(ref_half.argmax()) if reference_width > 0 else '',
            max_x_index=max_i if width > 0 else '', valid_width=int(valid),
            reference_isolated=int(ref_isolated.any()), isolated=int(islands.any()),
            reference_clipped=int(ref_clipped.any()), clipped=int(boundary.any()),
            missed_melt=int(reference_width > 0 and width == 0),
            false_melt=int(reference_width == 0 and width > 0),
        ))
    return results


def verify_algorithms():
    y = np.array([0.5, 1.5, 2.5, 3.5])
    profiles = SOLIDUS + np.array([[2, 1, -1, -2], [-1, -2, -3, -4],
                                  [-1, 1, 1, -1], [2, 1, 1, 1]])
    widths, islands, clipped = width_profiles(profiles, y)
    np.testing.assert_allclose(widths, [2, 0, 0, 4])
    np.testing.assert_array_equal(islands, [False, False, True, False])
    np.testing.assert_array_equal(clipped, [False, False, False, True])
    basis = np.linalg.qr(np.array([[2, 0], [1, 3], [2, 2], [1, 0]], dtype=float))[0]
    rows = np.array([0, 1, 2])
    inverse, _, rank, _ = sampled_inverse(basis, rows)
    coefficients = np.array([43.0, -22.0])
    assert rank == 2
    np.testing.assert_allclose(inverse @ (basis[rows] @ coefficients), coefficients)


def write_csv(path, records):
    with path.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)


def summarize(records, group_columns, noise=False):
    grouped = {}
    for record in records:
        key = tuple(record[column] for column in group_columns)
        grouped.setdefault(key, []).append(record)
    summary = []
    for key, group in grouped.items():
        row = dict(zip(group_columns, key, strict=True), count=len(group))
        row['valid_width_count'] = sum(item['valid_width'] for item in group)
        for metric in METRICS:
            if noise and 'time_s' not in group_columns:
                # Average across times within each repeat, then report across repeats.
                repeat_means = {}
                for item in group:
                    repeat_means.setdefault(item['repeat'], []).append(item[metric])
                values = [np.mean(values) for values in repeat_means.values()]
            else:
                values = [item[metric] for item in group]
            values = np.asarray(values)
            values = values[np.isfinite(values)]
            row[f'{metric}_n'] = len(values)
            if noise:
                q = np.quantile(values, [0.25, 0.5, 0.75]) if len(values) else [np.nan] * 3
                for suffix, value in zip(('q25', 'median', 'q75'), q, strict=True):
                    row[f'{metric}_{suffix}'] = float(value)
            else:
                row[f'{metric}_mean'] = float(values.mean()) if len(values) else np.nan
        summary.append(row)
    return summary


def run(out):
    verify_algorithms()
    x, y, xy, snapshots, digest = load_snapshots(SOURCE)
    out.mkdir(parents=True, exist_ok=True)
    sensors = {(layout, m): sensor_rows(layout, m, len(x), len(y))
               for m in BUDGETS for layout in LAYOUTS}
    idw = {key: interpolation_weights(xy, rows) for key, rows in sensors.items() if key[1] == 48}
    sensor_data = [dict(layout=layout, sensors=m, flat_index=int(i), x_index=int(i // len(y)),
                        y_index=int(i % len(y)), x_mm=xy[i, 0], y_mm=xy[i, 1])
                   for (layout, m), rows in sensors.items() for i in rows]
    rng = np.random.Generator(np.random.PCG64(SEED))
    data, spectra, training, noise_data = [], [], [], []
    main_fields = {'reference': snapshots.T, **{
        name: np.empty_like(snapshots.T) for name in ('projection', 'uniform', 'seam')}}

    for fold, time in enumerate(TIMES):
        reference = snapshots[:, fold]
        train = snapshots[:, np.arange(len(TIMES)) != fold]
        mean = train.mean(axis=1)
        centered = reference - mean
        basis, singular, _ = np.linalg.svd(train - mean[:, None], full_matrices=False)
        for k, value in enumerate(singular, 1):
            training.append(dict(time_s=time, mode=k, singular_K=value,
                                 normalized=value / singular[0],
                                 cumulative=np.sum(singular[:k] ** 2) / np.sum(singular ** 2)))

        draws = rng.standard_normal((REPEATS, len(xy)))
        projections = {}
        for r in range(1, 6):
            u = basis[:, :r]
            target_coefficients = u.T @ centered
            projected = mean + u @ target_coefficients
            projections[r] = projected
            if r == 3:
                main_fields['projection'][fold] = projected
            data.append(dict(time_s=time, method='projection', layout='full', sensors=len(xy),
                             modes=r, **evaluate(projected, reference, y)[0]))

        for (layout, m), rows in sensors.items():
            for r in range(1, 6) if m == 48 else (3,):
                u = basis[:, :r]
                inverse, values, rank, condition = sampled_inverse(u, rows)
                observed = reference[rows]
                estimate = mean + u @ (inverse @ (observed - mean[rows]))
                identity = dict(time_s=time, layout=layout, sensors=m, modes=r)
                stats = evaluate(estimate, reference, y)[0]
                data.append(dict(method='svd', **identity, **stats))
                projection_mse = np.mean((projections[r] - reference) ** 2)
                coefficient_mse = np.mean((estimate - projections[r]) ** 2)
                np.testing.assert_allclose(stats['rmse_K'] ** 2, projection_mse + coefficient_mse,
                                           rtol=1e-10, atol=1e-10)
                singular_columns = {f'alpha{k+1}': values[k] if k < r else '' for k in range(5)}
                spectra.append(dict(**identity, numerical_rank=rank, condition=condition,
                                    alpha_min=values[-1], **singular_columns,
                                    projection_rmse_K=np.sqrt(projection_mse),
                                    coefficient_rmse_K=np.sqrt(coefficient_mse)))
                if m != 48 or r != 3:
                    continue
                main_fields[layout][fold] = estimate
                idw_stats = evaluate(idw[layout, m] @ observed, reference, y)[0]
                idw_identity = dict(identity, modes=0)
                data.append(dict(method='idw', **idw_identity, **idw_stats))
                for method, key, result in [('svd', identity, stats), ('idw', idw_identity, idw_stats)]:
                    noise_data.append(dict(method=method, **key, sigma_K=0, repeat=0, **result))
                for sigma in (5, 20):
                    noisy = observed + sigma * draws[:, rows]
                    rebuilt = mean + ((noisy - mean[rows]) @ inverse.T) @ u.T
                    interpolated = noisy @ idw[layout, m].T
                    for method, key, fields in [('svd', identity, rebuilt),
                                                ('idw', idw_identity, interpolated)]:
                        noise_data.extend(dict(method=method, **key, sigma_K=sigma, repeat=repeat, **stats)
                                          for repeat, stats in enumerate(evaluate(fields, reference, y), 1))

    main = [item for item in data if (item['method'], item['sensors'], item['modes'])
            in {('svd', 48, 3), ('idw', 48, 0), ('projection', len(xy), 3)}]
    assert len(main) == 45 and len(data) == 189 and len(noise_data) == 2196
    metrics_by_group = ('method', 'layout', 'sensors', 'modes')
    for name, records in {
        '测点坐标': sensor_data, '无噪声明细': data, '主实验逐帧': main,
        '无噪声汇总': summarize(data, metrics_by_group), '训练谱': training,
        '观测谱与误差分量': spectra, '噪声明细': noise_data,
        '噪声逐帧汇总': summarize(noise_data, (*metrics_by_group, 'sigma_K', 'time_s'), noise=True),
        '噪声跨帧汇总': summarize(noise_data, (*metrics_by_group, 'sigma_K'), noise=True),
    }.items():
        write_csv(out / f'{name}.csv', records)

    candidates = [item for item in main if item['method'] == 'svd' and item['valid_width']
                  and item['time_s'] != 7]
    case = min(candidates, key=lambda item: (-item['width_abs_mm'], item['time_s']))
    worst = min((item for item in main if item['method'] == 'svd' and item['valid_width']),
                key=lambda item: (-item['width_abs_mm'], item['time_s']))
    case_specs = []
    profile_data = []
    for time, layout in [(7, 'reference'), (case['time_s'], case['layout'])]:
        fold = TIMES.index(time)
        fields = {name: frames[fold].reshape(len(x), len(y)) for name, frames in main_fields.items()}
        profile, _, _ = width_profiles(fields[layout], y)
        index = int(profile.argmax())
        case_specs.append(dict(time_s=time, slice_selected_by=layout, x_index=index, x_mm=x[index]))
        for j, coord in enumerate(y):
            profile_data.append(dict(time_s=time, x_mm=x[index], y_mm=coord,
                                     **{f'{name}_K': field[index, j] for name, field in fields.items()}))
    write_csv(out / '典型和异常帧剖面.csv', profile_data)
    np.savez_compressed(out / '主实验温度场.npz', x_mm=x, y_mm=y, time_s=TIMES, **main_fields)
    metadata = dict(source=str(SOURCE.relative_to(ROOT.parent)), sha256=digest, python=platform.python_version(),
                    numpy=np.__version__, seed=SEED, generator='PCG64', repeats=REPEATS,
                    cases=case_specs, worst_case=worst,
                    checks=['shared input grid and hash', 'synthetic modal recovery',
                            'four width profiles', 'orthogonal error identity in every SVD reconstruction',
                            'expected result row counts'])
    (out / '复现记录.json').write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'Wrote {len(main)} main, {len(data)} noise-free and {len(noise_data)} noise rows to {out}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT / '结果数据')
    run(parser.parse_args().out)
