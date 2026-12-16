"""Render the six figures from the exported experiment data."""

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, fontManager
from matplotlib.lines import Line2D
import numpy as np


ROOT = Path(__file__).resolve().parent
COLORS = {'uniform': '#146386', 'seam': '#A84B28', 'full': '#454A51'}
LAYOUT_NAMES = {'uniform': '均匀', 'seam': '焊道加密', 'full': '完整场投影'}
SERIES = (('svd', 'uniform'), ('svd', 'seam'), ('idw', 'uniform'),
          ('idw', 'seam'), ('projection', 'full'))
METRICS = ('rmse_K', 'width_abs_mm')
YLABELS = ('温度 RMSE (K)', '熔宽绝对误差 (mm)')
FIG_NAMES = ('01-布点与熔宽口径', '02-训练温度场奇异值谱', '03-逐帧重建误差',
             '04-模态数与测点数', '05-测温噪声敏感性', '06-等温线与横向剖面')


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def create_figure(rows=1, legend=False):
    fig, grid = plt.subplots(rows, 2, figsize=(6.25, 2.85 if rows == 1 else 5.15), squeeze=False)
    fig.subplots_adjust(left=.11, right=.977, bottom=.17 if rows == 1 else .102,
                        top=.79 if legend else .89, wspace=.39, hspace=.55)
    for index, ax in enumerate(grid.flat):
        ax.annotate(chr(ord('a') + index), (0, 1), xycoords='axes fraction',
                    xytext=(-19, 12), textcoords='offset points', va='bottom',
                    fontsize=10, fontweight='bold', annotation_clip=False)
    return fig, grid


def style(method, layout):
    return dict(color=COLORS[layout], linestyle={'svd': '-', 'idw': '--', 'projection': ':'}[method],
                marker={'uniform': 'o', 'seam': 's', 'full': '^'}[layout], markersize=3.0)


def series_name(method, layout):
    if method == 'projection':
        return LAYOUT_NAMES[layout]
    return LAYOUT_NAMES[layout] + (' SVD' if method == 'svd' else ' 插值')


def legend(fig, entries, columns):
    handles = [Line2D([], [], **props) for _, props in entries]
    fig.legend(handles, [label for label, _ in entries], loc='upper center',
               bbox_to_anchor=(.53, .98), ncols=columns, columnspacing=1.1)


def solidus(ax, x, y, field, **kwargs):
    # The nearest center is used at the symmetry line, as in width extraction.
    yy = np.r_[0, y]
    augmented = np.column_stack((field[:, 0], field))
    ax.contour(x, yy, augmented.T, levels=[1663], **kwargs)


def plot_layouts(fields, sensors, main):
    fig, axes = create_figure()
    x, y, time = (fields[k] for k in ('x_mm', 'y_mm', 'time_s'))
    index = int(np.flatnonzero(time == 7)[0])
    reference = fields['reference'][index].reshape(len(x), len(y))
    for ax, layout in zip(axes.flat, ('uniform', 'seam'), strict=True):
        selected = [row for row in sensors if row['layout'] == layout and row['sensors'] == '48']
        solidus(ax, x, y, reference, colors='#454A51', linewidths=1.05)
        ax.scatter([float(row['x_mm']) for row in selected], [float(row['y_mm']) for row in selected],
                   color=COLORS[layout], s=10, linewidths=0, zorder=3)
        ax.set(title=f'{LAYOUT_NAMES[layout]}布点', xlabel='焊向 x (mm)', ylabel='半域横向 y (mm)',
               xlim=(0, 40.5), ylim=(0, 18), xticks=[0, 10, 20, 30, 40], yticks=[0, 6, 12, 18])
    result = next(row for row in main if float(row['time_s']) == 7)
    half_width = float(result['reference_width_mm']) / 2
    position = x[int(result['reference_max_x_index'])]
    axes[0, 0].annotate('', xy=(position, half_width), xytext=(position, 0),
                        arrowprops={'arrowstyle': '<->', 'color': '#444444', 'lw': .8})
    return fig


def plot_spectra(training):
    fig, axes = create_figure(legend=True)
    ax1, ax2 = axes[0]
    colors = mpl.colormaps['viridis'](np.linspace(.10, .82, 9))
    handles = []
    for color, time in zip(colors, sorted({float(row['time_s']) for row in training}), strict=True):
        data = [row for row in training if float(row['time_s']) == time and int(row['mode']) <= 7]
        modes = [int(row['mode']) for row in data]
        ax1.semilogy(modes, [float(row['normalized']) for row in data], color=color, lw=1.05)
        ax2.plot(modes, [100 * float(row['cumulative']) for row in data], color=color, lw=1.05)
        handles.append((f'{time:g} s', dict(color=color, linewidth=1.2)))
    for ax, label in zip((ax1, ax2), ('归一化奇异值', '累计平方奇异值占比 (%)'), strict=True):
        ax.axvline(3, color='.55', lw=.75, ls=':')
        ax.set(xlabel='模态序号', ylabel=label, xticks=range(1, 8))
    legend(fig, handles, 9)
    return fig


def plot_main(main):
    fig, axes = create_figure(legend=True)
    fig.subplots_adjust(top=.73)
    for ax, metric, label in zip(axes.flat, METRICS, YLABELS, strict=True):
        for method, layout in SERIES:
            selected = [row for row in main if (row['method'], row['layout']) == (method, layout)]
            ax.plot([float(row['time_s']) for row in selected], [float(row[metric]) for row in selected],
                    **style(method, layout))
        ax.axvline(3, color='.55', ls=':', lw=.75)
        ax.set(xlabel='留出时刻 (s)', ylabel=label, xticks=[0, 3, 5, 7, 9, 11, 13], ylim=(0, None))
    legend(fig, [(series_name(*key), style(*key)) for key in SERIES], 3)
    return fig


def plot_sensitivity(summary):
    fig, axes = create_figure(2, legend=True)
    for column, (metric, label) in enumerate(zip(METRICS, YLABELS, strict=True)):
        ax = axes[0, column]
        for method, layout in (SERIES[0], SERIES[1], SERIES[-1]):
            selected = [row for row in summary if (row['method'], row['layout']) == (method, layout)
                        and (row['sensors'] == '48' or method == 'projection')]
            ax.plot([int(row['modes']) for row in selected], [float(row[f'{metric}_mean']) for row in selected],
                    **style(method, layout))
        ax.set(xlabel='保留模态数', ylabel=label, xticks=[1, 2, 3, 4, 5])
        ax = axes[1, column]
        for method, layout in SERIES[:2]:
            selected = [row for row in summary if (row['method'], row['layout'], row['modes'])
                        == (method, layout, '3')]
            ax.plot([int(row['sensors']) for row in selected], [float(row[f'{metric}_mean']) for row in selected],
                    **style(method, layout))
        ax.set(xlabel='测点数', ylabel=label, xticks=[24, 48, 96])
    legend(fig, [(series_name(*key), style(*key)) for key in (SERIES[0], SERIES[1], SERIES[-1])], 3)
    return fig


def plot_noise(noise):
    fig, axes = create_figure(legend=True)
    for ax, metric, label in zip(axes.flat, METRICS, YLABELS, strict=True):
        for method, layout in SERIES[:2]:
            selected = [row for row in noise if (row['method'], row['layout']) == (method, layout)]
            xs = [int(row['sigma_K']) for row in selected]
            lower, median, upper = ([float(row[f'{metric}_{key}']) for row in selected]
                                    for key in ('q25', 'median', 'q75'))
            ax.fill_between(xs, lower, upper, color=COLORS[layout], alpha=.14, linewidth=0)
            ax.plot(xs, median, **style(method, layout))
        ax.set(xlabel='测温噪声标准差 (K)', ylabel=label, xticks=[0, 5, 20])
    legend(fig, [(series_name(*key), style(*key)) for key in SERIES[:2]], 2)
    return fig


def plot_cases(fields, cases):
    fig, axes = create_figure(2, legend=True)
    x, y, times = (fields[key] for key in ('x_mm', 'y_mm', 'time_s'))
    lines = {'reference': dict(color='#30343A', linestyle='-', linewidth=1.35),
             'uniform': dict(color=COLORS['uniform'], linestyle='--', linewidth=1.08),
             'seam': dict(color=COLORS['seam'], linestyle=':', linewidth=1.35)}
    for row, case in enumerate(cases):
        time, location = case['time_s'], case['x_mm']
        index = int(np.flatnonzero(times == time)[0])
        for method, options in lines.items():
            values = fields[method][index].reshape(len(x), len(y))
            solidus(axes[row, 0], x, y, values, colors=options['color'],
                    linestyles=options['linestyle'], linewidths=options['linewidth'])
            axes[row, 1].plot(y, values[case['x_index']], **options)
        axes[row, 0].axvline(location, color='.55', lw=.7, ls='-.')
        axes[row, 0].set(title=f'{time:g} s 固相线', xlabel='焊向 x (mm)', ylabel='半域横向 y (mm)',
                         xlim=(5, 32), ylim=(0, 8), xticks=[5, 10, 15, 20, 25, 30], yticks=[0, 2, 4, 6, 8])
        axes[row, 1].axhline(1663, color='.55', lw=.7, ls='-.')
        axes[row, 1].set(title=f'{time:g} s · x = {location:.2f} mm', xlabel='半域横向 y (mm)',
                         ylabel='温度 (K)', xlim=(0, 14), xticks=[0, 3, 6, 9, 12])
    legend(fig, [('参考温度', lines['reference']), ('均匀 SVD', lines['uniform']),
                 ('焊道加密 SVD', lines['seam'])], 3)
    return fig


def render(data, out, audit_dir):
    font_file = Path('C:/Windows/Fonts/msyh.ttc')
    if font_file.is_file():
        fontManager.addfont(font_file)
        font_name = FontProperties(fname=font_file).get_name()
    else:
        font_name = 'Noto Sans CJK SC'
    mpl.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'DejaVu Sans'],
                         'font.size': 8, 'pdf.fonttype': 42, 'svg.fonttype': 'none',
                         'axes.unicode_minus': False, 'axes.spines.right': False,
                         'axes.spines.top': False, 'axes.linewidth': .7,
                         'axes.titlesize': 9, 'legend.frameon': False, 'legend.fontsize': 7.5,
                         'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'lines.linewidth': 1.15})
    mpl.rcParams['font.sans-serif'].insert(0, font_name)
    out.mkdir(parents=True, exist_ok=True)
    if audit_dir:
        sys.path.insert(0, str(audit_dir))
        from audit_panel_alignment import require_matplotlib_panel_alignment
    fields = np.load(data / '主实验温度场.npz')
    metadata = json.loads((data / '复现记录.json').read_text(encoding='utf-8'))
    main = read_csv(data / '主实验逐帧.csv')
    builders = [(plot_layouts, (fields, read_csv(data / '测点坐标.csv'), main)),
                (plot_spectra, (read_csv(data / '训练谱.csv'),)),
                (plot_main, (main,)),
                (plot_sensitivity, (read_csv(data / '无噪声汇总.csv'),)),
                (plot_noise, (read_csv(data / '噪声跨帧汇总.csv'),)),
                (plot_cases, (fields, metadata['cases']))]
    for name, (build, args) in zip(FIG_NAMES, builders, strict=True):
        fig = build(*args)
        if audit_dir:
            qa = out / '审计'
            qa.mkdir(exist_ok=True)
            require_matplotlib_panel_alignment(fig, json_out=qa / f'{name}.alignment.json',
                                              tolerance_pt=1.5, gutter_tolerance_pt=1.5, strict=True)
        fig.savefig(out / f'{name}.pdf')
        fig.savefig(out / f'{name}.svg')
        fig.savefig(out / f'{name}.png', dpi=300)
        plt.close(fig)
    fields.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / '结果数据')
    parser.add_argument('--out', type=Path, default=ROOT / '图表')
    parser.add_argument('--audit-scripts', type=Path)
    args = parser.parse_args()
    render(args.data, args.out, args.audit_scripts)
