"""Figure 5: segmentation and Grad-CAM examples (three representative ds007045 cases). Reads the maps written by
scripts/gradcam.py and re-checks every region Dice against results/per_case. Usage: python scripts/figures/fig5_gradcam.py"""
import sys, json
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import numpy as np, nibabel as nib
import gradcam as m          # import only; nothing is recomputed
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.patches import Patch

DESIGN = 1   # compact horizontal colour bar (published figure)
plt.rcParams.update({'font.family': 'Liberation Sans', 'font.size': 8, 'pdf.fonttype': 42, 'ps.fonttype': 42})
OUT = m.OUT; OUT.mkdir(parents=True, exist_ok=True)
log = json.loads(m.logpath.read_text())
assert log['completed'] and log['weights_unchanged'] and m.digest() == log['md5']
CMAP, ALPHA = 'jet', .5                 # unchanged from the paper's figure
W = 122.0
if DESIGN == 1: size, step, rowstep, H, bottom = 18.6, 19.2, 23.0, 84.0, 0
else:           size, step, rowstep, H, bottom = 17.0, 17.6, 21.2, 75.0, 0
left0 = 6.8
fig = plt.figure(figsize=(W / 25.4, H / 25.4), dpi=300)
titles = ['T1ce', 'Reference', 'Ours', 'Grad-CAM ET', 'Grad-CAM TC', 'Grad-CAM WT']
for i, (q, key) in enumerate(m.cases):
    r = m.data.loc[key]; meta = log['cases'][key]
    greg = m.regions_ds007045_gt(np.asarray(nib.load(r.seg).dataobj).astype(np.int16))
    kreg = m.s67_regions(key, m.P)
    m.check(key, kreg, greg, m.scores.loc[key])
    mean = float(np.mean([m.dice(a, b) for a, b in zip(kreg, greg)]))
    assert abs(mean - m.scores.loc[key, 'Dice_Mean']) < 1e-12 and f'{mean:.3f}' == ('0.914', '0.951', '0.967')[i]
    img3 = np.asarray(nib.load(r.t1c).dataobj, np.float32)
    z = int(greg[2].sum((0, 1)).argmax()); assert z == meta['slice']
    img = img3[:, :, z]; img = np.clip(img / np.percentile(img[img > 0], 99.5), 0, 1)
    x0, y0, w, h = meta['display_crop_xy']; cr = lambda a: a[x0:x0 + w, y0:y0 + h]
    maps3 = np.load(m.maps / (key + '.npz'))
    row_y = H - 5 - size - i * rowstep
    fig.text(3.15 / W, (row_y + size / 2) / H, f'P{int(q * 100)}', va='center', ha='center', rotation=90, weight='bold')
    for j, title in enumerate(titles):
        left = left0 + j * step
        ax = fig.add_axes([left / W, row_y / H, size / W, size / H]); ax.set_axis_off()
        if i == 0:
            fig.text((left + size / 2) / W, (H - 2.45) / H, title, fontsize=7.05 if DESIGN == 1 else 6.7, weight='bold', va='center', ha='center')
        ax.imshow(cr(img).T, cmap='gray', origin='lower', vmin=0, vmax=1)
        if j in (1, 2):
            sl = cr(m.to_labels(*(greg if j == 1 else kreg))[:, :, z]).T
            rgba = np.zeros(sl.shape + (4,))
            for v, col in m.COL.items(): rgba[sl == v] = col + (.62,)
            ax.imshow(rgba, origin='lower')
            if j == 2: fig.text((left + size / 2) / W, (row_y - 2.0) / H, f'{mean:.3f}', ha='center', va='center', fontsize=8 if DESIGN == 1 else 7.6)
        elif j >= 3:
            a = maps3[m.regions[j - 3]]
            assert a.shape == img3.shape and np.isfinite(a).all() and a.min() == 0 and a.max() == 1
            ax.imshow(cr(a[:, :, z]).T, cmap=CMAP, origin='lower', vmin=0, vmax=1, alpha=ALPHA)
legend = [Patch(fc=m.COL[1], label='Necrotic core'), Patch(fc=m.COL[2], label='Oedema'), Patch(fc=m.COL[4], label='Enhancing tumour')]
sm = matplotlib.cm.ScalarMappable(norm=matplotlib.colors.Normalize(0, 1), cmap=CMAP)
if DESIGN == 1:
    # Design 1: compact horizontal bar centred under the three Grad-CAM columns; region legend under the
    # segmentation columns, on the same line.
    seg_c = left0 + (2 * step + size) / 2
    fig.legend(handles=legend, frameon=False, loc='center', ncol=3, bbox_to_anchor=(seg_c / W, 5.6 / H), fontsize=6.9,
               handletextpad=.4, handlelength=1.1, columnspacing=.9)
    g0 = left0 + 3 * step; g1 = left0 + 5 * step + size
    bw = 0.62 * (g1 - g0); bx = g0 + (g1 - g0 - bw) / 2
    fig.text(((g0 + g1) / 2) / W, 9.0 / H, 'Grad-CAM (normalised)', ha='center', va='center', fontsize=6.9)
    cax = fig.add_axes([bx / W, 5.3 / H, bw / W, 1.5 / H])
    cb = fig.colorbar(sm, cax=cax, orientation='horizontal', ticks=[0, 0.5, 1])
    cb.ax.set_xticklabels(['0', '0.5', '1'])
else:
    # Design 2: slim vertical bar to the right of the Grad-CAM block, the height of the image rows;
    # region legend centred below the figure.
    top = H - 5; low = H - 5 - size - 2 * rowstep
    gx = left0 + 5 * step + size + 1.6
    cax = fig.add_axes([gx / W, (low + 1.5) / H, 1.7 / W, (top - low - 3.0) / H])
    cb = fig.colorbar(sm, cax=cax, orientation='vertical', ticks=[0, 0.5, 1])
    cb.ax.set_yticklabels(['0', '0.5', '1'])
    cb.set_label('Grad-CAM (normalised)', fontsize=6.6, labelpad=1.5)
    fig.legend(handles=legend, frameon=False, loc='center', ncol=3, bbox_to_anchor=(0.5, 2.6 / H), fontsize=7.0,
               handletextpad=.45, handlelength=1.2, columnspacing=1.4)
cb.ax.tick_params(labelsize=6.5, length=1.6, width=0.35, pad=1.2)
cb.outline.set_linewidth(0.35)
fig.savefig(OUT / 'fig5_gradcam.pdf', dpi=300); fig.savefig(OUT / 'fig5_gradcam.png', dpi=220)
print('saved', OUT / 'fig5_gradcam.pdf')
