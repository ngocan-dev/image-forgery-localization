# Thesis figures (paste as ONE Colab cell at the end of notebooks/topic2_end_to_end_colab.ipynb).
# Run sections 0-2 first (CONFIG, setup, CASIA data) and the status cell of section 3 (defines PLAN,
# checkpoint_for); with EVAL_ONLY = True nothing is trained. Reads only existing results on Drive.
import json, re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from PIL import Image

def roc(labels, scores):
    """ROC curve and AUC (trapezoid), ties handled by grouping equal scores."""
    labels, scores = np.asarray(labels, bool), np.asarray(scores, float)
    order = np.argsort(-scores, kind='mergesort')
    s, y = scores[order], labels[order]
    last = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]
    tpr = np.r_[0, np.cumsum(y)[last] / y.sum()]
    fpr = np.r_[0, np.cumsum(~y)[last] / (~y).sum()]
    return fpr, tpr, float(np.trapz(tpr, fpr) if hasattr(np, 'trapz') else np.trapezoid(tpr, fpr))

FIG_DIR = DRIVE_ROOT / 'figures_thesis'
FIG_DIR.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.family': 'serif', 'font.size': 10, 'axes.titlesize': 11,
                     'savefig.dpi': 300, 'savefig.bbox': 'tight'})

CONFIGS = [  # (architecture as written in summary.json, mode, label, colour, line style)
    ('unet_resnet34', 'rgb', 'U-Net RGB', '#1f77b4', '--'),
    ('unet_resnet34', 'noise', 'U-Net Noise', '#d62728', '--'),
    ('unet_resnet34', 'frequency', 'U-Net DCT', '#2ca02c', '--'),
    ('segformer_mit_b2', 'rgb', 'SegFormer RGB', '#7f7f7f', '-'),
    ('segformer_mit_b2-v2', 'rgb', 'Phase 2 RGB', '#1f77b4', '-'),
    ('segformer_mit_b2-v2', 'noise', 'Phase 2 Noise', '#d62728', '-'),
    ('segformer_mit_b2-v2', 'frequency', 'Phase 2 DCT', '#2ca02c', '-'),
]
LABEL = {(a, m): l for a, m, l, _, _ in CONFIGS}

def save(fig, name):
    fig.savefig(FIG_DIR / name); plt.show(); plt.close(fig)
    print('saved', (FIG_DIR / name).relative_to(DRIVE_ROOT))

# ---- all evaluation summaries: dataset, architecture, mode, seed, metrics ----
rows = []
for path in EVAL_DIR.glob('*/*/summary.json'):
    s = json.loads(path.read_text())
    rows.append(dict(dataset=s['dataset'], arch=s['architecture'], mode=s['mode'], seed=int(s['seed'] if s.get('seed') is not None else s['run'].rpartition('_seed')[2]),
                     run=s['run'], dir=path.parent, dice=s['pixel']['micro_dice'], f1=s['image']['f1'],
                     auc=s['image']['auc'], tn=s['image']['tn'], fp=s['image']['fp'],
                     fn=s['image']['fn'], tp=s['image']['tp'], score=s['thresholds']['score_method'],
                     image_threshold=s['thresholds']['image_threshold']))
R = pd.DataFrame(rows)
R = R[[(a, m) in LABEL for a, m in zip(R.arch, R['mode'])]].copy()
R['label'] = [LABEL[(a, m)] for a, m in zip(R.arch, R['mode'])]
print(R.groupby('dataset').size().to_string())

# =====================================================================================
# Figure 3.2  Example inputs: RGB, ground truth, noise residual, three DCT band maps
# =====================================================================================
from forgery_localization.datasets.casia_dataset import CASIADataset
from forgery_localization.features import FeatureBuilder

test_set = CASIADataset(TEST, root='/', image_size=(256, 256))
ref = R[(R.dataset == 'casia_test') & (R.arch == 'segformer_mit_b2') & (R.seed == 7)].iloc[0]
per = pd.read_csv(ref.dir / 'per_image.csv')
pick = per[per.forged & per.gt_area_pct.between(3, 20)].sort_values('dice', ascending=False).iloc[0]
image, mask = test_set[int(pick['index'])]
builder = FeatureBuilder('frequency')
noise = builder.noise(image).abs().mean(0).numpy()
bands = builder.frequency(image).numpy()
panels = [(image.permute(1, 2, 0).numpy(), 'RGB', None), (mask[0].numpy(), 'Ground truth', 'gray'),
          (np.clip(noise / np.percentile(noise, 99), 0, 1), '|Noise residual|', 'magma'),
          (bands[0], 'DCT band 1–3 (low)', 'viridis'), (bands[1], 'DCT band 4–7 (mid)', 'viridis'),
          (bands[2], 'DCT band 8–14 (high)', 'viridis')]
fig, axes = plt.subplots(1, 6, figsize=(15, 2.9))
for ax, (data, title, cmap) in zip(axes, panels):
    ax.imshow(data, cmap=cmap); ax.set_title(title, fontsize=9); ax.axis('off')
save(fig, 'fig3_2_input_representations.png')
print('example image:', pick['image_path'])

# =====================================================================================
# Figure 6.1  Validation learning curves (mean over seeds, min–max band)
# =====================================================================================
style = {(a, m): (c, ls) for a, m, _, c, ls in CONFIGS}
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
curves = {}
for arch, mode, seed in PLAN:
    ckpt = checkpoint_for(arch, mode, seed)
    if ckpt is None:
        continue
    key = (arch.replace('@', '-'), mode)
    curves.setdefault(key, []).append(pd.read_csv(ckpt.parent / 'history.csv').set_index('epoch'))
for key, runs in curves.items():
    if key not in style:
        continue
    color, ls = style[key]
    for ax, col in zip(axes, ['val_micro_dice', 'val_loss']):
        v = pd.concat([h[col] for h in runs], axis=1)
        ax.plot(v.index, v.mean(axis=1), color=color, linestyle=ls, linewidth=1.8, label=LABEL[key])
        ax.fill_between(v.index, v.min(axis=1), v.max(axis=1), color=color, alpha=.10)
axes[0].set(title='Validation micro Dice (threshold 0.5)', xlabel='Epoch', ylabel='Micro Dice')
axes[1].set(title='Validation loss', xlabel='Epoch', ylabel='Loss')
for ax in axes:
    ax.grid(alpha=.3)
axes[0].legend(fontsize=8, ncol=2, title='dashed = U-Net, solid = SegFormer', title_fontsize=8)
save(fig, 'fig6_1_learning_curves.png')

# =====================================================================================
# Figure 6.2  Confusion matrix and ROC (CASIA v2 test).
# Best model = highest VALIDATION image F1 (test is never used for the choice).
# =====================================================================================
val = R[R.dataset == 'casia_val']
best = val.sort_values('f1', ascending=False).iloc[0]
print(f'Best image-level model on validation: {best.run} (val F1 {best.f1:.3f})')
bt = R[(R.dataset == 'casia_test') & (R.run == best.run)].iloc[0]
cm = np.array([[bt.tn, bt.fp], [bt.fn, bt.tp]])
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw={'width_ratios': [1, 1.25]})
ax1.imshow(cm, cmap='Blues')
for i in range(2):
    for j in range(2):
        ax1.text(j, i, f'{cm[i, j]:,}', ha='center', va='center', fontsize=13,
                 color='white' if cm[i, j] > cm.max() / 2 else 'black')
ax1.set_xticks([0, 1], ['Real', 'Fake']); ax1.set_yticks([0, 1], ['Real', 'Fake'])
ax1.set(xlabel='Predicted', ylabel='Actual', title=f'{LABEL[(bt.arch, bt['mode'])]}, seed {bt.seed}')
# ROC: for every configuration, the seed with the best validation F1
for arch, mode, label, color, ls in CONFIGS:
    cand = val[(val.arch == arch) & (val['mode'] == mode)]
    if cand.empty:
        continue
    seed = cand.sort_values('f1', ascending=False).iloc[0].seed
    row = R[(R.dataset == 'casia_test') & (R.arch == arch) & (R['mode'] == mode) & (R.seed == seed)]
    if row.empty:
        continue
    row = row.iloc[0]
    p = pd.read_csv(row.dir / 'per_image.csv')
    fpr, tpr, area = roc(p.forged.astype(bool), p[f'score_{row.score}'])
    ax2.plot(fpr, tpr, color=color, linestyle=ls, linewidth=1.6, label=f'{label} (AUC {area:.3f})')
ax2.plot([0, 1], [0, 1], color='black', linewidth=.8, linestyle=':')
ax2.set(xlabel='False positive rate', ylabel='True positive rate', title='ROC, CASIA v2 test')
ax2.legend(fontsize=8, loc='lower right'); ax2.grid(alpha=.3)
save(fig, 'fig6_2_confusion_roc.png')

# =====================================================================================
# Figure 6.3  Best / worst examples of the best-Dice model on validation
# =====================================================================================
best_seg = val.sort_values('dice', ascending=False).iloc[0]
print(f'Best localization model on validation: {best_seg.run} (val Dice {best_seg.dice:.3f})')
vis = EVAL_DIR / 'casia_test' / best_seg.run / 'visuals'
picked = [(g, t, sorted((vis / g).glob('*.png'))) for g, t in
          [('best_tampered', 'Best tampered'), ('worst_tampered', 'Missed tampered'),
           ('worst_authentic_fp', 'False alarm on authentic')]]
picked = [(g, t, f[0]) for g, t, f in picked if f]
fig, axes = plt.subplots(len(picked), 1, figsize=(10, 2.75 * len(picked)))
for ax, (g, title, f) in zip(np.atleast_1d(axes), picked):
    ax.imshow(Image.open(f)); ax.axis('off')
    m = re.search(r'_dice([0-9.]+)_fp(\d+)$', f.stem)
    if not m:
        detail = f.stem
    elif g == 'worst_authentic_fp':
        detail = f'{int(m[2]):,} false-positive pixels (no manipulated pixel exists)'
    else:
        detail = f'Dice {float(m[1]):.3f}'
    ax.set_title(f'{title}: {detail}', fontsize=9, loc='left')
fig.text(0.5, 1.0, 'image | ground truth | probability map | prediction', ha='center', va='bottom', fontsize=9)
fig.tight_layout(h_pad=0.6)
save(fig, 'fig6_3_examples.png')

# =====================================================================================
# Figure 6.4  Cross-dataset micro Dice (mean ± SD over seeds)
# =====================================================================================
datasets = [d for d in ['casia_test', 'coverage', 'columbia', 'imd2020'] if d in set(R.dataset)]
names = {'casia_test': 'CASIA v2 test', 'coverage': 'Coverage', 'columbia': 'Columbia', 'imd2020': 'IMD2020'}
fig, ax = plt.subplots(figsize=(12, 4))
width = 0.8 / len(CONFIGS)
for k, (arch, mode, label, color, ls) in enumerate(CONFIGS):
    sub = R[(R.arch == arch) & (R['mode'] == mode)]
    means = [sub[sub.dataset == d].dice.mean() for d in datasets]
    sds = [sub[sub.dataset == d].dice.std() for d in datasets]
    ax.bar(np.arange(len(datasets)) + (k - (len(CONFIGS) - 1) / 2) * width, means, width, yerr=sds,
           color=color, alpha=.55 if ls == '--' else .95, hatch='//' if ls == '--' else None,
           edgecolor='black', linewidth=.4, capsize=2, label=label)
ax.set_xticks(range(len(datasets)), [names[d] for d in datasets])
ax.set(ylabel='Micro Dice', title='Zero-shot generalization (trained on CASIA v2; mean ± SD over 3 seeds)')
ax.set_ylim(bottom=0)
ax.legend(fontsize=8, ncol=4, loc='upper center', bbox_to_anchor=(0.5, -0.12), frameon=False)
ax.grid(axis='y', alpha=.3)
save(fig, 'fig6_4_cross_dataset_dice.png')

# =====================================================================================
# Figure 6.5  Robustness: micro Dice under perturbations (mean over the seeds evaluated)
# =====================================================================================
perturb = [('casia_test', 'Clean'), ('casia_test_jpeg90', 'JPEG 90'), ('casia_test_jpeg70', 'JPEG 70'),
           ('casia_test_jpeg50', 'JPEG 50'), ('casia_test_resize0p5', 'Resize 0.5'),
           ('casia_test_noise5', 'Noise σ5'), ('casia_test_blur1', 'Blur r1')]
perturb = [(d, n) for d, n in perturb if d in set(R.dataset)]
fig, ax = plt.subplots(figsize=(9, 4))
for arch, mode, label, color, ls in CONFIGS:
    sub = R[(R.arch == arch) & (R['mode'] == mode)]
    ys = [sub[sub.dataset == d].dice.mean() for d, _ in perturb]
    ax.plot(range(len(perturb)), ys, color=color, linestyle=ls, marker='o', markersize=4, linewidth=1.6, label=label)
ax.set_xticks(range(len(perturb)), [n for _, n in perturb])
seeds_per = sorted(set(R[R.dataset == perturb[-1][0]].seed))
ax.set(ylabel='Micro Dice', title=f'Robustness to post-processing (CASIA v2 test, thresholds unchanged; seeds {seeds_per})')
ax.legend(fontsize=8, ncol=2); ax.grid(alpha=.3)
save(fig, 'fig6_5_robustness.png')

print('\nAll figures in', FIG_DIR)
