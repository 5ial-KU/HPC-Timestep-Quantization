"""Recreate the report figures from saved experiment data."""
from pathlib import Path
import json, numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from PIL import Image
ROOT = Path(__file__).resolve().parent.parent
assert (ROOT / 'results/joint_validation/summary.csv').is_file(), 'Run from the project checkout.'
root = ROOT / 'results'
out = ROOT / 'paper/Figures'
out.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 320})

def save(fig, n):
    path = out / n
    fig.savefig(path, bbox_inches='tight', pad_inches=0.04, facecolor='white')
    plt.close(fig)
    return path
j = pd.read_csv(root / 'joint_validation/summary.csv', dtype={'bits': str})
raw = pd.concat([pd.read_csv(p, dtype={'bits': str}) for p in sorted((root / 'joint_validation').glob('bucket_*/metrics.csv'))], ignore_index=True)
cal_raw = pd.concat([pd.read_csv(p) for p in sorted((root / 'kernel_buckets').glob('bucket_*/metrics.csv'))], ignore_index=True)
cal = pd.concat([pd.read_csv(p) for p in sorted((root / 'kernel_buckets').glob('bucket_*/summary.csv'))], ignore_index=True)
assert len(raw) == 168 and len(cal_raw) == 384 and (raw.new_graphs.sum() == 0)
assert len(pd.read_csv(root / 'joint_scheduler/candidates.csv')) == 4096
for _, r in j.iterrows():
    a = raw[(raw.bucket == r.bucket) & (raw.bits == r.bits)]
    assert len(a) == 12
    assert np.isclose(a.latency_ms.mean(), r.actual_mean_ms, atol=1e-06)
    assert np.isclose(a.MSE.mean(), r.actual_MSE, atol=1e-10)
    assert np.isclose(100 * (a.latency_ms <= r.budget_ms).mean(), r.deadline_success_pct)
q = j[j.method == 'fixed_160_transition'].sort_values('budget_ms')
n = j[j.method == 'ours_joint'].sort_values('budget_ms')
m = j[j.method == 'fixed_160_matched_work'].sort_values('budget_ms')
assert (n.deadline_success_pct == 100).all() and n.samples.sum() == 48
print('PASS: 4096 candidates; 168 validation generations; 384 bucket calibrations; 48/48 joint deadlines; zero new graphs.')
fig, ax = plt.subplots(figsize=(3.42, 1.9))
a = pd.read_csv(root / 'timestep_sensitivity/summary.csv')
b = pd.read_csv(root / 'coco_calibration/summary.csv')
x = np.arange(1, 11)
for d, label, c, m in [(a, '3 custom prompts', '#4775a3', 'o'), (b, '20 COCO captions', '#d16f30', 's')]:
    ax.plot(x, d[d.method.str.startswith('steps_')].mean_MSE, marker=m, ms=3, lw=1.25, label=label, color=c)
ax.axvspan(6.5, 9.5, color='#e7f1ed')
ax.set_yscale('log')
ax.set_xticks(x, [f'{i * 5 - 4}–{i * 5}' for i in x], rotation=45, ha='right', fontsize=6.6)
ax.set_ylabel('Mean MSE')
ax.set_xlabel('FP8 step window')
ax.grid(axis='y', alpha=0.25)
ax.legend(fontsize=6.6, loc='upper right', frameon=False)
fig.subplots_adjust(bottom=0.27)
sens = save(fig, 'sensitivity.png')
fig, ax = plt.subplots(figsize=(3.4, 1.55))
names = ['FP16', 'Uniform FP8', 'Quality 15', 'Proposed 15', 'Quality 30', 'Proposed 30']
selected = json.loads((root / 'automatic_scheduler/selected_schedules.json').read_text())['selected']
arr = np.vstack([np.zeros(50), np.ones(50)] + [np.repeat(selected[m]['bits'], 5) for m in ['quality_15', 'latency_aware_15', 'quality_30', 'latency_aware_30']])
for i, row in enumerate(arr):
    for j, v in enumerate(row):
        ax.add_patch(plt.Rectangle((j, i - 0.36), 1, 0.72, color=['#4775a3', '#e58a42'][int(v)], linewidth=0))
ax.set_xlim(0, 50)
ax.set_ylim(5.5, -0.5)
ax.set_yticks(range(6), names, fontsize=7)
ax.set_xticks([0, 10, 20, 30, 40, 50], [1, 10, 20, 30, 40, 50])
ax.set_xlabel('Denoising step')
ax.tick_params(axis='y', length=0)
ax.spines['left'].set_visible(False)
ax.legend(handles=[Patch(color='#4775a3', label='FP16'), Patch(color='#e58a42', label='Selective FP8')], loc='upper center', bbox_to_anchor=(0.5, -0.34), frameon=False, ncol=2, fontsize=7)
sch = save(fig, 'schedule.png')
case = 20
folder = root / f'final_evaluation/case_{case}'
ref = np.array(Image.open(folder / 'FP16.png').convert('RGB'), dtype=np.float32) / 255
methods = ['FP16', 'early_15', 'quality_15']
labels = ['FP16 reference', 'Early 15', 'Quality 15']
fig, axs = plt.subplots(2, 3, figsize=(3.4, 2.4), gridspec_kw={'wspace': 0.025, 'hspace': 0.14})
for j, (m, l) in enumerate(zip(methods, labels)):
    im = np.array(Image.open(folder / f'{m}.png').convert('RGB'), dtype=np.float32) / 255
    axs[0, j].imshow(im)
    axs[0, j].set_title(l, fontsize=7, pad=2)
    axs[1, j].imshow(np.clip(np.abs(im - ref) * 5, 0, 1))
    axs[1, j].set_title('Reference' if j == 0 else f'{-10 * np.log10(np.mean((im - ref) ** 2)):.2f} dB', fontsize=7, pad=2)
for ax in axs.flat:
    ax.axis('off')
qual = save(fig, 'qualitative.png')
methods = ['fp16', 'fp8', 'ours_15', 'ours_30', 'qdiffusion']
labs = ['FP16', 'FP8', 'Prop. 15', 'Prop. 30', 'Q-Diff.']
evals = {m: {(Path(x['filename']).parts[-3], Path(x['filename']).name): x for x in map(json.loads, (root / f'geneval_scores/{m}.jsonl').read_text().splitlines())} for m in methods}
fig, axs = plt.subplots(2, 5, figsize=(3.42, 1.9), gridspec_kw={'wspace': 0.045, 'hspace': 0.35})
for i, pid in enumerate(['00232', '00353']):
    for j, m in enumerate(methods):
        p = root / f'geneval_subset/{m}/{pid}/samples/00000.png'
        ax = axs[i, j]
        ax.imshow(Image.open(p))
        ax.axis('off')
        ok = evals[m][pid, '00000.png']['correct']
        ax.set_title((labs[j] + '\n' if i == 0 else '') + ('pass' if ok else 'fail'), fontsize=6.6, color='#18724f' if ok else '#a83232', pad=1.5)
gen = save(fig, 'geneval_examples.png')
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7.5, 'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 350})
fig, ax = plt.subplots(figsize=(3.35, 1.65))
b = cal[cal.method == 'FP8'].sort_values('bucket')
f = cal[cal.method == 'FP16'].sort_values('bucket')
ax.plot(b.bucket, b.mean_latency_ms, 'o-', color='#d47736', label='Bucket FP8, all steps')
ax.plot(f.bucket, f.mean_latency_ms, 's--', color='#4775a3', label='FP16 path')
ax.set_xticks([40, 80, 120, 160])
ax.set_xlabel('Eligible FP8 linear layers')
ax.set_ylabel('Latency (ms)')
ax.legend(frameon=False, fontsize=6.8)
ax.grid(axis='y', alpha=0.2)
save(fig, 'bucket_curve.png')
fig, axs = plt.subplots(2, 1, figsize=(3.35, 2.75), gridspec_kw={'hspace': 0.55})
x = np.arange(4)
w = 0.35
ax = axs[0]
ax.bar(x - w / 2, q.fp8_macs / 1000000000000.0, w, color='#4775a3', label='Fixed-160')
ax.bar(x + w / 2, n.fp8_macs / 1000000000000.0, w, color='#d47736', label='Joint')
ax.set_ylabel('FP8 TMACs')
ax.set_xticks(x, q.budget_ms)
ax.legend(frameon=False, fontsize=6.6, loc='upper left')
ax.set_title('(a) Coverage at equal deadline', fontsize=8)
ax.grid(axis='y', alpha=0.2)
m = pd.read_csv(root / 'joint_validation/summary.csv')
m = m[m.method == 'fixed_160_matched_work'].sort_values('budget_ms')
ax = axs[1]
ax.plot(x, n.actual_mean_ms, 'o-', color='#d47736', label='Joint')
ax.plot(x, m.actual_mean_ms, 's--', color='#4775a3', label='Workload control')
ax.plot(x, q.budget_ms, ':', color='#666666', label='Deadline')
ax.set_ylabel('Latency (ms)')
ax.set_xticks(x, q.budget_ms)
ax.set_xlabel('Deadline (ms)')
ax.set_title('(b) Measured latency', fontsize=8)
ax.legend(frameon=False, fontsize=6.3, loc='upper left')
ax.grid(axis='y', alpha=0.2)
save(fig, 'joint_tradeoff.png')
fig, axs = plt.subplots(2, 3, figsize=(3.35, 2.35), gridspec_kw={'wspace': 0.04, 'hspace': 0.2})
folder = root / 'joint_validation'
files = [folder / 'bucket_80/reference.png', folder / 'bucket_160/schedule_0000000011.png', folder / 'bucket_80/schedule_0000011111.png']
ref = np.asarray(Image.open(files[0]).convert('RGB'), dtype=float) / 255
for i, (path, label) in enumerate(zip(files, ['FP16', '160 × 10', '80 × 25'])):
    a = np.asarray(Image.open(path).convert('RGB'), dtype=float) / 255
    axs[0, i].imshow(a)
    axs[0, i].set_title(label, fontsize=7)
    axs[1, i].imshow(np.clip(abs(a - ref) * 5, 0, 1))
    mse = np.mean((a - ref) ** 2)
    axs[1, i].set_title('Reference' if mse == 0 else f'{-10 * np.log10(mse):.1f} dB', fontsize=7)
for ax in axs.flat:
    ax.axis('off')
save(fig, 'joint_images.png')
print('Regenerated all seven paper figures.')
