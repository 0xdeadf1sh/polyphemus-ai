"""Hub model card for one T1DMAI variant on a phone-record cache: sim-only and LoRA checkpoints.
python -m tools.t1dmai_card VARIANT --sim CKPT --lora CKPT --exported E --cache C --out DIR
Scores export_submission's forecast and quantile band at every measured 5-min origin of the
cache's test days; given arms zero a dose channel in a cache copy, the causal track zeroes the
forecast zone's doses (--future-doses zero). Layout and figures follow tools.zoo_card."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys

import numpy as np

from config import HYPER_ALARM_QUANTILE_TAU, HYPO_ALARM_QUANTILE_TAU, QUANTILE_LEVELS
from config import BG_HYPER_THRESHOLD, BG_HYPO_THRESHOLD
from finetune_data import HORIZON_MINUTES
from tools.publish_hf import DISCLAIMER, DROID, SOURCE, T1DMAI_DATASET as DATASET
from tools.zoo_card import (TRACKS, fig_cgega, fig_detection, fig_examples, fig_grids,
                            fig_horizon, fig_reliability, pick_examples, score, tables)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INFERENCE_SPEC = 'https://github.com/0xdeadf1sh/polyphemus-common/blob/main/SPEC/inference.md'
SIM = 'https://github.com/0xdeadf1sh/polyphemus-sim'
DATASET_NAME = 'Type 1 diabetes, one person - CGM, insulin and meals'
LOSSES = {'dilate': ('DILATE', 'a DILATE shape and timing loss'), 'mse': ('MSE', 'an MSE loss')}
SIM_MIX = {'mdi': ('MDI', 'multiple-daily-injection patients only'),
           'mixed': ('mixed', 'a mix of injection, sensor-augmented pump and AID patients')}
DROPPED = {'insulin': ('carb', 'carb_g'), 'carbs': ('insulin', 'bolus_u', 'basal_u'),
           'none': ('carb', 'carb_g', 'insulin', 'bolus_u', 'basal_u')}
EVENT_LOOKBACK_STEPS = 12


def grid_subject(cache) -> int:
    """The authoritative grid: the one subject whose record reaches the test days."""
    hits = [i for i, r in enumerate(cache.subjects) if r['test_start'] >= 0]
    if len(hits) != 1:
        raise SystemExit(f'cache: {len(hits)} subjects carry test days, expected 1')
    return hits[0]


def write_template(cache, s: int, work: str) -> tuple[str, str, int]:
    """template.parquet (measured test origins) and truth.parquet (the whole grid) for subject s."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    rec = cache.subjects[s]
    n = int(rec['n'])
    bg = np.asarray(cache.channels(rec, 0, n)['bg'], np.float64)
    date = (int(rec['t0']) + 300 * np.arange(n)).astype('datetime64[s]').astype('datetime64[ms]')

    def table(idx, cgm=None):
        cols = {'source_file': pa.array([rec['source']] * len(idx)),
                'id': pa.array([rec['sid']] * len(idx)), 'date': pa.array(date[idx])}
        if cgm is not None:
            cols['CGM'] = pa.array(cgm, type=pa.float64())
        return pa.table(cols)
    rows = np.arange(int(rec['test_start']), n)
    rows = rows[np.isfinite(bg[rows])]
    tpl, truth = os.path.join(work, 'template.parquet'), os.path.join(work, 'truth.parquet')
    pq.write_table(table(rows), tpl)
    pq.write_table(table(np.arange(n), np.where(np.isfinite(bg), bg, np.nan)), truth)
    return tpl, truth, len(rows)


def ablated_cache(src: str, work: str, track: str) -> str:
    """A copy of ``src`` with ``DROPPED[track]`` zeroed over every subject."""
    dst = os.path.join(work, f'cache-{track}')
    if os.path.isdir(dst):
        return dst
    os.makedirs(dst)
    for f in os.listdir(src):
        path = os.path.join(src, f)
        if f[:-4] in DROPPED[track] and f.endswith('.bin'):
            with open(os.path.join(dst, f), 'wb') as out:
                out.truncate(os.path.getsize(path))
        else:
            shutil.copy(path, dst)
    return dst


def predict(ckpt: str, tpl: str, cache: str, out: str, ctx: int, causal: bool,
            dense: str | None) -> None:
    if os.path.isfile(out) and (dense is None or os.path.isfile(dense)):
        return
    cmd = [sys.executable, os.path.join(ROOT, 'export_submission.py'), '--checkpoint', ckpt,
           '--template', tpl, '--cache', cache, '--out', out, '--max-context', str(ctx),
           '--fill', 'ladder', '--quantiles', '--truth', os.devnull + '.absent',
           '--future-doses', 'zero' if causal else 'announced']
    if dense:
        cmd += ['--dense', dense]
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if r.returncode != 0 or not os.path.isfile(out):
        raise SystemExit(f'{out}: export_submission failed\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}')


def context_patches(desc: dict) -> int:
    return int(desc['geometry']['MAX_CONTEXT_PATCHES'])


def event_doses(cache, s: int, ts: float, n_zone: int) -> dict:
    """Point doses from the hour before the origin through the zone, as fig_examples reads them."""
    rec = cache.subjects[s]
    i = int(round((ts - int(rec['t0'])) / 300))
    lo, hi = i + 1 - EVENT_LOOKBACK_STEPS, i + 1 + n_zone
    ch = cache.channels(rec, max(lo, 0), min(hi, int(rec['n'])))
    pad = max(0, -lo), max(0, hi - int(rec['n']))
    return {'carb': np.pad(np.asarray(ch['carb_g'], np.float64), pad),
            'insulin': np.pad(np.asarray(ch['bolus_u'], np.float64)
                              + np.asarray(ch['basal_u'], np.float64), pad)}


def adapter_size(ckpt: dict, rank: int) -> int:
    """Parameters ``lora.attach`` adds to the model at ``ckpt``'s dims."""
    import lora
    from finetune import _apply_checkpoint_dims
    _apply_checkpoint_dims(ckpt)
    from model import T1DMAI
    return lora.attach(T1DMAI(), rank, float(rank))


def title_of(variant: str) -> tuple[str, str]:
    """('D16 MSE, mixed sim', sentence) for e.g. ``d16-mse-mixed``."""
    width, loss, mix = variant.split('-')
    return (f'T1DMAI {width.upper()} {LOSSES[loss][0]}, {SIM_MIX[mix][0]} sim',
            f'Trained with {LOSSES[loss][1]} on simulated {SIM_MIX[mix][1]}.')


def render(variant: str, ids: dict, descs: dict, scores: dict, figs: list[str],
           anchored: float, n_origins: int, test_days: float, lora_rank: int,
           lora_params: int) -> str:
    title, trained = title_of(variant)
    d = descs['lora']
    zone = d['geometry']['PREDICTION_PATCHES'] * d['geometry']['PATCH_SIZE'] * 5
    front = ['---', 'license: mit', 'library_name: executorch',
             'pipeline_tag: time-series-forecasting', f'datasets: [{DATASET}]',
             'tags: [blood-glucose, type-1-diabetes, cgm, executorch, xnnpack, t1dm-inference]',
             '---']
    files = '\n'.join(
        f'| `{ids[k]}` | {lab} | `{ids[k]}.xnnpack.descriptor.json`, `{descs[k]["artifact"]}`, '
        f'`{ids[k]}.head.bin` | {context_patches(descs[k]) * descs[k]["geometry"]["PATCH_SIZE"]} |'
        for k, lab in (('lora', 'simulator + LoRA'), ('sim', 'simulator only')))
    reach = ('Every origin carries a model forecast.' if anchored == 100.0 else
             f'{anchored:.1f}% of origins carry a model forecast; the rest carry the last reading.')

    def per_h(k):
        out = []
        for h in HORIZON_MINUTES:
            body = tables(scores[k], TRACKS, h)
            out.append(f'### {h} min\n\n{body}' if h == 60 else
                       f'<details>\n<summary>{h} min</summary>\n\n{body}\n\n</details>')
        return '\n'.join('\n' + p for p in out)
    fig_md = '\n\n'.join(f'![{f[:-4]}](figures/{f})' for f in figs)
    hub = f'https://huggingface.co/datasets/{DATASET}'
    return f"""{chr(10).join(front)}

# {title} - {DATASET.split('/')[1]}

{DISCLAIMER}

Transformer. {trained} Forecasts blood glucose every 5 minutes for the next {zone} minutes, in
mg/dL: a median, and a band at quantile levels
{', '.join(str(q) for q in QUANTILE_LEVELS)}, both from the model.

Pretrained on [polyphemus-sim]({SIM}) traces, then adapted with a rank-{lora_rank} LoRA adapter
({lora_params} parameters) on the training days of [{DATASET_NAME}]({hub}). Part of
[polyphemus-ai]({SOURCE}); runs on Android in [polyphemus-android]({DROID}).

## Files

ExecuTorch, XNNPACK, fp32. Descriptor and head file defined in
[SPEC/inference.md]({INFERENCE_SPEC}).

| Id | Training | Files | Context (5 min steps) |
| --- | --- | --- | ---: |
{files}

## Evaluation

The last {test_days:.0f} days of [{DATASET_NAME}]({hub}), which the adapter never trained on:
{n_origins} forecast origins, one at every measured 5-minute reading. {reach} Dose settings: the
model fed insulin and carbs, insulin only, carbs only or no doses (the others zeroed at its
input, before and after the origin), and past doses only, with the forecast window's doses
zeroed.

Each forecast is scored twice: the median, and the band projection, the point of the 25-75 band
nearest the CGM value. Hypo is below {BG_HYPO_THRESHOLD:.0f} mg/dL and hyper above
{BG_HYPER_THRESHOLD:.0f}; on the band rows a hypo alarm is the
q{round(100 * HYPO_ALARM_QUANTILE_TAU)} edge below the threshold, a hyper alarm the
q{round(100 * HYPER_ALARM_QUANTILE_TAU)} edge above it. Figures show `{ids['lora']}`. Per-horizon
values for both ids are in `metrics.json`.

{fig_md}

## Scores, `{ids['lora']}`

{per_h('lora')}

## Scores, `{ids['sim']}`

<details>
<summary>Simulator only, no adapter</summary>

{per_h('sim')}

</details>
"""


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('variant', help='e.g. d16-mse-mixed')
    p.add_argument('--sim', required=True, help='simulator-only checkpoint')
    p.add_argument('--lora', required=True, help='LoRA finetune of --sim, merged')
    p.add_argument('--exported', required=True, help='holds <id>/ per checkpoint')
    p.add_argument('--cache', required=True, help='phone-record cache with test days')
    p.add_argument('--out', required=True)
    args = p.parse_args()
    import torch

    import leaderboard
    from finetune_data import FinetuneCache

    ids = {'sim': f't1dmai-{args.variant}', 'lora': f't1dmai-{args.variant}-lora'}
    descs = {}
    for k, mid in ids.items():
        with open(os.path.join(args.exported, mid, f'{mid}.xnnpack.descriptor.json')) as f:
            descs[k] = json.load(f)
    ckpts = {'sim': args.sim, 'lora': args.lora}
    ft = torch.load(args.lora, map_location='cpu', weights_only=False)
    ft_args = ft['training_config']['finetune']
    lora_rank = int(ft_args['lora_rank'])
    if not lora_rank:
        raise SystemExit(f'{args.lora}: not a LoRA finetune')
    lora_params = adapter_size(ft, lora_rank)

    cache = FinetuneCache(args.cache)
    s = grid_subject(cache)
    work = os.path.join(args.out, 'work')
    figdir = os.path.join(args.out, 'figures')
    os.makedirs(work, exist_ok=True)
    os.makedirs(figdir, exist_ok=True)
    tpl, truth, n_origins = write_template(cache, s, work)
    caches = {'given': args.cache, 'causal': args.cache,
              **{t: ablated_cache(args.cache, work, t) for t in DROPPED}}

    entries = []
    for k in ('lora', 'sim'):
        for tr in TRACKS:
            path = os.path.join(work, f'{k}-{tr[0]}.parquet')
            dense = os.path.join(work, f'{k}-dense.parquet') if tr[0] == 'given' else None
            predict(ckpts[k], tpl, caches[tr[0]], path, context_patches(descs[k]), tr[2], dense)
            entries.append({'key': f'{k}-{tr[0]}', 'label': tr[1], 'path': path, 'bands': path,
                            **({'dense': dense} if dense else {})})
            print(f'{ids[k]}: predicted {tr[1]}', flush=True)
    d = leaderboard.load_track({'truth': truth, 'cache': args.cache, 'entries': entries})
    # An unanchored origin has no band: it collapses onto the ladder's fallback reading.
    bands = [np.where(np.isfinite(d['bands'][e['key']]), d['bands'][e['key']],
                      d['pred'][i][:, :, None]) for i, e in enumerate(entries)]
    anchored = np.isfinite(d['bands'][entries[0]['key']]).all(axis=(1, 2))
    scores = {k: {tr[0]: score(d, i, None, bands[i])
                  for i, tr in enumerate(TRACKS, start=n * len(TRACKS))}
              for n, k in enumerate(('lora', 'sim'))}
    with open(os.path.join(args.out, 'metrics.json'), 'w') as f:
        json.dump({'ids': ids, 'tracks': {tr[0]: tr[1] for tr in TRACKS}, 'scores': scores},
                  f, indent=1)

    grid = [(0, TRACKS[0][1]), (len(TRACKS) - 1, TRACKS[-1][1])]
    figs = fig_grids(d, grid, None, figdir, bands=bands)
    figs.append(fig_cgega(scores['lora'], [(TRACKS[i][0], lab) for i, lab in grid], figdir))
    figs += [fig_horizon(scores['lora'], TRACKS, figdir),
             fig_detection(scores['lora'], TRACKS, figdir),
             fig_reliability(scores['lora'], TRACKS, figdir)]
    dense_pred, dense_q = d['dense']['lora-given']
    examples = []
    for label, row in pick_examples(d, 0, anchored, apart='day'):
        if not np.isfinite(dense_pred[row]).all():
            continue
        g = {'median': dense_pred[row], 'q': dense_q[row].T,
             **event_doses(cache, s, float(d['ts'][row]), dense_pred.shape[1])}
        examples.append({'label': label, 'row': row, 'given': g, 'causal': None})
    if examples:
        figs.insert(0, fig_examples(d, examples, None, figdir, False))
    test_days = (cache.subjects[s]['n'] - cache.subjects[s]['test_start']) / 288
    with open(os.path.join(args.out, 'README.md'), 'w') as f:
        f.write(render(args.variant, ids, descs, scores, figs, 100 * float(anchored.mean()),
                       n_origins, test_days, lora_rank, lora_params))
    print(f'{args.variant}: card in {args.out}', flush=True)


if __name__ == '__main__':
    main()
