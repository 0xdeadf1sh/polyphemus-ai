"""The finetune/export path accepts a zone longer than 120 min and refuses a shorter one."""
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_SCRIPT = r'''
import argparse, json
import numpy as np
import finetune_data as fd
from config import PATCH_SIZE, PREDICTION_PATCHES, MASKED_PATCHES
from export_submission import _ExportDataset
from normalization import load_normalization_stats


class Cache:
    def __init__(self, n):
        bg = np.full(n, 120.0, np.float32)
        self.data = {c: (bg if c == "bg" else np.zeros(n, fd.CHANNEL_DTYPES[c]))
                     for c in fd.CACHE_CHANNELS}
        self.subjects = [{"n": n, "t0": 0}]

    def channels(self, rec, lo, hi):
        return {c: v[lo:hi] for c, v in self.data.items()}


n_ctx, n = 8, 12 * PATCH_SIZE
jobs = {"row": np.array([0]), "subject": np.array([0]), "origin": np.array([n]),
        "n_ctx": np.array([n_ctx])}
args = argparse.Namespace(max_interp_steps=1, future_doses="announced")
ds = _ExportDataset(Cache(n), load_normalization_stats(), jobs, args, PATCH_SIZE,
                    MASKED_PATCHES)
s = ds[0]
print(json.dumps({"pp": PREDICTION_PATCHES, "steps": list(fd.HORIZON_STEPS),
                  "patches": list(s["patches"].shape),
                  "finite": bool(np.isfinite(s["patches"].numpy()).all())}))
'''


def _run(hours: int) -> subprocess.CompletedProcess:
    pp = hours * 2
    env = os.environ | {'POLYPHEMUS_FINETUNE_CONFIG_PATCH': json.dumps({
        'PREDICTION_HORIZON_HOURS': hours, 'PREDICTION_PATCHES': pp,
        'LOOKAHEAD_PATCHES': 2, 'MASKED_PATCHES': pp + 2, 'MAX_SEQ_LEN': 336 + pp + 2})}
    return subprocess.run([sys.executable, '-c', _SCRIPT], cwd=ROOT, env=env,
                          capture_output=True, text=True, timeout=600)


def test_an_8h_zone_imports_and_exports_a_padded_window():
    out = _run(8)
    assert out.returncode == 0, out.stderr[-4000:]
    r = json.loads(out.stdout.strip().splitlines()[-1])
    print(f"\n[DUMP] 8h zone | patches {r['patches']}, horizon steps {r['steps']}")
    assert r['pp'] == 16 and r['steps'] == [5, 11, 17, 23]
    assert r['patches'][0] == 8 + 16 + 2 and r['finite']


def test_a_zone_short_of_120_min_is_refused():
    out = _run(1)
    assert out.returncode != 0 and 'cover the 120 min' in out.stderr
