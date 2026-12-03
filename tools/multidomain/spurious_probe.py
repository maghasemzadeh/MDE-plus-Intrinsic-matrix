#!/usr/bin/env python3
"""Spurious-correlation battery for a metric depth model.

Every intervention below changes something that carries NO information about
metric depth once K is known: the true depth of every pixel is unchanged (and
K is updated wherever the camera geometry changes). A model that predicts
depth from scene geometry + K must therefore return the same depth; any
systematic change of its predicted scale is a spurious dependence on that cue.

Per image and intervention we store
  abs_rel       AbsRel of the intervened prediction (its own valid pixels)
  abs_rel_ref   AbsRel of the untouched prediction on the SAME pixels
  log_ratio     median over valid pixels of log(pred_intervened / pred_ref)
                -> exp(mean) = systematic scale shift caused by the cue
  abs_log       median |log(pred_intervened / pred_ref)| (any change at all)

Interventions
  pixel statistics (image content only, K untouched)
    jpeg95 / jpeg75 / jpeg40   JPEG re-encode
    gray                       luminance copied to the three channels
    gamma0.6 / gamma1.6        brighter / darker
    warm / cool                white balance (R x1.15, B x0.85 and reverse)
    blur                       Gaussian sigma 1.5
    noise                      Gaussian noise sigma 8 (fixed seed per image)
  image frame (K updated exactly)
    hflip                      mirror, cx' = W-1-cx
    aspect                     central crop to the "other" aspect: 4:3 for
                               wide frames, 2:1 for 4:3 frames
    win_top/win_mid/win_bot    0.75 x 0.75 window (same aspect) at the top,
                               centre, bottom: vertical-position cue; win_mid
                               is the plain zoom baseline
    half                       image area-downsampled 2x, K halved
  camera descriptor only (K-aware models; pixels identical)
    vres0.5 / vres2            K and declared image size scaled together: the
                               same camera at another pixel count
  network resolution
    in392 / in686              inference short side (default 518)

Usage
  python tools/multidomain/spurious_probe.py --checkpoint X --out-dir results/spurious/md1_P
  python tools/multidomain/spurious_probe.py --released vkitti --out-dir ...
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from datasets.multidomain import EVAL_READERS  # noqa: E402
from eval_multidomain import load_model  # noqa: E402

PIXEL = ['jpeg95', 'jpeg75', 'jpeg40', 'gray', 'gamma0.6', 'gamma1.6', 'warm', 'cool', 'blur', 'noise']
FRAME = ['hflip', 'aspect', 'win_top', 'win_mid', 'win_bot', 'half']
DESC = ['vres0.5', 'vres2']
NETRES = ['in392', 'in686']
ALL = PIXEL + FRAME + DESC + NETRES


def pixel_op(name, bgr, seed):
    if name.startswith('jpeg'):
        _, buf = cv2.imencode('.jpg', bgr, [cv2.IMWRITE_JPEG_QUALITY, int(name[4:])])
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if name == 'gray':
        return cv2.cvtColor(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    if name.startswith('gamma'):
        g = float(name[5:])
        lut = (255.0 * (np.arange(256) / 255.0) ** g).round().astype(np.uint8)
        return cv2.LUT(bgr, lut)
    if name in ('warm', 'cool'):
        gains = np.array([0.85, 1.0, 1.15] if name == 'warm' else [1.15, 1.0, 0.85], dtype=np.float32)  # B G R
        return np.clip(bgr.astype(np.float32) * gains, 0, 255).round().astype(np.uint8)
    if name == 'blur':
        return cv2.GaussianBlur(bgr, (0, 0), 1.5)
    if name == 'noise':
        rng = np.random.default_rng(seed)
        return np.clip(bgr.astype(np.float32) + rng.normal(0, 8.0, bgr.shape), 0, 255).round().astype(np.uint8)
    raise KeyError(name)


def window(name, H, W):
    """(y0, y1, x0, x1) of the image window an intervention keeps."""
    if name == 'aspect':
        if W / H > 1.6:  # wide frame -> 4:3
            ww = int(round(H * 4 / 3))
            x0 = (W - ww) // 2
            return 0, H, x0, x0 + ww
        wh = int(round(W / 2))  # 4:3 frame -> 2:1
        y0 = (H - wh) // 2
        return y0, y0 + wh, 0, W
    wh, ww = int(round(0.75 * H)), int(round(0.75 * W))
    x0 = (W - ww) // 2
    y0 = {'win_top': 0, 'win_mid': (H - wh) // 2, 'win_bot': H - wh}[name]
    return y0, y0 + wh, x0, x0 + ww


class Runner:
    def __init__(self, model, feed_k, meta, amp):
        self.model, self.feed_k, self.meta, self.amp = model, feed_k, meta, amp
        self.device = next(model.parameters()).device

    @torch.no_grad()
    def __call__(self, bgr, K, input_size=518, decl=1.0):
        """Metric depth at the resolution of `bgr`. decl: factor applied to K
        and to the declared image size together (descriptor-only change)."""
        h, w = bgr.shape[:2]
        image, _ = self.model.image2tensor(np.ascontiguousarray(bgr), input_size)
        image = image.to(self.device)
        with torch.autocast('cuda', dtype=torch.float16, enabled=self.amp and self.device.type == 'cuda'):
            if self.feed_k:
                Kd = K.astype(np.float32).copy()
                Kd[:2] *= decl
                out = self.model(image, intrinsics=torch.from_numpy(Kd)[None].to(self.device),
                                 image_size=(h * decl, w * decl))
            else:
                out = self.model(image)
        out = F.interpolate(out.float()[:, None], (h, w), mode='bilinear', align_corners=True)[0, 0]
        pred = out.cpu().numpy()
        cf = self.meta.get('canonical_focal')
        if cf and self.feed_k:
            pred = pred * (K[1, 1] * input_size / min(h, w) / cf)
        return pred


def absrel(p, g):
    return float(np.mean(np.abs(np.maximum(p, 1e-3) - g) / g))


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--checkpoint')
    g.add_argument('--released', choices=['hypersim', 'vkitti'])
    ap.add_argument('--encoder', default='vitl')
    ap.add_argument('--datasets', default='nyu,kitti,cityscapes,diode_outdoor,sunrgbd_kv1,sunrgbd_kv2,'
                                          'sunrgbd_realsense,sunrgbd_xtion')
    ap.add_argument('--max-items', type=int, default=100, help='images per test set, evenly spaced')
    ap.add_argument('--interventions', default='all')
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--no-amp', action='store_true')
    ap.add_argument('--withhold-k', action='store_true')
    ap.add_argument('--device', default=None)
    args = ap.parse_args()
    args.k_scale = 1.0

    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    model, uses_k, meta = load_model(args, device)
    feed_k = uses_k and not args.withhold_k
    run = Runner(model, feed_k, meta, not args.no_amp)
    names = ALL if args.interventions == 'all' else args.interventions.split(',')
    if not feed_k:
        names = [n for n in names if n not in DESC]
    os.makedirs(args.out_dir, exist_ok=True)
    print(f"model: {meta['checkpoint']} | feed K: {feed_k} | interventions: {names}", flush=True)

    overview = {}
    for ds in [d.strip() for d in args.datasets.split(',') if d.strip()]:
        reader = EVAL_READERS[ds]()
        lo, hi = reader.eval_range
        idx = np.unique(np.linspace(0, len(reader) - 1, min(args.max_items, len(reader))).round().astype(int))
        rows, t0 = [], time.time()
        for i in idx:
            rgb, gt, K = reader.load(int(i))
            bgr = np.ascontiguousarray(rgb[..., ::-1])
            gt = np.asarray(gt, dtype=np.float32)
            K = np.asarray(K, dtype=np.float32)
            H, W = gt.shape
            valid = np.isfinite(gt) & (gt > lo) & (gt < hi) & reader.eval_mask(gt.shape)
            if valid.sum() < 10:
                continue
            ref = run(bgr, K)
            row = {'id': reader.item_id(int(i)), 'abs_rel_clean': absrel(ref[valid], gt[valid]),
                   'scale_clean': float(np.median(ref[valid]) / np.median(gt[valid])), 'iv': {}}
            for n in names:
                v, r, t = valid, ref, gt
                if n in PIXEL:
                    pred = run(pixel_op(n, bgr, int(i)), K)
                elif n == 'hflip':
                    Kf = K.copy()
                    Kf[0, 2] = (W - 1) - K[0, 2]
                    pred = run(bgr[:, ::-1], Kf)[:, ::-1]
                elif n in ('aspect', 'win_top', 'win_mid', 'win_bot'):
                    y0, y1, x0, x1 = window(n, H, W)
                    Kc = K.copy()
                    Kc[0, 2] -= x0
                    Kc[1, 2] -= y0
                    pred = run(bgr[y0:y1, x0:x1], Kc)
                    v, r, t = valid[y0:y1, x0:x1], ref[y0:y1, x0:x1], gt[y0:y1, x0:x1]
                elif n == 'half':
                    h2, w2 = H // 2, W // 2
                    small = cv2.resize(bgr[:2 * h2, :2 * w2], (w2, h2), interpolation=cv2.INTER_AREA)
                    Kh = K.copy()
                    Kh[0] = [K[0, 0] / 2, 0, (K[0, 2] + 0.5) / 2 - 0.5]
                    Kh[1] = [0, K[1, 1] / 2, (K[1, 2] + 0.5) / 2 - 0.5]
                    pred = cv2.resize(run(small, Kh), (W, H), interpolation=cv2.INTER_LINEAR)
                elif n.startswith('vres'):
                    pred = run(bgr, K, decl=float(n[4:]))
                elif n.startswith('in'):
                    pred = run(bgr, K, input_size=int(n[2:]))
                else:
                    raise KeyError(n)
                if v.sum() < 10:
                    continue
                lr = np.log(np.maximum(pred[v], 1e-3) / np.maximum(r[v], 1e-3))
                row['iv'][n] = {'abs_rel': absrel(pred[v], t[v]), 'abs_rel_ref': absrel(r[v], t[v]),
                                'log_ratio': float(np.median(lr)), 'abs_log': float(np.median(np.abs(lr)))}
            rows.append(row)
        summ = {'n': len(rows), 'abs_rel_clean': float(np.mean([r['abs_rel_clean'] for r in rows])),
                'scale_clean': float(np.median([r['scale_clean'] for r in rows])), 'iv': {}}
        for n in names:
            xs = [r['iv'][n] for r in rows if n in r['iv']]
            if not xs:
                continue
            lr = np.array([x['log_ratio'] for x in xs])
            summ['iv'][n] = {
                'n': len(xs),
                'scale_shift': float(np.exp(lr.mean())),         # systematic
                'scale_spread': float(np.exp(np.abs(lr).mean())),  # per-image |shift|
                'abs_log': float(np.mean([x['abs_log'] for x in xs])),
                'abs_rel': float(np.mean([x['abs_rel'] for x in xs])),
                'abs_rel_ref': float(np.mean([x['abs_rel_ref'] for x in xs])),
            }
        overview[ds] = summ
        with open(os.path.join(args.out_dir, f'{ds}.json'), 'w') as f:
            json.dump({'dataset': ds, 'model': meta, 'summary': summ, 'per_image': rows}, f)
        worst = sorted(summ['iv'].items(), key=lambda kv: -abs(np.log(kv[1]['scale_shift'])))[:4]
        print(f"{ds:18s} n={summ['n']:3d} clean={summ['abs_rel_clean']:.3f}  worst: "
              + '  '.join(f"{k} x{v['scale_shift']:.2f} ({v['abs_rel_ref']:.3f}->{v['abs_rel']:.3f})"
                          for k, v in worst) + f"  ({time.time() - t0:.0f}s)", flush=True)
    with open(os.path.join(args.out_dir, 'summary.json'), 'w') as f:
        json.dump({'model': meta, 'feed_k': feed_k, 'results': overview}, f, indent=1)
    print('PROBE_DONE', flush=True)


if __name__ == '__main__':
    main()
