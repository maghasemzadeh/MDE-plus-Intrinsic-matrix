#!/usr/bin/env python3
"""Inference speed and GPU memory of train.py checkpoints on real test images.

For each checkpoint, precision (fp32 / fp16 autocast) and test set, runs
single-image inference exactly as eval_multidomain.py does (model.image2tensor
on the CPU, forward at lower-bound 518 / multiple of 14, bilinear resize back
to the image size) with the stages timed separately, and records the peak GPU
memory of the process. AbsRel on the same images is stored per precision so
that fp16 can be checked against fp32.

Images: --n-images per set, evenly spread over the test set. The first
--warmup images of each configuration are run but not timed.
"""
import argparse
import json
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import eval_multidomain as em  # noqa: E402
from datasets.multidomain import EVAL_READERS  # noqa: E402


@torch.no_grad()
def run_one(model, bgr, K, input_size, amp, device):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    image, (h, w) = model.image2tensor(bgr, input_size)
    image = image.to(device)
    Kt = torch.from_numpy(K).float().unsqueeze(0).to(device) if K is not None else None
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    with torch.autocast('cuda', dtype=torch.float16, enabled=amp):
        depth = model.forward(image, intrinsics=Kt, image_size=(h, w))
    torch.cuda.synchronize()
    t2 = time.perf_counter()
    depth = F.interpolate(depth[:, None].float(), (h, w), mode='bilinear', align_corners=True)[0, 0]
    out = depth.cpu().numpy()
    t3 = time.perf_counter()
    return out, tuple(image.shape[-2:]), (t1 - t0, t2 - t1, t3 - t2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoints', nargs='+', required=True, help='name=path pairs')
    p.add_argument('--datasets', default='nyu,kitti,cityscapes')
    p.add_argument('--n-images', type=int, default=100)
    p.add_argument('--warmup', type=int, default=10)
    p.add_argument('--input-size', type=int, default=518)
    p.add_argument('--out', required=True)
    args = p.parse_args()
    device = 'cuda'
    # cudnn autotuning off, as in eval_multidomain.py: it tries algorithms with large
    # workspaces (inflating peak memory) and re-tunes for every new image size
    torch.backends.cudnn.benchmark = False

    # load the test images once (same for every model)
    data = {}
    for name in args.datasets.split(','):
        reader = EVAL_READERS[name]()
        idx = np.linspace(0, len(reader) - 1, args.n_images).round().astype(int)
        items = []
        for i in idx:
            rgb, depth, K = reader.load(int(i))
            gt = np.asarray(depth, dtype=np.float32)
            lo, hi = reader.eval_range
            valid = np.isfinite(gt) & (gt > lo) & (gt < hi) & reader.eval_mask(gt.shape)
            items.append((np.ascontiguousarray(rgb[..., ::-1]), gt, np.asarray(K, np.float32), valid))
        data[name] = items
        print(f'loaded {name}: {len(items)} images, {items[0][0].shape}', flush=True)

    out = {'gpu': torch.cuda.get_device_name(0), 'torch': torch.__version__,
           'n_images': args.n_images, 'warmup': args.warmup, 'input_size': args.input_size, 'runs': []}
    for spec in args.checkpoints:
        tag, path = spec.split('=', 1)
        model, uses_k, meta = em.load_model(SimpleNamespace(released=None, checkpoint=path), device)
        n_params = sum(q.numel() for q in model.parameters())
        for amp in (False, True):
            for name, items in data.items():
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                T, absrel, net_hw = [], [], None
                for j, (bgr, gt, K, valid) in enumerate(items[:args.warmup] + items):
                    pred, net_hw, t = run_one(model, bgr, K if uses_k else None, args.input_size, amp, device)
                    if j < args.warmup:
                        continue
                    T.append(t)
                    if valid.sum() >= 10:
                        pv = np.maximum(pred[valid], 1e-3).astype(np.float64)
                        absrel.append(float(np.mean(np.abs(pv - gt[valid]) / gt[valid])))
                T = np.asarray(T)
                r = {'model': tag, 'encoder': meta['encoder'], 'uses_k': uses_k, 'params_M': n_params / 1e6,
                     'precision': 'fp16' if amp else 'fp32', 'dataset': name,
                     'image_hw': list(items[0][0].shape[:2]), 'network_hw': list(net_hw),
                     'ms_pre': 1e3 * T[:, 0].mean(), 'ms_net': 1e3 * T[:, 1].mean(),
                     'ms_net_std': 1e3 * T[:, 1].std(), 'ms_post': 1e3 * T[:, 2].mean(),
                     'ms_total': 1e3 * T.sum(1).mean(),
                     'ms_net_median': 1e3 * float(np.median(T[:, 1])),
                     'ms_total_median': 1e3 * float(np.median(T.sum(1))),
                     'ms_total_p95': 1e3 * float(np.percentile(T.sum(1), 95)),
                     'fps_net': 1.0 / T[:, 1].mean(), 'fps_total': 1.0 / T.sum(1).mean(),
                     'peak_alloc_MiB': torch.cuda.max_memory_allocated() / 2 ** 20,
                     'peak_reserved_MiB': torch.cuda.max_memory_reserved() / 2 ** 20,
                     'abs_rel': float(np.mean(absrel)), 'n_scored': len(absrel)}
                out['runs'].append(r)
                print(json.dumps(r), flush=True)
        del model
        torch.cuda.empty_cache()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(out, f, indent=1)
    print('saved', args.out)


if __name__ == '__main__':
    main()
