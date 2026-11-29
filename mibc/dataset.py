"""One record per patient: every slice of every available sequence (with its two neighbors as channels), the two
tumor-centered T2WI views of every T2WI slice, zone weights, age and sex, and the radiomics components of the fold.

Training draws slices and augments them; inference uses every slice of every sequence.
"""
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from . import SEQUENCES, VARIANTS
from .augment import draw_transform, warp_images, warp_zones
from .common import case_name, clinical_input


def load_tabular(work, fold, variant, n, cfg):
    """Radiomics components of all patients from the transformation fitted on the training patients of the fold."""
    if variant == 'image_only':
        return np.zeros((n, cfg['radiomics']['components']), np.float32)
    feature_set = 't2' if variant == 't2_only' else 'all'
    with np.load(Path(work)/f'tabular/{feature_set}_fold_{fold}.npz') as z:
        return z['X64'].astype(np.float32)


class PatientBags(Dataset):
    def __init__(self, work, rows, indices, fold, clinical, cfg, training=False, variant='proposed'):
        assert variant in VARIANTS
        self.work, self.rows, self.indices, self.fold = Path(work), rows, list(indices), fold
        self.cfg, self.training, self.t2_only = cfg, training, variant == 't2_only'
        self.clinical = clinical_input(rows, clinical)
        self.tabular = load_tabular(work, fold, variant, len(rows), cfg)
        if training:
            assert set(self.indices) <= set(clinical['fit_indices'])

    def __len__(self):
        return len(self.indices)

    def _skip(self, name, s, images):
        if name not in images or (self.t2_only and s > 0):
            return True
        return self.training and s > 0 and np.random.random() < self.cfg['train']['sequence_dropout']

    def __getitem__(self, pos):
        i, t = self.indices[pos], self.cfg['train']
        row, target, grid = self.rows[i], None, self.cfg['grid_size']
        if self.training and row['public']:
            with np.load(self.work/f'targets/{case_name(i)}.npz') as z:
                target = z['mask'].astype(np.float32)
        images, sequence, location, truth, valid, zones = [], [], [], [], [], []
        with np.load(self.work/f'images/{case_name(i)}.npz') as z, \
                np.load(self.work/f'zones_{self.fold}/{case_name(i)}.npz') as zf:
            for s, name in enumerate(SEQUENCES):
                if self._skip(name, s, z):
                    continue
                a = z[name].astype(np.float32)
                n = len(a)
                if self.training and n > t['train_slices']:
                    bounds = np.linspace(0, n, t['train_slices']+1, dtype=int)
                    centers = np.array([np.random.randint(lo, hi) for lo, hi in zip(bounds[:-1], bounds[1:])])
                else:
                    centers = np.arange(n)
                neighbors = np.clip(centers[:, None]+[-1, 0, 1], 0, n-1)
                images.append(torch.from_numpy(a[neighbors]))
                sequence.append(torch.full((len(centers),), s, dtype=torch.long))
                location.append(torch.from_numpy((2*centers/max(n-1, 1)-1).astype(np.float32)))
                supervised = target is not None and s == 0
                truth.append(torch.from_numpy(target[centers]) if supervised else torch.zeros(len(centers), grid, grid))
                valid.append(torch.full((len(centers),), supervised, dtype=torch.bool))
                zones.append(torch.from_numpy(zf[f'global_{name}'][centers].astype(np.float32)))
                if s == 0:
                    with np.load(self.work/f'views_{self.fold}/{case_name(i)}.npz') as v:
                        data = v['views'].astype(np.float32)
                    views = torch.from_numpy(data[:, neighbors].transpose(1, 0, 2, 3, 4).copy())
                    view_zones = torch.from_numpy(zf['local'][centers].astype(np.float32))
        images, truth, sequence, zones = torch.cat(images), torch.cat(truth), torch.cat(sequence), torch.cat(zones)
        if self.training:
            for dim in (-1, -2):
                if np.random.random() < .5:
                    images, truth, views = images.flip(dim), truth.flip(dim), views.flip(dim)
                    zones, view_zones = zones.flip(dim), view_zones.flip(dim)
            gain = .9+.2*torch.rand(4)
            images = (images*gain[sequence, None, None, None]).clamp(0, 1)
            views = (views*gain[0]).clamp(0, 1)
            transform = draw_transform(np.random, t['rotation_deg'], t['elastic_sigma_px'], t['elastic_alpha_px'])
            images, views, truth = warp_images(images, views, truth, transform)
            zones, view_zones = warp_zones(zones, view_zones, transform)
        record = {'images': images, 'sequence': sequence, 'location': torch.cat(location), 'zones': zones,
                  'views': views, 'view_zones': view_zones, 'clinical': torch.from_numpy(self.clinical[i]),
                  'tabular': torch.from_numpy(self.tabular[i]), 'index': torch.tensor(i),
                  'public': torch.tensor(bool(row['public']))}
        if self.training:
            record.update(target=truth, supervised=torch.cat(valid), y=torch.tensor(float(row['y'])))
        return record


def collate(records):
    joined = ('images', 'sequence', 'location', 'zones', 'views', 'view_zones')
    batch = {k: torch.cat([r[k] for r in records]) for k in joined}
    batch['patient'] = torch.cat([torch.full((len(r['images']),), j, dtype=torch.long) for j, r in enumerate(records)])
    for k in ('clinical', 'tabular', 'index', 'public'):
        batch[k] = torch.stack([r[k] for r in records])
    if 'y' in records[0]:
        batch['y'] = torch.stack([r['y'] for r in records])
        for k in ('target', 'supervised'):
            batch[k] = torch.cat([r[k] for r in records])
    return batch
