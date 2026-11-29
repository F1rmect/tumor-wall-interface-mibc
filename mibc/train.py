"""Training and out-of-fold prediction of one fold with one seed."""
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from . import SEQUENCES
from .common import case_name, clinical_state, run_dir, save_json
from .dataset import PatientBags, collate
from .losses import sequence_prevalence, training_loss
from .network import TumorWallNet, imagenet_state


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False


def available_sequences(work, n):
    """Boolean array (patients, 4) from the prepared images."""
    out = np.zeros((n, len(SEQUENCES)), bool)
    for i in range(n):
        with np.load(Path(work)/f'images/{case_name(i)}.npz') as z:
            out[i] = [s in z.files for s in SEQUENCES]
    return out


def to_device(batch, device):
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def start_fold(work, rows, split, run_seed, cfg, device, backbone, variant):
    """Seeded loader, model and optimizer of one fold."""
    t = cfg['train']
    fold, fit = split['fold'], list(split['fit'])
    seed = cfg['seed']+100*fold+cfg['run_seed_offsets'][str(run_seed)]
    seed_everything(seed)
    clinical = clinical_state(rows, fit)
    prevalence = sequence_prevalence(rows, fit, available_sequences(work, len(rows)), cfg)
    data = PatientBags(work, rows, fit, fold, clinical, cfg, training=True, variant=variant)
    loader = DataLoader(data, batch_size=t['batch_size'], shuffle=True, generator=torch.Generator().manual_seed(seed),
                        num_workers=t['loader_workers'], persistent_workers=t['loader_workers'] > 0,
                        pin_memory=device == 'cuda', collate_fn=collate)
    backbone = imagenet_state() if backbone is None else backbone
    model = TumorWallNet(cfg, backbone, radiomics=variant != 'image_only').to(device)
    head = [p for n, p in model.named_parameters() if not n.startswith('encoder.')]
    optimizer = torch.optim.AdamW([{'params': model.encoder.parameters(), 'lr': t['backbone_lr']},
                                   {'params': head, 'lr': t['head_lr']}], weight_decay=t['weight_decay'])
    return seed, clinical, prevalence, loader, model, optimizer


def train_step(model, optimizer, batch, prevalence, cfg, device, variant):
    batch = to_device(batch, device)
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device, dtype=torch.bfloat16):
        loss = training_loss(model(batch), batch, prevalence, cfg, radiomics=variant != 'image_only')
    assert torch.isfinite(loss)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['train']['gradient_clip'], error_if_nonfinite=True)
    optimizer.step()
    return float(loss.detach())


def train_fold(work, rows, split, run_seed, cfg, device='cuda', backbone=None, variant='proposed', epochs=None,
               save=True, log=print):
    t, fold = cfg['train'], split['fold']
    seed, clinical, prevalence, loader, model, optimizer = start_fold(work, rows, split, run_seed, cfg, device,
                                                                      backbone, variant)
    history = []
    for epoch in range(1, (epochs or t['epochs'])+1):
        began = time.time()
        model.backbone_trainable(epoch > t['warmup_epochs'])
        model.train()
        losses = [train_step(model, optimizer, batch, prevalence, cfg, device, variant) for batch in loader]
        history.append({'epoch': epoch, 'loss': float(np.mean(losses)), 'seconds': time.time()-began})
        log({'variant': variant, 'fold': fold, 'run_seed': run_seed, **history[-1]})
    if save:
        path = run_dir(work, variant, run_seed, fold)
        path.mkdir(parents=True, exist_ok=True)
        torch.save({'state_dict': model.state_dict(), 'clinical': clinical, 'fit_indices': list(split['fit']),
                    'fold': fold, 'seed': seed, 'variant': variant}, path/'checkpoint.pt')
        save_json(path/'epochs.json', history)
    return model, clinical, history


def load_model(work, variant, run_seed, fold, cfg, device='cuda'):
    ckpt = torch.load(run_dir(work, variant, run_seed, fold)/'checkpoint.pt', map_location='cpu', weights_only=True)
    model = TumorWallNet(cfg, radiomics=variant != 'image_only').to(device)
    model.load_state_dict(ckpt['state_dict'])
    return model.eval(), ckpt


def drop_sequences(batch, dropped):
    """Remove the slices of the withheld sequences from a one-patient batch (image branch)."""
    codes = torch.tensor([SEQUENCES.index(s) for s in dropped], device=batch['sequence'].device)
    keep = ~torch.isin(batch['sequence'], codes)
    return {**batch, **{k: batch[k][keep] for k in ('images', 'sequence', 'location', 'patient', 'zones')}}


def remove_zones(batch, which):
    """Set zone weights to zero (zone removal at inference); which: indices of the zones."""
    zones, view_zones = batch['zones'].clone(), batch['view_zones'].clone()
    zones[:, which], view_zones[:, :, which] = 0, 0
    return {**batch, 'zones': zones, 'view_zones': view_zones}


@torch.inference_mode()
def predict_fold(model, work, rows, indices, fold, clinical, cfg, device='cuda', variant='proposed', withheld=None,
                 tabular=None, zones_removed=None):
    """Predictions of the patients in ``indices`` with a frozen model.

    withheld: sequences left out at inference; tabular: (n, 64) components recomputed without them (tabular.withhold);
    zones_removed: indices of zones set to zero. Every slice of every remaining sequence is used.
    """
    data = PatientBags(work, rows, indices, fold, clinical, cfg, variant=variant)
    loader = DataLoader(data, batch_size=1, num_workers=cfg['train']['loader_workers'], collate_fn=collate,
                        pin_memory=device == 'cuda')
    records = []
    for batch in loader:
        assert 'y' not in batch and 'target' not in batch
        i = int(batch['index'][0])
        if tabular is not None:
            batch['tabular'] = torch.from_numpy(np.asarray(tabular[i:i+1], np.float32))
        batch = to_device(batch, device)
        if withheld:
            batch = drop_sequences(batch, withheld)
        if zones_removed is not None:
            batch = remove_zones(batch, zones_removed)
        with torch.autocast(device, dtype=torch.bfloat16):
            out = model(batch)
        records.append({'index': i, 'fold': fold, 'logit': float(out['logit'][0]), 'z_img': float(out['z_img'][0]),
                        'z_rad': float(out['z_rad'][0]), 'g': float(out['clinical'][0]),
                        'sequence_logits': out['sequence_logits'][0].float().cpu().tolist(),
                        'present': out['present'][0].cpu().tolist()})
    return records
