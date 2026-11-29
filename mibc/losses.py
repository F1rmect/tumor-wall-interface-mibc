"""Training loss: sequence logits (weighted by availability), auxiliary T2WI segmentation, summed output and z_rad."""
import numpy as np
import torch
from torch.nn import functional as F


def sequence_prevalence(rows, fit, available, cfg):
    """Weighted prevalence of every sequence in the training patients (denominators of the sequence loss).

    available: boolean array (patients, 4) over all patients.
    """
    weight = np.array([cfg['train']['public_weight'] if rows[i]['public'] else 1. for i in fit])
    p = (available[fit]*weight[:, None]).mean(0)
    p[1:] *= 1-cfg['train']['sequence_dropout']
    assert (p > 0).all()
    return p.tolist()


def training_loss(out, batch, prevalence, cfg, radiomics=True):
    t = cfg['train']
    weight = torch.where(batch['public'], t['public_weight'], 1.)
    y4 = batch['y'][:, None].expand(-1, 4)
    error = F.binary_cross_entropy_with_logits(out['sequence_logits']+out['clinical'][:, None], y4, reduction='none')
    sequence = (error*out['present']*weight[:, None]/torch.as_tensor(prevalence, device=error.device)).mean()
    segmentation = out['segmentation'].sum()*0
    valid = batch['supervised']
    if valid.any():
        truth, pred = batch['target'][valid], out['segmentation'][valid]
        bce = F.binary_cross_entropy_with_logits(pred, truth, pos_weight=pred.new_tensor(5.))
        prob = pred.sigmoid()
        dice = 1-((2*(prob*truth).sum((1, 2))+1)/(prob.sum((1, 2))+truth.sum((1, 2))+1)).mean()
        segmentation = bce+dice
    loss = sequence+t['segmentation_weight']*segmentation
    if not radiomics:
        return loss
    final = (F.binary_cross_entropy_with_logits(out['logit'], batch['y'], reduction='none')*weight).mean()
    radiomic = (F.binary_cross_entropy_with_logits(out['z_rad'], batch['y'], reduction='none')*weight).mean()
    return loss+(final+t['tabular_loss_weight']*radiomic)
