"""The network: an image branch (zone pooling, attention MIL, T2WI-anchored fusion) and a radiomics branch, one output.

The sequence logits are combined with a T2WI anchor and a bounded clinical term, and the radiomics logit is added to
give the patient logit.
"""
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny


def imagenet_state(path=None):
    """torchvision ConvNeXt-Tiny ImageNet weights, from a local file or the torchvision URL."""
    if path:
        return torch.load(path, map_location='cpu', weights_only=True)
    url = ConvNeXt_Tiny_Weights.IMAGENET1K_V1.url
    return torch.hub.load_state_dict_from_url(url, map_location='cpu', check_hash=True)


class TumorWallNet(nn.Module):
    CHANNELS = 192                                       # three projected stages of 64 channels

    def __init__(self, cfg, backbone=None, radiomics=True):
        """backbone: state dict of ConvNeXt-Tiny (see imagenet_state); None leaves it randomly initialized.
        radiomics: False gives the image-only network."""
        super().__init__()
        m, c = cfg['model'], self.CHANNELS
        self.grid, self.chunk = cfg['grid_size'], cfg['train']['encoder_chunk']
        self.clinical_bound, self.view_weights = m['clinical_bound'], cfg['views']['embedding_weights']
        base = convnext_tiny(weights=None)
        if backbone is not None:
            base.load_state_dict(backbone, strict=True)
        self.encoder = base.features
        self.projections = nn.ModuleList([nn.Conv2d(n, 64, 1) for n in (192, 384, 768)])
        self.segmentation = nn.Sequential(nn.Conv2d(c, 32, 3, padding=1), nn.GELU(), nn.Conv2d(32, 1, 1))
        nn.Linear(3*c, c)                                # keeps the initialization order of the layers below
        self.modality_embedding = nn.Embedding(4, c)
        self.location_embedding = nn.Sequential(nn.Linear(1, 32), nn.GELU(), nn.Linear(32, c))
        self.attention = nn.Sequential(nn.Linear(c, 64), nn.Tanh(), nn.Linear(64, 1))
        self.heads = nn.ModuleList([nn.Linear(c, 1) for _ in range(4)])
        self.clinical = nn.Sequential(nn.Linear(4, 8), nn.GELU(), nn.Linear(8, 1))
        self.register_buffer('mean', torch.tensor([.485, .456, .406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([.229, .224, .225]).view(1, 3, 1, 1))
        self.backbone_trainable(False)
        zones = 1+len(cfg['zones']['names'])             # whole slice and the three zones
        self.embedding = nn.Sequential(nn.LayerNorm(c*zones), nn.Linear(c*zones, c), nn.GELU())
        self.tab = None
        if radiomics:
            self.tab = nn.Sequential(nn.Linear(cfg['radiomics']['components'], m['tab_hidden']), nn.GELU(),
                                     nn.Dropout(m['tab_dropout']), nn.Linear(m['tab_hidden'], 1))
        self.register_buffer('fusion_w', torch.full((3,), float(m['fusion_weight'])))

    def backbone_trainable(self, enabled):
        """Stem and stages 1-2 stay frozen; stages 3-4 are trained when enabled."""
        for j, block in enumerate(self.encoder):
            block.requires_grad_(enabled and j >= 4)

    def feature_map(self, images):
        """Multi-scale map F (n, 192, 28, 28) and the auxiliary tumor-mask logits."""
        x, maps = (images.float()-self.mean)/self.std, []
        for j, block in enumerate(self.encoder):
            x = block(x)
            if j in (3, 5, 7):                           # stages 2, 3, 4
                maps.append(x)
        f = torch.cat([F.interpolate(p(m), size=(self.grid, self.grid), mode='bilinear', align_corners=False)
                       for p, m in zip(self.projections, maps)], 1)
        return f, self.segmentation(f)

    @staticmethod
    def zone_pool(f, zones):
        """Mean of F over the whole slice and over every zone; an empty zone falls back to the whole-slice mean."""
        whole = f.mean((-2, -1))
        parts = [whole]
        for j in range(zones.shape[1]):
            w = zones[:, j:j+1].float()
            total = w.sum((-2, -1))
            mean = (f*w).sum((-2, -1))/total.clamp_min(1e-6)
            parts.append(torch.where(total > 1e-3, mean, whole))
        return torch.cat(parts, 1)

    def encode(self, images, zones):
        embeddings, masks = [], []
        for start in range(0, len(images), self.chunk):
            f, logits = self.feature_map(images[start:start+self.chunk])
            embeddings.append(self.embedding(self.zone_pool(f.float(), zones[start:start+self.chunk])))
            masks.append(logits[:, 0])
        return torch.cat(embeddings), torch.cat(masks)

    def slice_embeddings(self, batch):
        e, masks = self.encode(batch['images'], batch['zones'])
        t2 = batch['sequence'] == 0
        views = batch['views']
        ev, _ = self.encode(views.flatten(0, 1), batch['view_zones'].flatten(0, 1))
        ev = ev.reshape(len(views), 2, -1)
        w = self.view_weights
        combined = e.clone()
        combined[t2] = w[0]*e[t2]+w[1]*ev[:, 0]+w[2]*ev[:, 1]
        h = combined+self.modality_embedding(batch['sequence'])+self.location_embedding(batch['location'][:, None])
        return h, masks

    def forward(self, batch):
        h, masks = self.slice_embeddings(batch)
        scores = self.attention(h)[:, 0].float()
        logits, present, attention = [], [], torch.zeros_like(scores)
        for patient in range(len(batch['clinical'])):
            z, available = [], []
            for s, head in enumerate(self.heads):
                selected = (batch['patient'] == patient) & (batch['sequence'] == s)
                active = bool(selected.any())
                available.append(active)
                if active:
                    a = scores[selected].softmax(0)
                    attention[selected] = a
                    z.append(head((h[selected]*a[:, None]).sum(0))[0])
                else:
                    z.append(h.sum()*0)
            assert available[0], 'T2WI must be present'
            logits.append(torch.stack(z))
            present.append(available)
        logits = torch.stack(logits).float()
        present = torch.tensor(present, device=h.device, dtype=torch.bool)
        g = self.clinical_bound*torch.tanh(self.clinical(batch['clinical'])[:, 0]).float()
        keep = present.float()
        z_img = logits[:, 0]+g+((logits[:, 1:]-logits[:, :1])*keep[:, 1:]*self.fusion_w).sum(1)
        z_rad = torch.zeros_like(z_img) if self.tab is None else self.tab(batch['tabular'].float())[:, 0].float()
        return {'sequence_logits': logits, 'present': present, 'clinical': g, 'z_img': z_img, 'z_rad': z_rad,
                'logit': z_img+z_rad, 'segmentation': masks.float(), 'attention': attention}
