"""Portable inference for the frozen V3J_both_context checkpoint."""
from pathlib import Path
import json
import torch
from .verifier import RecurrentVerifier
from .gate import EvidenceGate, endpoints, evidence, gate_values

FIELDS = ('p', 'x', 'sam', 'fa', 'fb', 'adapted_priors')


def validate_evidence(b):
    missing = set(FIELDS) - b.keys()
    if missing:
        raise ValueError(f'Missing evidence tensors: {sorted(missing)}')
    q = b['sam'].shape[1]
    shapes = {'p': (1, 1, 512, 512), 'x': (1, 2, q, 24, 48, 48),
              'sam': (1, q, 512, 512), 'fa': (1, 64, 36, 36),
              'fb': (1, 64, 36, 36), 'adapted_priors': (1, 2, 512, 512)}
    for key, shape in shapes.items():
        if tuple(b[key].shape) != shape or not torch.isfinite(b[key]).all():
            raise ValueError(f'{key}: expected finite tensor {shape}, got {tuple(b[key].shape)}')
    for key in ('p', 'sam', 'adapted_priors'):
        if torch.any((b[key] < 0) | (b[key] > 1)):
            raise ValueError(f'{key} must contain probabilities in [0, 1]')


class TSP:
    def __init__(self, weights, config=None, device='cuda'):
        self.device = torch.device(device)
        weights = Path(weights)
        self.config = config or {'model_id': 'V3J_both_context', 'verifier_threshold': .65, 'gate_threshold': .20}
        if self.config['model_id'] != 'V3J_both_context':
            raise ValueError('This package contains only V3J_both_context.')
        fixed = {'support_spatial': .02, 'support_semantic': .05,
                 'direct_spatial': .5, 'direct_semantic': .5, 'image_size': 512, 'rounds': 3}
        for key, value in fixed.items():
            if key in self.config and self.config[key] != value:
                raise ValueError(f'{key} is fixed to {value} in this validated release.')
        self.tau = float(self.config['verifier_threshold'])
        self.gate_tau = float(self.config['gate_threshold'])
        self.verifier = RecurrentVerifier().to(self.device).eval()
        self.gate = EvidenceGate('context').to(self.device).eval()
        for model, filename in ((self.verifier, 'verifier.pt'), (self.gate, 'context_gate.pt')):
            model.load_state_dict(torch.load(weights/filename, map_location='cpu', weights_only=True), strict=True)
            model.requires_grad_(False)

    @torch.inference_mode()
    def __call__(self, batch):
        validate_evidence(batch)
        b = {k: batch[k].to(self.device) for k in FIELDS}
        out = self.verifier(b)
        prob = out['probability']
        base_masks, verified_masks, final_masks, scores = [], [], [], []
        for q in range(b['sam'].shape[1]):
            base, verified, _, _ = endpoints(b, prob, self.tau, q)
            ids = torch.where((base != verified).flatten())[0]
            values = gate_values(self.gate, evidence(b, prob, self.tau, q)[ids])
            mask = base.clone()
            selected = ids[values >= self.gate_tau]
            mask.flatten()[selected] = verified.flatten()[selected]
            score = torch.full_like(prob[0, q], float('nan'))
            score.flatten()[ids] = values
            base_masks.append(base); verified_masks.append(verified)
            final_masks.append(mask); scores.append(score)
        support = (b['p'][0] >= .02) & (b['sam'][0] >= .05)
        empty = prob[0].bool()
        stack = lambda values: torch.stack(values) if values else empty
        return {'query': stack(final_masks), 'base': stack(base_masks),
                'verified': stack(verified_masks), 'support': support,
                'stages': torch.stack([support & (v[0] >= self.tau) for v in out['stages']]),
                'round_probability': torch.stack([v[0] for v in out['stages']]),
                'accepted': torch.stack([v[0] for v in out['accepted']]) if out['accepted'] else prob.new_empty((2, 0, 512, 512)),
                'gate': torch.stack(scores) if scores else prob[0], 'probability': prob[0]}


def load_paths(repo, config='configs/paths.json'):
    repo = Path(repo).resolve()
    path = Path(config)
    path = path if path.is_absolute() else repo/path
    values = json.loads(path.read_text(encoding='utf8'))
    return {k: Path(v) if Path(v).is_absolute() else repo/v for k, v in values.items()}
