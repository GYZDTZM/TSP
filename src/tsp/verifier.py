"""Final TSP verifier; state-dict keys match the validated checkpoint."""
import math
import torch
from torch import nn
import torch.nn.functional as F

class AdaptiveSurvival(nn.Module):

    def __init__(self, mode='adaptive_prune'):
        super().__init__()
        assert mode in ('adaptive_prune', 'adaptive_free', 'fixed_prune')
        self.mode = mode
        self.adapter = nn.Sequential(nn.Conv2d(64, 32, 1), nn.GroupNorm(4, 32), nn.GELU())
        self.visual = nn.Sequential(nn.Conv2d(96, 32, 3, padding=1), nn.GroupNorm(4, 32), nn.GELU())
        self.query = nn.Sequential(nn.Conv2d(48, 32, 1), nn.GELU(), nn.Conv2d(32, 32, 3, padding=1, groups=32), nn.GELU())
        self.fusion = nn.Sequential(nn.Conv2d(64, 32, 3, padding=1), nn.GroupNorm(4, 32), nn.GELU())
        self.recurrent_gates = nn.Conv2d(65, 64, 3, padding=1)
        self.recurrent_proposal = nn.Conv2d(65, 32, 3, padding=1)
        self.output = nn.Sequential(nn.Conv2d(34, 16, 1), nn.GELU(), nn.Conv2d(16, 2, 1))
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)
        self.prior_coefficients = nn.Parameter(torch.zeros(2))
        halt = 0.0 if mode == 'fixed_prune' else 0.2
        (lo, hi) = (0.0, 1.0)
        for _ in range(80):
            g = (lo + hi) / 2
            value = halt * g + (1 - halt) * halt * g * g + (1 - halt) ** 2 * g ** 3
            if value < 0.5:
                lo = g
            else:
                hi = g
        g = (lo + hi) / 2
        self.register_buffer('gate_bias', torch.tensor(math.log(g / (1 - g))))
        self.register_buffer('halt_bias', torch.tensor(math.log(0.2 / 0.8)))

class IntegratedSurvival(AdaptiveSurvival):

    def __init__(self, mode='adaptive_prune'):
        super().__init__(mode)
        self.expert_visual = nn.Conv2d(2, 32, 1)
        self.expert_gate = nn.Conv2d(32, 2, 1)
        for m in (self.expert_visual, self.expert_gate):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

class ControlledVerifier(IntegratedSurvival):
    def __init__(self, update='prune', acceptance='learned', experts=(1, 1)):
        super().__init__('adaptive_free' if update == 'free' else 'adaptive_prune')
        assert update in ('prune', 'free', 'direct')
        assert acceptance in ('learned', 'fixed02', 'none')
        self.update_kind = update; self.acceptance = acceptance; self.experts = experts
        self.rounds = 1 if update == 'direct' else 3

    def forward(self, b):
        x = b['x'].float(); sam_all = b['sam'].float()
        if x.shape[2] == 0:
            return {'probability': sam_all, 'stages': [sam_all] * self.rounds, 'halt': [], 'accepted': []}
        expert = torch.logit(b['adapted_priors'].float().clamp(1e-4, 1-1e-4))
        expert = expert * expert.new_tensor(self.experts)[None, :, None, None]
        fa, fb = self.adapter(b['fa'].float()), self.adapter(b['fb'].float())
        visual = self.visual(torch.cat(((fa+fb)/2, (fa-fb).abs(), fa*fb), 1))
        visual = F.interpolate(visual, x.shape[-2:], mode='bilinear', align_corners=False)
        visual = visual + self.expert_visual(F.interpolate(expert, x.shape[-2:], mode='bilinear', align_corners=False))
        stages = [[] for _ in range(self.rounds)]; halts = [[], []]; accepted = [[], []]
        pl = torch.logit(b['p'].float().clamp(1e-4, 1-1e-4))
        # Deterministic neutral output matching; no labels or calibration data used.
        neutral = math.log(.5**(1/3)/(1-.5**(1/3))) if self.acceptance == 'none' else self.gate_bias
        for c in range(x.shape[2]):
            qa, qb = x[:, 0, c], x[:, 1, c]
            query = self.query(torch.cat(((qa+qb)/2, (qa-qb).abs()), 1))
            evidence = self.fusion(torch.cat((visual, query), 1)); hidden = evidence
            sam = sam_all[:, c:c+1]; r = torch.ones_like(sam); baseline = torch.ones_like(sam)
            w = torch.ones_like(sam); a = torch.zeros_like(sam); cumulative = torch.zeros_like(sam)
            previous = torch.ones_like(sam)
            prior = self.prior_coefficients[0]*torch.logit(sam.clamp(1e-4, 1-1e-4)) + self.prior_coefficients[1]*pl
            for i in range(self.rounds):
                residual = F.interpolate(r-baseline, evidence.shape[-2:], mode='bilinear', align_corners=False)
                reset, update = torch.sigmoid(self.recurrent_gates(torch.cat((evidence, hidden, residual), 1))).chunk(2, 1)
                proposal = torch.tanh(self.recurrent_proposal(torch.cat((evidence, reset*hidden, residual), 1)))
                hidden = (1-update)*hidden + update*proposal
                gate = self.output(torch.cat((hidden, residual, torch.full_like(residual, i/2)), 1))
                gate = F.interpolate(gate, sam.shape[-2:], mode='bilinear', align_corners=False).float()
                weights = F.interpolate(torch.tanh(self.expert_gate(hidden)), sam.shape[-2:], mode='bilinear', align_corners=False).float()
                delta = gate[:, :1] + prior + (weights*expert).sum(1, keepdim=True)
                if self.update_kind == 'direct':
                    r = torch.sigmoid(delta); total = r
                else:
                    baseline = baseline*torch.sigmoid(neutral + torch.zeros_like(delta))
                    if self.update_kind == 'free':
                        cumulative = cumulative + delta
                        base_logit = torch.logit(baseline.clamp(1e-6, 1-1e-6))
                        r = (baseline + (torch.sigmoid(base_logit+cumulative)-torch.sigmoid(base_logit))).clamp(0, 1)
                    else:
                        r = r*torch.sigmoid(neutral+delta)
                    total = (a+w*r).clamp(0, 1)
                    if self.update_kind == 'prune': total = torch.minimum(previous, total)
                previous = total; stages[i].append(total)
                if i < self.rounds-1:
                    if self.acceptance == 'learned': halt = torch.sigmoid(self.halt_bias+gate[:, 1:2])
                    elif self.acceptance == 'fixed02': halt = torch.full_like(r, .2)
                    else: halt = torch.zeros_like(r)
                    a = a+w*halt*r; w = w*(1-halt)
                    halts[i].append(halt); accepted[i].append(a)
        stages = [torch.cat(v, 1) for v in stages]
        return {'probability': stages[-1], 'stages': stages,
                'halt': [torch.cat(v, 1) for v in halts if v],
                'accepted': [torch.cat(v, 1) for v in accepted if v]}

class RecurrentVerifier(ControlledVerifier):
    """Three monotonic pruning rounds with learned absorbing acceptance and both experts."""
    def __init__(self):
        super().__init__(update="prune", acceptance="learned", experts=(1, 1))
