from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from ai.domain.viterbi import viterbi_crf_numpy, viterbi_dynamic_crf_numpy


class MarginalLinearChainCRF(nn.Module):
    def __init__(self, num_tags: int = 145, stay_bonus: float = 2.4):
        super().__init__()
        self.num_tags = num_tags
        self.transitions = nn.Parameter(torch.zeros(num_tags, num_tags))
        self.start_transitions = nn.Parameter(torch.zeros(num_tags))
        self.end_transitions = nn.Parameter(torch.zeros(num_tags))
        self._init_musical_prior(stay_bonus)

    def _init_musical_prior(self, stay_bonus: float) -> None:
        with torch.no_grad():
            self.transitions.zero_()
            idx = torch.arange(self.num_tags)
            self.transitions[idx, idx] = stay_bonus
            if self.num_tags == 145:
                for r in range(12):
                    lo = 1 + r * 12
                    hi = lo + 12
                    block = self.transitions[lo:hi, lo:hi]
                    block += 0.35
                    block[torch.arange(12), torch.arange(12)] = stay_bonus

    def forward(self, emissions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        em = emissions.float()
        bsz, seq_len, num_tags = em.shape
        obs_mask = (targets >= 0) & (targets < num_tags)
        n_obs = obs_mask.sum(dim=1).float()
        if not obs_mask.any():
            return em.sum() * 0.0

        trans = self.transitions.float()
        start_t = self.start_transitions.float()
        end_t = self.end_transitions.float()

        neg_inf = -1e9
        constraint = torch.zeros_like(em)
        if obs_mask.any():
            safe_tgt = targets.clamp(0, num_tags - 1)
            one_hot = torch.zeros_like(em).scatter_(-1, safe_tgt.unsqueeze(-1), 1.0)
            obs_pen = torch.where(one_hot > 0.5, 0.0, neg_inf)
            constraint = torch.where(obs_mask.unsqueeze(-1), obs_pen, 0.0)

        em_clamped = em + constraint

        alpha = start_t.unsqueeze(0) + em[:, 0, :]
        beta = start_t.unsqueeze(0) + em_clamped[:, 0, :]
        trans_b = trans.unsqueeze(0)

        for t in range(1, seq_len):
            alpha = em[:, t, :] + torch.logsumexp(alpha.unsqueeze(2) + trans_b, dim=1)
            beta = em_clamped[:, t, :] + torch.logsumexp(beta.unsqueeze(2) + trans_b, dim=1)

        log_z = torch.logsumexp(alpha + end_t.unsqueeze(0), dim=1)
        log_gold = torch.logsumexp(beta + end_t.unsqueeze(0), dim=1)

        valid_seq = n_obs > 0
        nll = (log_z - log_gold).clamp(min=0.0) / n_obs.clamp(min=1.0)
        return nll[valid_seq].mean()

    @torch.no_grad()
    def decode(self, emissions: torch.Tensor) -> torch.Tensor:
        em = emissions.float()
        bsz, seq_len, num_tags = em.shape
        trans = self.transitions.float().unsqueeze(0)
        dp = self.start_transitions.float().unsqueeze(0) + em[:, 0, :]
        backptrs: list[torch.Tensor] = []

        for t in range(1, seq_len):
            scores = dp.unsqueeze(2) + trans
            best_scores, best_idx = scores.max(dim=1)
            backptrs.append(best_idx)
            dp = best_scores + em[:, t, :]

        dp = dp + self.end_transitions.float().unsqueeze(0)
        best_last = dp.argmax(dim=-1)

        paths = [best_last]
        cur = best_last
        for bp in reversed(backptrs):
            cur = bp.gather(1, cur.unsqueeze(1)).squeeze(1)
            paths.append(cur)
        paths.reverse()
        return torch.stack(paths, dim=1)


class DynamicBoundaryCRF(nn.Module):
    def __init__(
        self,
        num_tags: int = 169,
        stay_bonus: float = 2.4,
        prior_matrix: np.ndarray | None = None,
        boundary_stay_scale: float = 0.85,
        boundary_trans_boost: float = 1.25,
    ):
        super().__init__()
        self.num_tags = num_tags
        if prior_matrix is not None:
            prior_t = torch.tensor(prior_matrix, dtype=torch.float32)
        else:
            prior_t = torch.zeros(num_tags, num_tags, dtype=torch.float32)
            idx = torch.arange(num_tags)
            prior_t[idx, idx] = stay_bonus

        self.register_buffer("prior_transitions", prior_t.clone())
        self.register_buffer("diag_mask", torch.eye(num_tags, dtype=torch.float32), persistent=False)
        self.transitions = nn.Parameter(prior_t.clone())
        self.start_transitions = nn.Parameter(torch.zeros(num_tags))
        self.end_transitions = nn.Parameter(torch.zeros(num_tags))
        self.boundary_stay_scale = nn.Parameter(torch.tensor(float(boundary_stay_scale)))
        self.boundary_trans_boost = nn.Parameter(torch.tensor(float(boundary_trans_boost)))

    def prior_reg_loss(self) -> torch.Tensor:
        return torch.mean((self.transitions.float() - self.prior_transitions.float()) ** 2)

    def _effective_params(self) -> tuple[torch.Tensor, torch.Tensor]:
        stay_s = self.boundary_stay_scale.float().clamp(0.20, 0.98)
        boost = self.boundary_trans_boost.float().clamp(0.0, 3.0)
        return stay_s, boost

    def forward(
        self,
        emissions: torch.Tensor,
        targets: torch.Tensor,
        boundary_prob: torch.Tensor | None = None,
    ) -> torch.Tensor:
        em = emissions.float()
        bsz, seq_len, num_tags = em.shape
        obs_mask = (targets >= 0) & (targets < num_tags)
        n_obs = obs_mask.sum(dim=1).float()
        if not obs_mask.any():
            return em.sum() * 0.0

        trans = self.transitions.float()
        start_t = self.start_transitions.float()
        end_t = self.end_transitions.float()
        diag_m = self.diag_mask.float()
        off_m = 1.0 - diag_m
        stay_s, boost = self._effective_params()

        neg_inf = -1e9
        safe_tgt = targets.clamp(0, num_tags - 1)
        one_hot = torch.zeros_like(em).scatter_(-1, safe_tgt.unsqueeze(-1), 1.0)
        obs_pen = torch.where(one_hot > 0.5, 0.0, neg_inf)
        em_clamped = em + torch.where(obs_mask.unsqueeze(-1), obs_pen, 0.0)

        c_t = trans.detach().max()
        exp_off = torch.exp((trans - c_t).clamp(min=-80.0)) * off_m
        diag_vec = trans.diagonal().unsqueeze(0)

        em_both = torch.cat([em, em_clamped], dim=0)
        ab = start_t.unsqueeze(0) + em_both[:, 0, :]

        if boundary_prob is not None:
            b_prob = boundary_prob.float().clamp(0.0, 1.0)
            b_both = torch.cat([b_prob, b_prob], dim=0)
            stay_mult_all = 1.0 - stay_s * b_both
            boost_all = boost * b_both
        else:
            stay_mult_all = None
            boost_all = None

        for t in range(1, seq_len):
            m_ab = ab.amax(dim=-1, keepdim=True)
            sum_off = torch.matmul(torch.exp((ab - m_ab).clamp(min=-80.0)), exp_off)
            log_off = m_ab + c_t + torch.log(sum_off.clamp(min=1e-38))
            if stay_mult_all is not None and boost_all is not None:
                log_off = log_off + boost_all[:, t : t + 1]
                log_diag = ab + diag_vec * stay_mult_all[:, t : t + 1]
            else:
                log_diag = ab + diag_vec
            ab = em_both[:, t, :] + torch.logaddexp(log_diag, log_off)

        ab_end = ab + end_t.unsqueeze(0)
        log_z = torch.logsumexp(ab_end[:bsz], dim=1)
        log_gold = torch.logsumexp(ab_end[bsz:], dim=1)
        valid_seq = n_obs > 0
        nll = (log_z - log_gold).clamp(min=0.0) / n_obs.clamp(min=1.0)
        return nll[valid_seq].mean()

    @torch.no_grad()
    def decode(
        self,
        emissions: torch.Tensor,
        boundary_prob: torch.Tensor | None = None,
    ) -> torch.Tensor:
        em = emissions.float()
        bsz, seq_len, num_tags = em.shape
        trans = self.transitions.float()
        diag_m = self.diag_mask.float()
        off_m = 1.0 - diag_m
        diag_vals = trans * diag_m
        stay_s, boost = self._effective_params()
        b_prob = boundary_prob.float().clamp(0.0, 1.0) if boundary_prob is not None else None

        dp = self.start_transitions.float().unsqueeze(0) + em[:, 0, :]
        backptrs: list[torch.Tensor] = []

        for t in range(1, seq_len):
            if b_prob is not None:
                bt = b_prob[:, t].view(bsz, 1, 1)
                step_trans = trans.unsqueeze(0) - (stay_s * bt) * diag_vals.unsqueeze(0) + (boost * bt) * off_m.unsqueeze(0)
            else:
                step_trans = trans.unsqueeze(0)
            scores = dp.unsqueeze(2) + step_trans
            best_scores, best_idx = scores.max(dim=1)
            backptrs.append(best_idx)
            dp = best_scores + em[:, t, :]

        dp = dp + self.end_transitions.float().unsqueeze(0)
        best_last = dp.argmax(dim=-1)

        paths = [best_last]
        cur = best_last
        for bp in reversed(backptrs):
            cur = bp.gather(1, cur.unsqueeze(1)).squeeze(1)
            paths.append(cur)
        paths.reverse()
        return torch.stack(paths, dim=1)


__all__ = [
    "DynamicBoundaryCRF",
    "MarginalLinearChainCRF",
    "viterbi_crf_numpy",
    "viterbi_dynamic_crf_numpy",
]
