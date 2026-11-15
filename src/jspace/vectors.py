"""Pure helpers for J-lens vectors and subspace ablation (no I/O except load_J)."""
import torch


def fold_unembed(w, norm_weight=None, center=False):
    """Fold the final norm into unembedding rows: logit = w . norm(x) with norm = gamma * (x - mean)/sigma (LayerNorm) or
    gamma * x/rms (RMSNorm). Returns the effective row acting on the pre-norm vector (up to the positive scale 1/sigma)."""
    if norm_weight is not None:
        w = w * norm_weight
    if center:
        w = w - w.mean(dim=-1, keepdim=True)
    return w


def lens_vector(J, w):
    """J-lens vector of a token: u with logit_tok ~ u . h  (J: [d,d] mapping h_l -> h_final; w: [d])."""
    return J.T @ w


def build_basis(vecs, tol=1e-3):
    """Orthonormal basis Q [d,r] of span(vecs) (rows normalised first); drops directions below tol * largest singular value."""
    V = torch.stack([v / v.norm().clamp_min(1e-12) for v in vecs]).double()
    U, S, Vh = torch.linalg.svd(V, full_matrices=False)
    r = int((S > tol * S[0]).sum())
    return Vh[:r].T.contiguous().float()


def random_basis(d, r, seed):
    g = torch.Generator().manual_seed(seed)
    Q, _ = torch.linalg.qr(torch.randn(d, r, generator=g, dtype=torch.float64))
    return Q.float()


def project_out(model, Q, layers):
    """W <- (I - Q Q^T) W for the attention output and MLP output matrices of `layers`. Returns weights touched."""
    n = 0
    with torch.no_grad():
        for l in layers:
            blk = model.model.layers[l]
            for w in (blk.self_attn.o_proj.weight, blk.mlp.down_proj.weight):
                Qd = Q.to(w.device, torch.float32)
                new = w.float() - Qd @ (Qd.T @ w.float())
                w.copy_(new.to(w.dtype))
                n += w.numel()
    return n


def nn_pursuit(h, Dn, k, tol_cos=0.0):
    """Sparse nonnegative decomposition of h over unit-norm dictionary rows Dn [V,d] (greedy selection, NNLS refit).
    Returns (selected indices, share of ||h||^2 explained). Simplified stand-in for the paper's gradient pursuit."""
    import numpy as np
    from scipy.optimize import nnls
    sel, r = [], h.clone()
    coef = None
    for _ in range(k):
        c = Dn @ r
        if sel:
            c[torch.tensor(sel, device=c.device)] = -1e9
        j = int(c.argmax())
        if c[j] <= tol_cos:
            break
        sel.append(j)
        A = Dn[torch.tensor(sel, device=Dn.device)].T.double().cpu().numpy()
        coef, _ = nnls(A, h.double().cpu().numpy())
        r = h - torch.tensor(A @ coef, dtype=h.dtype, device=h.device)
    share = 1 - float(r.norm() ** 2 / h.norm() ** 2) if sel else 0.0
    return sel, share
