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
