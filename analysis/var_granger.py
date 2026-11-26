import numpy as np

def fit_var_granger(Z, p=5, prewhiten=False, rss_mode="shortcut", ridge=0.0,
                    return_diag=False):
    """Conditional VAR Granger causality, standard log-RSS-ratio metric.

    Z : (n, T) signals (variables x time). Returns (GC, F, sign):
      GC[i,j]    = log(RSS_reduced/RSS_full) for target i excluding source j  (>=0)
      F[i,j]     = F statistic
      sign[i,j]  = sign of summed lag betas from source j to target i  ([-1,0,1])
      diag(GC)=0, diag(F)=0.

    Implementation: least squares solved through shared normal equations
    (X'X via BLAS dgemm, per-source reduced solves via SVD-pinv of the
    (K x K) Gram submatrix -- robust to rank-deficient/zero-band channels,
    unlike a bare Cholesky). Numerically equivalent to lstsq-up-to-roundoff
    but ~20-50x faster on the (n=16, p<=75, T~30k) band scales here.

    rss_mode / ridge (added 2026-10-15, defaults preserve the validated
    backbone exactly):
      rss_mode="shortcut"  RSS = YY - B'C computed from the Gram  (legacy)
      rss_mode="residual"  RSS = ||y - Xb||^2 from the actual residuals
      rss_mode="nested"   one design; source's lag columns ZEROED and refit.
                           Mathematically the same reduced model, but nested by
                           construction -> RSS_red >= RSS_full for ANY
                           conditioning, so no RSS floor and no GC ~ 690.
                           Reproduces the stored beta/gamma files to ~1e-9.
      ridge>0              ridge-regularised normal equations instead of pinv
    The legacy shortcut cancels ~log10(cond) digits and returns NEGATIVE RSS
    for some targets whenever cond(X'X) is large (low bands after
    band-pass + decimation), which then floors RSS and produces
    GC ~ log(1e300) = 690.8 instead of a number. Use
    rss_mode="residual", ridge=1e-6 for the delta/theta/alpha bands.
    """
    if prewhiten:
        Z = whiten_series(Z, p)
    n, T = Z.shape
    np_ = n * p
    N = T - p
    X = np.zeros((N, np_ + 1))
    for l in range(1, p + 1):
        X[:, (l - 1) * n:l * n] = Z[:, p - l:T - l].T
    X[:, np_] = 1.0
    Y = Z[:, p:].T                       # (N, n)
    YY = (Y ** 2).sum(0)                 # (n,) energy per target

    G = X.T @ X                          # (np_+1, np_+1) gram
    C = X.T @ Y                          # (np_+1, n)   cross-gram
    G = (G + G.T) / 2.0

    def _solve(A, b):
        if ridge > 0:
            A = A + _ridge_pen
            return np.linalg.solve(A, b)
        return np.linalg.pinv(A, rcond=None) @ b

    # A single penalty strength is used for the full AND every reduced model
    # (scaled by the FULL design), otherwise the two models are not nested and
    # RSS_red can fall below RSS_full purely as a numerical artefact.
    _ridge_pen = (ridge * np.trace(G) / G.shape[0]) * np.eye(G.shape[0]) if ridge > 0 else None

    if rss_mode == "nested":
        # ------------------------------------------------------------------
        # NESTED formulation: one design matrix; the reduced model is obtained
        # by ZEROING the source's lag columns and refitting. This is exactly
        # the reduced-model fit, but it is nested BY CONSTRUCTION, so
        # RSS_red >= RSS_full holds for ANY conditioning of the design: no RSS
        # floor is needed and the GC ~ log(1e300) = 690.8 artefact of the
        # legacy normal-equations shortcut cannot occur.
        # Validated: reproduces the stored beta/gamma backbone to ~1e-9 and
        # keeps the ill-conditioned delta/theta/alpha bands in a sane range.
        # ------------------------------------------------------------------
        dfr = N - (np_ + 1 - p)              # N - keep.sum() for any source
        B_full, *_ = np.linalg.lstsq(X, Y, rcond=None)
        RSS_full = ((Y - X @ B_full) ** 2).sum(0)
        RSS_full = np.maximum(RSS_full, 1e-300)
        GC = np.zeros((n, n)); F = np.zeros((n, n))
        for j in range(n):
            J = np.arange(j, np_, n)         # source j's p lag columns
            Xj = X[:, J].copy()              # save the block (p columns, cheap)
            X[:, J] = 0.0                    # remove source j in place
            Br, *_ = np.linalg.lstsq(X, Y, rcond=None)
            RSS_red = ((Y - X @ Br) ** 2).sum(0)   # computed with the ZEROED design
            X[:, J] = Xj                      # restore
            RSS_red = np.maximum(RSS_red, 1e-320)
            GC[:, j] = np.log(RSS_red / RSS_full)
            F[:, j] = ((RSS_red - RSS_full) / p) / (RSS_full / dfr)
        GC = np.clip(GC, 0.0, None)
        np.fill_diagonal(GC, 0.0)
        np.fill_diagonal(F, 0.0)
        sign = np.zeros((n, n))
        for j in range(n):
            s = np.zeros(n)
            for l in range(p):
                s += B_full[l * n + j, :]
            sign[:, j] = np.sign(s)
        if return_diag:
            sv = np.linalg.svd(X, compute_uv=False)
            cond = float(sv.max() / max(sv[-1], 1e-300))
            return GC, F, sign, dict(cond=cond, n_neg_full=0, n_neg_red=0,
                                     rss_floor=0.0, max_gc=float(GC.max()))
        return GC, F, sign

    def _rss(B, A, cols=None, Yy=None):
        if rss_mode == "residual":
            return ((Yy - A @ B) ** 2).sum(0)
        return Yy - (B * C[cols, :] if cols is not None else (B * C)).sum(0)

    B_full = _solve(G, C)
    RSS_full = _rss(B_full, X, None, YY)              # per target
    n_neg_full = int((RSS_full < 0).sum())
    RSS_full[RSS_full < 0] = 0.0                    # numerical
    RSS_floor = max(RSS_full.max() * 1e-300, 1e-300)   # avoid div-by-zero on ~zero-band channels
    RSS_full = np.maximum(RSS_full, RSS_floor)

    GC = np.zeros((n, n)); F = np.zeros((n, n))
    n_neg_red = 0
    for j in range(n):
        keep = np.ones(np_ + 1, bool)
        keep[j::n] = False               # drop all p lags of source j (col c of every lag block)
        Gr = G[np.ix_(keep, keep)]
        Cr = C[keep, :]
        dfr = N - keep.sum()
        Br = _solve(Gr, Cr)
        if rss_mode == "residual":
            RSS_red = ((Y - X[:, keep] @ Br) ** 2).sum(0)
        else:
            RSS_red = YY - (Br * Cr).sum(0)
        n_neg_red += int((RSS_red < 0).sum())
        RSS_red[RSS_red < 0] = 0.0
        RSS_red = np.maximum(RSS_red, 1e-320)
        GC[:, j] = np.log(RSS_red / RSS_full)
        F[:, j] = ((RSS_red - RSS_full) / p) / (RSS_full / dfr)
    GC = np.clip(GC, 0.0, None)          # RSS_red >= RSS_full mathematically
    np.fill_diagonal(GC, 0.0)            # self edges undefined (matches saved backbone)
    np.fill_diagonal(F, 0.0)

    sign = np.zeros((n, n))
    for j in range(n):
        s = np.zeros(n)
        for l in range(p):
            s += B_full[l * n + j, :]
        sign[:, j] = np.sign(s)
    if return_diag:
        sv = np.linalg.svd(X, compute_uv=False)
        cond = float(sv.max() / max(sv[-1], 1e-300))
        return GC, F, sign, dict(cond=cond, n_neg_full=n_neg_full,
                                 n_neg_red=n_neg_red, rss_floor=RSS_floor,
                                 max_gc=float(GC.max()))
    return GC, F, sign

def whiten_series(Z, p=5):
    """AR(p) innovation residuals per univariate series (this is what the var16
    pipeline did with prewhiten=True)."""
    out = np.zeros_like(Z, dtype=np.float64)
    n, T = Z.shape
    for i in range(n):
        y = Z[i, p:]
        D = np.column_stack([Z[i, p - k:T - k] for k in range(1, p + 1)] + [np.ones(T - p)])
        b, *_ = np.linalg.lstsq(D, y, rcond=None)
        out[i, p:] = y - D @ b
    return out