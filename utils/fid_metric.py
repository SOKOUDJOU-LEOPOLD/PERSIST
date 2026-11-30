"""FID (Frechet Inception Distance) feature extraction for the Oasis fine-tuning eval pipeline --
mirrors utils/fvd_metric.py's structure (load model once, extract_*_features per clip/frame,
compute_frechet_distance shared with FVD) so FVD and FID are computed the same way: pool raw
features across every episode/shard, then one Frechet-distance call over the pooled set.

FID did not exist anywhere in this repo's Oasis pipeline before this (only in the separate
WorldMem baseline, baselines/WorldMem/calculate_fid.py, using the same torchmetrics primitive).
Unlike FVD's I3D features (extracted per 16-frame CLIP), FID is a per-FRAME metric -- each frame
independently produces one 2048-dim Inception feature vector, no temporal clipping involved.

We use torchmetrics' FrechetInceptionDistance only as a feature extractor (its own .inception
submodule), bypassing its .update()/.compute() running-sum bookkeeping, so features can be pooled
across shards exactly like utils/fvd_metric.py's I3D features -- symmetric with the existing
FVD shard/merge pattern (Frechet distance isn't linear across differently-sized feature pools, so
it must be computed once on the fully pooled set, not averaged per-shard).

`load_fid_inception`/`extract_fid_features` below are that original (full29k Oasis fine-tuning
eval) pipeline's API -- loaded dynamically by `baselines/extract_per_frame_fid_features.py`,
`baselines/compute_per_frame_fid.py`, `baselines/eval_oasis_finetuned_fvd.py`,
`baselines/eval_oasis_finetuned_fvd_shard.py`, and `baselines/merge_oasis_fvd_shards.py` by exact
name -- kept unchanged. `load_fid_model`/`extract_inception_features`/
`compute_frechet_distance_gpu` below are a second, later addition for the seg10k dynamic-dataset
eval (`scripts/score_fid_videos_bootstrap.py`): same Inception feature space, but exposed as the
whole `FrechetInceptionDistance` wrapper (not just its `.inception` submodule) and paired with a
GPU eigendecomposition-based Frechet distance, since `fvd_metric.compute_frechet_distance`'s
`scipy.linalg.sqrtm` is ~30x too slow at FID's 2048-dim covariance for an episode-level bootstrap
with 1000+ resamples (verified to match scipy's sqrtm to ~1e-6 relative error).
"""
from __future__ import annotations

import numpy as np
import torch
from torchmetrics.image.fid import FrechetInceptionDistance

FID_FEATURE_DIM = 2048


def load_fid_inception(device: str = "cuda"):
    """Returns the InceptionV3 feature extractor (2048-dim pool3 features, torch-fidelity
    weights via torchmetrics), in eval mode on `device`. Requires the `torch-fidelity` package."""
    metric = FrechetInceptionDistance(feature=FID_FEATURE_DIM, normalize=True).to(device)
    metric.eval()
    return metric.inception


@torch.no_grad()
def extract_fid_features(
    frames: torch.Tensor, inception, device: str = "cuda", batch_size: int = 32,
) -> np.ndarray:
    """frames: (N, C, H, W) uint8 in [0, 255] -- one row per FRAME (not per-clip like I3D, FID is
    a per-image metric). Returns (N, 2048) float32 pooled Inception features."""
    feats = []
    for i in range(0, frames.shape[0], batch_size):
        batch = frames[i : i + batch_size].to(device)
        f = inception(batch)
        if f.dim() == 1:
            f = f.unsqueeze(0)
        feats.append(f.float().cpu().numpy())
    return np.concatenate(feats, axis=0) if feats else np.zeros((0, FID_FEATURE_DIM), dtype=np.float32)


def compute_frechet_distance_gpu(feats_real: np.ndarray, feats_gen: np.ndarray, device: str = "cuda",
                                  eps: float = 1e-6) -> float:
    """Fréchet distance via GPU-side symmetric eigendecomposition instead of
    `fvd_metric.compute_frechet_distance`'s `scipy.linalg.sqrtm` -- numerically equivalent
    (Tr(sqrtm(A@B)) = sum(sqrt(eigvals(A^.5 @ B @ A^.5))) for PSD A, B, verified to match scipy's
    sqrtm to ~1e-6 relative error) but ~30x faster at FID's 2048-dim feature covariance, where
    scipy's Schur-based sqrtm takes several seconds per call -- prohibitive for an episode-level
    bootstrap with 1000+ resamples (FVD's I3D features are only 400-dim, where scipy's sqrtm is
    cheap enough that this isn't needed there)."""
    real = torch.as_tensor(feats_real, dtype=torch.float64, device=device)
    gen = torch.as_tensor(feats_gen, dtype=torch.float64, device=device)
    mu_real, mu_gen = real.mean(dim=0), gen.mean(dim=0)
    real_c, gen_c = real - mu_real, gen - mu_gen
    d = real.shape[1]
    eye = torch.eye(d, dtype=torch.float64, device=device) * eps
    sigma_real = (real_c.T @ real_c) / (real.shape[0] - 1) + eye
    sigma_gen = (gen_c.T @ gen_c) / (gen.shape[0] - 1) + eye

    w1, v1 = torch.linalg.eigh(sigma_real)
    w1 = torch.clamp(w1, min=0)
    sqrt_real = (v1 * torch.sqrt(w1)) @ v1.T
    m = sqrt_real @ sigma_gen @ sqrt_real
    m = (m + m.T) / 2
    w_m = torch.clamp(torch.linalg.eigvalsh(m), min=0)
    tr_sqrt = torch.sum(torch.sqrt(w_m))

    diff = mu_real - mu_gen
    fid = diff @ diff + torch.trace(sigma_real) + torch.trace(sigma_gen) - 2 * tr_sqrt
    return float(fid.item())


def load_fid_model(device: str = "cuda") -> FrechetInceptionDistance:
    """Load the standard FID Inception-v3 feature extractor. Expects uint8 (N, C, H, W) frames
    in [0, 255] at `extract_inception_features` time -- resizing to 299x299 (antialiased
    bilinear) and [-1, 1] normalization happen inside the model itself."""
    fid = FrechetInceptionDistance(feature=FID_FEATURE_DIM, normalize=False)
    fid.inception = fid.inception.to(device).eval()
    return fid


@torch.no_grad()
def extract_inception_features(
    frames: torch.Tensor,
    fid: FrechetInceptionDistance,
    device: str = "cuda",
    batch_size: int = 32,
) -> np.ndarray:
    """Extract FID Inception features for a set of frames.

    Args:
        frames: (N, C, H, W) tensor, RGB, any spatial size, values in [0, 255].
        fid: loaded model (see `load_fid_model`).
        batch_size: frames per forward pass.

    Returns:
        (N, FID_FEATURE_DIM) numpy array.
    """
    if frames.dtype != torch.uint8:
        frames = frames.round().clamp(0, 255).byte()
    feats = []
    for i in range(0, frames.shape[0], batch_size):
        batch = frames[i : i + batch_size].to(device)
        f = fid.inception(batch)
        feats.append(f.detach().cpu().numpy())
    return np.concatenate(feats, axis=0)
