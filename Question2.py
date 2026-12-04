import json
import warnings
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import KFold
from sklearn.exceptions import ConvergenceWarning

warnings.filterwarnings("ignore", category=ConvergenceWarning)

IMAGE_PATH = "3096.jpg"
DOWNSAMPLE = 12                   
K_GRID = list(range(1, 31))       
K_FOLDS = 10
N_INIT = 3                       
SEED = 3096

def load_image(path):
    img = np.asarray(Image.open(path).convert("RGB")).astype(float)
    H, W, _ = img.shape
    print(f"Image: {W} x {H} pixels ({H * W} total); RGB range {img.min():.0f}-{img.max():.0f}")
    return img

def extract_features(img):
    H, W, _ = img.shape
    rows, cols = np.mgrid[0:H, 0:W]
    raw = np.column_stack([rows.ravel(), cols.ravel(), img.reshape(-1, 3)])
    fmin, fmax = raw.min(axis=0), raw.max(axis=0)
    feats = (raw - fmin) / (fmax - fmin)          
    print(f"Features: {feats.shape}; min per feature {feats.min(0)}, max per feature {feats.max(0)}")
    return feats, fmin, fmax

def downsample(feats, H, W, step):
    grid = feats.reshape(H, W, 5)[::step, ::step]
    h, w = grid.shape[:2]
    print(f"Downsampled by {step}: {w} x {h} = {h * w} pixels used for CV and fitting")
    return grid.reshape(-1, 5), h, w

def cross_validate(X):
    kf = KFold(n_splits=K_FOLDS, shuffle=True, random_state=SEED)
    folds = list(kf.split(X))
    scores = np.zeros(len(K_GRID))
    fold_scores = np.zeros((len(K_GRID), K_FOLDS))
    for j, K in enumerate(K_GRID):
        total = 0.0
        for k, (tr, va) in enumerate(folds):
            gmm = GaussianMixture(n_components=K, covariance_type="full", n_init=N_INIT,
                                  max_iter=500, tol=1e-4, reg_covar=1e-6,
                                  random_state=SEED + 100 * K + k).fit(X[tr])   
            ll = gmm.score_samples(X[va])          
            fold_scores[j, k] = ll.mean()
            total += ll.sum()
        scores[j] = total / len(X)
        print(f"  K={K:2d}: CV log-likelihood per pixel = {scores[j]:.4f}", flush=True)
    best_K = K_GRID[int(np.argmax(scores))]
    print(f"CV: best K = {best_K} (CV log-likelihood {scores.max():.4f})")
    return best_K, scores, fold_scores

def fit_final_gmm(X, K):
    gmm = GaussianMixture(n_components=K, covariance_type="full", n_init=10,
                          max_iter=1000, tol=1e-5, reg_covar=1e-6,
                          random_state=SEED).fit(X)
    print(f"Final GMM: K={K}, converged={gmm.converged_}, "
          f"training log-likelihood per pixel = {gmm.score(X):.4f}")
    return gmm

def segment(gmm, feats, H, W):
    post = gmm.predict_proba(feats)                 
    labels = post.argmax(axis=1).reshape(H, W)      
    return labels, post

def label_to_gray(labels, gmm, fmin, fmax):
    K = gmm.n_components
    mean_rgb = gmm.means_[:, 2:] * (fmax[2:] - fmin[2:]) + fmin[2:]
    order = np.argsort(mean_rgb.mean(axis=1))      
    rank = np.empty(K, dtype=int); rank[order] = np.arange(K)
    gray_levels = np.linspace(0, 255, K)           
    return gray_levels[rank[labels]], mean_rgb

def make_figures(img, labels, gray, mean_rgb, scores, fold_scores, best_K, labels_small, h, w):
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    sd = fold_scores.std(axis=1)
    ax.plot(K_GRID, scores, "o-", ms=4, label="mean over 10 folds")
    ax.fill_between(K_GRID, scores - sd, scores + sd, alpha=0.25, label="± 1 std across folds")
    ax.plot(best_K, scores.max(), "r*", ms=16, label=f"best K = {best_K}")
    ax.set_xlabel("Number of GMM components K"); ax.set_ylabel("Validation log-likelihood per pixel")
    ax.set_title("10-fold cross-validation for GMM order"); ax.grid(alpha=0.3); ax.legend()
    plt.tight_layout(); plt.show(); plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    axes[0].imshow(img.astype(np.uint8)); axes[0].set_title("Original image (BSDS300 #3096)")
    axes[1].imshow(gray, cmap="gray", vmin=0, vmax=255)
    axes[1].set_title(f"GMM segmentation, K = {best_K} (gray levels uniformly spaced)")
    for a in axes: a.axis("off")
    plt.tight_layout(); plt.show(); plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    axes[0].imshow(img.astype(np.uint8)); axes[0].set_title("Original image")
    axes[1].imshow(mean_rgb[labels].astype(np.uint8))
    axes[1].set_title("Segments shown in their component's mean color")
    for a in axes: a.axis("off")
    plt.tight_layout(); plt.show(); plt.close()

if __name__ == "__main__":
    img = load_image(IMAGE_PATH)
    H, W, _ = img.shape
    feats, fmin, fmax = extract_features(img)
    X, h, w = downsample(feats, H, W, DOWNSAMPLE)
    best_K, scores, fold_scores = cross_validate(X)
    gmm = fit_final_gmm(X, best_K)
    labels, post = segment(gmm, feats, H, W)                    
    labels_small = gmm.predict(X).reshape(h, w)                 
    gray, mean_rgb = label_to_gray(labels, gmm, fmin, fmax)
    make_figures(img, labels, gray, mean_rgb, scores, fold_scores, best_K, labels_small, h, w)

    counts = np.bincount(labels.ravel(), minlength=best_K)
    summary = {"image": IMAGE_PATH, "size": [W, H], "downsample": DOWNSAMPLE,
               "n_fit_pixels": int(len(X)), "K_grid": K_GRID, "cv_loglik": scores.tolist(),
               "best_K": int(best_K), "weights": gmm.weights_.tolist(),
               "pixels_per_segment": counts.tolist(),
               "mean_max_posterior": float(post.max(axis=1).mean())}
    with open("a4q2_results.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Segments used: {np.count_nonzero(counts)} of {best_K}; "
          f"mean max posterior = {summary['mean_max_posterior']:.3f}")