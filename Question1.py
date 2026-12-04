import json
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from scipy.optimize import minimize, check_grad
from scipy.special import logsumexp, expit
from sklearn.svm import SVC
from sklearn.model_selection import KFold

R = {-1: 2.0, +1: 4.0}      
SIGMA = 1.0                  
PRIORS = {-1: 0.5, +1: 0.5} 
N_TRAIN, N_TEST = 1000, 10000
K_FOLDS = 10

SVM_C_GRID = np.logspace(-2, 3, 11)         
SVM_WIDTH_GRID = np.logspace(-1, 1, 11)      
MLP_P_GRID = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32]

SEED_DATA, SEED_CV, SEED_MLP = 4001, 4002, 4003


#**************** Data Generation *****************
def sample_data(N, rng):
    labels = rng.choice([-1, +1], size=N, p=[PRIORS[-1], PRIORS[+1]])
    theta = rng.uniform(-np.pi, np.pi, N)
    radius = np.where(labels == -1, R[-1], R[+1])
    X = radius[:, None] * np.column_stack([np.cos(theta), np.sin(theta)])
    X += rng.normal(0.0, SIGMA, (N, 2))
    return X, labels

def generate_data():
    rng = np.random.default_rng(SEED_DATA)
    Xtr, ytr = sample_data(N_TRAIN, rng)
    Xte, yte = sample_data(N_TEST, rng)
    np.savez("a4q1_data.npz", Xtr=Xtr, ytr=ytr, Xte=Xte, yte=yte)
    print(f"Data: training set {Xtr.shape}, class counts "
          f"{(ytr == -1).sum()}/{(ytr == 1).sum()};  test set {Xte.shape}, "
          f"class counts {(yte == -1).sum()}/{(yte == 1).sum()}")
    return Xtr, ytr, Xte, yte

#**************** MLP Model ***********************
C, D = 2, 2   

def to_index(y):
    return (y == 1).astype(int)         

def unpack(theta, P):
    i = 0
    W1 = theta[i:i + P * D].reshape(P, D); i += P * D
    b1 = theta[i:i + P];                   i += P
    W2 = theta[i:i + C * P].reshape(C, P); i += C * P
    b2 = theta[i:i + C]
    return W1, b1, W2, b2

def n_params(P):
    return P * D + P + C * P + C

def forward(theta, X, P):
    W1, b1, W2, b2 = unpack(theta, P)
    A = X @ W1.T + b1
    H = np.logaddexp(0.0, A)                      
    Z = H @ W2.T + b2
    return A, H, Z - logsumexp(Z, axis=1, keepdims=True)   

def loss_grad(theta, X, Y1h, P):
    N = X.shape[0]
    W1, b1, W2, b2 = unpack(theta, P)
    A, H, logp = forward(theta, X, P)
    loss = -np.sum(Y1h * logp) / N
    G = (np.exp(logp) - Y1h) / N
    GA = (G @ W2) * expit(A)
    grad = np.concatenate([(GA.T @ X).ravel(), GA.sum(0), (G.T @ H).ravel(), G.sum(0)])
    return loss, grad

def train_mlp(X, y, P, rng, n_restarts=5, maxiter=2000):
    Y1h = np.eye(C)[to_index(y)]
    best_theta, best_loss = None, np.inf
    for _ in range(n_restarts):
        W1 = rng.normal(0, np.sqrt(2 / (D + P)), (P, D))
        W2 = rng.normal(0, np.sqrt(2 / (P + C)), (C, P))
        theta0 = np.concatenate([W1.ravel(), np.zeros(P), W2.ravel(), np.zeros(C)])
        res = minimize(loss_grad, theta0, args=(X, Y1h, P), jac=True,
                       method="L-BFGS-B", options={"maxiter": maxiter})
        if res.fun < best_loss:
            best_loss, best_theta = res.fun, res.x
    return best_theta, best_loss

def mlp_predict(theta, X, P):
    idx = forward(theta, X, P)[2].argmax(1)       
    return np.where(idx == 1, +1, -1)

def verify_mlp():
    rng = np.random.default_rng(0)
    X, y = sample_data(60, rng)
    Y1h = np.eye(C)[to_index(y)]
    for P in (1, 6):
        th = rng.normal(0, 0.5, n_params(P))
        err = check_grad(lambda t: loss_grad(t, X, Y1h, P)[0],
                         lambda t: loss_grad(t, X, Y1h, P)[1], th)
        print(f"MLP check: gradient P={P}: ||analytic - numeric|| = {err:.2e}")
    p = np.exp(forward(rng.normal(0, 0.5, n_params(4)), X, 4)[2])
    print(f"MLP check: softmax outputs sum to 1: max|sum-1| = {np.abs(p.sum(1) - 1).max():.1e}")

#********** SVM Model ******************
def svm_model(C_box, width):
    return SVC(kernel="rbf", C=C_box, gamma=1.0 / (2.0 * width ** 2))

#*************** SVM Cross Validation *****************
def make_folds(N):
    return list(KFold(n_splits=K_FOLDS, shuffle=True, random_state=SEED_CV).split(np.zeros(N)))

def svm_cross_validation(Xtr, ytr, folds):
    cv_err = np.zeros((len(SVM_C_GRID), len(SVM_WIDTH_GRID)))
    for i, C_box in enumerate(SVM_C_GRID):
        for j, width in enumerate(SVM_WIDTH_GRID):
            wrong = 0
            for tr, va in folds:
                model = svm_model(C_box, width).fit(Xtr[tr], ytr[tr])
                wrong += np.sum(model.predict(Xtr[va]) != ytr[va])
            cv_err[i, j] = wrong / len(ytr)
    i, j = np.unravel_index(np.argmin(cv_err), cv_err.shape)
    best = {"C": float(SVM_C_GRID[i]), "width": float(SVM_WIDTH_GRID[j]),
            "cv_error": float(cv_err[i, j])}
    print(f"SVM CV: best C = {best['C']:.4g}, kernel width = {best['width']:.4g}, "
          f"CV P(error) = {best['cv_error']:.4f}")
    return best, cv_err

#******** MLP Cross Validation ***************
def mlp_cross_validation(Xtr, ytr, folds, cv_restarts=3, cv_maxiter=1000):
    rng = np.random.default_rng(SEED_MLP)
    cv_err = np.zeros(len(MLP_P_GRID))
    for j, P in enumerate(MLP_P_GRID):
        wrong = 0
        for tr, va in folds:
            th, _ = train_mlp(Xtr[tr], ytr[tr], P, rng, cv_restarts, cv_maxiter)
            wrong += np.sum(mlp_predict(th, Xtr[va], P) != ytr[va])
        cv_err[j] = wrong / len(ytr)
        print(f"        MLP P={P:2d}: CV P(error) = {cv_err[j]:.4f}", flush=True)
    j = int(np.argmin(cv_err))                   
    best = {"P": MLP_P_GRID[j], "cv_error": float(cv_err[j])}
    print(f"MLP CV: best P = {best['P']}, CV P(error) = {best['cv_error']:.4f}")
    return best, cv_err

#*********** Final Training *************
def train_final_models(Xtr, ytr, svm_best, mlp_best):
    svm = svm_model(svm_best["C"], svm_best["width"]).fit(Xtr, ytr)
    rng = np.random.default_rng(SEED_MLP + 100)
    theta, loss = train_mlp(Xtr, ytr, mlp_best["P"], rng, n_restarts=10)
    print(f"Final models: SVM has {svm.n_support_.sum()} support vectors; "
          f"MLP training cross-entropy = {loss:.4f}")
    return svm, theta, loss

def evaluate_test(svm, theta, P, Xte, yte):
    pred_svm = svm.predict(Xte)
    pred_mlp = mlp_predict(theta, Xte, P)
    err_svm = np.mean(pred_svm != yte)
    err_mlp = np.mean(pred_mlp != yte)
    print(f"Test P(error): SVM = {err_svm:.4f}, MLP = {err_mlp:.4f}")
    return pred_svm, pred_mlp, err_svm, err_mlp

def boundary_grid(lim=8.0, n=400):
    g = np.linspace(-lim, lim, n)
    G1, G2 = np.meshgrid(g, g)
    return G1, G2, np.column_stack([G1.ravel(), G2.ravel()])

def plot_decisions(ax, X, y, pred, decision_fn, title):
    G1, G2, grid = boundary_grid()
    F = decision_fn(grid).reshape(G1.shape)
    ax.contourf(G1, G2, F, levels=[-1e9, 0, 1e9], colors=["#dbe7f5", "#f8dfd4"], alpha=0.8)
    correct = pred == y
    ax.scatter(X[correct & (y == -1), 0], X[correct & (y == -1), 1], s=2, c="#2c6fbb", label="class −1, correct")
    ax.scatter(X[correct & (y == 1), 0], X[correct & (y == 1), 1], s=2, c="#d1603d", label="class +1, correct")
    ax.scatter(X[~correct, 0], X[~correct, 1], s=4, c="k", marker="x", label="misclassified")
    ax.contour(G1, G2, F, levels=[0], colors="k", linewidths=1.5)
    ax.set_title(title); ax.set_aspect("equal"); ax.set_xlim(-8, 8); ax.set_ylim(-8, 8)
    ax.legend(loc="upper right", fontsize=7, markerscale=3)

def make_figures(Xtr, ytr, Xte, yte, svm_cv, svm_best, mlp_cv, mlp_best,
                 svm, theta, pred_svm, pred_mlp, err_svm, err_mlp):

    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.scatter(*Xtr[ytr == -1].T, s=6, c="#2c6fbb", label="class −1 (r = 2)")
    ax.scatter(*Xtr[ytr == 1].T, s=6, c="#d1603d", label="class +1 (r = 4)")
    ax.set_aspect("equal"); ax.legend(); ax.set_title("Training data (N = 1000)")
    plt.tight_layout(); plt.show; plt.close()

    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    im = ax.imshow(svm_cv, origin="lower", aspect="auto", cmap="viridis_r")
    ax.set_xticks(range(len(SVM_WIDTH_GRID))); ax.set_xticklabels([f"{w:.2g}" for w in SVM_WIDTH_GRID], rotation=45)
    ax.set_yticks(range(len(SVM_C_GRID))); ax.set_yticklabels([f"{c:.2g}" for c in SVM_C_GRID])
    i, j = np.unravel_index(np.argmin(svm_cv), svm_cv.shape)
    ax.plot(j, i, "r*", ms=16, label=f"best: C={svm_best['C']:.3g}, width={svm_best['width']:.3g}, "
                                       f"P(error)={svm_best['cv_error']:.3f}")
    ax.set_xlabel("Gaussian kernel width s"); ax.set_ylabel("Box constraint C")
    ax.set_title("SVM: 10-fold CV P(error)"); ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=9)
    fig.colorbar(im, ax=ax, label="CV P(error)")
    plt.tight_layout(); plt.show(); plt.close()

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.semilogx(MLP_P_GRID, mlp_cv, "o-")
    ax.plot(mlp_best["P"], mlp_best["cv_error"], "r*", ms=16,
            label=f"best: P={mlp_best['P']}, P(error)={mlp_best['cv_error']:.3f}")
    ax.set_xticks(MLP_P_GRID); ax.set_xticklabels(MLP_P_GRID)
    ax.set_xlabel("Hidden perceptrons P"); ax.set_ylabel("10-fold CV P(error)")
    ax.set_title("MLP: 10-fold CV P(error)"); ax.grid(alpha=0.3); ax.legend()
    plt.tight_layout(); plt.show(); plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(13, 6.5))
    plot_decisions(axes[0], Xte, yte, pred_svm, svm.decision_function,
                   f"SVM on test data: P(error) = {err_svm:.4f}")
    P = mlp_best["P"]
    mlp_score = lambda G: np.diff(forward(theta, G, P)[2], axis=1).ravel()  
    plot_decisions(axes[1], Xte, yte, pred_mlp, mlp_score,
                   f"MLP (P={P}) on test data: P(error) = {err_mlp:.4f}")
    plt.tight_layout(); plt.show(); plt.close()

    summary = {"svm": {**svm_best, "test_error": float(err_svm), "n_support": int(svm.n_support_.sum())},
               "mlp": {**mlp_best, "test_error": float(err_mlp)},
               "svm_cv_grid": svm_cv.tolist(), "mlp_cv": mlp_cv.tolist()}
    with open("a4q1_results.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("\nSummary (test P(error)):")
    print(f"  SVM : {err_svm:.4f}  (C={svm_best['C']:.3g}, width={svm_best['width']:.3g})")
    print(f"  MLP : {err_mlp:.4f}  (P={mlp_best['P']})")

if __name__ == "__main__":
    Xtr, ytr, Xte, yte = generate_data()
    verify_mlp()
    folds = make_folds(len(ytr))
    svm_best, svm_cv = svm_cross_validation(Xtr, ytr, folds)
    mlp_best, mlp_cv = mlp_cross_validation(Xtr, ytr, folds)
    svm, theta, _ = train_final_models(Xtr, ytr, svm_best, mlp_best)
    pred_svm, pred_mlp, err_svm, err_mlp = evaluate_test(svm, theta, mlp_best["P"], Xte, yte)
    make_figures(Xtr, ytr, Xte, yte, svm_cv, svm_best, mlp_cv, mlp_best,
                 svm, theta, pred_svm, pred_mlp, err_svm, err_mlp)