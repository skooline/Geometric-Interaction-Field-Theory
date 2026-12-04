"""Interactive 2-D demonstration of GIFT equation (5.1).

Dependencies: numpy, matplotlib
Run: python gift_eq51_reinforcement_geometry.py

The response moments are computed exactly for diagonal affine diffusions
 dW_s = (Lambda_r W_s + Xi_r z + c_r) ds + Sigma dB_s.
The visualization follows the paper's causal order: moment-memory update,
Gibbs choice and mean shift, regularized field update, then action sampling.
"""
from dataclasses import dataclass
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button
from matplotlib.patches import Ellipse


@dataclass
class Config:
    episodes: int = 100
    seed: int = 1
    beta: float = 2.4
    theta: float = 0.24
    alpha: float = 0.55
    lam: float = 0.9          # regularization lambda in (4.4)
    epsilon: float = 0.8      # mean-moment utility weight
    eta: float = 0.8          # second-moment utility weight
    tau: float = 0.7          # within-episode diffusion horizon
    field_radius: float = 4.0 # parameter projection radius


# Five distinct expressed-interaction/action vectors (n=2).
H = np.array([[-1.0, -0.45], [0.9, -0.55], [-0.15, 1.0],
              [0.95, 0.8], [-0.9, 0.85]])
A = H.copy()                   # action features a_i
G_FOOT = H.copy()               # calibrated received-space footprints g_i
PSI = np.einsum("ia,ib->iab", G_FOOT, G_FOOT)
U0 = np.array([0.12, 0.02, 0.18, -0.04, -0.08])
BASELINE = 0
CONTEXT_NAMES = ("baseline", "reinforced", "counter-pulse")
# Context transition matrix kappa(r, r'). The schedule is stochastic.
KAPPA = np.array([[0.55, 0.38, 0.07],
                  [0.12, 0.78, 0.10],
                  [0.32, 0.28, 0.40]])

# Two smooth, bounded RBF features over interaction space.
CENTERS = np.array([[-0.65, -0.20], [0.55, 0.50]])
WIDTH = 0.95

# Diagonal affine response diffusion parameters, one pair per context.
# Lambda and Xi are diagonal; noise covariance D is also diagonal.
RESP_LAMBDA = np.array([[-0.75, -0.55], [-0.62, -0.48], [-0.83, -0.60]])
RESP_XI = np.array([[0.10, 0.08], [0.27, 0.18], [-0.08, 0.20]])
RESP_C = np.array([[0.00, 0.00], [0.16, 0.24], [-0.20, 0.08]])
DIFFUSION_VARIANCE = np.array([0.16, 0.12])


def features(x):
    """RBF feature vector phi(x), shape (m,)."""
    d = x[None, :] - CENTERS
    return np.exp(-0.5 * np.sum(d * d, axis=1) / WIDTH**2)


def feature_jacobian(x):
    """Rows are grad phi_j(x), shape (m,n)."""
    p = features(x)
    return -p[:, None] * (x[None, :] - CENTERS) / WIDTH**2


def response_moments(z, context, tau):
    """Return exact m(z,r)=E[W_tau] and T(z,r)=E[W_tau W_tau^T].

    For each coordinate j, dW_j=(ell_j W_j+xi_j z_j+c_j)ds+sqrt(D_j)dB_j.
    This is a diagonal affine specialization of equations (2.6)-(2.9).
    """
    ell, xi, c = RESP_LAMBDA[context], RESP_XI[context], RESP_C[context]
    e = np.exp(ell * tau)
    integ = np.where(np.abs(ell) < 1e-10, tau, np.expm1(ell * tau) / ell)
    mean = e * z + integ * (xi * z + c)
    var = np.where(np.abs(ell) < 1e-10,
                   DIFFUSION_VARIANCE * tau,
                   DIFFUSION_VARIANCE * np.expm1(2 * ell * tau) / (2 * ell))
    cov = np.diag(var)
    raw_second = np.outer(mean, mean) + cov
    return mean, raw_second


def softmax(v):
    y = v - np.max(v)
    e = np.exp(y)
    return e / e.sum()


def project_parameter_ball(theta, radius):
    norm = np.linalg.norm(theta)
    return theta if norm <= radius else theta * (radius / norm)


def field_and_jacobian(theta, x):
    """f(x)=Gamma_theta(x)x and J=D_x f(x), per (1.2),(6.2)."""
    phi = features(x)
    grad_phi = feature_jacobian(x)
    gamma = np.einsum("j,jab->ab", phi, theta)
    # Sum_j (A_j x) (grad phi_j)^T
    j_extra = np.einsum("ja,jb->ab", np.einsum("jab,b->ja", theta, x), grad_phi)
    jac = gamma + j_extra
    return gamma @ x, jac


def simulate(cfg):
    rng = np.random.default_rng(cfg.seed)
    n, m = 2, len(CENTERS)
    theta = np.zeros((m, n, n))
    # A small, non-isotropic starting field makes geometric changes visible.
    theta[0] = np.array([[0.34, 0.10], [-0.04, 0.23]])
    theta[1] = np.array([[0.12, -0.06], [0.08, 0.19]])
    x = H[2].copy()
    u = np.zeros(n)
    S = np.zeros((n, n))
    context = 1
    q0 = softmax(cfg.beta * U0)
    mu0 = q0 @ H
    history = {"x": [x.copy()], "z": [], "theta": [theta.copy()],
               "u": [u.copy()], "S": [S.copy()], "q": [], "delta": [],
               "context": [], "dm": [], "dT": [], "Gdet": []}

    for k in range(cfg.episodes):
        # (5.1), step 1: received interaction under current field.
        z, _ = field_and_jacobian(theta, x)
        # (5.1), step 2: matched first/raw-second moment contrasts.
        m_r, T_r = response_moments(z, context, cfg.tau)
        m_0, T_0 = response_moments(z, BASELINE, cfg.tau)
        dm, dT = m_r - m_0, T_r - T_0
        u_next = (1.0 - cfg.theta) * u + cfg.theta * dm
        S_next = (1.0 - cfg.theta) * S + cfg.theta * dT
        S_next = 0.5 * (S_next + S_next.T)  # numerical symmetry

        # (3.1)-(3.3): moments -> utilities -> Gibbs probabilities -> mean shift.
        utilities = U0 + cfg.epsilon * (A @ u_next) - 0.5 * cfg.eta * np.einsum(
            "ab,iab->i", S_next, PSI)
        q = softmax(cfg.beta * utilities)
        delta = q @ H - mu0

        # (4.4),(4.7): regularized local field update, followed by projection.
        phi = features(x)
        denom = cfg.lam + np.dot(phi, phi) * np.dot(x, x)
        Bstar = phi[:, None, None] * np.outer(delta, x)[None, :, :] / denom
        theta_next = project_parameter_ball(theta + cfg.alpha * Bstar,
                                            cfg.field_radius)

        # Sample next expressed interaction and the next reinforcement context.
        action = rng.choice(len(H), p=q)
        context_next = rng.choice(len(CONTEXT_NAMES), p=KAPPA[context])

        history["z"].append(z.copy())
        history["q"].append(q.copy())
        history["delta"].append(delta.copy())
        history["context"].append(context)
        history["dm"].append(dm.copy())
        history["dT"].append(dT.copy())
        history["Gdet"].append(np.linalg.det(np.eye(n) + field_and_jacobian(theta, x)[1].T @
                                                field_and_jacobian(theta, x)[1]))
        x = H[action].copy()
        u, S, theta, context = u_next, S_next, theta_next, context_next
        history["x"].append(x.copy())
        history["theta"].append(theta.copy())
        history["u"].append(u.copy())
        history["S"].append(S.copy())
    return history


def geometry_grid(theta, xx, yy):
    """Metric area factor sqrt(det G), G=I+J^T J, on a grid."""
    area = np.empty_like(xx)
    for iy in range(xx.shape[0]):
        for ix in range(xx.shape[1]):
            _, J = field_and_jacobian(theta, np.array([xx[iy, ix], yy[iy, ix]]))
            G = np.eye(2) + J.T @ J
            area[iy, ix] = np.sqrt(max(np.linalg.det(G), 0.0))
    return area


def run_visualization(cfg):
    hist = simulate(cfg)
    fig, (ax_path, ax_metric, ax_mom) = plt.subplots(1, 3, figsize=(15, 6))
    plt.subplots_adjust(bottom=0.21, top=0.86, wspace=0.32)
    fig.suptitle("GIFT equation (5.1): reinforcement moments update path and geometry",
                 fontsize=13, fontweight="bold")

    bound = 1.55
    grid = np.linspace(-bound, bound, 55)
    xx, yy = np.meshgrid(grid, grid)
    theta0 = hist["theta"][0]
    area0 = geometry_grid(theta0, xx, yy)
    image = ax_metric.contourf(xx, yy, area0, levels=18, cmap="viridis")
    contour_holder = [image]
    cbar = fig.colorbar(image, ax=ax_metric, fraction=0.046, pad=0.04)
    cbar.set_label(r"metric area factor $\sqrt{\det G}$")

    ax_path.set_title("Interaction path in state space")
    ax_path.set_xlabel(r"$X^{(1)}$")
    ax_path.set_ylabel(r"$X^{(2)}$")
    ax_path.set_xlim(-bound, bound)
    ax_path.set_ylim(-bound, bound)
    ax_path.set_aspect("equal", adjustable="box")
    ax_path.grid(alpha=0.22)
    ax_path.scatter(H[:, 0], H[:, 1], marker="s", c="black", s=22, label="available actions")
    pathline, = ax_path.plot([], [], "o-", color="#d1495b", lw=1.7, ms=3, label="sampled path")
    current, = ax_path.plot([], [], "o", color="#f4a261", ms=10, mec="black", label="current state")
    zmark, = ax_path.plot([], [], "*", color="#277da1", ms=12, label="received state $Z_k$")
    ax_path.legend(loc="upper left", fontsize=7)

    ax_metric.set_title("Induced interaction geometry")
    ax_metric.set_xlabel(r"state coordinate $x_1$")
    ax_metric.set_ylabel(r"state coordinate $x_2$")
    ax_metric.set_xlim(-bound, bound)
    ax_metric.set_ylim(-bound, bound)
    ax_metric.set_aspect("equal", adjustable="box")
    ax_metric.scatter(H[:, 0], H[:, 1], marker="s", c="white", edgecolors="black", s=20)
    metric_marker, = ax_metric.plot([], [], "o", color="white", mec="black", ms=7)
    ellipse_holder = []

    ax_mom.set_title("Stored reinforcement moments")
    ax_mom.set_xlabel("episode")
    ax_mom.set_ylabel("moment contrast / memory")
    ax_mom.grid(alpha=0.25)
    ax_mom.set_xlim(0, cfg.episodes)
    ax_mom.plot(np.arange(cfg.episodes), [d[0] for d in hist["dm"]],
                color="#277da1", alpha=0.32, label=r"input $\Delta m_1$")
    ax_mom.plot(np.arange(cfg.episodes), [d[1] for d in hist["dm"]],
                color="#43aa8b", alpha=0.32, label=r"input $\Delta m_2$")
    ax_mom.plot(np.arange(cfg.episodes), [s[0, 0] for s in hist["S"][1:]],
                color="#f9844a", lw=1.8, label=r"stored $S_{11}$")
    ax_mom.plot(np.arange(cfg.episodes), [s[1, 1] for s in hist["S"][1:]],
                color="#9b5de5", lw=1.8, label=r"stored $S_{22}$")
    ax_mom.legend(fontsize=7, loc="best")
    moment_cursor = ax_mom.axvline(0, color="black", ls="--", lw=1)

    slider_ax = fig.add_axes([0.17, 0.09, 0.62, 0.035])
    episode_slider = Slider(slider_ax, "episode k", 0, cfg.episodes,
                            valinit=0, valstep=1, valfmt="%0.0f")
    button_ax = fig.add_axes([0.82, 0.075, 0.12, 0.06])
    reset_button = Button(button_ax, "Reset view")

    def draw(k):
        k = int(k)
        points = np.asarray(hist["x"][:k + 1])
        pathline.set_data(points[:, 0], points[:, 1])
        current.set_data([points[-1, 0]], [points[-1, 1]])
        if k:
            z = hist["z"][k - 1]
            zmark.set_data([z[0]], [z[1]])
            theta_k = hist["theta"][k]
            ctx = hist["context"][k - 1]
            q = hist["q"][k - 1]
            S = hist["S"][k]
            dT = hist["dT"][k - 1]
            dm = hist["dm"][k - 1]
            _, J = field_and_jacobian(theta_k, points[-1])
            G = np.eye(2) + J.T @ J
            eigval, eigvec = np.linalg.eigh(G)
            order = np.argsort(eigval)[::-1]
            eigval, eigvec = eigval[order], eigvec[:, order]
            angle = np.degrees(np.arctan2(eigvec[1, 0], eigvec[0, 0]))
            for patch in ellipse_holder:
                patch.remove()
            ellipse_holder.clear()
            # G-unit circle pulled into state coordinates: axes proportional to 1/sqrt(eigenvalue).
            ell = Ellipse(points[-1], width=0.46 / np.sqrt(eigval[0]),
                          height=0.46 / np.sqrt(eigval[1]), angle=angle,
                          fill=False, lw=2.0, edgecolor="white")
            ax_metric.add_patch(ell)
            ellipse_holder.append(ell)
            detail = (f"episode {k-1} | context: {CONTEXT_NAMES[ctx]} | "
                      f"q={np.round(q, 2)}\n"
                      f"Δm=({dm[0]:+.2f},{dm[1]:+.2f}) | "
                      f"ΔT diag=({dT[0,0]:+.2f},{dT[1,1]:+.2f}) | "
                      f"memory S diag=({S[0,0]:+.2f},{S[1,1]:+.2f})")
        else:
            zmark.set_data([], [])
            theta_k = hist["theta"][0]
            _, J = field_and_jacobian(theta_k, points[-1])
            G = np.eye(2) + J.T @ J
            eigval, eigvec = np.linalg.eigh(G)
            order = np.argsort(eigval)[::-1]
            eigval, eigvec = eigval[order], eigvec[:, order]
            angle = np.degrees(np.arctan2(eigvec[1, 0], eigvec[0, 0]))
            for patch in ellipse_holder:
                patch.remove()
            ellipse_holder.clear()
            ell = Ellipse(points[-1], width=0.46 / np.sqrt(eigval[0]),
                          height=0.46 / np.sqrt(eigval[1]), angle=angle,
                          fill=False, lw=2.0, edgecolor="white")
            ax_metric.add_patch(ell)
            ellipse_holder.append(ell)
            detail = "initial state | u₀=0, S₀=0"
        metric_marker.set_data([points[-1, 0]], [points[-1, 1]])
        # Update displayed metric map and its color scale for current episode.
        new_area = geometry_grid(theta_k, xx, yy)
        contour_holder[0].remove()
        contour = ax_metric.contourf(xx, yy, new_area, levels=18, cmap="viridis",
                                     vmin=1.0, vmax=max(1.15, float(np.max(new_area))))
        contour_holder[0] = contour
        # Keep only the original colorbar and refresh its mappable.
        cbar.update_normal(contour)
        ax_metric.add_patch(ellipse_holder[0])
        moment_cursor.set_xdata([max(0, k - 1), max(0, k - 1)])
        fig.suptitle("GIFT equation (5.1): reinforcement moments update path and geometry\n" + detail,
                     fontsize=11, fontweight="bold")
        fig.canvas.draw_idle()

    episode_slider.on_changed(draw)
    reset_button.on_clicked(lambda _event: episode_slider.reset())
    draw(0)
    plt.show()


if __name__ == "__main__":
    run_visualization(Config())


