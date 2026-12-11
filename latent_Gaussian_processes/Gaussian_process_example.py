import math
import numpy as np
import torch
import matplotlib.pyplot as plt
from copy import deepcopy

class VGM_PVI_GP:
    def __init__(self, x, y, k_init, beta, gamma=1.0,
                 varying_weights=True, jitter=1e-6):
        self.dtype = torch.float64
        self.x = x.to(dtype=self.dtype)
        self.y = y.to(dtype=self.dtype).flatten()
        self.n = len(self.y)
        self.k = k_init
        self.beta = beta
        self.gamma = gamma
        self.varying_weights = varying_weights
        self.jitter = jitter

        self.x_w = torch.cat([torch.ones(self.n, 1, dtype=self.dtype,
                                        device=self.x.device), self.x], dim=1)
        p_w = self.x_w.shape[1] if varying_weights else 1
        self.eta = torch.cat([
            torch.zeros(1, p_w, dtype=self.dtype, device=self.x.device),
            torch.randn(self.k-1, p_w, dtype=self.dtype, device=self.x.device)
        ])
        self.mu = 2 * torch.randn(self.k, self.n, dtype=self.dtype, device=self.x.device)
        self.log_s = torch.full((self.k, self.n), -1.0,
                                dtype=self.dtype, device=self.x.device)
        self.log_sigma = torch.full((self.k,), -2.5,
                                    dtype=self.dtype, device=self.x.device)

        self.K = self.kernel(self.x, self.x) + jitter * torch.eye(
            self.n, dtype=self.dtype, device=self.x.device)
        self.Lk = torch.linalg.cholesky(self.K)
        self.Kinv_diag = torch.diagonal(torch.cholesky_inverse(self.Lk))
        self.logdetK = 2 * torch.log(torch.diagonal(self.Lk)).sum()

    def kernel(self, xa, xb):
        d2 = (xa[:, None, :] - xb[None, :, :]).pow(2).sum(dim=2)
        return torch.exp(-0.5 * self.gamma * d2)

    def gmm_parameters(self, x_w=None, return_parameters=True):
        if x_w is None:
            x_w = self.x_w
        if self.varying_weights:
            logits = x_w @ self.eta.T
        else:
            logits = self.eta[:, 0].unsqueeze(0).expand(len(x_w), -1)
        self.w = torch.softmax(logits, dim=1)
        self.w_bar = torch.softmax(
            (self.x_w @ self.eta.T) if self.varying_weights
            else self.eta[:, 0].unsqueeze(0).expand(self.n, -1), dim=1
        ).mean(dim=0)
        self.sigma = self.log_s.exp().pow(2)
        if return_parameters:
            return self.w, self.mu, self.sigma

    def entropy_gmm(self):
        entropy = 0
        log_w = torch.log(self.w_bar.clamp_min(1e-300))
        for i in range(self.k):
            overlaps = []
            for j in range(self.k):
                var = self.sigma[i] + self.sigma[j]
                log_density = -0.5 * (
                    self.n * math.log(2 * math.pi)
                    + torch.log(var).sum()
                    + ((self.mu[i] - self.mu[j]).pow(2) / var).sum()
                )
                overlaps.append(log_w[j] + log_density)
            entropy -= self.w_bar[i] * torch.logsumexp(torch.stack(overlaps), dim=0)
        return entropy

    def predictive_score(self):
        log_w = torch.log(self.w.clamp_min(1e-300))
        log_density = []
        for comp in range(self.k):
            variance = self.sigma[comp] + self.log_sigma[comp].exp().pow(2)
            log_density.append(torch.distributions.Normal(
                self.mu[comp], variance.sqrt()).log_prob(self.y))
        return torch.logsumexp(log_w + torch.stack(log_density, dim=1), dim=1).sum()

    def expected_log_prior(self):
        l = 0
        for comp in range(self.k):
            quadratic = self.mu[comp] @ torch.cholesky_solve(
                self.mu[comp].unsqueeze(1), self.Lk).squeeze(1)
            trace = (self.sigma[comp] * self.Kinv_diag).sum()
            l += self.w_bar[comp] * (-0.5 * (
                self.n * math.log(2 * math.pi) + self.logdetK
                + quadratic + trace))
        return l

    def expected_log_likelihood(self):
        l = 0
        for comp in range(self.k):
            sigma2 = self.log_sigma[comp].exp().pow(2)
            l += self.w_bar[comp] * (
                -0.5 * self.n * (math.log(2 * math.pi) + 2 * self.log_sigma[comp])
                -0.5 / sigma2 * (
                    (self.y - self.mu[comp]).pow(2).sum()
                    + self.sigma[comp].sum())
            )
        return l

    def sga(self, n_iter=20000, lr=0.01):
        parameters = [self.eta, self.mu, self.log_s, self.log_sigma]
        for par in parameters:
            par.requires_grad_(True)
        mask_eta = torch.ones_like(self.eta)
        mask_eta[0] = 0
        hook = self.eta.register_hook(lambda grad: grad * mask_eta)
        optimizer = torch.optim.Adam(parameters, lr=lr, maximize=True)
        for t in range(n_iter):
            optimizer.zero_grad()
            self.gmm_parameters(return_parameters=False)
            ps = self.predictive_score()
            ell = self.expected_log_likelihood()
            prior = self.expected_log_prior()
            ent = self.entropy_gmm()
            target = ps + self.beta * (ell + prior + ent)
            target.backward()
            torch.nn.utils.clip_grad_norm_(parameters, max_norm=5.0)
            optimizer.step()
        hook.remove()
        for par in parameters:
            par.requires_grad_(False)

    @torch.no_grad()
    def split_merge(self):
        no_effect = True
        self.gmm_parameters(return_parameters=False)
        keep = torch.where(self.w_bar > 0.01)[0]
        if len(keep) == 0:
            keep = torch.argmax(self.w_bar).reshape(1)
        if len(keep) == self.k and self.k > 1:
            w_norm = self.w / self.w.norm(dim=0, keepdim=True).clamp_min(1e-12)
            overlap = w_norm.T @ w_norm
            sigma = self.sigma + 1e-3
            distances = torch.full((self.k, self.k), float('inf'),
                                   dtype=self.dtype, device=self.x.device)
            for k in range(self.k):
                for l in range(k+1, self.k):
                    diff = self.mu[k] - self.mu[l]
                    d = 0.25 * (
                        (sigma[k] / sigma[l] + sigma[l] / sigma[k]).sum()
                        - 2 * self.n
                        + (diff.pow(2) * (1 / sigma[k] + 1 / sigma[l])).sum()
                    )
                    distances[k, l] = d
                    distances[l, k] = d
            distances[overlap < 0.95] = float('inf')
            if distances.min() < 0.1:
                idx = torch.argmin(distances).item()
                k, l = divmod(idx, self.k)
                remove = k if self.w_bar[k] < self.w_bar[l] else l
                keep = keep[keep != remove]
        eta_new = self.eta[keep]
        self.eta = (eta_new - eta_new[0]).detach().clone()
        self.mu = self.mu[keep].detach().clone()
        self.log_s = self.log_s[keep].detach().clone()
        self.log_sigma = self.log_sigma[keep].detach().clone()
        if self.k != len(keep):
            no_effect = False
        self.k = len(keep)
        return no_effect

    def train(self, n_iter=100000, lr=0.001):
        no_effect = False
        while not no_effect:
            self.sga(n_iter=10000, lr=lr)
            no_effect = self.split_merge()
        self.sga(n_iter=n_iter, lr=lr)

    @torch.no_grad()
    def predict(self, x_star):
        x_star = x_star.to(dtype=self.dtype, device=self.x.device)
        x_w_star = torch.cat([torch.ones(len(x_star), 1, dtype=self.dtype,
                                       device=self.x.device), x_star], dim=1)
        if self.varying_weights:
            w = torch.softmax(x_w_star @ self.eta.T, dim=1)
        else:
            w = torch.softmax(self.eta[:, 0], dim=0).expand(len(x_star), -1)
        Kxs = self.kernel(self.x, x_star)
        A = torch.cholesky_solve(Kxs, self.Lk)
        base_var = (1 - (Kxs * A).sum(dim=0)).clamp_min(0)
        means = A.T @ self.mu.T
        variances = base_var[:, None] + (A.pow(2).T @ self.log_s.exp().pow(2).T)
        variances = variances + self.log_sigma.exp().pow(2)[None, :]
        return w, means, variances

    @torch.no_grad()
    def sample_predictive(self, x_star, n_samples=10000):
        w, means, variances = self.predict(x_star)
        comp = torch.multinomial(w, n_samples, replacement=True)
        sample_means = means.gather(1, comp)
        sample_stds = variances.sqrt().gather(1, comp)
        return torch.distributions.Normal(sample_means, sample_stds).sample()

    @torch.no_grad()
    def predictive_p(self, n_samples=5000, batch_size=250):
        # G(y) is the average marginal log predictive density.
        self.gmm_parameters(return_parameters=False)
        means = self.mu.T
        variances = (self.log_s.exp().pow(2)
                     + self.log_sigma.exp().pow(2)[:, None]).T
        log_w = torch.log(self.w.clamp_min(1e-300))
        stds = variances.sqrt()
        log_obs = torch.logsumexp(
            log_w + torch.distributions.Normal(means, stds).log_prob(self.y[:, None]),
            dim=1)
        g_obs = log_obs.mean()
        greater = 0
        for start in range(0, n_samples, batch_size):
            b = min(batch_size, n_samples - start)
            comp = torch.multinomial(self.w, b, replacement=True)
            sample_y = torch.distributions.Normal(
                means.gather(1, comp), stds.gather(1, comp)).sample()
            log_rep = []
            for k in range(self.k):
                log_rep.append(log_w[:, k, None] +
                               torch.distributions.Normal(
                                   means[:, k, None], stds[:, k, None]
                               ).log_prob(sample_y))
            g_rep = torch.logsumexp(torch.stack(log_rep, dim=2), dim=2).mean(dim=0)
            greater += (g_obs > g_rep).sum().item()
        return torch.tensor(greater / n_samples, dtype=self.dtype)

def train_pvi(beta):
    pvi = VGM_PVI_GP(
        x=x,
        y=y,
        k_init=10,
        beta=beta,
        gamma=1.0,
        varying_weights=True
    )
    pvi.train()
    p = pvi.predictive_p()
    print(beta, p)
    return pvi, p

def optimal_beta(alpha_level):
    beta_high = 100
    beta_low = 0.01
    pvi_high, p_high = train_pvi(beta_high)
    if p_high>=alpha_level:
        return pvi_high
    pvi_low, p_low = train_pvi(beta_low)
    if p_low<=alpha_level:
        return pvi_low
    for _ in range(15):
        beta_new = np.exp(np.log(beta_low)+(np.log(beta_high)-np.log(beta_low))/2)
        pvi_new, p_new = train_pvi(beta_new)
        if p_new <= alpha_level:
            beta_high,pvi_high = deepcopy(beta_new),deepcopy(pvi_new)
        else:
            beta_low, pvi_low = deepcopy(beta_new),deepcopy(pvi_new)
        if beta_high-beta_low < 0.01:
            break
    return pvi_low

# load data
x_obs = np.array([
    390, 391, 393, 394, 396, 397, 399, 400, 402, 403, 405, 406, 408, 409, 411, 412,
    414, 415, 417, 418, 420, 421, 423, 424, 426, 427, 429, 430, 432, 433, 435, 436,
    438, 439, 441, 442, 444, 445, 447, 448, 450, 451, 453, 454, 456, 457, 459, 460,
    462, 463, 465, 466, 468, 469, 471, 472, 474, 475, 477, 478, 480, 481, 483, 484,
    486, 487, 489, 490, 492, 493, 495, 496, 498, 499, 501, 502, 504, 505, 507, 508,
    510, 511, 513, 514, 516, 517, 519, 520, 522, 523, 525, 526, 528, 529, 531, 532,
    534, 535, 537, 538, 540, 541, 543, 544, 546, 547, 549, 550, 552, 553, 555, 556,
    558, 559, 561, 562, 564, 565, 567, 568, 570, 571, 573, 574, 576, 577, 579, 580,
    582, 583, 585, 586, 588, 589, 591, 592, 594, 595, 597, 598, 600, 601, 603, 604,
    606, 607, 609, 610, 612, 613, 615, 616, 618, 619, 621, 622, 624, 625, 627, 628,
    630, 631, 633, 634, 636, 637, 639, 640, 642, 643, 645, 646, 648, 649, 651, 652,
    654, 655, 657, 658, 660, 661, 663, 664, 666, 667, 669, 670, 672, 673, 675, 676,
    678, 679, 681, 682, 684, 685, 687, 688, 690, 691, 693, 694, 696, 697, 699, 700,
    702, 703, 705, 706, 708, 709, 711, 712, 714, 715, 717, 718, 720
],dtype=float)

y_obs = np.array([
    -0.050355730, -0.060097060, -0.041900910, -0.050984700, -0.059913450, -0.028423920, -0.059584210, -0.039888810,
    -0.029395820, -0.039494450, -0.047647490, -0.060380000, -0.031230340, -0.038165840, -0.075622690, -0.050017510,
    -0.045729500, -0.077669660, -0.024606410, -0.071331840, -0.013207460, -0.031626150, -0.032474780, -0.088407970,
    -0.070241660, -0.028772630, -0.036967020, -0.101562500, -0.068313730, -0.031757510, -0.053368190, -0.057263810,
    -0.022955150, -0.014791660, -0.025318840, -0.095389440, -0.081261080, -0.064738010, -0.049400040, -0.024539830,
    -0.004223316, -0.046929080, -0.072642600, -0.063754970, -0.048675710, -0.079021940, -0.055083920, -0.036009150,
    -0.008198360, -0.029916380, -0.059044170, -0.043490760, -0.108366700, -0.071644950, -0.108043100, -0.011447560,
    -0.090664970, -0.074388490, -0.088807160, -0.072401300, -0.039412080, -0.084136980, -0.044777780, -0.148665100,
    -0.080272660, -0.054824790, -0.012024890,  0.019348600, -0.083894270, -0.041574770, -0.061091210, -0.060443250,
    -0.082201860, -0.075303490, -0.044809910,  0.008222156, -0.067588090, -0.032499460, -0.021981460, -0.042326210,
    -0.077852130, -0.078061950,  0.026907170, -0.092260960, -0.091590450, -0.004001756, -0.018189330, -0.025276170,
    -0.058424990, -0.052573050, -0.026062480, -0.118087700, -0.052631100, -0.041351480, -0.009199134, -0.083366440,
    -0.012533340, -0.062903320, -0.060180180, -0.103568600, -0.126116600, -0.038870120, -0.056549840, -0.074448420,
    -0.003788664, -0.092039710, -0.055173560, -0.100433700, -0.169438000, -0.064141840, -0.186734800, -0.090860060,
    -0.059187140, -0.081035100, -0.103477600, -0.065673940, -0.182124500, -0.085712700, -0.121604100, -0.134269200,
    -0.193390800, -0.117863900, -0.287109000, -0.273944700, -0.186719400, -0.189195300, -0.294862500, -0.371198400,
    -0.232675300, -0.271973600, -0.275020400, -0.310527100, -0.399157200, -0.425672200, -0.519027200, -0.424584400,
    -0.398271100, -0.346376700, -0.440465100, -0.416947400, -0.366367800, -0.412190200, -0.525884900, -0.458107900,
    -0.460408100, -0.521879200, -0.566426900, -0.708995600, -0.650540200, -0.571982900, -0.401473600, -0.525136200,
    -0.563555800, -0.590039200, -0.424141300, -0.489361900, -0.542304700, -0.655504900, -0.509341000, -0.483083200,
    -0.600755200, -0.683696500, -0.515332200, -0.485786300, -0.663813500, -0.769263200, -0.479689100, -0.772027200,
    -0.540661400, -0.565100900, -0.456521700, -0.419902300, -0.539716900, -0.923823200, -0.640224000, -0.825267700,
    -0.596618300, -0.546587100, -0.423674600, -0.707649500, -0.455401300, -0.675938200, -0.658868800, -0.719863500,
    -0.568205500, -0.639420400, -0.731023700, -0.611648100, -0.617259600, -0.755963700, -0.766384800, -0.712309300,
    -0.708644300, -0.537711200, -0.724290000, -0.621456400, -0.632412100, -0.949553500, -0.675763100, -0.588709700,
    -0.911435300, -0.432679400, -0.859001700, -0.798765300, -0.693147200, -0.886574000, -0.796826100, -0.502526800,
    -0.471670200, -0.780108800, -0.666843100, -0.578347900, -0.787452200, -0.615695600, -0.896760200, -0.707737900,
    -0.672567000, -0.621841300, -0.865761100, -0.557754000, -0.802668400
],dtype=float)

x_mean, x_std = x_obs.mean(), x_obs.std()
x = ((x_obs - x_mean) / x_std).reshape(-1, 1)  # shape (n,1)
y_mean, y_std = y_obs.mean(), y_obs.std()
y = (y_obs - y_mean) / y_std
x = torch.from_numpy(x).double()
y = torch.from_numpy(y).double()
n = x.shape[0]

pvi05 = optimal_beta(.05)
pvi99 = optimal_beta(.99)

x_star = torch.linspace(x.min(), x.max(), 1000, dtype=torch.float64).reshape(-1, 1)

samples05 = pvi05.sample_predictive(x_star, n_samples=100000)
samples99 = pvi99.sample_predictive(x_star, n_samples=100000)

quantiles05 = torch.quantile(samples05,torch.tensor([0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99],dtype=samples05.dtype),dim=1)
quantiles99 = torch.quantile(samples99,torch.tensor([0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99],dtype=samples99.dtype),dim=1)

color_posterior = "tab:blue"
color_pvi99 = "tab:red"
color_pvi05 = 'tab:orange'
fig_width = 8
size_labels = 8
size_titles = 10
fig, axs = plt.subplots(1,2,dpi=800,sharex=True,figsize=(fig_width,3/2*.5*((5**.5 - 1) / 2)*fig_width))
for q in range(7):
    axs[0].plot(x_star.numpy(), quantiles99[q].numpy(), color="gray")
    axs[1].plot(x_star.numpy(), quantiles05[q].numpy(), color="gray")
axs[0].text(-0.05, 1.05,'A)', transform=axs[0].transAxes, weight='bold')
axs[0].set_title(r'VGM-PVI $(\alpha=0.99)$')
axs[1].text(-0.05, 1.05,'B)', transform=axs[1].transAxes, weight='bold')
axs[1].set_title(r'VGM-PVI $(\alpha=0.05)$')
for ax in axs.flatten():
    ax.scatter(x.numpy(), y.numpy(), s=3, color="black")
    ax.grid(alpha=0.3)
fig.tight_layout()
plt.show()
