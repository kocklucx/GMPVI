import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pymc as pm
import torch
import math
import pickle
from copy import deepcopy

def train_pvi(beta):
    # learns VGM_PVI for a given penalty parameter beta
    pvi = VGM_PVI_Hierarchical(n,dim_a,dim_b,dim_beta,x_w,x_tilde,x_subject,y,10,sigma_a,sigma_b,sigma_eps,beta)
    pvi.train()
    p = pvi.predictive_p(5000)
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


class VGM_PVI_Hierarchical:
    def __init__(self,n,dim_a,dim_b,dim_beta,x_w,x_tilde,x_subject,y,k_init,sigma_a,sigma_b,sigma_eps,beta,diagonal_covariances=False,varying_weights=True):
        super().__init__()
        self.n,self.dim_a,self.dim_b,self.dim_beta,self.x_w,self.x_tilde,self.x_subject,self.y = n,dim_a,dim_b,dim_beta,x_w,x_tilde,x_subject,y.flatten()
        self.sigma_a,self.sigma_b,self.sigma_eps = sigma_a,sigma_b,sigma_eps
        self.k = k_init
        self.p = len(x_tilde[0])
        self.dtype = torch.float64
        self.beta = beta
        self.varying_weights = varying_weights
        self.diagonal_covariances = diagonal_covariances
        if varying_weights:
            self.eta = torch.cat([torch.zeros(1,len(x_w[0]),dtype=self.dtype),torch.randn((self.k-1,len(x_w[0])),dtype=self.dtype)])
        else:
            self.eta = torch.cat([torch.zeros(1,1,dtype=self.dtype),torch.randn((self.k-1,1),dtype=self.dtype)])
        self.mu = torch.randn((self.k,self.p),dtype=self.dtype)
        self.mu[:,0] = self.y.mean()
        self.l_ast = torch.zeros((self.k,self.p,self.p),dtype=self.dtype)
        self.l_ast[:,torch.arange(self.p),torch.arange(self.p)] = -3
        self.m = torch.zeros(self.dim_a,dtype=self.dtype)
        self.log_tau = -2*torch.ones(self.dim_a,dtype=self.dtype)
        self.prior_diag = torch.tensor([100**2 for _ in range(dim_beta)]+[sigma_b**2 for _ in range(dim_b)],dtype=self.dtype)

    def gmm_parameters(self,return_parameters=True):
        if self.varying_weights:
            w = self.x_w@self.eta.T
        else:
            w = self.eta[:,0].unsqueeze(0).expand(len(self.x_w),-1)
        w = (w-torch.logsumexp(w,1).unsqueeze(1)).exp()
        L = torch.zeros((self.k,self.p,self.p),dtype=self.dtype)
        idx = torch.arange(self.p)
        L[:,idx,idx] = torch.exp(self.l_ast[:,idx,idx])
        tril_indices = torch.tril_indices(row=self.p,col=self.p,offset=-1)
        L[:,tril_indices[0],tril_indices[1]] = self.l_ast[:,tril_indices[0],tril_indices[1]]
        sigma = torch.matmul(L,L.transpose(-1,-2))+1e-5*torch.eye(self.p)
        self.w = w
        self.sigma = sigma
        self.w_bar = self.w.mean(axis=0)
        if return_parameters:
            return w,self.mu,sigma

    def entropy_gmm(self):
        entropy = 0
        for i in range(self.k):
            inner = 0
            for j in range(self.k):
                zij = torch.distributions.MultivariateNormal(self.mu[j],self.sigma[i]+self.sigma[j]).log_prob(self.mu[i]).exp()
                inner += self.w_bar[j]*zij
            entropy += self.w_bar[i]*inner.log()
        return -entropy
    
    def predictive_score(self):
        log_w = torch.log_softmax(
            self.x_w @ self.eta.T, dim=1
        ) if self.varying_weights else torch.log_softmax(
            self.eta[:, 0], dim=0
        ).unsqueeze(0).expand(self.n, -1)
    
        log_components = []
    
        for comp in range(self.k):
            mean = self.x_tilde @ self.mu[comp]
    
            variance = (
                (self.x_tilde * (
                    self.x_tilde @ self.sigma[comp]
                )).sum(dim=1)
                + self.sigma_eps**2
                + self.sigma_a**2
            )
    
            log_prob = torch.distributions.Normal(
                mean, variance.sqrt()
            ).log_prob(self.y)
    
            log_components.append(
                log_w[:, comp] + log_prob
            )
    
        return torch.logsumexp(
            torch.stack(log_components, dim=1),
            dim=1
        ).sum()


    def expected_log_prior(self):
        l = -.5*self.p*math.log(2*math.pi)-.5*torch.log(self.prior_diag).sum()
        for comp in range(self.k):
            l += -.5*self.w_bar[comp]*((self.mu[comp].pow(2)+torch.diag(self.sigma[comp]))/self.prior_diag).sum()
        l += -.5*self.dim_a*math.log(2*math.pi*self.sigma_a**2)-1/(2*self.sigma_a**2)*(self.m.pow(2).sum()+self.log_tau.exp().pow(2).sum())
        return l

    def expected_log_likelihood(self):
        l = 0
        random_variance = (self.x_subject.pow(2)@self.log_tau.exp().pow(2)).sum()
        for comp in range(self.k):
            residual = self.y-self.x_tilde@self.mu[comp]-self.x_subject@self.m
            variance = (self.x_tilde*(self.x_tilde@self.sigma[comp])).sum(axis=1).sum()
            l += self.w_bar[comp]*(-.5*self.n*math.log(2*math.pi*self.sigma_eps**2)-1/(2*self.sigma_eps**2)*(residual.pow(2).sum()+variance+random_variance))
        return l

    def sga(self,n_iter=20000,lr=0.01):
        parameters = [self.eta,self.mu,self.l_ast,self.m,self.log_tau]
        for par in parameters:
            par.requires_grad = True
        mask_eta = torch.ones(self.eta.shape,dtype=self.dtype)
        mask_eta[0] = 0
        self.eta.register_hook(lambda grad: grad*mask_eta)
        mask_l_ast = torch.ones(self.l_ast.shape,dtype=self.dtype)
        mask_l_ast[:,torch.triu_indices(row=self.p,col=self.p,offset=1)[0],torch.triu_indices(row=self.p,col=self.p,offset=1)[1]] = 0
        if self.diagonal_covariances:
            mask_l_ast[:,torch.tril_indices(row=self.p,col=self.p,offset=-1)[0],torch.tril_indices(row=self.p,col=self.p,offset=-1)[1]] = 0
        self.l_ast.register_hook(lambda grad: grad*mask_l_ast)
        optimizer = torch.optim.Adam(parameters,lr=lr,maximize=True)
        for t in range(n_iter):
            optimizer.zero_grad()
            self.gmm_parameters(return_parameters=False)
            ps = self.predictive_score()
            ell = self.expected_log_likelihood()
            prior = self.expected_log_prior()
            ent = self.entropy_gmm()+.5*self.dim_a*math.log(2*math.pi*math.e)+self.log_tau.sum()
            target = ps+self.beta*(ell+prior+ent)
            target.backward()
            torch.nn.utils.clip_grad_norm_(parameters,max_norm=5.0)
            optimizer.step()
        for par in parameters:
            par.requires_grad = False

    def split_merge(self):
        no_effect = True
        self.gmm_parameters(return_parameters=False)
        keep = torch.where(self.w.mean(dim=0)>0.01)[0]
        if len(keep)==0:
            keep = torch.argmax(self.w_bar).reshape(1)
        if len(keep)==self.k and self.k>1:
            w = self.w
            mu = self.mu
            sigma = self.sigma+1e-3*torch.eye(self.p,dtype=self.dtype)
            w_bar = self.w.mean(dim=0)
            w_norm = w/w.norm(dim=0,keepdim=True).clamp_min(1e-12)
            overlap = w_norm.T@w_norm
            inv_sigma = torch.linalg.inv(sigma)
            distances = torch.full((self.k,self.k),float('inf'),dtype=self.dtype)
            for k in range(self.k):
                for l in range(k+1,self.k):
                    diff = mu[k]-mu[l]
                    trace_term = torch.trace(inv_sigma[l]@sigma[k]+inv_sigma[k]@sigma[l])
                    mean_term = diff@(inv_sigma[k]+inv_sigma[l])@diff
                    d = .25*(trace_term-2*self.p+mean_term)
                    distances[k,l] = d
                    distances[l,k] = d
            distances[overlap<0.95] = float('inf')
            if distances.min()<0.1:
                k,l = np.unravel_index(torch.argmin(distances).item(),distances.shape)
                remove = k if w_bar[k]<w_bar[l] else l
                keep = keep[keep!=remove]
        eta_new = self.eta[keep]
        eta_new = eta_new-eta_new[0]
        self.eta = eta_new.detach().clone()
        self.mu = self.mu[keep].detach().clone()
        self.l_ast = self.l_ast[keep].detach().clone()
        if self.k!=self.mu.shape[0]:
            no_effect = False
        self.k = self.mu.shape[0]
        return no_effect

    def train(self,n_iter=100000,lr=0.001):
        no_effect = False
        while not no_effect:
            self.sga(n_iter=10000,lr=lr)
            no_effect = self.split_merge()
        self.sga(n_iter=n_iter,lr=lr)


    @torch.no_grad()
    def predictive_p(self, n_samples=5000, batch_size=100):
        self.gmm_parameters(return_parameters=False)
    
        g = self.dim_b
        n_days = self.dim_a
    
        # Data are ordered by depth, then by day
        y = self.y.reshape(g, n_days).T
        X = self.x_tilde.reshape(
            g, n_days, self.p
        ).permute(1, 0, 2)
    
        w = self.w.reshape(g, n_days, self.k)[0]
        log_w = torch.log(w.clamp_min(1e-300))
    
        # Component-specific marginal means and variances
        means = torch.stack([
            X @ self.mu[k]
            for k in range(self.k)
        ], dim=1)  # (n_days, K, g)
    
        variances = torch.stack([
            (X @ self.sigma[k] * X).sum(dim=2)
            + self.sigma_a**2
            + self.sigma_eps**2
            for k in range(self.k)
        ], dim=1)  # (n_days, K, g)
    
        stds = variances.sqrt()
    
        # Marginal log-score of observed data
        log_prob_obs = torch.distributions.Normal(
            means, stds
        ).log_prob(y.unsqueeze(1))
    
        log_density_obs = torch.logsumexp(
            log_w.unsqueeze(-1) + log_prob_obs,
            dim=1
        )
    
        p_obs = log_density_obs.mean()
    
        # Joint predictive covariance for each component
        covariances = torch.stack([
            X @ self.sigma[k] @ X.transpose(1, 2)
            + self.sigma_a**2
            * torch.ones((g, g), dtype=self.dtype)
            + self.sigma_eps**2
            * torch.eye(g, dtype=self.dtype)
            for k in range(self.k)
        ], dim=1)  # (n_days, K, g, g)
    
        # Precompute Cholesky factors
        L = torch.linalg.cholesky(covariances)
    
        count = 0
    
        for start in range(0, n_samples, batch_size):
            B = min(batch_size, n_samples - start)
    
            # One mixture component per day and replication
            comp = torch.multinomial(
                w, B, replacement=True
            )  # (n_days, B)
    
            # Select component means and Cholesky factors
            day_idx = torch.arange(n_days).unsqueeze(1)
    
            selected_means = means[day_idx, comp]
            selected_L = L[day_idx, comp]
    
            # Sample jointly across depths
            eps = torch.randn(
                (n_days, B, g, 1),
                dtype=self.dtype
            )
    
            sample_y = (
                selected_means
                + (selected_L @ eps).squeeze(-1)
            )  # (n_days, B, g)
    
            # Marginal mixture log-density of replicated data
            log_density = None
    
            for k in range(self.k):
                log_prob = torch.distributions.Normal(
                    means[:, k].unsqueeze(1),
                    stds[:, k].unsqueeze(1)
                ).log_prob(sample_y)
    
                log_term = (
                    log_w[:, k].unsqueeze(1).unsqueeze(2)
                    + log_prob
                )
    
                if k == 0:
                    log_density = log_term
                else:
                    log_density = torch.logaddexp(
                        log_density, log_term
                    )
    
            # Average over days and depths
            p_rep = log_density.mean(dim=(0, 2))
    
            count += (p_obs > p_rep).sum().item()
    
        return torch.tensor(
            count / n_samples, dtype=self.dtype
        )



df = pd.read_csv('temperature_data.csv')

df['Date'] = pd.to_datetime(df['Date'], format="%d/%m/%Y")
df.set_index('Date',inplace=True)
df = df.asfreq('D')

df.rename(columns={'0.5m':'y_1','2m':'y_2','4m':'y_3','6m':'y_4','8m':'y_5','10m':'y_6','12m':'y_7','14m':'y_8','16m':'y_9','18m':'y_10','Bottom':'y_11'},inplace=True)
df['x_0'] = 1
df['x_1'] = np.linspace(0,1,len(df))
df['x_2'] = df['x_1']**2
df['x_3'] = df['x_1']**3

y_cols = [c for c in df.columns if c.startswith('y_')] 
x_cols = [c for c in df.columns if c.startswith('x_')]

df_na = df.dropna().copy()
df_na['indx'] = np.arange(len(df_na))

long_df = df_na.melt(
    id_vars=['indx']+x_cols,
    value_vars=y_cols,
    var_name='y_col',
    value_name='y'
)

subjects = long_df['indx'].astype('category')
long_df['subject_idx'] = subjects.cat.codes

long_df['group'] = long_df['y_col'].str.replace('y_', '', regex=False).astype(int) - 1  # 0..g-1
groups = long_df['group'].astype('category')
long_df['group_idx'] = groups.cat.codes

X = long_df[x_cols].to_numpy()                # shape: (N, p)
y = long_df['y'].to_numpy().astype(float)     # shape: (N,)
subject_idx = long_df['subject_idx'].to_numpy()  # shape: (N,)
group_idx = long_df['group_idx'].to_numpy()      # shape: (N,)

n_subjects = subjects.cat.categories.size
n_groups = groups.cat.categories.size
p = len(x_cols)
N = y.shape[0]


coords = {
    'obs': np.arange(N),
    'feature': x_cols,
    'subject': subjects.cat.categories,
    'group': groups.cat.categories
}

   
with pm.Model(coords=coords) as model:
    X_data = pm.Data('X', X, dims=('obs', 'feature'))
    y_data = pm.Data('y', y, dims=('obs',))
    subj_idx = pm.Data('subj_idx', subject_idx, dims=('obs',))
    grp_idx = pm.Data('grp_idx', group_idx, dims=('obs',))
    beta = pm.Normal('beta', mu=0, sigma=100, dims=('feature'))  # regression coefficients
    sigma_a = 0.1
    sigma_b = 0.2
    sigma_eps = 0.1
    a = pm.Normal('a', mu=0.0, sigma=sigma_a, dims=('subject'))     # subject-specific intercepts a_i
    b = pm.Normal('b', mu=0.0, sigma=sigma_b, dims=('group'))   # group-specific intercepts b_j
    mu = pm.math.dot(X_data, beta) + a[subj_idx] + b[grp_idx]
    y_like = pm.Normal('y_like', mu=mu, sigma=sigma_eps, observed=y_data, dims=('obs',))
    trace =  pm.sample(6000, tune=2000, cores=4, chains=4)

sigma_a = 0.1
sigma_b = 0.2
sigma_eps = 0.1
y = torch.tensor(y).to(torch.float64)
n = len(y)
dim_a = len(subjects.unique())
dim_beta = 4
dim_b = 11
    
x_w = torch.tensor(long_df[x_cols].to_numpy()).to(torch.float64)
x_group = torch.zeros((n,dim_b)).to(torch.float64)
x_group[np.arange(n),group_idx] = 1
x_tilde = torch.cat([x_w,x_group],axis=1)
x_subject = torch.zeros((n,dim_a)).to(torch.float64)
x_subject[np.arange(n),subject_idx] = 1

pvi99 = optimal_beta(.99)
pvi05 = optimal_beta(.05)


df['indx'] = np.arange(len(df))
df['Date']=df.index
long_df_plot = df.melt(
    id_vars=['indx','Date']+x_cols,
    value_vars=y_cols,
    var_name='y_col',
    value_name='y',
)

subjects_plot = long_df_plot['indx'].astype('category')
long_df_plot['subject_idx'] = subjects_plot.cat.codes

long_df_plot['group'] = long_df_plot['y_col'].str.replace('y_', '', regex=False).astype(int) - 1  # 0..g-1
groups_plot= long_df_plot['group'].astype('category')
long_df_plot['group_idx'] = groups_plot.cat.codes

X_plot = long_df_plot[x_cols].to_numpy()                # shape: (N, p)    # shape: (N,)
group_idx_plot = long_df_plot['group_idx'].to_numpy()    

x_w_plot = torch.tensor(long_df_plot[x_cols].to_numpy()).to(torch.float64)
x_group_plot = torch.zeros((len(long_df_plot),dim_b)).to(torch.float64)
x_group_plot[np.arange(len(long_df_plot)),group_idx_plot] = 1
x_tilde_plot = torch.cat([x_w_plot,x_group_plot],axis=1)

w99,mu99,sigma99 = pvi99.gmm_parameters()

w99 = x_w_plot@pvi99.eta.T
w99 = (w99-torch.logsumexp(w99, 1).unsqueeze(1)).exp()

plot99 = (w99*(x_tilde_plot@mu99.T)).sum(axis=1).detach()

w05,mu05,sigma05 = pvi05.gmm_parameters()

w05 = x_w_plot@pvi05.eta.T
w05 = (w05-torch.logsumexp(w05, 1).unsqueeze(1)).exp()

plot05 = (w05*(x_tilde_plot@mu05.T)).sum(axis=1).detach()


fig_width = 8
fig, axs = plt.subplots(2,2,figsize=(fig_width,1.5*((5**.5 - 1) / 2)*fig_width),dpi=800,sharex=True,sharey=True)
for j in range(11):
    axs[0][0].plot(df['y_'+str(j+1)],color=['dimgray','grey','darkgrey','silver','lightgrey'][j%5])
    axs[0][1].plot(df.index,plot05[group_idx_plot==j],color=['dimgray','grey','darkgrey','silver','lightgrey'][j%5])
    axs[1][0].plot(df.index,plot99[group_idx_plot==j],color=['dimgray','grey','darkgrey','silver','lightgrey'][j%5])
    axs[1][1].plot(df.index,np.asarray(df[x_cols])@np.concatenate(trace.posterior["beta"].values,axis=0).mean(axis=0)+np.concatenate(trace.posterior["b"].values,axis=0).mean(axis=0)[j],color=['dimgray','grey','darkgrey','silver','lightgrey'][j%5])
for j in range(6):
    where_active05 = list(np.arange(len(df.index))[w05[group_idx_plot==0].argmax(axis=1)==j])
    axs[0][1].scatter(df.index[where_active05],27.3*np.ones(len(where_active05)),marker='s',s=1,color=['tab:blue','tab:orange','tab:green','tab:red','tab:purple','tab:brown'][j])
    axs[0][1].scatter(df.index[where_active05],27.32*np.ones(len(where_active05)),marker='s',s=1,color=['tab:blue','tab:orange','tab:green','tab:red','tab:purple','tab:brown'][j])
    axs[0][1].scatter(df.index[where_active05],27.34*np.ones(len(where_active05)),marker='s',s=1,color=['tab:blue','tab:orange','tab:green','tab:red','tab:purple','tab:brown'][j])
    axs[0][1].scatter(df.index[where_active05],27.36*np.ones(len(where_active05)),marker='s',s=1,color=['tab:blue','tab:orange','tab:green','tab:red','tab:purple','tab:brown'][j])

    where_active99 = list(np.arange(len(df.index))[w99[group_idx_plot==0].argmax(axis=1)==j])
    axs[1][0].scatter(df.index[where_active99],27.3*np.ones(len(where_active99)),marker='s',s=1,color=['tab:blue','tab:orange','tab:green','tab:red','tab:purple','tab:brown'][j])
    axs[1][0].scatter(df.index[where_active99],27.32*np.ones(len(where_active99)),marker='s',s=1,color=['tab:blue','tab:orange','tab:green','tab:red','tab:purple','tab:brown'][j])
    axs[1][0].scatter(df.index[where_active99],27.34*np.ones(len(where_active99)),marker='s',s=1,color=['tab:blue','tab:orange','tab:green','tab:red','tab:purple','tab:brown'][j])
    axs[1][0].scatter(df.index[where_active99],27.36*np.ones(len(where_active99)),marker='s',s=1,color=['tab:blue','tab:orange','tab:green','tab:red','tab:purple','tab:brown'][j])
for j in range(4):
    ax = axs.flatten()[j]
    ax.grid(alpha=0.3)
    ax.tick_params(axis='x', labelrotation=45)
    ax.text(-0.05, 1.05,['A)','B)','C)','D)'][j], transform=ax.transAxes, weight='bold')
axs[0][0].set_title('Data')
axs[0][1].set_title(r'VGM-PVI $(\alpha=0.05)$')
axs[1][0].set_title(r'VGM-PVI $(\alpha=0.99)$')
axs[1][1].set_title('Posterior')
axs[0][0].set_ylabel('water temperature (°C)')
axs[1][0].set_ylabel('water temperature (°C)')
fig.tight_layout()
plt.show()
