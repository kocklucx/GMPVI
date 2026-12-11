import torch
import numpy as np
import matplotlib.pyplot as plt
from vgm_pvi import VGM_PVI
from copy import deepcopy
import pymc as pm

def train_pvi(beta):
    pvi = VGM_PVI(p=len(x[0]),beta=beta,k_init=10,model='Bernoulli',prior='Gaussian',additional_parameters={'tau2': 2.5})
    pvi.train(y,x)
    p = pvi.predictive_p(x,y,5000)
    print(beta,p)
    return pvi, p
    
def optimal_beta(y,x,alpha_level=0.05):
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

# generate data
n = 5000
x = 4*torch.rand((n,2),dtype=torch.float64)-2
y = 1.*(torch.rand((n,1),dtype=torch.float64)>.5)
y[(x[:,0]<0)*(x[:,1]>0)] = 0
y[(x[:,0]>0)*(x[:,1]<0)] = 1

# sample from true posterior
x_np = x.numpy()
y_np = y.flatten().numpy()
with pm.Model() as bayesian_logistic_model:
    theta = pm.Normal('theta', mu=0, sigma=2.5, shape=x_np.shape[1])
    linear_predictor = pm.math.dot(x_np,theta)
    p_success = pm.Deterministic('p_success', pm.math.sigmoid(linear_predictor))
    likelihood = pm.Bernoulli('likelihood', p=p_success, observed=y_np)
    trace = pm.sample(5000, tune=1000, cores=1, chains=4) 
posterior_samples = np.concatenate(trace.posterior["theta"].values,axis=0)

# train PVI for different choices of beta
low = 0.05
mid = 0.5
high = 0.99
pvi_low = optimal_beta(y,x,alpha_level=low)
pvi_mid = optimal_beta(y,x,alpha_level=mid)
pvi_high = optimal_beta(y,x,alpha_level=high)

# generate figure
fig_width = 8
size_labels = 8
size_titles = 10
pos = np.linspace(-2,2,500)
xx,yy = np.meshgrid(pos,pos)
x_plot = torch.tensor(np.stack([xx.flatten(),yy.flatten()]).T)
fig, axs = plt.subplot_mosaic([['A','B','C','D']],dpi=800,figsize=(fig_width,.5*((5**.5 - 1) / 2)*fig_width))#, 
for j in range(3):
    idx = 2-j
    pvi = [pvi_low,pvi_mid,pvi_high][idx]
    w,mu,sigma = pvi.gmm_parameters(x_plot)
    pvi_mean = 0
    for comp in range(pvi.k):
        x_theta = (x_plot@pvi.mu[comp]).unsqueeze(0)+pvi.quadrature_nodes.unsqueeze(1)*(x_plot*(x_plot@pvi.sigma[comp])).sum(axis=1).sqrt().unsqueeze(0)
        inner = pvi.quadrature_weights.unsqueeze(1)*torch.distributions.Bernoulli(logits=x_theta).mean
        pvi_mean += pvi.w[:,comp]*inner.sum(axis=0)
    pvi_mean = pvi_mean.numpy().reshape(xx.shape)
    ax = axs[['A','B','C'][j]]
    ax.contourf(xx,yy,pvi_mean,50,cmap='Blues',vmin=0,vmax=1)
    ax.grid(alpha=0.3)
    ax.set_title(r'$\alpha='+str([low,mid,high][idx])+'$',size=size_titles)
    ax.set_aspect('equal')
    ax.text(-0.05, 1.05,['A)','B)','C)'][j], transform=ax.transAxes, weight='bold')
x_plot@posterior_samples.mean(axis=0)
cs = axs['D'].contourf(xx,yy,torch.special.expit(x_plot@posterior_samples.mean(axis=0)).reshape(xx.shape),50,cmap='Blues',vmin=0,vmax=1)
axs['D'].grid(alpha=0.3)
axs['D'].set_title('posterior',size=size_titles)
axs['D'].set_aspect('equal')
axs['D'].text(-0.05, 1.05,'D)', transform=axs['D'].transAxes, weight='bold')
for j in range(4):
    ax = axs[['A','B','C','D'][j]]
    for filled, label in [(False, 0), (True, 1)]:
        m = (y == label).flatten()
        ax.scatter(x[m, 0][:200], x[m, 1][:200], marker='o' if filled else '^',facecolors='none',edgecolors='black',alpha=0.6,s=6)
    ax.set_xticks([-2,0,2],labels=[-2,0,2],fontsize=size_labels)
    ax.set_yticks([-2,0,2],labels=[-2,0,2],fontsize=size_labels)
cb = fig.colorbar(cs, ax=[axs['A'],axs['B'],axs['C'],axs['D']],shrink=0.6,location='right',pad=0.02)
cb.set_ticks([0,.2,.4,.6,.8,1.],labels=[0,.2,.4,.6,.8,1.],fontsize=size_labels)
cb.set_label('Probability')
plt.show()
