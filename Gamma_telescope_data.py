from ucimlrepo import fetch_ucirepo 
import pandas as pd
import numpy as np
import pymc as pm
import torch
import matplotlib.pyplot as plt
import sklearn.metrics as metrics
from vgm_pvi import VGM_PVI
from copy import deepcopy
import pickle
from jax import random
import pyprop as pro
import jax
import jax.numpy as jnp

def train_pvi(beta,varying_weights=True):
    pvi = VGM_PVI(p=len(x_train[0]),beta=beta,k_init=10,model='Bernoulli',prior='Gaussian',additional_parameters={'tau2': 2.5},varying_weights=varying_weights)
    pvi.train(y=y_train,x=x_train)
    p = pvi.predictive_p(x=x_train,y=y_train,n_samples=5000)
    print(beta,p)
    return pvi, p
    
def optimal_beta(alpha_level,varying_weights=True):
    beta_high = 100
    beta_low = 0.01
    pvi_high, p_high = train_pvi(beta_high,varying_weights=varying_weights)
    if p_high>=alpha_level:
        return pvi_high
    pvi_low, p_low = train_pvi(beta_low,varying_weights=varying_weights)
    if p_low<=alpha_level:
        return pvi_low
    for _ in range(15):
        beta_new = np.exp(np.log(beta_low)+(np.log(beta_high)-np.log(beta_low))/2)
        pvi_new, p_new = train_pvi(beta_new,varying_weights=varying_weights)
        if p_new <= alpha_level:
            beta_high,pvi_high = deepcopy(beta_new),deepcopy(pvi_new)
        else:
            beta_low, pvi_low = deepcopy(beta_new),deepcopy(pvi_new)
        if beta_high-beta_low < 0.01:
            break
        print(beta_low,beta_high)
    return pvi_low
    
def roc_for_pvi(pvi):
    
    roc_pvi = []

    w,mu,sigma = pvi.gmm_parameters(x_test)

    pvi_mean = 0
    for comp in range(pvi.k):
        x_theta = (x_test@pvi.mu[comp]).unsqueeze(0)+pvi.quadrature_nodes.unsqueeze(1)*(x_test*(x_test@pvi.sigma[comp])).sum(axis=1).sqrt().unsqueeze(0)
        inner = pvi.quadrature_weights.unsqueeze(1)*torch.distributions.Bernoulli(logits=x_theta).mean
        pvi_mean += pvi.w[:,comp]*inner.sum(axis=0)
    prb_pvi = pvi_mean.numpy()
    
    fpr_pvi, tpr_pvi, threshold_posterior = metrics.roc_curve(y_test, prb_pvi)
    roc_pvi.append((fpr_pvi,tpr_pvi))
        
    print(np.round(np.interp(np.asarray([0.01,0.02,0.05,0.1,0.2]), fpr_pvi,tpr_pvi),4),len(w[0]))
    
    return roc_pvi    

# load data
magic_gamma_telescope = fetch_ucirepo(id=159)
df = magic_gamma_telescope.data.original
df['y'] = 1*(df['class']=='g')
df = df.drop('class',axis=1)
df['intercept'] = 1
df = df.sample(frac=1,random_state=2025).reset_index(drop=True)

# test train split and preprocessing
n_train = 12680#5000 
df_train = df.iloc[:n_train]
df_test = df.iloc[n_train:]

y_train = np.asarray(df_train['y']).flatten()
y_test = np.asarray(df_test['y']).flatten()
x_train = np.asarray(df_train.drop('y',axis=1))
mean_preprocess = np.mean(x_train[:,:-1],axis=0)
std_preprocess = np.std(x_train[:,:-1],axis=0)
x_train[:,:-1] = (x_train[:,:-1]-mean_preprocess)/std_preprocess
x_test = np.asarray(df_test.drop('y',axis=1))
x_test[:,:-1] = (x_test[:,:-1]-mean_preprocess)/std_preprocess

# true posterior
with pm.Model() as bayesian_logistic_model:
    theta = pm.Normal('theta', mu=0, sigma=np.sqrt(2.5), shape=x_train.shape[1])
    linear_predictor = pm.math.dot(x_train,theta)
    likelihood = pm.Bernoulli('likelihood', logit_p=linear_predictor, observed=y_train)
    trace = pm.sample(10000, tune=1000, cores=1, chains=1) #chains=4
posterior_samples = np.concatenate(trace.posterior["theta"].values,axis=0)

# PRO

flow_num_particles = 2 ** 7
flow_num_steps = 4_000
key = random.PRNGKey(1234)
init_particles = random.normal(key, shape=(flow_num_particles, 11)) * np.sqrt(10)

family = pro.LogisticRegLogLoss(
    # data
    X=jnp.asarray(x_train),
    k=jnp.asarray(y_train),
    n=np.ones(len(y_train)),
    # learning rate
    lambda_n=1/np.sqrt(len(y_train)),
    # prior hyper-parameters
    mu_0=0, 
    sigma_0=np.sqrt(2.5),
)

flow = pro.WassersteinFlowExactLog(family=family)
flow.sample(
    init_particles=init_particles,
    num_particles=flow_num_particles, 
    num_steps=flow_num_steps
)

pro_samples = jnp.reshape(flow.trajectory, (-1, family.dim))[-4000:, :]

###

y_train = torch.tensor(y_train).unsqueeze(1).to(torch.float64)
x_train = torch.tensor(x_train).to(torch.float64)


vgm_pvi99 = optimal_beta(alpha_level=0.99,varying_weights=True)
vgm_pvi05 = optimal_beta(alpha_level=0.05,varying_weights=True)
gm_pvi99 = optimal_beta(alpha_level=0.99,varying_weights=False)
gm_pvi05 = optimal_beta(alpha_level=0.05,varying_weights=False)
g_pvi = VGM_PVI(p=len(x_train[0]),beta=0.0,k_init=1,model='Bernoulli',prior='Gaussian',additional_parameters={'tau2':2.5},diagonal_covariances=True,varying_weights=False)
g_pvi.train(y=y_train,x=x_train)

x_test = torch.tensor(x_test).to(torch.float64)

print('VGM-PVI a=0.99')
roc99=roc_for_pvi(vgm_pvi99)
print('VGM-PVI  a=0.05')
roc05=roc_for_pvi(vgm_pvi05)
print('GM-PVI a=0.99')
roc99gm=roc_for_pvi(gm_pvi99)
print('GM-PVI  a=0.05')
roc05gm=roc_for_pvi(gm_pvi05)
print('G-PVI b=0')
roc0g = roc_for_pvi(g_pvi)

prb_posterior = torch.special.expit(x_test@posterior_samples.T).mean(axis=1)
fpr_posterior, tpr_posterior, threshold_posterior = metrics.roc_curve(y_test, prb_posterior)
roc_auc_posterior = metrics.auc(fpr_posterior, tpr_posterior)
print('posterior',np.round(np.interp(np.asarray([0.01,0.02,0.05,0.1,0.2]), fpr_posterior,tpr_posterior),4))

prb_pro = torch.special.expit(x_test@torch.tensor(pro_samples).to(torch.float64).T).mean(axis=1)
fpr_pro, tpr_pro, threshold_pro = metrics.roc_curve(y_test, prb_pro)
roc_auc_pro = metrics.auc(fpr_pro, tpr_pro)
print('PRO',np.round(np.interp(np.asarray([0.01,0.02,0.05,0.1,0.2]), fpr_pro,tpr_pro),4))


fig_width = 8
size_labels = 8
size_titles = 1
fig, ax = plt.subplots(1,1,dpi=800,figsize=(fig_width,((5**.5 - 1) / 2)*fig_width))
ax.plot(roc99[0][0], roc99[0][1],alpha=0.7,label=r'VGM-PVI $(\alpha=0.99)$',color='tab:red',linestyle='-.')
ax.plot(roc05[0][0], roc05[0][1],alpha=0.7,label=r'VGM-PVI $(\alpha=0.05)$',color='tab:orange',linestyle='--')
ax.plot(roc99gm[0][0], roc99gm[0][1],alpha=0.7,label=r'GM-PVI $(\alpha=0.99)$',color='tab:green',linestyle='-.')
ax.plot(roc05gm[0][0], roc05gm[0][1],alpha=0.7,label=r'GM-PVI $(\alpha=0.05)$',color='tab:purple',linestyle='--')
ax.plot(roc0g[0][0], roc0g[0][1],alpha=0.7,label=r'G-PVI $(\beta=0)$',color='tab:cyan',linestyle=':')
ax.plot(fpr_pro, tpr_pro,alpha=0.7,label=r'PRO',color='tab:olive',linestyle=':')
ax.plot(fpr_posterior, tpr_posterior,alpha=0.7,label='posterior predictive',color='tab:blue',linestyle='-')
ax.plot([0,1],[0,1],color='gray',alpha=0.3)
ax.set_xlim([0, 1])
ax.set_ylim([0, 1])
ax.legend(fontsize='small')
ax.tick_params(axis='both', which='major', labelsize=size_labels)
ax.grid(alpha=0.3)
ax.set_ylabel('True Positive Rate')
ax.set_xlabel('False Positive Rate')
ax.set_aspect('equal', adjustable='box')
fig.tight_layout()
plt.show()

mean = x_train.mean(axis=0)

fig_width = 8
fig, axs = plt.subplots(2,5,dpi=800,figsize=(2*fig_width,2*((5**.5 - 1) / 2)*fig_width))
for j in range(10):
    eval_points = mean * torch.ones((250,len(mean)))
    eval_points[:,j] = torch.linspace(x_train[:,j].quantile(q=0.025),x_train[:,j].quantile(q=0.975),len(eval_points))
    sample = vgm_pvi99.sample_gmm(eval_points,n_samples=100000)#
    
    ax = axs.flatten()[j]
    ax.plot(eval_points[:,j],sample.mean(axis=1)[:,:-1],label=df.columns[:-1],alpha=0.8)
    for jj in range(10):
        ax.fill_between(eval_points[:,j],sample[:,:,jj].quantile(axis=1,q=0.025),sample[:,:,jj].quantile(axis=1,q=0.975),alpha=0.2,color='C'+str(jj))
    if j == 0:
        ax.legend(fontsize='small',ncols=2)
    ax.grid(alpha=0.1,linestyle='--')
    ax.set_xlabel(df.columns[j],color='C'+str(j))
    ax.set_ylabel('VGM-PVI mean')
    ax.text(-0.05, 1.05,['A)','B)','C)','D)','E)','F)','G)','H)','I)','J)'][j], transform=ax.transAxes, weight='bold')
fig.tight_layout()
plt.show()
