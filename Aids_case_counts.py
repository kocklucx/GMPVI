import torch
import numpy as np
import matplotlib.pyplot as plt
import pymc as pm
from vgm_pvi import VGM_PVI
from copy import deepcopy
import pyprop as pro
import jax
import jax.numpy as jnp

def train_pvi(beta,varying_weights=True):
    # learns VGM_PVI for a given penalty parameter beta
    pvi = VGM_PVI(p=len(x[0]),beta=beta,k_init=10,model='Poisson',prior='Gaussian',additional_parameters={'tau2': 5.0},varying_weights=varying_weights)
    pvi.train(y=y,x=x)
    p = pvi.predictive_p(x,y,5000)
    print(beta, p)
    return pvi, p

def optimal_beta(y,x,alpha_level,varying_weights=True):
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
    return pvi_low

# load data and specify design matrix
y = torch.tensor([2,6,10,8,12,9,28,28,35,32,46,47,50,61,99,95,150,143,197,159,204,168,196,194,210,180,277,181,327,276,365]).unsqueeze(1)#,300,356,304,307,386,331,358,415,374,412,358,416,414,496
n = len(y)
t = torch.linspace(0,1,n)
t2 = t.pow(2)
intercept = torch.ones(n)
q1 = torch.zeros(n)
q1[::4]=1
q2 = torch.zeros(n)
q2[1::4]=1
q3 = torch.zeros(n)
q3[2::4]=1
x = torch.stack([intercept,t,t2,q1,q2,q3]).T#

x = x.to(torch.float64)
y = y.to(torch.float64)


# sample from conventional posterior
x_np = np.asarray(x)
y_np = np.asarray(y).flatten()
with pm.Model() as poisson_model:
    theta = pm.Normal('theta', mu=0, sigma=np.sqrt(5), shape=x.shape[1])
    linear_predictor = pm.math.dot(x_np,theta)
    likelihood = pm.Poisson('likelihood', mu=pm.math.exp(linear_predictor), observed=y_np)
    trace = pm.sample(5000, tune=1000, cores=1, chains=1)#chains=4
posterior_samples = np.concatenate(trace.posterior["theta"].values,axis=0)

# Train VGM-PVI
pvi99 = optimal_beta(y,x,0.99)
pvi05 = optimal_beta(y,x,0.05)


# generate figure for main paper
pos = t
x_plot = x.to(torch.float64)
upper_posterior, lower_posterior, mean_posterior = [],[],[]
for i in range(len(x_plot)):
    x_theta = x_plot[i]@posterior_samples.T
    sample = torch.distributions.Poisson(x_theta.exp()).sample().numpy()
    lower_posterior.append(np.quantile(sample,q=0.025))
    upper_posterior.append(np.quantile(sample,q=0.975))
    mean_posterior.append(np.mean(sample))
sample_pred_pvi99 = pvi99.sample_predictive(x_plot,50000)
upper99, lower99, mean99 = torch.quantile(sample_pred_pvi99,q=0.975,dim=1),torch.quantile(sample_pred_pvi99,q=0.025,dim=1),sample_pred_pvi99.mean(dim=1)
sample_pred_pvi05 = pvi05.sample_predictive(x_plot,50000)
upper05, lower05, mean05 = torch.quantile(sample_pred_pvi05,q=0.975,dim=1),torch.quantile(sample_pred_pvi05,q=0.025,dim=1),sample_pred_pvi05.mean(dim=1)
x_plot_trend = x_plot.clone()
x_plot_trend[:,[3,4,5]] = 1/3
sample_pred_pvi99_trend = pvi99.sample_predictive(x_plot_trend,50000)
upper_trend99, lower_trend99, mean_trend99 = torch.quantile(sample_pred_pvi99_trend,q=0.975,dim=1),torch.quantile(sample_pred_pvi99_trend,q=0.025,dim=1),sample_pred_pvi99_trend.mean(dim=1)
sample_pred_pvi05_trend = pvi05.sample_predictive(x_plot_trend,50000)
upper_trend05, lower_trend05, mean_trend05 = torch.quantile(sample_pred_pvi05_trend,q=0.975,dim=1),torch.quantile(sample_pred_pvi05_trend,q=0.025,dim=1),sample_pred_pvi05_trend.mean(dim=1)
upper_posterior_trend, lower_posterior_trend, mean_posterior_trend = [],[],[]
for i in range(len(x_plot_trend)):
    x_theta = x_plot_trend[i]@posterior_samples.T
    sample = torch.distributions.Poisson(x_theta.exp()).sample().numpy()
    lower_posterior_trend.append(np.quantile(sample,q=0.025))
    upper_posterior_trend.append(np.quantile(sample,q=0.975))
    mean_posterior_trend.append(np.mean(sample))

color_posterior = "tab:blue"
color_pvi99 = "tab:red"
color_pvi05 = 'tab:orange'
fig_width = 8
size_labels = 8
size_titles = 10
fig, axs = plt.subplots(2,dpi=800,sharex=True,figsize=(fig_width,((5**.5 - 1) / 2)*fig_width))

axs[0].plot(pos,mean99,color=color_pvi99,label=r'VGM-PVI $(\alpha=0.99)$',alpha=0.8,linestyle='-.')
axs[0].fill_between(pos,lower99,upper99,color=color_pvi99,alpha=0.1)
axs[0].plot(pos,lower99,color=color_pvi99,linestyle=':',alpha=0.8)
axs[0].plot(pos,upper99,color=color_pvi99,linestyle=':',alpha=0.8)

axs[0].plot(pos,mean05,color=color_pvi05,label=r'VGM-PVI $(\alpha=0.05)$',alpha=0.8,linestyle='--')
axs[0].fill_between(pos,lower05,upper05,color=color_pvi05,alpha=0.1)
axs[0].plot(pos,lower05,color=color_pvi05,linestyle=':',alpha=0.8)
axs[0].plot(pos,upper05,color=color_pvi05,linestyle=':',alpha=0.8)


axs[0].plot(pos,mean_posterior,color=color_posterior,label='posterior predictive',alpha=0.8,linestyle='-')
axs[0].fill_between(pos,lower_posterior,upper_posterior,color=color_posterior,alpha=0.1)
axs[0].plot(pos,lower_posterior,color=color_posterior,alpha=0.8,linestyle=':')
axs[0].plot(pos,upper_posterior,color=color_posterior,alpha=0.8,linestyle=':')

axs[0].set_xticks(t[::4])
axs[0].set_xticklabels(['1983','1984','1985','1986','1987','1988','1989','1990'])
axs[0].grid(alpha=0.3)
axs[0].scatter(pos,y,s=4,alpha=1,color='black',label='data')
axs[0].legend(fontsize='small')
axs[0].set_ylabel('number of cases')
axs[0].text(-0.05, 1.05,'A)', transform=axs[0].transAxes, weight='bold')

axs[1].plot(pos,mean_trend99,color=color_pvi99,label=r'VGM-PVI $(\alpha=0.99)$',alpha=0.8,linestyle='-.')
axs[1].fill_between(pos,lower_trend99,upper_trend99,color=color_pvi99,alpha=0.1)
axs[1].plot(pos,lower_trend99,color=color_pvi99,linestyle=':',alpha=0.8)
axs[1].plot(pos,upper_trend99,color=color_pvi99,linestyle=':',alpha=0.8)

axs[1].plot(pos,mean_trend05,color=color_pvi05,label=r'VGM-PVI $(\alpha=0.05)$',alpha=0.8,linestyle='--')
axs[1].fill_between(pos,lower_trend05,upper_trend05,color=color_pvi05,alpha=0.1)
axs[1].plot(pos,lower_trend05,color=color_pvi05,linestyle=':',alpha=0.8)
axs[1].plot(pos,upper_trend05,color=color_pvi05,linestyle=':',alpha=0.8)

axs[1].plot(pos,mean_posterior_trend,color=color_posterior,label='posterior predictive',alpha=0.8,linestyle='-')
axs[1].fill_between(pos,lower_posterior_trend,upper_posterior_trend,color=color_posterior,alpha=0.1)
axs[1].plot(pos,lower_posterior_trend,color=color_posterior,alpha=0.8,linestyle=':')
axs[1].plot(pos,upper_posterior_trend,color=color_posterior,alpha=0.8,linestyle=':')

axs[1].grid(alpha=0.3)
axs[1].set_ylabel('number of cases')
axs[1].text(-0.05, 1.05,'B)', transform=axs[1].transAxes, weight='bold')
plt.show()

########################################################
# train benchmarks and generate figures for supplement #
########################################################

# other benchmarks
gm_pvi99 = optimal_beta(y,x,alpha_level=0.99,varying_weights=False)
gm_pvi05 = optimal_beta(y,x,alpha_level=0.05,varying_weights=False)
g_pvi = VGM_PVI(p=len(x[0]),beta=0.0,k_init=1,model='Poisson',prior='Gaussian',additional_parameters={'tau2':5.0},diagonal_covariances=True,varying_weights=False)
g_pvi.train(y=y,x=x)

# PRO
num_particles = 2 ** 7
flow_num_steps = 100_000
x_np = np.asarray(x)
y_np = np.asarray(y).flatten()

family = pro.PoissonRegLog(
    X=jnp.asarray(x_np),
    y=jnp.asarray(y_np),
    lambda_n=1/np.sqrt(len(y)),
    mu_0=0.0,
    sigma_0=np.sqrt(5.0)
    )

rng = np.random.default_rng(42)
init_particles = jnp.asarray(
    posterior_samples.mean(axis=0)
    + rng.normal(
        scale=0.1,
        size=(num_particles, 6)
    )
)

flow = pro.WassersteinFlowExactLog(family=family)
flow.sample(
    num_particles=num_particles, 
    num_steps=flow_num_steps, 
    init_particles=init_particles,dt=1e-6
)
flow.plot_samples()
flow.plot_posterior_histograms()

flow_traj = np.asarray(flow.trajectory)
pro_samples = flow_traj.reshape(-1, family.dim)[-5_000:,]

pro_pred = torch.distributions.Poisson(torch.einsum('ip,imp->im', x_plot, torch.tensor(pro_samples).unsqueeze(0).to(torch.float64)).exp()).sample()

# plot
sample_postpred = torch.distributions.Poisson(torch.einsum('ip,imp->im', x_plot, torch.tensor(posterior_samples).unsqueeze(0).to(torch.float64)).exp()).sample()
sample_pred_gm_a05 = gm_pvi05.sample_predictive(x_plot,50000)
sample_pred_gm_a99 = gm_pvi99.sample_predictive(x_plot,50000)
sample_pred_g_pvi = g_pvi.sample_predictive(x_plot,50000)

def plot_results2(ax,sample,label):
    color='black'
    ax.plot(pos,sample.mean(axis=1),color=color,label=label,alpha=0.9)
    ax.fill_between(pos,np.quantile(sample,q=0.025,axis=1),np.quantile(sample,q=0.975,axis=1),color=color,alpha=0.2,linewidth=0)
    ax.set_title(label)

fig_width = 8
size_labels = 8
size_titles = 10

fig, axs = plt.subplots(4,2,dpi=800,figsize=(1.5*fig_width,2*((5**.5 - 1) / 2)*fig_width),sharex=True,sharey=False)
plot_results2(axs[1,0],sample_pred_pvi05,r'VGM-PVI $(\alpha=0.05)$')
plot_results2(axs[0,1],sample_pred_pvi99,r'VGM-PVI $(\alpha=0.99)$')
plot_results2(axs[1,1],sample_pred_gm_a05,r'GM-PVI $(\alpha=0.05)$')
plot_results2(axs[2,0],sample_pred_gm_a99,r'GM-PVI $(\alpha=0.99)$')
plot_results2(axs[2,1],pro_pred,r'PRO')
plot_results2(axs[3,0],sample_pred_g_pvi,r'G-PVI $(\beta=0)$')
plot_results2(axs[0,0],sample_postpred,r'posterior predictive')
for j in range(7):
    ax = axs.flatten()[j]
    ax.set_xticks(t[::4])
    ax.set_xticklabels(['1983','1984','1985','1986','1987','1988','1989','1990'])
    ax.grid(alpha=0.3)
    ax.scatter(pos,y,s=4,alpha=1,color='black',label='data')
    ax.set_ylabel('number of cases')
    ax.grid(alpha=0.1,linestyle='--')
    ax.text(-0.05, 1.05,['A)','B)','C)','D)','E)','F)','G)'][j], transform=ax.transAxes, weight='bold')
    ax.tick_params(labelbottom=True)
    ax.tick_params(labelleft=True)
   # ax.set_ylim((0,450))
fig.delaxes(axs[3,1])
fig.tight_layout()    
plt.show()
