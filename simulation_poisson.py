import torch
import numpy as np
import matplotlib.pyplot as plt
from vgm_pvi import VGM_PVI
import copy
import pymc as pm
import pickle
import pyprop as pro
import jax
import jax.numpy as jnp

def train_pvi(beta,varying_weights=True):
    pvi = VGM_PVI(p=len(x[0]),k_init=10,beta=beta,model='Poisson',prior='Gaussian',additional_parameters={'tau2': tau2},varying_weights=varying_weights)
    pvi.train(y,x)
    p = pvi.predictive_p(x,y,5000)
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
            beta_high,pvi_high = copy.deepcopy(beta_new),copy.deepcopy(pvi_new)
        else:
            beta_low, pvi_low = copy.deepcopy(beta_new),copy.deepcopy(pvi_new)
        if beta_high-beta_low < 0.01:
            break
        print(beta_low,beta_high)
    return pvi_low
        
# train all benchmarks
for degree_of_misspecification in [0,0.2,0.5,1]:
    n = 1000 # number of observations
    tau2 = 100 # pior variance
    covariable = 4*torch.rand((n,1),dtype=torch.float64)-2
    
    predictor = 1+degree_of_misspecification*(2*covariable-2).abs()+covariable#(1+degree_of_misspecification*covariable**2/2+(1-degree_of_misspecification)*covariable)
    y = torch.distributions.Poisson(predictor.exp()).sample()
    
    # set up base model
    x = torch.cat([torch.ones((n,1)),covariable],axis=1) # design matrix
    
    x_np = np.asarray(x)
    y_np = np.asarray(y).flatten()
    with pm.Model() as poisson_model:
        theta = pm.Normal('theta', mu=0, sigma=np.sqrt(100), shape=x.shape[1])
        linear_predictor = pm.math.dot(x_np,theta)
        likelihood = pm.Poisson('likelihood', mu=pm.math.exp(linear_predictor), observed=y_np)
        trace = pm.sample(5000, tune=1000, cores=1, chains=4)
    posterior_samples = np.concatenate(trace.posterior["theta"].values,axis=0)
    
    # train VGM-PVI
    vgm_pvi_a05 = optimal_beta(alpha_level=.05,varying_weights=True)
    gm_pvi_a05 = optimal_beta(alpha_level=.05,varying_weights=False)
    vgm_pvi_a99= optimal_beta(alpha_level=.99,varying_weights=True)
    gm_pvi_a99 = optimal_beta(alpha_level=.99,varying_weights=False)
    g_pvi = VGM_PVI(p=len(x[0]),beta=0.0,k_init=1,model='Poisson',prior='Gaussian',additional_parameters={'tau2':tau2},diagonal_covariances=True,varying_weights=False)
    g_pvi.train(y=y,x=x)
    
    pos = torch.linspace(-2,2,500,dtype=torch.float64)
    x_plot = torch.vstack([torch.ones(500),pos]).T
    
    sample_pred_vgm_a05 = vgm_pvi_a05.sample_predictive(x=x_plot,n_samples=100000)
    sample_pred_vgm_a99 = vgm_pvi_a99.sample_predictive(x=x_plot,n_samples=100000)
    sample_pred_gm_a05 = gm_pvi_a05.sample_predictive(x=x_plot,n_samples=100000)
    sample_pred_gm_a99 = gm_pvi_a99.sample_predictive(x=x_plot,n_samples=100000)
    sample_pred_g_pvi = g_pvi.sample_predictive(x=x_plot,n_samples=100000)
    sample_postpred = torch.distributions.Poisson(torch.einsum('ip,imp->im', x_plot, torch.tensor(posterior_samples).unsqueeze(0)).exp()).sample()
    
    family = pro.PoissonRegLog(
        X=jnp.asarray(x_np),
        y=jnp.asarray(y_np),
        lambda_n=1/np.sqrt(len(y)),
        mu_0=0.0,
        sigma_0=np.sqrt(100)
        )
    
    # sample from the WGF
    num_particles = 2 ** 7
    flow_num_steps = 10_000
    
    rng = np.random.default_rng(42)
    init_particles = jnp.asarray(
        posterior_samples.mean(axis=0)
        + rng.normal(
            scale=0.5,
            size=(num_particles, 2)
        )
    )
    
    flow = pro.WassersteinFlowExactLog(family=family)
    flow.sample(
        num_particles=num_particles, 
        num_steps=flow_num_steps, 
        init_particles=init_particles,
    )
    flow.plot_samples()
    flow.plot_posterior_histograms()

    flow_traj = np.asarray(flow.trajectory)
    pro_samples = flow_traj.reshape(-1, family.dim)[-5_000:,]
    
    pro_pred = torch.distributions.Poisson(torch.einsum('ip,imp->im', x_plot, torch.tensor(pro_samples).unsqueeze(0).to(torch.float64)).exp()).sample()
    

    results = {'y': y, 'x': x, 'degree_of_misspecification': degree_of_misspecification, 'covariable':covariable, 'predictor': predictor,
               'vgm_pvi_a05': vgm_pvi_a05,'gm_pvi_a05': gm_pvi_a05, 'vgm_pvi_a99': vgm_pvi_a99, 'gm_pvi_a99': gm_pvi_a99,'g_pvi': g_pvi,
               'sample_pred_vgm_a05': sample_pred_vgm_a05, 'sample_pred_vgm_a99': sample_pred_vgm_a99, 'sample_pred_gm_a05': sample_pred_gm_a05,
               'sample_pred_gm_a99': sample_pred_gm_a99, 'sample_postpred': sample_postpred, 'pro_pred': pro_pred, 'sample_pred_g_pvi': sample_pred_g_pvi, 
               }
    pickle.dump(results,open('results/poisson_sim_'+str(round(10*degree_of_misspecification))+'.p','wb'))
    
# figures

def plot_results1(ax,sample,color,label,linestyle):
    ax.plot(pos,sample.mean(axis=1),color=color,label=label,linestyle=linestyle,alpha=0.9)

fig_width = 8
size_labels = 8
size_titles = 10
fig, axs = plt.subplots(2,2,dpi=800,figsize=(fig_width,((5**.5 - 1) / 2)*fig_width))
for j in range(4):
    ax = axs.flatten()[j]
    
    degree_of_misspecification = [0,0.2,0.5,1][j]
    
    results = pickle.load(open('results/poisson_sim_'+str(round(10*degree_of_misspecification))+'.p','rb')) 
    covariable = results['covariable']
    y = results['y']
    predictor = results['predictor']
    sample_pred_vgm_a05 = results['sample_pred_vgm_a05']
    sample_pred_vgm_a99 = results['sample_pred_vgm_a99']
    sample_pred_gm_a05 = results['sample_pred_gm_a05']
    sample_pred_gm_a99 = results['sample_pred_gm_a99']
    sample_postpred = results['sample_postpred']
    sample_pred_g_pvi = results['sample_pred_g_pvi']
    pro_pred = results['pro_pred']
    
    ax.scatter(covariable,y,s=3,color='black',label='data',alpha=0.2)
    
    sort = torch.argsort(covariable.flatten())
    ax.plot(covariable.flatten()[sort],predictor.flatten()[sort].exp(),color='gray',label='DGP')
    
    plot_results1(ax,sample_postpred,'tab:blue',r'posterior predictive','-')
    plot_results1(ax,sample_pred_vgm_a05,'tab:orange',r'VGM-PVI $(\alpha=0.05)$','--')
    plot_results1(ax,sample_pred_vgm_a99,'tab:red',r'VGM-PVI $(\alpha=0.99)$','-.')
    plot_results1(ax,sample_pred_gm_a05,'tab:purple',r'GM-PVI $(\alpha=0.05)$','--')
    plot_results1(ax,sample_pred_gm_a99,'tab:green',r'GM-PVI $(\alpha=0.99)$','-.')
    plot_results1(ax,pro_pred,'tab:olive',r'PRO',':')
    plot_results1(ax,sample_pred_g_pvi,'tab:cyan',r'G-PVI $(\beta=0)$',':')
    
    
    ax.set_title(r'$\gamma='+str(degree_of_misspecification)+'$')
    if j==0:
        ax.legend(fontsize="x-small")
    ax.grid(alpha=0.1,linestyle='--')
    ax.text(-0.05, 1.05,['A)','B)','C)','D)'][j], transform=ax.transAxes, weight='bold')
fig.tight_layout()    
plt.show()


def plot_results2(ax,sample,label):
    color='black'
    ax.plot(pos,sample.mean(axis=1),color=color,label=label,alpha=0.9)
    ax.fill_between(pos,np.quantile(sample,q=0.025,axis=1),np.quantile(sample,q=0.975,axis=1),color=color,alpha=0.2,linewidth=0)
    ax.set_title(label)

for degree_of_misspecification in [0,0.2,0.5,1]:
    results = pickle.load(open('results/poisson_sim_'+str(round(10*degree_of_misspecification))+'.p','rb')) 
    fig_width = 8
    size_labels = 8
    size_titles = 10
    
    predictor = results['predictor']
    sample_pred_vgm_a05 = results['sample_pred_vgm_a05']
    sample_pred_vgm_a99 = results['sample_pred_vgm_a99']
    sample_pred_gm_a05 = results['sample_pred_gm_a05']
    sample_pred_gm_a99 = results['sample_pred_gm_a99']
    sample_postpred = results['sample_postpred']
    pro_pred = results['pro_pred']
    sample_pred_g_pvi = results['sample_pred_g_pvi']
    
    fig, axs = plt.subplots(4,2,dpi=800,figsize=(1.5*fig_width,2*((5**.5 - 1) / 2)*fig_width))
    
    plot_results2(axs[1,0],sample_pred_vgm_a05,r'VGM-PVI $(\alpha=0.05)$')
    plot_results2(axs[0,1],sample_pred_vgm_a99,r'VGM-PVI $(\alpha=0.99)$')
    plot_results2(axs[2,0],sample_pred_gm_a05,r'GM-PVI $(\alpha=0.05)$')
    plot_results2(axs[1,1],sample_pred_gm_a99,r'GM-PVI $(\alpha=0.99)$')
    plot_results2(axs[2,1],pro_pred,r'PRO')
    plot_results2(axs[3,0],sample_pred_g_pvi,r'G-PVI $(\beta=0)$')
    plot_results2(axs[0,0],sample_postpred,r'posterior predictive')
        
    for j in range(7):
        ax = axs.flatten()[j]
        covariable = results['covariable']
        y = results['y']
        ax.scatter(covariable,y,s=3,color='black',label='data',alpha=0.4)
        
        sort = torch.argsort(covariable.flatten())
        ax.plot(covariable.flatten()[sort],predictor.flatten()[sort].exp(),color='gray',label='DGP')

        ax.grid(alpha=0.1,linestyle='--')
        ax.text(-0.05, 1.05,['A)','B)','C)','D)','E)','F)','G)'][j], transform=ax.transAxes, weight='bold')
    fig.delaxes(axs[3,1])
    fig.tight_layout()    
    plt.show()
    
def sample_gmm(w, mu, sigma, n):
    idx = torch.multinomial(w, n, replacement=True)
    dist = torch.distributions.MultivariateNormal(
        loc=mu[idx],
        covariance_matrix=sigma[idx]
    )
    return dist.sample()

fig_width = 8
fig, axs = plt.subplots(4,3,dpi=800,figsize=(1.5*fig_width,2*((5**.5 - 1) / 2)*fig_width),sharex='row',sharey='row')
for j in range(4):
    degree_of_misspecification = [0,0.2,0.5,1.0][j]

    results = pickle.load(open('results/poisson_sim_'+str(round(10*degree_of_misspecification))+'.p','rb'))
    x, y = results['x'], results['y']
    x_np = x.numpy()
    y_np = y.numpy().flatten()

    pos = torch.linspace(-2,2,500,dtype=torch.float64)
    x_plot = torch.vstack([torch.ones(500),pos]).T

    with pm.Model() as poisson_model:
        theta = pm.Normal('theta', mu=0, sigma=np.sqrt(100), shape=x.shape[1])
        linear_predictor = pm.math.dot(x_np,theta)
        likelihood = pm.Poisson('likelihood', mu=pm.math.exp(linear_predictor), observed=y_np)
        trace = pm.sample(2000, tune=1000, cores=4, chains=1)
    posterior_samples = np.concatenate(trace.posterior["theta"].values,axis=0)


    pvi99 = results['vgm_pvi_a99']
    pvi05 = results['vgm_pvi_a05']
    pvi99.gmm_parameters(results['x'],return_parameters=False)
    pvi05.gmm_parameters(results['x'],return_parameters=False)

    sample99 = sample_gmm(pvi99.w_bar, pvi99.mu, pvi99.sigma, n=len(posterior_samples))
    sample05 = sample_gmm(pvi05.w_bar, pvi05.mu, pvi05.sigma, n=len(posterior_samples))
    
    axs[j,0].scatter(posterior_samples[:,0],posterior_samples[:,1],s=3,alpha=0.3,color='gray')
    axs[j,1].scatter(sample99[:,0],sample99[:,1],s=3,alpha=0.3,color='gray')
    axs[j,2].scatter(sample05[:,0],sample05[:,1],s=3,alpha=0.3,color='gray')
    
axs[0,0].set_title('Posterior')
axs[0,1].set_title(r'$VGM-PVI (\alpha=0.99)$')
axs[0,2].set_title(r'$VGM-PVI (\alpha=0.05)$')
for ax in axs.flatten():
    ax.grid(alpha=0.1,linestyle='--')
    ax.set_xlabel('intercept')
    ax.set_ylabel('slope')
plt.tight_layout()
plt.show()