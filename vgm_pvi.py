import torch
import numpy as np
import math

class VGM_PVI:
    """
    Inputs:
        - p: dimension of the linear predictor / dimension of the parameter vector theta
        - k_init: initial number of mixture components
        - beta: penalty parameter beta
        - model: name of the underlying base model:
                - 'Gaussian': for a Gaussian regression model with fixed variance
                - 'Gaussian_var': for a Gaussian regression model with unknown variance, the last entry in theta corresponds to the variance in this model
                - 'Poisson': a Poisson GLM with log-link
                - 'Bernoulli': logistic regression
        - prior: prior for theta:
                - 'Gaussian': joint Gaussian prior  N(0, τ^2 I). tau needs to be specified in the dictionary additional_parameters
                -  'multGaussian': a multivariate Gaussian prior N(0,Omega). Omega needs to be specified in the dictionary additional_parameters.
        - diagonal_covariance: True if the mixture covariance matrices are restricted to be diagonal (default: False)
        - additional_parameters: Dictionary of additional hyperparameters for the prior and/or likelihood model
    """
    def __init__(self,p,k_init,beta,model,prior,additional_parameters=None,diagonal_covariances=False,varying_weights=True):
        super().__init__()
        self.p = p
        self.k = k_init
        self.model = model
        self.dtype=torch.float64
        self.beta = beta
        self.varying_weights = varying_weights
        
        if self.varying_weights:
            self.eta = torch.cat([torch.zeros(1,self.p,dtype=self.dtype),torch.randn((self.k-1,self.p),dtype=self.dtype)])
        else:
            self.eta = torch.cat([torch.zeros(1,1,dtype=self.dtype),torch.randn((self.k-1,1),dtype=self.dtype)])
        
        if model=='Gaussian_var':
            self.p += 1
        self.mu = torch.randn((self.k,self.p),dtype=self.dtype)
        #self.l_ast = 0.1*torch.randn((self.k,self.p,self.p),dtype=self.dtype)
        #self.l_ast[:,torch.triu_indices(row=self.p, col=self.p, offset=1)[0],torch.triu_indices(row=self.p, col=self.p, offset=1)[1]] = 0
        self.l_ast = torch.zeros((self.k,self.p,self.p),dtype=self.dtype)
        self.l_ast[:,torch.arange(self.p),torch.arange(self.p)]=-3
        
        self.prior = prior
        if prior=='Gaussian':
            self.tau2 = torch.tensor(additional_parameters['tau2'],dtype=self.dtype)
        if prior=='multGaussian':
            self.omega_inv = torch.linalg.inv(additional_parameters['Omega']).to(dtype=self.dtype)
        if model=='Gaussian':
            self.gaussian_variance = torch.tensor(additional_parameters['sigma2'],dtype=self.dtype)
        quadrature_nodes, quadrature_weights = np.polynomial.hermite.hermgauss(20) 
        self.quadrature_nodes = torch.tensor(quadrature_nodes, dtype=self.dtype)*torch.tensor(2).sqrt()
        self.quadrature_weights = torch.tensor(quadrature_weights, dtype=self.dtype)/torch.tensor(torch.pi).sqrt()
        
        self.diagonal_covariances = diagonal_covariances
        if diagonal_covariances==True:
            self.l_ast[:,torch.tril_indices(row=self.p, col=self.p, offset=-1)[0],torch.tril_indices(row=self.p, col=self.p, offset=-1)[1]] = 0
            
    def gmm_parameters(self,x,return_parameters=True):
        x = x.to(dtype=self.dtype)
        if self.varying_weights:
            w = x@self.eta.T
        else:
            w = self.eta[:,0].unsqueeze(0).expand(len(x), -1)
        w = (w-torch.logsumexp(w, 1).unsqueeze(1)).exp()
        L = torch.zeros((self.k, self.p, self.p),dtype=self.dtype)
        idx = torch.arange(self.p)
        L[:, idx, idx] = torch.exp(self.l_ast[:,idx,idx])
        tril_indices = torch.tril_indices(row=self.p, col=self.p, offset=-1)
        L[:, tril_indices[0], tril_indices[1]] = self.l_ast[:,tril_indices[0], tril_indices[1]]
        sigma = torch.matmul(L, L.transpose(-1, -2))+1e-5*torch.eye(self.p)
        self.w = w
        self.sigma = sigma
        self.w_bar = self.w.mean(axis=0)
        if return_parameters:
            return w,self.mu,sigma
    
    def entropy_gmm(self):
        """
        Lower bound for the entropy of a GMM
        """
        entropy = 0
        for i in range(self.k):
            inner = 0
            for j in range(self.k):
                zij = torch.distributions.MultivariateNormal(self.mu[j],self.sigma[i]+self.sigma[j]).log_prob(self.mu[i]).exp()
                inner += self.w_bar[j]*zij
            entropy += self.w_bar[i] * inner.log()
        return -entropy  
    
    def predictive_score(self,y,x):
        x = x.to(dtype=self.dtype)
        y = y.to(dtype=self.dtype)
        if self.model == 'Gaussian':
            s = 0
            for comp in range(self.k):
                s+=self.w[:,comp]*torch.distributions.Normal(x@self.mu[comp],((x*(x@self.sigma[comp])).sum(axis=1)+self.gaussian_variance).sqrt()).log_prob(y.flatten()).exp()
            return s.clip(1e-5,None).log().sum()
        
        if self.model=='Gaussian_var':
            s = 0
            for comp in range(self.k):
                mu_beta = self.mu[comp][:self.p-1]
                mu_tau = self.mu[comp][-1]
                sigma_betabeta = self.sigma[comp][:-1,:-1]
                sigma_taubeta = self.sigma[comp][-1,:-1]
                sigma_tautau = self.sigma[comp][-1,-1]
                mean = x@(mu_beta+sigma_taubeta/sigma_tautau.sqrt()*self.quadrature_nodes.unsqueeze(1)).T
                cov = ((x*(x@sigma_betabeta)).sum(axis=1)+(mu_tau+sigma_tautau.sqrt()*self.quadrature_nodes.unsqueeze(1)).exp()).T
                s+=self.w_bar[comp]*(self.quadrature_weights*torch.distributions.Normal(mean,cov).log_prob(y).exp()).sum(axis=1)
            return s.clip(1e-5,None).log().sum()
        
        if self.model == 'Poisson':
            s=0
            for comp in range(self.k):
                x_theta = (x@self.mu[comp]).unsqueeze(0)+self.quadrature_nodes.unsqueeze(1)*(x*(x@self.sigma[comp])).sum(axis=1).sqrt().unsqueeze(0)
                inner = self.quadrature_weights.unsqueeze(1)*torch.distributions.Poisson(x_theta.exp()).log_prob(y.flatten()).exp()
                s += self.w[:,comp]*inner.sum(axis=0).clamp_min(1e-300)
            return s.log().sum()
        
        if self.model == 'Bernoulli':
            s=0
            for comp in range(self.k):
                x_theta = (x@self.mu[comp]).unsqueeze(0)+self.quadrature_nodes.unsqueeze(1)*(x*(x@self.sigma[comp])).sum(axis=1).sqrt().unsqueeze(0)
                inner = self.quadrature_weights.unsqueeze(1)*torch.distributions.Bernoulli(logits=x_theta).log_prob(y.flatten()).exp()
                s += self.w[:,comp]*inner.sum(axis=0).clamp_min(1e-300)
            return s.log().sum()

    def expected_log_prior(self):
        if self.prior == 'Gaussian':
            l = 0
            for comp in range(self.k):
                l+=self.w_bar[comp]*(-.5*self.p*torch.log(2*torch.pi*self.tau2)-1/(2*self.tau2)*(torch.diag(self.sigma[comp]).sum()+self.mu[comp].pow(2).sum()))
            return l
        if self.prior == 'multGaussian':
            l = 0
            for comp in range(self.k):
                l+=self.w_bar[comp]*(-.5*self.p*torch.log(2*torch.tensor(torch.pi))+1/2*torch.linalg.det(self.omega_inv).log()-1/2*self.mu[comp].T@self.omega_inv@self.mu[comp]-.5*torch.trace(self.omega_inv@self.sigma[comp]))
            return l
        if self.prior=='Laplace':
            l = 0
            for comp in range(self.k):
                variance = torch.diag(self.sigma[comp])
                mean = self.mu[comp]
                l+=(variance*torch.sqrt(torch.tensor(2/torch.pi))*(-mean.pow(2)/(2*variance)).exp()+mean.abs()*(2*torch.distributions.Normal(0,1).cdf(mean.abs()/variance.sqrt())-1)).sum()
            return l
        
    def expected_log_likelihood(self,y,x):
        x = x.to(dtype=self.dtype)
        y = y.to(dtype=self.dtype)
        if self.model == 'Gaussian':
            n = len(y)
            l = 0
            for comp in range(self.k):
               l+=self.w_bar[comp]*(-.5*n*torch.log(2*torch.pi*self.gaussian_variance)-1/(2*self.gaussian_variance)*((y.flatten()-x@self.mu[comp]).pow(2)+(x*(x@self.sigma[comp])).sum(axis=1)).sum())
            return l
        if self.model=='Gaussian_var':
            n = len(y)
            l = 0
            for comp in range(self.k):
                mu_beta = self.mu[comp][:self.p-1]
                mu_tau = self.mu[comp][-1]
                sigma_betabeta = self.sigma[comp][:-1,:-1]
                sigma_taubeta = self.sigma[comp][-1,:-1]
                sigma_tautau = self.sigma[comp][-1,-1]
                
                l+=self.w_bar[comp]*(-.5*n*math.log(2*math.pi)-n/2*mu_tau-1/2*(-mu_tau+0.5*sigma_tautau).exp()*((y.flatten()-x@(mu_beta-sigma_taubeta)).pow(2)+(x*(x@sigma_betabeta)).sum(axis=1)).sum())              
            return l
        
        if self.model == 'Poisson':
            l = 0
            for comp in range(self.k):
               l+=self.w_bar[comp]*(y*x@self.mu[comp]-(x@self.mu[comp]+.5*(x*(x@self.sigma[comp])).sum(axis=1)).exp()-torch.lgamma(y.flatten()+1)).sum()
            return l
        if self.model == 'Bernoulli':
            l = 0
            for comp in range(self.k):
                x_theta = x@self.mu[comp]+self.quadrature_nodes.unsqueeze(1)*(x*(x@self.sigma[comp])).sum(axis=1).sqrt().unsqueeze(0)
                l+= self.w_bar[comp]*(self.quadrature_weights.unsqueeze(1)*torch.distributions.Bernoulli(logits=x_theta).log_prob(y.flatten())).sum()
            return l
        
    def sga(self,y,x,n_iter=20000,lr=0.01):
        x = x.to(dtype=self.dtype)
        y = y.to(dtype=self.dtype) 
        
        parameters = [self.eta,self.mu,self.l_ast]
        for par in parameters:
            par.requires_grad = True
        
        mask_eta = torch.ones(self.eta.shape,dtype=self.dtype)
        mask_eta[0] = 0
        self.eta.register_hook(lambda grad: grad * mask_eta)
        mask_l_ast = torch.ones(self.l_ast.shape,dtype=self.dtype)
        mask_l_ast[:,torch.triu_indices(row=self.p, col=self.p, offset=1)[0],torch.triu_indices(row=self.p, col=self.p, offset=1)[1]] = 0
        if self.diagonal_covariances==True:
            mask_l_ast[:,torch.tril_indices(row=self.p, col=self.p, offset=-1)[0],torch.tril_indices(row=self.p, col=self.p, offset=-1)[1]] = 0    
        self.l_ast.register_hook(lambda grad: grad * mask_l_ast)
        
        optimizer = torch.optim.Adam(parameters, lr=lr, maximize=True)  
        for t in range(n_iter):
            optimizer.zero_grad()
            self.gmm_parameters(x,return_parameters=False)
            ps = self.predictive_score(y, x)
            ell = self.expected_log_likelihood(y, x)
            prior = self.expected_log_prior()
            ent = self.entropy_gmm()
            target = ps + self.beta * (ell + prior + ent)
            target.backward()
            torch.nn.utils.clip_grad_norm_(parameters, max_norm=5.0)
            optimizer.step()
        parameters = [self.eta,self.mu,self.l_ast]
        for par in parameters:
            par.requires_grad = False
      
    def split_merge(self,x):
        no_effect = True
        # remove empty components
        self.gmm_parameters(x,return_parameters=False)
        keep = torch.where(self.w.mean(dim=0) > 0.01)[0]
        if len(keep) == self.k:
            w = self.w
            mu = self.mu
            sigma = self.sigma + 1e-3*torch.eye(self.p)
            w_bar = self.w.mean(dim=0)
            # Cosine similarity of gating functions
            w_norm = w / w.norm(dim=0, keepdim=True).clamp_min(1e-12)
            overlap = w_norm.T @ w_norm
            # SKL distance
            inv_sigma = torch.linalg.inv(sigma)
            distances = torch.full((self.k, self.k),float("inf"),dtype=self.dtype)
            for k in range(self.k):
                 for l in range(k + 1, self.k):
                     diff = mu[k] - mu[l]
            
                     trace_term = torch.trace(
                         inv_sigma[l] @ sigma[k]
                         + inv_sigma[k] @ sigma[l]
                     )
            
                     mean_term = diff @ (
                         inv_sigma[k] + inv_sigma[l]
                     ) @ diff
            
                     d = 0.25 * (
                         trace_term - 2 * self.p + mean_term
                     )
            
                     distances[k, l] = d
                     distances[l, k] = d
            distances += 100000*(overlap<0.95) 
            if distances.min()<0.1:
                k, l = np.unravel_index(torch.argmin(distances).item(),distances.shape)
                remove = k if w_bar[k] < w_bar[l] else l
                keep = keep[keep != remove]

        eta_new = self.eta[keep]
        eta_new = eta_new - eta_new[0] # standardize first row to 0 for identifiability
        self.eta = eta_new.detach().clone()
        self.mu = self.mu[keep].detach().clone()
        self.l_ast = self.l_ast[keep].detach().clone()
        if self.k != self.mu.shape[0]:
            no_effect = False
        self.k = self.mu.shape[0]
        return no_effect
        
    def train(self,y,x,n_iter=100000,lr=0.001):
        no_effect = False
        while not no_effect:
            self.sga(y,x,n_iter=10000,lr=lr)
            no_effect = self.split_merge(x)
        self.sga(y,x,n_iter=n_iter,lr=lr)
    
    def sample_gmm(self,x,n_samples = 10000):
        self.gmm_parameters(x,return_parameters=False)
        sample = []
        for i in range(len(x)):
            sample_loc = []
            anz = np.random.multinomial(n_samples,self.w[i].numpy())
            for comp in range(self.k):
                if anz[comp]>0:
                    sample_theta = torch.distributions.MultivariateNormal(self.mu[comp],self.sigma[comp]).sample((anz[comp],))
                    sample_loc.append(sample_theta)
            sample.append(torch.cat(sample_loc))
        sample = torch.stack(sample)
        return sample
    
    def sample_predictive(self,x,n_samples):
        sample_self = self.sample_gmm(x,n_samples)
        sample_theta = torch.einsum('ip,imp->im', x, sample_self)
        if self.model == 'Gaussian':
            return torch.distributions.Normal(sample_theta,self.gaussian_variance.sqrt()).sample()
        if self.model == 'Poisson':
            return torch.distributions.Poisson(sample_theta.exp()).sample()
        if self.model == 'Bernoulli':
            return torch.distributions.Bernoulli(logits=sample_theta).sample()
        
    def predictive_p(self,x,y,n_samples,batch_size=100):
        self.gmm_parameters(x, return_parameters=False)
    
        if self.model == 'Gaussian_var':
            y = y.flatten()
            theta = self.sample_gmm(x, n_samples)
            mean = (theta[:, :, :-1]* x.unsqueeze(1)).sum(dim=2)
            sigma = torch.exp(0.5 * theta[:, :, -1])
            sample_y = torch.distributions.Normal(mean, sigma).sample()
            log_f = []
            for comp in range(self.k):
                mu_beta = self.mu[comp, :-1]
                mu_tau = self.mu[comp, -1]
                sigma_bb = self.sigma[comp, :-1, :-1]
                sigma_bt = self.sigma[comp, :-1, -1]
                sigma_tt = self.sigma[comp, -1, -1]
                nodes = self.quadrature_nodes
                weights = self.quadrature_weights
                tau_nodes = (mu_tau+ sigma_tt.sqrt() * nodes)
                beta_means = mu_beta.unsqueeze(0)+ nodes.unsqueeze(1)* sigma_bt.unsqueeze(0)/ sigma_tt.sqrt()
                sigma_cond = sigma_bb- torch.outer(sigma_bt, sigma_bt)/ sigma_tt
                pred_means = x @ beta_means.T
                pred_var =(x * (x @ sigma_cond)).sum(dim=1).unsqueeze(1)+ tau_nodes.exp().unsqueeze(0)
                values = torch.cat([y.unsqueeze(1), sample_y], dim=1)
                log_prob = torch.distributions.Normal(pred_means.unsqueeze(1),pred_var.sqrt().unsqueeze(1)).log_prob(values.unsqueeze(2))
                log_integral = torch.logsumexp(log_prob+ weights.log().reshape(1, 1, -1),dim=2)
                log_f.append(self.w[:, comp].log().unsqueeze(1)+ log_integral)
            log_density = torch.logsumexp(torch.stack(log_f, dim=2),dim=2)
            p_obs = log_density[:, 0].mean()
            p_rep = log_density[:, 1:].mean(dim=0)
            return (p_obs > p_rep).double().mean()
        
        if self.model == 'Poisson':
            x = x.to(dtype=self.dtype)
            g_obs = self.log_predictive(x, y.reshape(-1, 1).to(self.dtype)).mean(0)
            greater = 0
            for start in range(0, n_samples, batch_size):
                b = min(batch_size, n_samples - start)
                y_rep = self.sample_predictive(x, b)
                g_rep = self.log_predictive(x, y_rep).mean(0) 
                greater += (g_obs > g_rep).sum().item()
            return greater / n_samples
        
        if self.model == 'Bernoulli':
            sample_theta = torch.einsum('ip,imp->im', x, self.sample_gmm(x,n_samples))
            sample_y = self.sample_predictive(x,n_samples)
            prbs = torch.distributions.Bernoulli(logits=sample_theta).probs
            p_obs = -(y*(prbs-y).pow(2)+(1-y)*((1-prbs)-(1-y)).pow(2)).mean()
            p_rep = []
            for i in range(n_samples):
                y_local = sample_y[:,i].unsqueeze(1)
                prbs = torch.distributions.Bernoulli(logits=sample_theta).probs
                p_rep.append(-(y_local*(prbs-y_local).pow(2)+(1-y_local)*((1-prbs)-(1-y_local)).pow(2)).mean())
            p_rep = torch.stack(p_rep)
            return (1.*(p_obs>p_rep)).mean()

    def log_predictive(self, x, y):
        self.gmm_parameters(x, return_parameters=False)
        log_wq = self.quadrature_weights.log()
        terms = []
        for k in range(self.k):
            m = x @ self.mu[k]  
            v = (x * (x @ self.sigma[k])).sum(1)
            if self.model == 'Gaussian':
                lq = torch.distributions.Normal(
                    m[:, None], (v + self.gaussian_variance).sqrt()[:, None]).log_prob(y)
            else:
                eta = m[:, None] + v.sqrt()[:, None] * self.quadrature_nodes[None, :]   # (n, B)
                if self.model == 'Poisson':
                    lp = torch.distributions.Poisson(eta.exp()[:, None, :]).log_prob(y[:, :, None])
                elif self.model == 'Bernoulli':
                    lp = torch.distributions.Bernoulli(logits=eta[:, None, :]).log_prob(y[:, :, None])
                else:
                    raise NotImplementedError(self.model)
                lq = torch.logsumexp(lp + log_wq, dim=2)    # (n, R)
            terms.append(self.w[:, k].clamp_min(1e-300).log()[:, None] + lq)
        return torch.logsumexp(torch.stack(terms, dim=2), dim=2)
