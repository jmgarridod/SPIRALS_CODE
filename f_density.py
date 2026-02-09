import numpy as np

from scipy.integrate import quad

def call_density(r,sigma_case,Md,rin,rD,R0,p,Ms):

    if sigma_case == "powerlaw":
        def integral_disk_mass(r, p,R0):
            return (r/R0)**(-p) * r * 2*np.pi

        Id     = quad(integral_disk_mass, rin, rD, args=(p,R0))
        s0     = Md/Id[0]
        sigma0 = s0*(r/R0)**(-p)
        
        def sigma0_f(ri): return s0*(ri/R0)**(-p)
        
        sigma0       = s0*(r)**(-p)*(R0)**(p)
        dsigma0_dr   = s0*(-p)*(r)**(-p-1)*(R0)**(p)
        dsigma02_dr2 = s0*(-p)*(-p-1)*(r)**(-p-2)*(R0)**(p)
        dsigma03_dr3 = s0*(-p)*(-p-1)*(-p-2)*(r)**(-p-3)*(R0)**(p)
        
        sigmas       = s0

        return sigmas,sigma0,dsigma0_dr,dsigma02_dr2,dsigma03_dr3

def call_density_exp(r,sigma_case,Md,rin,rD,R0,p,Ms,Rc,lout):

    if sigma_case == "powerlaw_exp":
        def integral_disk_mass(r, p,R0,Rc,lout):
            return (r)**(-p)*(R0)**(p)*0.5*(1+np.arctan((Rc-r)/lout)) * r * 2*np.pi

        Id     = quad(integral_disk_mass, rin, rD, args=(p,R0,Rc,lout))
        s0     = Md/Id[0]
        sigma0 = s0*(r)**(-p)*(R0)**(p)*0.5*(1+np.arctan((Rc-r)/lout))
        
        def sigma0_f(ri): return s0*(ri)**(-p)*(R0)**(p)*0.5*(1+np.arctan((Rc-ri)/lout))

        sigma0       = s0*(r)**(-p)*(R0)**(p)*0.5*(1+np.arctan((Rc-r)/lout))
        dsigma0_dr   = np.gradient(sigma0,r,edge_order=2)
        dsigma02_dr2 = np.gradient(dsigma0_dr,r,edge_order=2)
        dsigma03_dr3 = np.gradient(dsigma02_dr2,r,edge_order=2)
        
        sigmas       = s0
        
        print("here",s0)
        return sigmas,sigma0,dsigma0_dr,dsigma02_dr2,dsigma03_dr3
    
def call_density_exp2(r,sigma_case,Md,rin,rD,R0,p,Ms,Rcin,lin):

    if sigma_case == "powerlaw_exp2":
        def integral_disk_mass(r, p,R0,Rcin,lin):
            return (r)**(-p)*(R0)**(p)*0.5*(1+np.arctan((r-Rcin)/lin)) * r * 2*np.pi

        Id     = quad(integral_disk_mass, rin, rD, args=(p,R0,Rcin,lin))
        s0     = Md/Id[0]
        sigma0 = s0*(r)**(-p)*(R0)**(p)*0.5*(1+np.arctan((r-Rcin)/lin))
        
        def sigma0_f(ri): return s0*(ri)**(-p)*(R0)**(p)*0.5*(1+np.arctan((r-Rcin)/lin))

        sigma0       = s0*(r)**(-p)*(R0)**(p)*0.5*(1+np.arctan((r-Rcin)/lin))
        dsigma0_dr   = np.gradient(sigma0,r,edge_order=2)
        dsigma02_dr2 = np.gradient(dsigma0_dr,r,edge_order=2)
        dsigma03_dr3 = np.gradient(dsigma02_dr2,r,edge_order=2)
        
        sigmas       = s0
        
        print("here",s0)
        return sigmas,sigma0,dsigma0_dr,dsigma02_dr2,dsigma03_dr3
    

def call_density_exp3(r,sigma_case,Md,rin,rD,R0,p,Ms,Rcin,lin,Rc,lout):

    if sigma_case == "powerlaw_exp3":
        def integral_disk_mass(r, p,R0,Rcin,lin,Rc,lout):
            return (r)**(-p)*(R0)**(p)*0.5*(1+np.arctan((r-Rcin)/lin))*0.5*(1+np.arctan((Rc-r)/lout)) * r * 2*np.pi

        Id     = quad(integral_disk_mass, rin, rD, args=(p,R0,Rcin,lin,Rc,lout))
        s0     = Md/Id[0]
        sigma0 = s0*(r)**(-p)*(R0)**(p)*0.5*(1+np.arctan((r-Rcin)/lin))*0.5*(1+np.arctan((Rc-r)/lout))
        
        def sigma0_f(ri): return s0*(ri)**(-p)*(R0)**(p)*0.5*(1+np.arctan((r-Rcin)/lin))*0.5*(1+np.arctan((Rc-r)/lout))

        sigma0       = s0*(r)**(-p)*(R0)**(p)*0.5*(1+np.arctan((r-Rcin)/lin))*0.5*(1+np.arctan((Rc-r)/lout))
        dsigma0_dr   = np.gradient(sigma0,r,edge_order=2)
        dsigma02_dr2 = np.gradient(dsigma0_dr,r,edge_order=2)
        dsigma03_dr3 = np.gradient(dsigma02_dr2,r,edge_order=2)
        
        sigmas       = s0
        
        print("here",s0)
        return sigmas,sigma0,dsigma0_dr,dsigma02_dr2,dsigma03_dr3
    
def call_density_bump(r,sigma_case,Md,rin,rD,R0w,w2,Ms):
    
    if sigma_case == "bump":
        def integral_disk_mass(r, R0w,w2):
            return np.exp(-(r-R0w)**2/(w2)) * r * 2 * np.pi

        Id     = quad(integral_disk_mass, rin, rD, args=(R0w,w2))
        s0     = Md/Id[0]
        sigma0 = s0*np.exp(-(r-R0w)**2/(w2)) 
        
        def sigma0_f(ri): return s0*np.exp(-(r-R0w)**2/(w2)) 

        dsigma0_dr   = (-2*(r-R0w)/w2)*sigma0
        dsigma02_dr2 = 4*sigma0*(r-R0w)**2/w2**2 - 2*sigma0/w2
        dsigma03_dr3 = -8*sigma0*(r-R0w)**3/w2**3+12*sigma0*(r-R0w)/w2**2

        sigmas       = s0
        
        return sigmas,sigma0,dsigma0_dr,dsigma02_dr2,dsigma03_dr3
    

def call_density_bump_RWI(r,sigma_case,Md,rin,rD,A,rn,delta_w):
    if Md != 0.0:
        def integral_disk_mass(r,A,rn,delta_w):
            return (1 + A*np.exp(-0.5*((r-rn)/delta_w)**2)) * r * 2 * np.pi
        Id     = quad(integral_disk_mass, rin, rD, args=(A,rn,delta_w))
        sigmab = Md/Id[0]

    else: sigmab = 1.0
    
    sigmas       = sigmab
    sigma0       = sigmab*(1 + A*np.exp(-0.5*((r-rn)/delta_w)**2))
    dsigma0_dr   = np.gradient(sigma0,r,edge_order=2)
    dsigma02_dr2 = np.gradient(dsigma0_dr,r,edge_order=2)
    dsigma03_dr3 = np.gradient(dsigma02_dr2,r,edge_order=2)
    
    return sigmas,sigma0,dsigma0_dr,dsigma02_dr2,dsigma03_dr3