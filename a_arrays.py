import gc

import numpy as np
import matplotlib.pyplot as plt

import f_functions as func
import f_potential as pot
import f_density   as dens

from scipy.integrate import quad

def run(nx,m,rin,rD,spacing,sigma_case,Ms,Md,Qs,file_name,eta0,gammap,beta,expantion,theta,BC,type_perturbation,type_keplerian,type_eigen,p,q):
    
    G   = 1.0
    R0  = rin ; Rs  = rin ; Rd  = rD

    R0w  = 0.45
    w2   = 0.05
    Rc   = rD*0.9
    lout = rD*0.5

    re,r = func.grid(rin,rD,nx,spacing)
    
    if   sigma_case == "powerlaw": print("Surface density: power","p: "+str(p),"q: "+str(q),"\n")
    elif sigma_case == "bump"    : print("Surface density: bump","R0w: "+str(R0w),"w2: "+str(w2),"\n")

    if eta0 == 0.0: soft_P0 = False
    else:           soft_P0 = True

    soft_P1 = False
    eta1    = 1e-2
    #----------------------------------------------------------------#

    #Surface density
    if   sigma_case == "powerlaw":
        sigmas,sigma0,dsigma0_dr,dsigma02_dr2,dsigma03_dr3 = dens.call_density(r,sigma_case,Md,rin,rD,R0,p,Ms)
    elif sigma_case == "bump":
        sigmas,sigma0,dsigma0_dr,dsigma02_dr2,dsigma03_dr3 = dens.call_density_bump(r,sigma_case,Md,rin,rD,R0w,w2,Ms)
    elif sigma_case == "powerlaw_exp":
        sigmas,sigma0,dsigma0_dr,dsigma02_dr2,dsigma03_dr3 = dens.call_density_exp(r,sigma_case,Md,rin,rD,R0,p,Ms,Rc,lout)
    elif sigma_case == "powerlaw_exp2":
        sigmas,sigma0,dsigma0_dr,dsigma02_dr2,dsigma03_dr3 = dens.call_density_exp2(r,sigma_case,Md,rin,rD,R0,p,Ms,Rcin,lin)        
    elif sigma_case == "powerlaw_exp3":
        sigmas,sigma0,dsigma0_dr,dsigma02_dr2,dsigma03_dr3 = dens.call_density_exp3(r,sigma_case,Md,rin,rD,R0,p,Ms,Rcin,lin,Rc,lout)        
    elif sigma_case == "bump_RWI":
        sigmas,sigma0,dsigma0_dr,dsigma02_dr2,dsigma03_dr3 = dens.call_density_bump_RWI(r,sigma_case,Md,rin,rD,Amp,rn,delta_w)

    Md = np.trapz(sigma0*r*2*np.pi,r) ; print("Md:",Md,"\n")

    #Potential Background
    print("Calculating Potential Background")
    if type_keplerian == 5:
        phi0,dphi0_dr,dphi02_dr2,dphi03_dr3       = np.zeros(nx),np.zeros(nx),np.zeros(nx),np.zeros(nx)
    else:
        if Md != 0.0:
            if soft_P0 == False:
                phi0       = pot.P_f_US(nx,6,100,r,re,sigma0,G)
                dphi0_dr   = np.gradient(phi0      ,r,edge_order=2)
                dphi02_dr2 = np.gradient(dphi0_dr  ,r,edge_order=2)
                dphi03_dr3 = np.gradient(dphi02_dr2,r,edge_order=2)
            else: 
                phi0       = pot.P_f_S(nx,eta0,0,G,r,re,sigma0)
                dphi0_dr   = pot.P_f_S(nx,eta0,1,G,r,re,sigma0)
                dphi02_dr2 = pot.P_f_S(nx,eta0,2,G,r,re,sigma0)
                dphi03_dr3 = pot.P_f_S(nx,eta0,3,G,r,re,sigma0)
        else:
            phi0,dphi0_dr,dphi02_dr2,dphi03_dr3       = np.zeros(nx),np.zeros(nx),np.zeros(nx),np.zeros(nx)

    np.savetxt("./folder_phi0/"+str(file_name)+".txt",np.asarray([phi0,dphi0_dr,dphi02_dr2,dphi03_dr3]).T)

    #Arrays
    if gammap == 1.0:
        cs,dcs_dr,dcs2_dr2,cs2,dcs2_dr,dcs22_dr2,omega,domega_dr,domega2_dr2,kappa,dkappa_dr = func.cal_inputs(Qs,sigmas,r,q,G,Ms,R0,Rs,
                                                                                                                sigma0,dsigma0_dr,dsigma02_dr2,dsigma03_dr3,
                                                                                                                dphi0_dr,dphi02_dr2,dphi03_dr3)
    else:
        cs,dcs_dr,dcs2_dr2,cs2,dcs2_dr,dcs22_dr2,omega,domega_dr,domega2_dr2,kappa,dkappa_dr = func.cal_inputs_adi(Qs,sigmas,r,q,G,Ms,R0,Rs,
                                                                                                                sigma0,dsigma0_dr,dsigma02_dr2,dsigma03_dr3,
                                                                                                                dphi0_dr,dphi02_dr2,dphi03_dr3,
                                                                                                                gammap,type_keplerian)


    np.savetxt("./folder_arrays/"+str(file_name)+".txt",np.asarray([r,sigma0,dsigma0_dr,dsigma02_dr2,cs,dcs_dr,dcs2_dr2,cs2,dcs2_dr,dcs22_dr2,omega,domega_dr,domega2_dr2,kappa,dkappa_dr]).T)

    #Potential Perturbation
    print("Calculating Potential Perturbation")

    #type_perturbation = 0 #h1+Psi1+Psi2
    #type_perturbation = 1 #h1
    #type_perturbation = 2 #h1+Psi1
    #type_perturbation = 3 #h1+Psi2
    #type_perturbation = 4 #Psi1+Psi2

    if type_keplerian == 5:
        phi1 = np.zeros((nx,nx),dtype=complex)
    else:
        if Md != 0.0:
            if soft_P1 == False:
                phi1 = pot.P1_f_US(nx,6,100,m,"Ps1",r,re,sigma0,G)
            else:
                phi1 = pot.P1_f_S(nx,eta1,m,0,G,re,r)
        else:
            phi1 = np.zeros((nx,nx),dtype=complex)
        
    phi1.tofile("./folder_phi1/"+str(file_name)+".dat")
    print("\n","Saved:","./folder_phi1/"+str(file_name)+".dat","\n")

    #Inderect Potential
    
    if m == 1:
        print("Calculating Potential Perturbation")
        phi2 = pot.P2_f(nx,r,re,Ms,Md,sigma0,dsigma0_dr)
    else:
        phi2 = np.zeros((nx,nx),dtype=complex)
    
    #phi2 = pot.P2_f(nx,r,re,Ms,Md,sigma0,dsigma0_dr)
    phi2.tofile("./folder_phi2/"+str(file_name)+".dat")
    print("\n","Saved:","./folder_phi2/"+str(file_name)+".dat","\n")
    #- - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - #

    del r,sigma0,dsigma0_dr,dsigma02_dr2,cs,dcs_dr,dcs2_dr2,cs2,dcs2_dr,dcs22_dr2,omega,domega_dr,domega2_dr2,kappa,dkappa_dr,phi0,dphi0_dr,dphi02_dr2,dphi03_dr3,phi1,phi2
    gc.collect()