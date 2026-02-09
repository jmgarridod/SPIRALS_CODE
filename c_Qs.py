import numpy as np
import matplotlib.pyplot as plt

import f_functions as func
import f_potential as pot
import f_density   as dens

from scipy.integrate import quad

def run(nx,m,rin,rD,spacing,sigma_case,Ms,Md,Qs,file_name,eta0,gammap,beta,expantion,theta,BC,type_perturbation,type_keplerian,type_eigen,p,q,find_Qmin):
    
    G   = 1.0
    R0  = rin ; Rs  = rin ; Rd  = rD

    R0w  = 0.45
    w2   = 0.2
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


    test_Qmin = True

    if test_Qmin == True:
        if gammap == 1.0:
            cs,dcs_dr,dcs2_dr2,cs2,dcs2_dr,dcs22_dr2,omega,domega_dr,domega2_dr2,kappa,dkappa_dr = func.cal_inputs(Qs,sigmas,r,q,G,Ms,R0,Rs,
                                                                                                                   sigma0,dsigma0_dr,dsigma02_dr2,dsigma03_dr3,
                                                                                                                   dphi0_dr,dphi02_dr2,dphi03_dr3)
        else:
            cs,dcs_dr,dcs2_dr2,cs2,dcs2_dr,dcs22_dr2,omega,domega_dr,domega2_dr2,kappa,dkappa_dr = func.cal_inputs_adi(Qs,sigmas,r,q,G,Ms,R0,Rs,
                                                                                                                       sigma0,dsigma0_dr,dsigma02_dr2,dsigma03_dr3,
                                                                                                                       dphi0_dr,dphi02_dr2,dphi03_dr3,
                                                                                                                       gammap,type_keplerian)
        Q =  kappa*cs/np.pi/G/sigma0

        Qmin = np.min(Q)
        #print("Qmin:",Qmin,"Qs:",Qs)

    Qs_searched = find_Qmin
    Qs0         = Qs
    i           = 0

    while i<1000:
        if gammap == 1.0: cs,dcs_dr,dcs2_dr2,cs2,dcs2_dr,dcs22_dr2,omega,domega_dr,domega2_dr2,kappa,dkappa_dr = func.cal_inputs(    Qs0,sigmas,r,q,G,Ms,R0,Rs,sigma0,dsigma0_dr,dsigma02_dr2,dsigma03_dr3,dphi0_dr,dphi02_dr2,dphi03_dr3)
        else            : cs,dcs_dr,dcs2_dr2,cs2,dcs2_dr,dcs22_dr2,omega,domega_dr,domega2_dr2,kappa,dkappa_dr = func.cal_inputs_adi(Qs0,sigmas,r,q,G,Ms,R0,Rs,sigma0,dsigma0_dr,dsigma02_dr2,dsigma03_dr3,dphi0_dr,dphi02_dr2,dphi03_dr3,gammap,type_keplerian)
        
        Q     =  kappa*cs/np.pi/G/sigma0
        Qmin = np.min(Q)
        
        print("Qmin:",Qmin,"Qs:",Qs0,"Qs_search:",Qs_searched)
        if np.isnan(Qmin):
            Qs0 = 0.0
            print("\n") ; print("iter: ",i,"\t","Qmin: ",Qmin,"\t","Qs: ",Qs0,"\t","Md: ",Md) ; print("[",round(Md,4),",",round(Qs0,3),"]")
            break
        else:
            if   Qmin > Qs_searched+0.001: Qs0 = Qs0 - Qs0/9.9
            elif Qmin < Qs_searched-0.001: Qs0 = Qs0 + Qs0/10.1
            
            else:
                print("\n") ; print("iter: ",i,"\t","Qmin: ",Qmin,"\t","Qs: ",Qs0,"\t","Md: ",Md) ; print("[",round(Md,4),",",round(Qs0,3),"]")
                break
        i+=1
    
    return round(Md,3),round(Qs0,3),Qs_searched
