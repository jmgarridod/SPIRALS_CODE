import numpy as np

def grid(rmin,rmax,nx,spacing):
    if spacing == "log":
        
        f   =  1/(nx-1)*np.log(rmax/rmin)
        d_r =  rmin/2*(1-1/np.exp(f))

        rc = (rmin    )*np.exp(f*(np.arange(nx  ))) #arange -> 0 to nx-1
        re = (rmin-d_r)*np.exp(f*(np.arange(nx+1))) #arange -> 0 to nx
        
    elif spacing == "lin":
        rc  = np.linspace(rmin,rmax,nx)
        dr  = rc[1]-rc[0]
        re  = np.linspace(rmin-dr/2,rmax+dr/2,nx+1)
    
    return np.asarray(re),np.asarray(rc)

def cal_inputs(Qs,sigmas,r,q,G,M,R0,Rs,
               sigma0,dsigma0_dr,dsigma02_dr2,dsigma03_dr3,
               dphi0_dr,dphi02_dr2,dphi03_dr3):
    
    #print("\n","Isothermal","Qs="+str(Qs),"\n")

    omegas  = np.sqrt(G*M/Rs**3)
    css     = Qs*np.pi*G*sigmas/omegas

    cs      = css*(r/R0)**(-q/2)
    cs2     = cs**2
    
    dcs_dr   = -(q/2)/r*cs
    dcs2_dr2 = (q/2)*(q/2+1)/r**2*cs

    dcs2_dr   = 2*cs*dcs_dr
    dcs22_dr2 = 2*dcs_dr**2 + 2*cs*dcs2_dr2
    
    #r0 = r[-1]/2
    #omegaK    = np.sqrt(G*M/(r0)**3)
    omegaK    = np.sqrt(G*M/r**3)
    omega     = np.sqrt(omegaK**2 + cs**2/sigma0*dsigma0_dr/r + dphi0_dr/r)
    
    domega_dr   = np.gradient(omega,r,edge_order=2)
    domega2_dr2 = np.gradient(domega_dr,r,edge_order=2)
    
    #domega_dr = (-r**3*cs2*dsigma0_dr**2+r**2*sigma0*cs*(2*r*dsigma0_dr*dcs_dr+cs*(-dsigma0_dr+r*dsigma02_dr2))+sigma0**2*(-3*G*M-r**2*dphi0_dr+r**3*dphi02_dr2))/(2*r**4*sigma0**2*omega)

    #domega2_dr2  = -(r**3*cs2*dsigma0_dr**2+r**2*sigma0*cs*(-2*r*dsigma0_dr*dcs_dr+cs*(dsigma0_dr-r*dsigma02_dr2))+sigma0**2*(3*G*M+r**2*(dphi0_dr-r*dphi02_dr2)))**2
    #domega2_dr2 += 2*(r**2*cs2*dsigma0_dr+sigma0*(G*M+r**2*dphi0_dr))*(2*r**4*cs2*dsigma0_dr**3+r**3*sigma0*cs*dsigma0_dr*(2*dsigma0_dr*(cs-2*r*dcs_dr)-3*r*cs*dsigma02_dr2)+r**2*sigma0**2*(2*r**2*dsigma0_dr*dcs_dr**2+2*r*cs*(-2*dcs_dr*(dsigma0_dr-r*dsigma02_dr2)+r*dsigma0_dr*dcs2_dr2)+cs2*(2*dsigma0_dr-2*r*dsigma02_dr2+r**2*dsigma03_dr3))+sigma0**3*(12*G*M+2*r**2*dphi0_dr-2*r**3*dphi02_dr2+r**4*dphi03_dr3))
    #domega2_dr2 /= 4*r**8*sigma0**4*(omega)**(3)

    kappa      = np.sqrt(2*omega*(2*omega+r*domega_dr))
    dkappa_dr = np.gradient(kappa,r,edge_order=2)
    #dkappa_dr  = (r*domega_dr**2+omega*(5*domega_dr+r*domega2_dr2))/(np.sqrt(2*(omega*(2*omega+r*domega_dr))))

    return cs,dcs_dr,dcs2_dr2,cs2,dcs2_dr,dcs22_dr2,omega,domega_dr,domega2_dr2,kappa,dkappa_dr

def cal_inputs_adi(Qs,sigmas,r,q,G,M,R0,Rs,
                   sigma0,dsigma0_dr,dsigma02_dr2,dsigma03_dr3,
                   dphi0_dr,dphi02_dr2,dphi03_dr3,
                   gammap,type_keplerian):
    
    omegas  = np.sqrt(G*M/Rs**3)
    K       = (Qs*np.pi*G*sigmas/omegas)**2/(gammap*sigmas**(gammap-1))
    
    #print(sigmas)
    #print("\n","Adiabatic","K: "+str(K),"Qs: "+str(Qs),"\n")

    cs2     = K*gammap*sigma0**(gammap-1.0)
    cs      = np.sqrt(cs2)
    
    dcs_dr   = (-1+gammap)*np.sqrt(K*gammap*sigma0**(-1+gammap))*dsigma0_dr/(2*sigma0)
    dcs2_dr2 = (-1+gammap)*np.sqrt(K*gammap*sigma0**(-1+gammap))*((-3+gammap)*dsigma0_dr**2+2*sigma0*dsigma02_dr2)/(4*sigma0**2)

    dcs2_dr    = K*gammap*(gammap-1.0)*sigma0**(gammap-2.0)*dsigma0_dr
    dcs22_dr2  = K*gammap*(gammap-1.0)*((gammap-2.0)*sigma0**(gammap-3.0)*dsigma0_dr**2 + sigma0**(gammap-2)*dsigma02_dr2)


    #type_keplerian 0 r^3 + analytic
    #type_keplerian 1 r^3 + gradient
    #type_keplerian 2 r^2 + gradient
    #type_keplerian 3 r^1 + gradient
    #type_keplerian 4 r^0 + gradient

    if   type_keplerian == 0: omegaK    = np.sqrt(G*M/r**3)
    elif type_keplerian == 1: omegaK    = np.sqrt(G*M/r**3)
    elif type_keplerian == 2: omegaK    = np.sqrt(G*M/r**2)
    elif type_keplerian == 3: omegaK    = np.sqrt(G*M/r**1)
    elif type_keplerian == 4: omegaK    = np.sqrt(G*M/r[0])
    elif type_keplerian == 5: 
        omegaK    = np.sqrt(G*M/r**3)
        dphi0_dr    = 0.0
        dphi02_dr2  = 0.0
        dphi03_dr3  = 0.0

    omega     = np.sqrt(omegaK**2 + cs**2/sigma0*dsigma0_dr/r + dphi0_dr/r)
    #omega     = np.sqrt(omegaK**2 + cs**2/sigma0*dsigma0_dr/r)
        
    if type_keplerian == 1 or type_keplerian == 2 or type_keplerian == 3 or type_keplerian == 4:
        domega_dr   = np.gradient(omega    ,r,edge_order=2)
        domega2_dr2 = np.gradient(domega_dr,r,edge_order=2)
    else:
        domega_dr  = K*r**3*(-2+gammap)*gammap*sigma0**gammap*dsigma0_dr**2
        domega_dr += K*r**2*gammap*sigma0**(1+gammap)*(-dsigma0_dr+r*dsigma02_dr2)
        domega_dr += sigma0**3*(-3*G*M-r**2*dphi0_dr+r**3*dphi02_dr2)
        domega_dr /= 2*r**4*sigma0**3*np.sqrt((G*M+K*r**2*gammap*sigma0**(-2+gammap)*dsigma0_dr+r**2*dphi0_dr)/r**3)
        
        domega2_dr2  = -(K*r**3*(-2+gammap)*gammap*sigma0**gammap*dsigma0_dr**2+K*r**2*gammap*sigma0**(1+gammap)*(-dsigma0_dr+r*dsigma02_dr2)+sigma0**3*(-3*G*M-r**2*dphi0_dr+r**3*dphi02_dr2))**2
        domega2_dr2 += 2*(K*r**2*gammap*sigma0**gammap*dsigma0_dr+sigma0**2*(G*M+r**2*dphi0_dr)) * (K*r**4*gammap*(6-5*gammap+gammap**2)*sigma0**gammap*dsigma0_dr**3+K*r**3*(-2+gammap)*gammap*sigma0**(1+gammap)*dsigma0_dr*(-2*dsigma0_dr+3*r*dsigma02_dr2)+K*r**2*gammap*sigma0**(2+gammap)*(2*dsigma0_dr+r*(-2*dsigma02_dr2+r*dsigma03_dr3))+sigma0**4*(12*G*M+2*r**2*dphi0_dr-2*r**3*dphi02_dr2+r**4*dphi03_dr3))
        domega2_dr2 /= 4*r**8*sigma0**6*((G*M+K*r**2*gammap*sigma0**(-2+gammap)*dsigma0_dr+r**2*dphi0_dr)/r**3)**(3/2)

    kappa      = np.sqrt(2*omega*(2*omega+r*domega_dr))
    dkappa_dr  = (r*domega_dr**2+omega*(5*domega_dr+r*domega2_dr2))/(np.sqrt(2*(omega*(2*omega+r*domega_dr))))

    return cs,dcs_dr,dcs2_dr2,cs2,dcs2_dr,dcs22_dr2,omega,domega_dr,domega2_dr2,kappa,dkappa_dr

def call_derivate(nx,r,spacing):
    I  = np.identity(nx,dtype=complex)
    D1 = np.zeros((nx,nx),dtype=complex)
    D2 = np.zeros((nx,nx),dtype=complex)

    for i in range(0,nx): 
        for k in range(0,nx):
            
            if i == 0:
                pass
                D1[i,0:3] = [-3, 4,-1]
                D2[i,0:4] = [2 ,-5, 4,-1]
                
            elif i == nx-1:
                pass
                D1[i,-3:] = [   1,-4,3]
                D2[i,-4:] = [-1,4,-5,2]
                
            else:
                if i==k:
                    D1[i,k-1:k+1+1] = [-1,0 ,1]
                    D2[i,k-1:k+1+1] = [1 ,-2,1]

    if spacing == "lin":
        dr = r[1]-r[0]
        D1 /= 2*dr
        D2 /= dr**2

    elif spacing == "log":
        log_f =  1/(nx-1)*np.log(r[-1]/r[0])
        D1 /= 2*log_f
        D2 /= log_f**2

    return I,D1,D2

def call_fname(nx,m,rin,rD,spacing,sigma_case,Ms,Md,Qs,eta0,gammap,beta,expantion,theta,BC,
               type_perturbation,type_keplerian,type_eigen,p,q):

    file_name  = "nx_"+str(nx)+"_"
    file_name += "m_"+str(m)+"_"
    file_name += "Rs_"+str(rin)+"_"
    file_name += "Rd_"+str(rD)+"_"
    file_name += "SP_"+str(spacing)+"_"
    file_name += "SC_"+str(sigma_case)+"_"
    file_name += "Ms_"+str(Ms)+"_"
    file_name += "Md_"+str(Md)+"_"
    file_name += "Qs_"+str(Qs)+"_"
    file_name += "ES_"+str(eta0)+"_"
    file_name += "gp_"+str(gammap)+"_"
    file_name += "b_"+str(beta)+"_"
    file_name += "V_"+str(expantion)+"_"
    file_name += "th_"+str(theta)+"_"
    file_name += "BC_"+str(BC)+"_"
    file_name += "TP_"+str(type_perturbation)+"_"
    file_name += "TK_"+str(type_keplerian)+"_"
    file_name += "TE_"+str(type_eigen)+"_"
    file_name += "p_"+str(p)+"_"
    file_name += "q_"+str(q)

    return file_name

def call_from_fname(file_name):
    variables = file_name.split("_")
    nx,m,rin,rD,spacing,sigma_case,Ms,Md,Qs,eta0,gammap,beta,expantion,BC = variables[1::2]
    return nx,m,rin,rD,spacing,sigma_case,Ms,Md,Qs,eta0,gammap,beta,expantion,BC

def call_fname_longarini(nx,m,rin,rD,spacing,sigma_case,Ms,Md,gammap,beta,expantion,theta,BC):

    file_name  = "nx_"+str(nx)+"_"
    file_name += "m_"+str(m)+"_"
    file_name += "Rs_"+str(rin)+"_"
    file_name += "Rd_"+str(rD)+"_"
    file_name += "SP_"+str(spacing)+"_"
    file_name += "SC_"+str(sigma_case)+"_"
    file_name += "Ms_"+str(Ms)+"_"
    file_name += "Md_"+str(Md)+"_"
    file_name += "gp_"+str(gammap)+"_"
    file_name += "b_"+str(beta)+"_"
    file_name += "V_"+str(expantion)+"_"
    file_name += "th_"+str(theta)+"_"
    file_name += "BC_"+str(BC)

    return file_name