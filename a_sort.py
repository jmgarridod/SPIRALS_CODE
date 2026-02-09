import numpy as np
import matplotlib.pyplot as plt
import f_functions as func
from scipy.integrate import quad

def find_nearest(array, value):
    array = np.asarray(array)
    idx = (np.abs(array - value)).argmin()
    return idx

def run(nx,m,rin,rD,spacing,sigma_case,Ms,Md,Qs,file_name,eta0,gammap,beta,expantion,theta,BC):
    #Units

    G      = 1.0
    #omegaD = np.sqrt(G*(Ms+Md)/rD**3)
    omegaD = np.sqrt(G*(Ms)/rD**3)
    #omegaD = 1.0

    r,sigma0,dsigma0_dr,dsigma02_dr2,cs,dcs_dr,dcs2_dr2,cs2,dcs2_dr,dcs22_dr2,omega,domega_dr,domega2_dr2,kappa,dkappa_dr = np.loadtxt("./folder_arrays/"+str(file_name)+".txt").T

    #Get domains
    r_idx_1 = find_nearest(omega , np.max(omega-kappa/m))
    r_idx_2 = find_nearest(omega , np.min(omega+kappa/m))

    if m==1: r_idx_1 = 0

    omega_root_min = np.min([omega[r_idx_1],omega[r_idx_2]])/omegaD
    omega_root_max = np.max([omega[r_idx_1],omega[r_idx_2]])/omegaD
    
    omega_min = np.min(omega)/omegaD
    omega_max = np.max(omega)/omegaD

    print("Omegas:",omega_min,omega_max)
    print("Lindblad:",omega_root_min,omega_root_max)
   
    beta_RC_real,beta_RC_imag = np.loadtxt("./folder_ev/"+str(file_name)+".txt").T

    #El negativo es para convertir el y a positivo y selecciones las raices
    #pero en verdad estamos tomando el y correcto es decir que contenga el negativo
    beta_RC = beta_RC_real - 1j * beta_RC_imag

    #for beta_RC_imag_i in beta_RC_imag:
        #print(beta_RC_imag_i)
    
    sorted_g = np.asarray(sorted(beta_RC/omegaD, key=lambda x: (x.real, x.imag), reverse=False)) #menor omega
    #sorted_g = np.asarray(sorted(beta_RC/omegaD, key=lambda x: (x.imag, x.real), reverse=True)) #ordena por growthrate
    pos_g2   = sorted_g[np.imag(sorted_g) > 1e-3]
    #pos_g2   = sorted_g[np.imag(sorted_g) > 1e-4]
    pos_g    = pos_g2[np.real(pos_g2) > 0]
    
    #selecciona raices solo dentro del dominio
    roots_all     = []
    for i in range(len(pos_g)):
        #if np.real(pos_g[i]) > np.min(omega/omegaD) and np.real(pos_g[i]) < np.max(omega/omegaD):
        if np.real(pos_g[i]) > omega_root_min and np.real(pos_g[i]) < omega_root_max:
            roots_all.append(pos_g[i])
    
    roots_all = np.asarray(roots_all)

    #ordena de menor a mayor omega
    roots_all_2 = np.copy(roots_all)
    #roots_all_2 = sorted(roots_all, key=lambda x: (x.real, x.imag), reverse=False)

    # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - #
    # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - #
    # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - #

    plt.figure(figsize=(3.2*1.5,2.4*1.5),dpi=300)
    plt.subplots_adjust(left=0.14, bottom=0.14, right=1.-0.02, top=1-0.12, wspace=0.0, hspace=0.0)

    plt.scatter(beta_RC_real/omegaD,-beta_RC_imag/omegaD,marker="1",lw=0.7)
    plt.scatter(roots_all.real,roots_all.imag           ,marker="2",lw=0.7)
    plt.scatter(roots_all_2[0].real,roots_all_2[0].imag ,marker="3",lw=0.7)

    plt.xscale("log")
    plt.yscale("log")
    
    plt.xlim(omega_min-omega_min/2,omega_max+omega_max)
    plt.ylim(1e-6,None)

    plt.axvline(omega_min     ,lw=0.4,color="black",ls="solid",label=r"$\Omega_{\rm max}$")
    plt.axvline(omega_max     ,lw=0.4,color="black",ls="solid",label=r"$\Omega_{\rm min}$")

    plt.axvline(omega_root_min,lw=0.4,color="black",ls="dashed",label=r"$\Omega_{\rm max}$")
    plt.axvline(omega_root_max,lw=0.4,color="black",ls="dashed",label=r"$\Omega_{\rm min}$")
    
    """
    ax = plt.gca()
    ymin, ymax = ax.get_ylim()
    y_80 = 10**(np.log10(ymin) + 0.8 * (np.log10(ymax) - np.log10(ymin)))
    y_90 = 10**(np.log10(ymin) + 0.9 * (np.log10(ymax) - np.log10(ymin)))
    
    plt.text(omega_min,y_90, r"$\Omega_{r_{\rm in}}$", rotation=-90, va='center', ha='left')
    plt.text(omega_max,y_90, r"$\Omega_{r_{\rm out}}$", rotation=-90, va='center', ha='left')

    plt.text(omega_root_min,y_80, r"$\Omega_{\rm OLR}$", rotation=-90, va='center', ha='left')

    if m == 1: pass
    else     : plt.text(omega_root_max,y_80, r"$\Omega_{\rm ILR}$", rotation=-90, va='center', ha='left')
    """
    plt.xlabel(r"$\Omega_{\rm p}/\Omega_{\rm D}$")
    plt.ylabel(r"$\gamma_{\rm p}/\Omega_{\rm D}$")

    plt.title("nx: "+str(nx)+",  "+
              "m: "+str(m)+",  "+
              "Rs: "+str(rin)+",  "+
              "Rd: "+str(rD)+",  "+
              "SP: "+str(spacing)+",  "+
              "SC: "+str(sigma_case)+",  "+
              "Ms: "+str(Ms)+",  "+
              "Md: "+str(Md)+",  "+"\n"
              "Qs: "+str(Qs)+",  "+
              "ES: "+str(eta0)+",  "+
              "gp: "+str(gammap)+",  "+
              "b: "+str(beta)+",  "+
              "V: "+str(expantion)+",  "+
              "th: "+str(theta),
              fontsize=6)
    
    plt.savefig("./folder_plot/plot_roots/"+str(file_name)+".png",dpi=300)
    plt.close()
    
    # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - #
    # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - #
    
    print("[",Md/Ms,",",roots_all_2[0].real,",",roots_all_2[0].imag,"]")

    if beta == None: beta = 0.0
    np.savetxt("./folder_ev_lom/"+str(file_name)+".txt",np.asarray([Qs,beta,roots_all_2[0].real,roots_all_2[0].imag,m]).T)
    
    print("\n","Saved:","./folder_ev_lom/"+str(file_name)+".txt","\n")

