import os
import re
import csv
import numpy             as np
import matplotlib.pyplot as plt
import matplotlib        as mpl

from matplotlib.colors       import ListedColormap
from matplotlib.colors       import SymLogNorm
from matplotlib.lines        import Line2D
from mpl_toolkits.axes_grid1 import make_axes_locatable

colors  = plt.get_cmap('tab10').colors

mpl.rcParams['figure.figsize']    = [3.2,3.2]  # Cambiar el tamaño visible
mpl.rcParams['figure.dpi']        = 250  # Mantener alta resolución
mpl.rcParams['lines.linewidth']   = 1  # Aumentar el grosor de las líneas
mpl.rcParams['lines.markersize']  = 4  # Tamaño de los marcadores
mpl.rcParams['font.size']         = 6  # Tamaño de la fuente general
mpl.rcParams['font.family']       = 'sans-serif'  # Tipo de fuente
mpl.rcParams['axes.titlesize']    = 6  # Tamaño del título
mpl.rcParams['axes.labelsize']    = 6  # Tamaño de las etiquetas de los ejes
mpl.rcParams['legend.fontsize']   = 6  # Tamaño de la leyenda
mpl.rcParams['legend.frameon']    = False
mpl.rcParams['axes.grid']         = False  # Activar la grilla
mpl.rcParams['grid.color']        = 'whitesmoke'  # Color de la grilla
mpl.rcParams['grid.linestyle']    = 'solid'  # Estilo de línea de la grilla (discontinua)
mpl.rcParams['grid.linewidth']    = 0.3  # Grosor de la grilla
mpl.rcParams['xtick.direction']   = 'out'  # Direcciones de las marcas
mpl.rcParams['ytick.direction']   = 'out'
mpl.rcParams['xtick.major.size']  = 2  # Tamaño de las marcas mayores
mpl.rcParams['ytick.major.size']  = 2
mpl.rcParams['axes.spines.top']   = True  # Desactiva el borde superior
mpl.rcParams['axes.spines.right'] = True  # Desactiva el borde derecho
mpl.rcParams['axes.prop_cycle']   = plt.cycler(color=plt.get_cmap('tab10').colors)

import f_functions as func

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - #
# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - #

def get_w_LS_LB(version,rama,krR,n_kr,nx,
                r,m,omega,domega_dr,kappa,cs,Q):
    
    w_M   = np.zeros((n_kr,nx),dtype=complex)
    
    for i in range(0,n_kr):
        kr = krR[i]/r
        
        c2 = np.ones(nx,dtype=complex)
        c1 = -2*m*omega
        
        T1 = -(2*m*omega/(kappa*r))**2*domega_dr*(r/omega)
        X  = T1/(kr**2+m**2/r**2)
        RH = kappa**2 + (kr**2+m**2/r**2    )*cs**2*(1+X) - 2*cs*kappa/Q*np.sqrt(np.complex128((kr**2+m**2/r**2)))*(1+X)
        
        #Lin and Shu
        if   version == "LS": c0 = (m*omega)**2 - (kappa**2 - 2*(kappa*cs/Q)*np.abs(kr) + cs**2*kr**2)
            
        #Lau and Bertin
        elif version == "LB": c0 = (m*omega)**2 - RH
        
        omegaD = 1.0
        if   rama == 0 : w_l = (-c1 + np.sqrt(np.complex128(c1**2-4*c2*c0)))/(2*c2)/(m*omegaD)
        elif rama == 1 : w_l = (-c1 - np.sqrt(np.complex128(c1**2-4*c2*c0)))/(2*c2)/(m*omegaD)
        
        w_M[i,:] = w_l
        
    return w_M


def get_w_LS_cooling(krR,n_kr,nx,beta,theta,
                     r,m,gamma,omega,kappa,cs,Q):
    
    if beta == 0: w_M = np.zeros((2,n_kr,nx),dtype=complex)
    else        : w_M = np.zeros((3,n_kr,nx),dtype=complex)
        
    omegaD = 1.0
    for i in range(0,n_kr):
        kr  = np.abs(krR[i]/r)
        
        f_div = -1j*beta
        cw0 = -1j/Q/(f_div)*(-1j*Q*gamma*kappa**2*omega - m*Q*beta*gamma*kappa**2*omega + 1j*m**2*Q*gamma*omega**3 + m**3*Q*beta*gamma*omega**3 + 2*1j*gamma*kappa*omega*cs*kr + 2*m*beta*gamma*kappa*omega*cs*kr - m*Q*beta*gamma*omega*cs**2*kr**2 - 1j*Q*theta*omega*cs**2*kr**2)
        cw1 = -1j/Q/(f_div)*(Q*beta*gamma*kappa**2 - 2*1j*m*Q*gamma*omega**2 - 3*m**2*Q*beta*gamma*omega**2 - 2*beta*gamma*kappa*cs*kr + Q*beta*gamma*cs**2*kr**2)
        cw2 = -1j/Q/(f_div)*(1j*Q*gamma*omega + 3*m*Q*beta*gamma*omega)
        cw3 = 1j/(f_div)*beta*gamma*np.ones(nx,dtype=complex)
        
        if beta == 0.0:
            for j in range(0,nx):
                roots = np.roots([cw2[j],cw1[j],cw0[j]])
                for l in range(0,2): w_M[l,i,j] = roots[l]#/(m*omegaD)
        else:
            for j in range(0,nx):
                roots = np.roots([cw3[j],cw2[j],cw1[j],cw0[j]])
                for l in range(0,3): w_M[l,i,j] = roots[l]#/(m*omegaD)

    return w_M

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - #
# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - #

def Eq_M99(krR,n_kr,nx,r,m,G,sigma0,omega,domega_dr,kappa,cs,Q):
    E11_M   = np.zeros((n_kr,nx),dtype=complex)
    E12_M   = np.zeros((n_kr,nx),dtype=complex)
    E13_M   = np.zeros((3,n_kr,nx),dtype=complex)
    E16_M   = np.zeros((n_kr,nx),dtype=complex)

    for i in range(0,n_kr):
        kr      = krR[i]/r
        
        k_crit  = kappa**2/(2*np.pi*G*sigma0)
        kr_hat  = (kr**2 + m**2/r**2)**(1/2)
        eta     = k_crit/np.abs(kr)
        eta_hat = k_crit/kr_hat

        T1     = -(2*m*omega/(kappa*r))**2*domega_dr*(r/omega)
        J2     = T1/k_crit**2
        # - -  - -  - -  - -  - -  - -  - -  - - #

        s   = 2/kappa*np.sqrt(np.complex128(-omega*r*domega_dr))
        a   = cs
        eps = 1/(kr_hat*r*eta_hat)

        # - -  - -  - -  - -  - -  - -  - -  - - #
        E11_1 = 1 + (Q**2/(4*eta_hat**2) - 1/eta_hat)*(1 + J2*eta_hat**2)
        E11_M[i,:] = E11_1

        # - -  - -  - -  - -  - -  - -  - -  - - #
        E12_1 = (Q**2/(4*eta_hat**2) - 1/eta_hat)*((Q**2/(4*eta_hat**2) - 1/eta_hat) - 4*J2*eta_hat**2)
        E12_M[i,:] = E12_1

        # - -  - -  - -  - -  - -  - -  - -  - - #
        E13_1 = 1/eta_hat
        E13_2 = Q**2/(4*eta_hat**2)
        E13_3 = 1/eta_hat + 4*J2*eta_hat**2
        
        E13_M[0,i,:] = E13_2/E13_1
        E13_M[1,i,:] = E13_3/E13_2

        # - -  - -  - -  - -  - -  - -  - -  - - #
        E16_1 = a/(kappa*r)
        E16_2 = 2*s*m/(kr**2*r**2+m**2)
        
        E16_M[i,:] = E16_2/E16_1
    
    E13_M[2,:,:] = ((E13_M[0] > 1.0) & (E13_M[1] > 1.0)).astype(int)
    
    return E11_M,E12_M,E13_M,E16_M

def get_w_SOE(vT1,vT2,vT3,vY1,vY2,vY3,
              krR,n_kr,nx,m,r,omega,kappa,sigma0,cs,Q,dsigma0_dr,domega_dr,dkappa_dr):
    w_M     = np.zeros((5,n_kr,nx),dtype=complex)
    w_M_min = np.zeros((n_kr,nx),dtype=complex)
    w_M_abs = np.zeros((n_kr,nx),dtype=complex)
    
    omegaD = 1.0
    T1 = -(2*m*omega/(kappa*r))**2*domega_dr*(r/omega)
    T2 = 4*omega*m/kappa**2/r*dkappa_dr
    T3 = 2*omega*m/r/kappa*(-1/r+2*dkappa_dr/kappa-dsigma0_dr/sigma0)
    Y1 = 1/r +dsigma0_dr/sigma0 - 2*dkappa_dr/kappa
    Y2 = -2*m*domega_dr
    Y3 = -2/kappa*dkappa_dr
    
    if vT1 == 0: T1 = 0.0
    if vT2 == 0: T2 = 0.0    
    if vT3 == 0: T3 = 0.0
    if vY1 == 0: Y1 = 0.0
    if vY1 == 0: Y2 = 0.0
    if vY1 == 0: Y3 = 0.0
        
    for i in range(0,n_kr):
        kr  = krR[i]/r
        
        x   = kr**2 + m**2/r**2
        phi = -2*cs*kappa/Q/np.sqrt(np.complex128(x)) + cs**2
        C2  = -kappa**2
        
        cv0 = T3*phi
        cv1 = C2 - T1*phi - x*phi + 1j*kr*Y1*phi
        cv2 = T2*phi - T3*phi + 1j*kr*Y2*phi
        cv3 = -2*C2+x*phi - 1j*kr*Y1*phi + 1j*kr*Y3*phi
        cv4 = np.zeros(nx,dtype=complex)
        cv5 = C2
        
        roots_l = []
        for j in range(0,nx):
            roots_v    = np.roots([cv5[j],cv4[j],cv3[j],cv2[j],cv1[j],cv0[j]])
            roots      = [(xi*kappa[j] + m*omega[j]) for xi in roots_v]
            
            for l in range(0,5): w_M[l,i,j] = roots[l]/omegaD
            
            #This filter to take the min real part of omega non negative
            roots_non_negative_real = [z for z in roots if z.real >= 0]
            roots_min = min(roots_non_negative_real, key=lambda z: z.real)
            w_M_min[i,j] = roots_min/omegaD
            
            roots_min_abs = min(roots, key=abs)
            w_M_abs[i,j]  = roots_min_abs/omegaD


    return w_M#,w_M_min,w_M_abs

def get_w_M99_E10(krR,n_kr,nx,r,m,G,sigma0,omega,domega_dr,kappa,Q):
    w_M   = np.zeros((4,n_kr,nx),dtype=complex)
    
    for i in range(0,n_kr):
        kr = krR[i]/r
        
        k_crit  = kappa**2/(2*np.pi*G*sigma0)
        kr_hat  = (kr**2 + m**2/r**2)**(1/2)
        eta_hat = k_crit/kr_hat

        T1     = -(2*m*omega/(kappa*r))**2*domega_dr*(r/omega)
        J2     = T1/k_crit**2
        
        alpha  = (Q**2/4/eta_hat**2 - 1/eta_hat)
        D      = alpha*(alpha - 4*J2*eta_hat**2)
        
        nu2_p = 1 + 1/2*(alpha + np.sqrt(np.complex128(D)))
        nu2_m = 1 + 1/2*(alpha - np.sqrt(np.complex128(D)))
        
        w_M[0,i,:] = m*omega + kappa*np.sqrt(np.complex128(nu2_p))
        w_M[1,i,:] = m*omega + kappa*np.sqrt(np.complex128(nu2_m))
        w_M[2,i,:] = m*omega - kappa*np.sqrt(np.complex128(nu2_p))
        w_M[3,i,:] = m*omega - kappa*np.sqrt(np.complex128(nu2_m))

    #In this way we do not mix branches.
    return w_M

def get_w_M99_E15(krR,n_kr,nx,r,m,G,sigma0,omega,domega_dr,kappa,Q,cs):
    w_M   = np.zeros((4,n_kr,nx),dtype=complex)
    
    for i in range(0,n_kr):
        kr = krR[i]/r
        
        k_crit  = kappa**2/(2*np.pi*G*sigma0)
        eta     = k_crit/np.abs(kr)
        kr_hat  = (kr**2 + m**2/r**2)**(1/2)
        eta_hat = k_crit/kr_hat
        
        s   = 2/kappa*np.sqrt(np.complex128(-omega*r*domega_dr))
        s2  = -4*omega*r*domega_dr/kappa**2
        eps = 1/(kr_hat*r*eta_hat)
        a   = kappa*r*Q*eps/2
        #a = cs
    
        b = -(2 + a**2*kr_hat**2/kappa**2)
        c = 1+ a**2*(kr_hat**2 + s**2*m**2/r**2)/kappa**2 
    
        nu2_p = 1/2 * (-b + np.sqrt(np.complex128(b**2-4*c)))
        nu2_m = 1/2 * (-b - np.sqrt(np.complex128(b**2-4*c)))

        w_M[0,i,:] = m*omega + kappa*np.sqrt(np.complex128(nu2_p))
        w_M[1,i,:] = m*omega + kappa*np.sqrt(np.complex128(nu2_m))
        w_M[2,i,:] = m*omega - kappa*np.sqrt(np.complex128(nu2_p))
        w_M[3,i,:] = m*omega - kappa*np.sqrt(np.complex128(nu2_m))

    return w_M

def get_eta_K15_E15(nx,m,G,r,omega,kappa,domega_dr,sigma0,Q):

    k_crit  = kappa**2/(2*np.pi*G*sigma0)
    T1      = -(2*m*omega/(kappa*r))**2*domega_dr*(r/omega)
    J2      = T1/k_crit**2

    ceta0 = -Q**4
    ceta1 = 6*Q**2
    ceta2 = -8*np.ones(nx,dtype=complex)
    ceta3 = np.zeros(nx,dtype=complex)
    ceta4 = np.zeros(nx,dtype=complex)
    ceta5 = 16*J2

    roots_eta_M = np.zeros((5,nx),dtype=complex)
    for j in range(0,nx):
        roots_eta = np.roots([ceta5[j],ceta4[j],ceta3[j],ceta2[j],ceta1[j],ceta0[j]])
        for l in range(0,5): roots_eta_M[l,j] = roots_eta[l]
    
    return roots_eta_M


def get_LB_RHS(krR,n_kr,nx,
               r,m,omega,domega_dr,kappa,cs,Q):
    
    RHS_M = np.zeros((n_kr,nx),dtype=complex)
    
    for i in range(0,n_kr):
        kr = krR[i]/r
        
        T1 = -(2*m*omega/(kappa*r))**2*domega_dr*(r/omega)
        X  = T1/(kr**2+m**2/r**2)
        RHS = kappa**2 + (kr**2+m**2/r**2)*cs**2*(1+X) - 2*cs*kappa/Q*np.sqrt(np.complex128((kr**2+m**2/r**2)))*(1+X)
        
        RHS_M[i,:] = RHS
        
    return RHS_M
