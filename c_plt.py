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

colors  = plt.get_cmap('tab10').colors

#os.getcwd()
#os.chdir('/Users/jmgarrido/Desktop/Projects/SPIRALS/CODE')
#os.getcwd()

import f_functions as func

import c_dps as cdps
import c_plt as cplt
import c_eqs as ceqs

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - #
# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - #

def plot_background(r,sigma0,cs,omega,kappa,Q):
    plt.figure(figsize=(2.4*4,2.6),dpi=300)
    
    plt.subplot(1,4,1) ; plt.plot(r,sigma0) ; plt.xscale("log") ; plt.title(r"$\Sigma$") ; plt.xlabel(r"$r$");plt.grid()
    plt.subplot(1,4,2) ; plt.plot(r,cs)     ; plt.xscale("log") ; plt.yscale("log") ; plt.title(r"$c_s$") ; plt.xlabel(r"$r$");plt.grid()
    plt.subplot(1,4,3) ; plt.plot(r,omega)  ; plt.plot(r,kappa) ; plt.xscale("log") ; plt.yscale("log") ; plt.title(r"$\Omega, \;\;\kappa$") ; plt.xlabel(r"$r$");plt.grid()
    plt.subplot(1,4,4) ; plt.plot(r,Q)      ; plt.xscale("log") ; plt.yscale("log") ; plt.axhline(1.0,lw=0.3,c="k",ls="--") ; plt.title(r"$Q$") ; plt.xlabel(r"$r$");plt.grid()
    plt.grid()
    plt.tight_layout()

def plot_simple_plot(x,y,x_label,y_label,labels=None):
    markers = ["1","2","3","4","x","o","s","P"]
    n_plots = len(x)

    if labels == None: labels_l = [None]*n_plots
    else: labels_l = labels
    
    plt.figure(figsize=(1.5,1.4),dpi=300)
    for i in range(0,n_plots): plt.plot(x[i],y[i],"-"+markers[i],lw=0.3,ms=5,mew=0.3,color=colors[i],markevery=5,label=labels_l[i])
    
    if labels != None : plt.legend(fontsize=5)

    plt.xlabel(x_label)
    plt.ylabel(y_label)


def plot_evals_evec(n_eval,e_val_r,e_val_i,e_vec,
                    m,r,omega,kappa,Q):

    plt.figure(figsize=(3.2*2,3.0*1),dpi=300)

    ni = n_eval

    # - - - - - - - - - - - - - - - - - - - - #
    # Map eigenvalues
    plt.subplot(1,2,1)

    # Plot
    plt.scatter(e_val_r    ,-e_val_i    ,marker="1",lw=0.5,s=20,zorder=2,color="teal",label=r"$m=$"+str(int(m)))
    plt.scatter(e_val_r[ni],-e_val_i[ni],marker="o",lw=0.8,s=20,zorder=3,color="darkslateblue",facecolor="none")

    # Options
    plt.axvline(np.min(omega) ,color="black",lw=0.2)
    plt.axvline(np.max(omega),color="black",lw=0.2)
    #plt.xlim(np.min(omega)/1.4,np.max(omega)*1.4)
    #plt.ylim(np.min(-e_val_i)/10,np.max(-e_val_i)*10)
    #plt.ylim(1e-5,np.max(-e_val_i)*10)
    plt.xlabel(r"$\Omega_p$")
    plt.ylabel(r"$\gamma_p$")
    plt.xscale("log")
    plt.yscale("log")
    #plt.xscale("symlog",linthresh=1e-6)
    #plt.yscale("symlog",linthresh=1e-25)
    plt.legend(loc=2,fontsize=4)
    plt.grid(lw=0.3,zorder=1)
    
    # - - - - - - - - - - - - - - - - - - - - #
    # Plot eigenvector
    plt.subplot(1,2,2)
    
    #Plot
    plt.plot(r,e_vec[ni].real   ,lw=1.2,color="darkslateblue")
    plt.plot(r,e_vec[ni].imag   ,lw=1.2,color="coral")
    plt.plot(r,np.abs(e_vec[ni]),lw=1.0,color="black",ls="dashed")
    #plt.plot(r,e_vec[ni].real/sigma0,lw=0.6,color="darkslateblue") #remember call sigma0
    #plt.plot(r,e_vec[ni].imag/sigma0,lw=0.6,color="coral") #remember call sigma0

    # Options
    res_options = [["black"         ,"dashed"], #BC
                   ["midnightblue" ,"solid"  ], #LR
                   ["lightseagreen","dashed" ], #QB
                   ["black"        ,"solid"  ]] #CR
    
    omegap         = e_val_r[ni]
    turning_points = list(ceqs.get_turning_points(omegap,m,r,omega,kappa,Q)) #r_IBC,r_ILR,r_IQB,r_CR,r_OQB,r_OLR,r_OBC
    
    for i in range(0,len(turning_points)//2+1): 
        if i == 3: plt.axvline(turning_points[i],lw=1.0,color=res_options[i][0],ls=res_options[i][1],zorder=0)
        else:
            plt.axvline(turning_points[i]  ,lw=1.0,color=res_options[i][0],ls=res_options[i][1],zorder=0)
            plt.axvline(turning_points[6-i],lw=1.0,color=res_options[i][0],ls=res_options[i][1],zorder=0)
        

    plt.xscale("log")
    plt.xlabel(r"$r$")
    plt.ylabel(r"$\sigma_1$")
    #plt.ylabel(r"$S = \sigma_1/\sigma_0$")
    plt.grid(lw=0.3,zorder=1)
    #plt.title("$m=$"+str(m)+"  "+r"$\Omega_p/\Omega_D$ = "+str(round(w.real/m/omegaD,3))+"  "+r"$\gamma_p/\Omega_D=$"+str(round(w.imag/omegaD,3)))

    plt.tight_layout()


def plot_contour_evec(Z_l,e_val_r_glob,e_val_i_glob,e_vec_glob,kr_lim,nl,
                      X,Y,r,m,sigma0,omega,kappa,Q):

    #nl       = 40
    nl       = nl
    omegaD   = 1.0
    plot_global_results = True
    turning_points = list(ceqs.get_turning_points(e_val_r_glob,m,r,omega,kappa,Q)) #r_IBC,r_ILR,r_IQB,r_CR,r_OQB,r_OLR,r_OBC
    res_levels = turning_points
    res_options = [ ["black"         ,"dashed"], #BC
                    ["midnightblue" ,"solid"  ], #LR
                    ["lightseagreen","dashed" ], #QB
                    ["black"        ,"solid"  ], #CR
                    ["lightseagreen","dashed" ], #QB
                    ["midnightblue" ,"solid"  ], #LR
                    ["black"         ,"dashed"]] #BC 
    
    #res_colors = ["midnightblue","lightseagreen","black","lightseagreen","midnightblue"]
    #res_lss    = ["solid","dashed","solid","dashed","solid"]

    #Figure options
    fig, axes = plt.subplots(2,2,gridspec_kw={'height_ratios': [2, 1]},figsize=(6.0,4.8),dpi=300)
    plt.subplots_adjust(left=0.08, bottom=0.08, right=1.-0.02, top=1-0.01, wspace=0.06, hspace=0.08)
    ax        = axes.flatten()
    dark_cmap = ListedColormap(plt.get_cmap("RdBu")(np.linspace(0, 1, 48))[:, :3] *0.95) #:3 no cambia alpha
    for i in range(0,4): ax[i].label_outer() #This must be here to dont break the framing.

    # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - #
    # Plot contourplot 
    for i,Z in enumerate(Z_l):
        # Pcolormesh
        Zlth =  np.mean(np.abs(Z))/1e3
        Zmin = -np.abs(np.max(Z))*1e2
        Zmax =  np.abs(np.max(Z))*1e2
        
        im = ax[i].pcolormesh(X, Y, Z, cmap=dark_cmap, norm=SymLogNorm(linthresh=Zlth, linscale=1.0, vmin=Zmin, vmax=Zmax))
        cbar = fig.colorbar(im, ax=ax[i], orientation='horizontal',location="top",pad=0.02,aspect=40)
        cbar.set_label(r"$\Omega_p/\Omega_D$")    
        
        # Contours
        Zlth_c    =  np.min(np.abs(Z)[np.abs(Z) != 0])/1e4
        Zmax_c    =  np.abs(np.max(Z))
        n_levels  = np.concatenate([-np.logspace(np.log10(Zmax_c),np.log10(Zlth_c),nl),np.logspace(np.log10(Zlth_c),np.log10(Zmax_c),nl)])

        CS = ax[i].contour(X,Y,Z,levels=n_levels,colors="whitesmoke",linewidths=0.2,linestyles="solid")

        # Global contour
        if plot_global_results == True: 
            ax[i].contour(X,Y,Z,levels=[e_val_r_glob/omegaD],colors='whitesmoke',linewidths=1.5,linestyles="solid")
            ax[i].contour(X,Y,Z,levels=[e_val_r_glob/omegaD],colors='lawngreen',linewidths=1.2,linestyles="dashed")

        # Plots
        #ax[i].plot(r,kappa/Q/cs*r) #kr_max
        #ax[i].plot(r,r/cs) #soundwaves kr

        #if extra_1.any() != None or extra_2.any() != None:
        #    ax[i].plot(r,extra_1) 
        #    ax[i].plot(r,extra_2) 

        # Options
        if i == 0 : ax[i].set_ylabel(r"$k_{\rm r}\cdot r$");
        ax[i].set_xscale("log")
        ax[i].set_ylim(-kr_lim,kr_lim)

    # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - #
    # Plot eigenvector   

    for i in range(2,4):
        ax[i].plot(r,e_vec_glob.real/sigma0,lw=0.7,zorder=12,color="darkslateblue",label=r"$\mathcal{Re}$")
        ax[i].plot(r,e_vec_glob.imag/sigma0,lw=0.7,zorder=12,color="coral",label=r"$\mathcal{Im}$")

        #Options
        ax[i].figure.draw_without_rendering()
        sci=ax[i].yaxis.get_major_formatter().get_offset()
        ax[i].set_xscale("log")
        
        z_max = np.max([np.abs(e_vec_glob.real/sigma0),np.abs(e_vec_glob.imag/sigma0)])
        if i == 2: ax[i].set_ylabel(r"$S = \sigma_1/\sigma_0$")
        ax[i].set_ylim(-z_max,z_max)
        ax[i].set_xlabel(r"$r$")
    
    ax[2].legend(loc=1,frameon=True,facecolor="white",
                framealpha=1.0,edgecolor="white",borderpad=0.3,fontsize=5)

    for i in range(0,4):
        ax[i].set_xlim(r[0],r[-1])
        for j in range(0,len(res_levels)):
            contornos = ax[i].axvline(res_levels[j],color=res_options[j][0],ls=res_options[j][1],lw=1.2,zorder=10)
            legend_lines = [Line2D([0],[0],c=res_options[0][0],ls=res_options[0][1],lw=1.2,label="IBC/OBC"),
                            Line2D([0],[0],c=res_options[1][0],ls=res_options[1][1],lw=1.2,label="ILR/OLR"),
                            Line2D([0],[0],c=res_options[2][0],ls=res_options[2][1],lw=1.2,label="IQB/OQB"),
                            Line2D([0],[0],c=res_options[3][0],ls=res_options[3][1],lw=1.2,label="CR"     ),
                            Line2D([0],[0],c="lawngreen",ls="dashed",lw=1.2,label="Global"     )]
            
    ax[0].legend(handles=legend_lines,loc=2,frameon=True,facecolor="white",
                framealpha=1.0,edgecolor="white",borderpad=0.3,fontsize=5)
    
    ax[3].set_title(r"$m=$"+str(m)+",  "+r"$\Omega_p/\Omega_D = $"+str(round(e_val_r_glob/omegaD,6))+",  "+r"$\gamma_p/\Omega_D = $"+str(round(e_val_i_glob/omegaD,10)),pad=0.3)
            #plt.tight_layout();
            
    #plt.savefig("/Users/jmgarrido/Desktop/Projects/SPIRALS/PAPER/GLOBAL/"+"LS_"+str(file_name)+".png");





def getranges(Z):
    vmin, vmax = np.percentile(Z, [10, 80])
    levels = np.linspace(vmin, vmax, 21)
    return levels, vmin, vmax

def plot_contour(Z_l,e_val_r_glob,e_val_i_glob,e_vec_glob,kr_lim,
                 X,Y,r,m,sigma0,omega,kappa,Q):

    nl       = 40
    omegaD   = 1.0
    plot_global_results = False
    turning_points = list(get_turning_points(e_val_r_glob,m,r,omega,kappa,Q)) #r_IBC,r_ILR,r_IQB,r_CR,r_OQB,r_OLR,r_OBC
    res_levels = turning_points
    res_options = [ ["black"         ,"dashed"], #BC
                    ["midnightblue" ,"solid"  ], #LR
                    ["lightseagreen","dashed" ], #QB
                    ["black"        ,"solid"  ], #CR
                    ["lightseagreen","dashed" ], #QB
                    ["midnightblue" ,"solid"  ], #LR
                    ["black"         ,"dashed"]] #BC 
    
    #Figure options
    fig, axes = plt.subplots(1,2,figsize=(6.0,4.8),dpi=300)
    plt.subplots_adjust(left=0.08, bottom=0.08, right=1.-0.02, top=1-0.01, wspace=0.06, hspace=0.08)
    ax        = axes.flatten()
    dark_cmap = ListedColormap(plt.get_cmap("RdBu")(np.linspace(0, 1, 48))[:, :3] *0.95) #:3 no cambia alpha
    for i in range(0,2): ax[i].label_outer() #This must be here to dont break the framing.

    # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - #
    # Plot contourplot 
    for i,Z in enumerate(Z_l):
        # Pcolormesh
        Zlth =  np.mean(np.abs(Z))/1e4
        Zmin = -np.abs(np.max(Z))*1e2
        Zmax =  np.abs(np.max(Z))*1e2
        vmin, vmax = np.percentile(Z, [10, 80])
        levels = np.linspace(vmin, vmax, 21)

        #im = ax[i].pcolormesh(X, Y, Z, cmap=dark_cmap, norm=SymLogNorm(linthresh=Zlth, linscale=1.0, vmin=Zmin, vmax=Zmax))
        #im = ax[i].pcolormesh(X, Y, np.log10(Z), cmap=dark_cmap)
        im = ax[i].pcolormesh(X, Y, np.log10(Z), cmap=dark_cmap,vmin=np.log10(vmin),vmax=np.log10(vmax))
        cbar = fig.colorbar(im, ax=ax[i], orientation='horizontal',location="top",pad=0.02,aspect=40)
        cbar.set_label(r"$\Omega_p/\Omega_D$")    
        
        # Contours
        #Zlth_c    =  np.min(np.abs(Z)[np.abs(Z) != 0])/1e4
        #Zmax_c    =  np.abs(np.max(Z))
        #n_levels  = np.concatenate([-np.logspace(np.log10(Zmax_c),np.log10(Zlth_c),nl),np.logspace(np.log10(Zlth_c),np.log10(Zmax_c),nl)])

        #CS = ax[i].contour(X,Y,Z,levels=n_levels,colors="whitesmoke",linewidths=0.2,linestyles="solid")
        CS = ax[i].contour(X,Y,Z,levels=nl,colors="whitesmoke",linewidths=0.2,linestyles="solid")

        # Global contour
        if plot_global_results == True: 
            ax[i].contour(X,Y,Z,levels=[e_val_r_glob/omegaD],colors='whitesmoke',linewidths=1.5,linestyles="solid")
            ax[i].contour(X,Y,Z,levels=[e_val_r_glob/omegaD],colors='lawngreen',linewidths=1.2,linestyles="dashed")

        # Plots
        #ax[i].plot(r,kappa/Q/cs*r) #kr_max
        #ax[i].plot(r,r/cs) #soundwaves kr
    
        # Options
        if i == 0 : ax[i].set_ylabel(r"$k_{\rm r}\cdot r$")
        ax[i].set_xlabel(r"$r$")
        ax[i].set_xscale("log")
        ax[i].set_ylim(-kr_lim,kr_lim)


def plot_evals_beta(beta_l,n_eval_beta,
                    nx,m ,rin,rD,spacing,sigma_case,Ms,Md,Qs,eta0,gammap,expantion,theta,BC):
    e_val_r_beta_l = []
    e_val_i_beta_l = []
    e_vec_beta_l   = []
    plt.figure(figsize=(3.2,3.2),dpi=300)
    for i,beta_i in enumerate(beta_l): 
        file_name_beta = func.call_fname(nx,m ,rin,rD,spacing,sigma_case,Ms,Md,Qs,eta0,gammap,beta_i,expantion,theta,BC) #; print("\n",file_name,"\n")    
        
        e_val_r,e_val_i,e_vec = ceqs.call_eval_evec(nx,m,file_name_beta,1)
        
        markers = ["1","2","3","4","x","1","2","3","4"]
    
        plt.scatter(e_val_r,-e_val_i,marker=markers[i],lw=0.5,s=30,zorder=2,color=colors[i],label=r"$\beta=$"+str(beta_i))
        plt.scatter(e_val_r[n_eval_beta[i]],-e_val_i[n_eval_beta[i]],marker="o",lw=0.8,s=20,zorder=3,color=colors[i],facecolor="none")

        e_val_r_beta_l.append(e_val_r[n_eval_beta[i]])
        e_val_i_beta_l.append(e_val_i[n_eval_beta[i]])
        e_vec_beta_l.append(e_vec[n_eval_beta[i]])
        
    # Options
    #plt.axvline(np.min(omega) ,color="black",lw=0.2)
    #plt.axvline(np.max(omega),color="black",lw=0.2)

    plt.xlabel(r"$\Omega_p$")
    plt.ylabel(r"$\gamma_p$")
    plt.xscale("log")
    plt.yscale("log")
    plt.ylim(1e-2,1e1)
    #plt.xscale("symlog",linthresh=1e-6)
    #plt.yscale("symlog",linthresh=1e-25)
    plt.legend(loc=2,fontsize=4)
    plt.grid(lw=0.3,zorder=1)

    return np.asarray(e_val_r_beta_l),np.asarray(e_val_r_beta_l),np.asarray(e_vec_beta_l)


def plot_contour_simple(n_plots,Z,n_levels,X,Y,r,
                        omegap_contours,
                        arrays_y,
                        limits,type_lim="symlog",vmin_l=None,vmax_l=None,vlth_l=None):
    
        
    cmap = ListedColormap(plt.get_cmap("RdBu")(np.linspace(0, 1, 64))[:, :3] *1.0) #:3 no cambia alpha

    # Pre-options        
    if n_plots == 1: Z = [Z]
    if limits == False: vmin_l,vmax_l,vlth_l = [None]*n_plots,[None]*n_plots,[None]*n_plots
    else: 
        if type_lim == "lin" or type_lim == "log" or type_lim == "bin": vlth_l = [None]*n_plots

    # Figure
    if n_plots == 1.0: fig, ax = plt.subplots(1,n_plots,figsize=(2.4*n_plots,2.8),dpi=200)
    else: fig, ax = plt.subplots(1,n_plots,figsize=(2.4*n_plots,2.8),dpi=300)     
    
    plt.subplots_adjust(left=0.08, bottom=0.08, right=1.-0.02, top=1-0.01, wspace=0.1, hspace=0.08)
    if n_plots == 1: ax = [ax]

    for i in range(0,n_plots):
        ax[i].label_outer() #This must be here to dont break the framing.
        
        # Limits
        Zmin,Zmax,Zlth = vmin_l[i],vmax_l[i],vlth_l[i]
        if Zlth == None: Zlth = np.mean(np.abs(Z))/5e1
        if Zmin == None: Zmin = -np.abs(np.max(Z))*2e1
        if Zmax == None: Zmax =  np.abs(np.max(Z))*2e1

        # Pcolormesh
        if type_lim == "symlog":
            im   = ax[i].pcolormesh(X,Y,Z[i],cmap=cmap,norm=SymLogNorm(linthresh=Zlth, linscale=1, vmin=Zmin, vmax=Zmax))
        elif type_lim == "log":
            im   = ax[i].pcolormesh(X,Y,np.log10(Z[i]),cmap=cmap,vmin=np.log10(Zmin),vmax=np.log10(Zmax))
        elif type_lim == "lin" or type_lim == "bin":
            im   = ax[i].pcolormesh(X,Y,Z[i],cmap=cmap,vmin=Zmin,vmax=Zmax)

        cbar = fig.colorbar(im, ax=ax[i], orientation='horizontal',location="top",pad=0.02,aspect=40)
        #cbar.set_label(r"$\Omega_p/\Omega_D$")    
        
        # Contours
        CS = ax[i].contour(X,Y,Z[i],levels=n_levels,colors='black',linewidths=0.1)
        
        if omegap_contours != None: 
            ax[i].contour(X,Y,Z[i],levels=omegap_contours,colors='whitesmoke',linewidths=1.5,linestyles="solid")
        if arrays_y != None:
            for arrays_y_i in arrays_y:
                ax[i].plot(r,arrays_y_i,lw=0.7,color="coral",ls="dashed")

        # Figure Optinos    
        ax[i].set_xlabel(r"$r$")
        if i == 0: ax[i].set_ylabel(r"$k_{\rm r}\cdot r$")
        ax[i].set_ylim(-np.max(Y),np.max(Y))
        ax[i].set_xscale("log")
    

        