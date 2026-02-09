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

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - #
# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - #

def f_n(array, value): return (np.abs(array - value)).argmin()

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - #
# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - #

def call_eval_evec(nx,m,file_name,sort_option):

    e_val_r,e_val_i = np.loadtxt("./folder_eval/"+str(file_name)+".txt").T #omegap,gamma sin unidades
    e_vec = np.fromfile("./folder_evec/"+str(file_name)+".dat",dtype=complex).reshape(int(len(e_val_r)),int(nx))
    
    if sort_option == 0: pass #sort by small Op to large
    else: #sort by large gp to small gp
        combinado = sorted(zip(e_val_r, e_val_i, e_vec), key=lambda x: x[1], reverse=False)
        e_val_r, e_val_i, e_vec = zip(*combinado)
        e_val_r = np.asarray(e_val_r)
        e_val_i = np.asarray(e_val_i)
        e_vec   = np.asarray(e_vec)
    
    return e_val_r,e_val_i,e_vec


def call_eval_evec_beta(nx,m,file_name,sort_option):

    e_val_r,e_val_i = np.loadtxt("./folder_eval/"+str(file_name)+".txt").T #omegap,gamma sin unidades
    e_vec = np.fromfile("./folder_evec/"+str(file_name)+".dat",dtype=complex).reshape(int(len(e_val_r)),int(nx))
    evec = 0
    if sort_option == 0: pass #sort by small Op to large
    else: #sort by large gp to small gp
        combinado = sorted(zip(e_val_r, e_val_i, e_vec), key=lambda x: x[1], reverse=False)
        e_val_r, e_val_i, e_vec = zip(*combinado)
        e_val_r = np.asarray(e_val_r)
        e_val_i = np.asarray(e_val_i)
        e_vec   = np.asarray(e_vec)
    
    return e_val_r,e_val_i,e_vec


def get_turning_points(omegap,m,r,omega,kappa,Q):
    r_CR  = r[f_n(omegap,omega)]

    if m == 1: r_ILR = np.nan
    else     : r_ILR = r[f_n(omegap,(omega-kappa/m))]

    r_OLR = r[f_n(omegap,(omega+kappa/m))]
    r_IQB = r[f_n(omegap,(omega-kappa/m*(1-1/Q**2)**(1/2)))]
    r_OQB = r[f_n(omegap,(omega+kappa/m*(1-1/Q**2)**(1/2)))]

    r_IBC = r[0]
    r_OBC = r[-1]
    
    return r_IBC,r_ILR,r_IQB,r_CR,r_OQB,r_OLR,r_OBC


from scipy.optimize import linear_sum_assignment

def sort_branches(br_0,br_1,br_2,len_n): #len_n indicate nx or n_kr, and depend by sort x or y
    soluciones = []
    for i in range(0,len_n):
        soluciones.append([br_0[i],br_1[i],br_2[i]])

    num_r      = len(soluciones)
    num_raices = len(soluciones[0])
    
    ramas = np.zeros((num_raices, num_r), dtype=complex)
    ramas[:, 0] = soluciones[0]

    for i in range(1, num_r):
        anteriores = ramas[:, i-1]   
        
        actuales = np.array(soluciones[i])
        
        C = np.abs(anteriores[:, None] - actuales[None, :])
        
        fila, col = linear_sum_assignment(C)
        
        ramas[:, i] = actuales[col]
    
    return ramas


def sort_3_matrix(Z):

    n_kr = Z.shape[1]
    nx   = Z.shape[2]

    M0,M1,M2 = Z[0],Z[1],Z[2]

    #Sort in X
    M_sort_x = np.zeros((3,n_kr,nx),dtype=complex)
    M_sort_y = np.zeros((3,n_kr,nx),dtype=complex)
    
    for i in range(0,n_kr):
        br_0_x,br_1_x,br_2_x  = M0[i],M1[i],M2[i]
        
        ramas = sort_branches(br_0_x,br_1_x,br_2_x,nx)

        M_sort_x[0,i,:] = ramas[0]
        M_sort_x[1,i,:] = ramas[1]
        M_sort_x[2,i,:] = ramas[2]

    #Sort in Y
    M0_y,M1_y,M2_y = M_sort_x[0],M_sort_x[1],M_sort_x[2]
    
    for i in range(0,nx):
        br_0_y,br_1_y,br_2_y = M0_y[:,i],M1_y[:,i],M2_y[:,i]

        ramas = sort_branches(br_0_y,br_1_y,br_2_y,n_kr)

        M_sort_y[0,:,i] = ramas[0]
        M_sort_y[1,:,i] = ramas[1]
        M_sort_y[2,:,i] = ramas[2]
        
    return M_sort_y



def sort_branches_5(br_0,br_1,br_2,br_3,br_4,len_n): #len_n indicate nx or n_kr, and depend by sort x or y
    soluciones = []
    for i in range(0,len_n):
        soluciones.append([br_0[i],br_1[i],br_2[i],br_3[i],br_4[i]])

    num_r      = len(soluciones)
    num_raices = len(soluciones[0])
    
    ramas = np.zeros((num_raices, num_r), dtype=complex)
    ramas[:, 0] = soluciones[0]

    for i in range(1, num_r):
        anteriores = ramas[:, i-1]   
        
        actuales = np.array(soluciones[i])
        
        C = np.abs(anteriores[:, None] - actuales[None, :])
        
        fila, col = linear_sum_assignment(C)
        
        ramas[:, i] = actuales[col]
    
    return ramas




def sort_5_matrix(Z):

    n_kr = Z.shape[1]
    nx   = Z.shape[2]

    M0,M1,M2,M3,M4 = Z[0],Z[1],Z[2],Z[3],Z[4]

    #Sort in X
    M_sort_x = np.zeros((5,n_kr,nx),dtype=complex)
    M_sort_y = np.zeros((5,n_kr,nx),dtype=complex)
    
    for i in range(0,n_kr):
        br_0_x,br_1_x,br_2_x,br_3_x,br_4_x  = M0[i],M1[i],M2[i],M3[i],M4[i]
        
        ramas = sort_branches_5(br_0_x,br_1_x,br_2_x,br_3_x,br_4_x,nx)

        M_sort_x[0,i,:] = ramas[0]
        M_sort_x[1,i,:] = ramas[1]
        M_sort_x[2,i,:] = ramas[2]
        M_sort_x[3,i,:] = ramas[3]
        M_sort_x[4,i,:] = ramas[4]

    #Sort in Y
    M0_y,M1_y,M2_y,M3_y,M4_y = M_sort_x[0],M_sort_x[1],M_sort_x[2],M_sort_x[3],M_sort_x[4]
    
    for i in range(0,nx):
        br_0_y,br_1_y,br_2_y,br_3_y,br_4_y = M0_y[:,i],M1_y[:,i],M2_y[:,i],M3_y[:,i],M4_y[:,i]

        ramas = sort_branches_5(br_0_y,br_1_y,br_2_y,br_3_y,br_4_y,n_kr)

        M_sort_y[0,:,i] = ramas[0]
        M_sort_y[1,:,i] = ramas[1]
        M_sort_y[2,:,i] = ramas[2]
        M_sort_y[3,:,i] = ramas[3]
        M_sort_y[4,:,i] = ramas[4] 
        
    return M_sort_y












