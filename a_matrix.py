import gc

import numpy as np

import f_functions as func
import f_expantion as expand
import f_potential as pot
import f_polinomio as poli

from scipy.linalg    import eig
from scipy.linalg    import inv



def run(nx,m,rin,rD,spacing,sigma_case,Ms,Md,Qs,file_name,eta0,gammap,beta,expantion,theta,BC,type_perturbation,type_keplerian,type_eigen,p,q):
    G  = 1.0

    r,sigma0,dsigma0_dr,dsigma02_dr2,cs,dcs_dr,dcs2_dr2,cs2,dcs2_dr,dcs22_dr2,omega,domega_dr,domega2_dr2,kappa,dkappa_dr = np.loadtxt("./folder_arrays/"+str(file_name)+".txt").T

    print("Calculating Matrices","\n")
    if beta == None: 
        if m == 0:
            if expantion == "VN":
                Y1,Y2,Y3,Y4,Y1w2,Y2w2,Y3w2,YBR1,YBR2,YBC1,YBC2,YBC3,YBR1w2,YBR2w2,YBC1w2,YBC2w2 = expand.call_s_4th_m0(nx,m,r,np.pi,G,sigma0,dsigma0_dr,dsigma02_dr2,cs,dcs_dr,dcs2_dr2,omega,domega_dr,kappa,dkappa_dr) 
            elif expantion == "DR":
                Y1,Y2,Y3,Y4,Y1w2,Y2w2,Y3w2,YBR1,YBR2,YBC1,YBC2,YBC3,YBR1w2,YBR2w2,YBC1w2,YBC2w2 = expand.call_s_2th_m0_DR(nx,m,r,np.pi,G,sigma0,dsigma0_dr,dsigma02_dr2,cs,dcs_dr,dcs2_dr2,omega,domega_dr,kappa,dkappa_dr) 
        else:
            if expantion == "VN":
                Y1,Y2,Y3,Y4,Y1w2,Y2w2,Y3w2,YBR1,YBR2,YBC1,YBC2,YBC3,YBR1w2,YBR2w2,YBC1w2,YBC2w2 = expand.call_s_5th(nx,m,r,np.pi,G,sigma0,dsigma0_dr,dsigma02_dr2,cs,dcs_dr,dcs2_dr2,omega,domega_dr,kappa,dkappa_dr) 
                YBT1,YBT2,YBT3 = expand.call_s_5th_TBC(nx,m,r,np.pi,G,sigma0,dsigma0_dr,dsigma02_dr2,cs,dcs_dr,dcs2_dr2,omega,domega_dr,kappa,dkappa_dr) 
            elif expantion == "DR":
                Y1,Y2,Y3,Y4,Y1w2,Y2w2,Y3w2,YBR1,YBR2,YBC1,YBC2,YBC3,YBR1w2,YBR2w2,YBC1w2,YBC2w2 = expand.call_s_3th_DR(nx,m,r,np.pi,G,sigma0,dsigma0_dr,dsigma02_dr2,cs,dcs_dr,dcs2_dr2,omega,domega_dr,kappa,dkappa_dr) 
            elif expantion == "AN":
                Y1,Y2,Y3,Y4,Y1w2,Y2w2,Y3w2,YBR1,YBR2,YBC1,YBC2,YBC3,YBR1w2,YBR2w2,YBC1w2,YBC2w2 = expand.call_s_5th(nx,m,r,np.pi,G,sigma0,dsigma0_dr,dsigma02_dr2,cs,dcs_dr,dcs2_dr2,omega,domega_dr,kappa,dkappa_dr)                 
                Y2 = [np.zeros(nx, dtype=complex) for _ in range(6)]

    else:
        if m == 0:
            if expantion == "V1":
                Y1,Y2,Y3,Y4,Y5,Y6,Y7,Y8,Y9,Y10,Y11,Y12,Y13,Y14,Y15,Y1w2,Y2w2,Y3w2,YBR1,YBR2,YBR3,YBR4,YBR5,YBR6,YBC1,YBC2,YBC3,YBC4,YBC5,YBC6,YBC7,YBR1w2,YBR2w2,YBC1w2,YBC2w2 = expand.call_s_7th_m0(nx,m,r,np.pi,G,sigma0,dsigma0_dr,dsigma02_dr2,cs,dcs_dr,dcs2_dr2,omega,domega_dr,domega2_dr2,kappa,dkappa_dr,beta,gammap,theta)
            elif expantion == "DR":
                Y1,Y2,Y3,Y4,Y5,Y6,Y7,Y8,Y9,Y10,Y11,Y12,Y13,Y14,Y15,Y1w2,Y2w2,Y3w2,YBR1,YBR2,YBR3,YBR4,YBR5,YBR6,YBC1,YBC2,YBC3,YBC4,YBC5,YBC6,YBC7,YBR1w2,YBR2w2,YBC1w2,YBC2w2 = expand.call_s_3th_m0_DR(nx,m,r,np.pi,G,sigma0,dsigma0_dr,dsigma02_dr2,cs,dcs_dr,dcs2_dr2,omega,domega_dr,domega2_dr2,kappa,dkappa_dr,beta,gammap,theta)
            elif expantion == "DR2":
                Y1,Y2,Y3,Y4,Y5,Y6,Y7,Y8,Y9,Y10,Y11,Y12,Y13,Y14,Y15,Y1w2,Y2w2,Y3w2,YBR1,YBR2,YBR3,YBR4,YBR5,YBR6,YBC1,YBC2,YBC3,YBC4,YBC5,YBC6,YBC7,YBR1w2,YBR2w2,YBC1w2,YBC2w2 = expand.call_s_3th_m0_DR2(nx,m,r,np.pi,G,sigma0,dsigma0_dr,dsigma02_dr2,cs,dcs_dr,dcs2_dr2,omega,domega_dr,domega2_dr2,kappa,dkappa_dr,beta,gammap,theta)

        else:
            if expantion == "V1": 
                #Y1,Y2,Y3,Y4,Y5,Y6,Y7,Y8,Y9,Y10,Y11,Y12,Y13,Y14,Y15,Y1w2,Y2w2,Y3w2,YB1,YB2,YB3,YB4,YB5,YB6,YB7,YB1w2,YB2w2 = expand.call_s_8th_V1(nx,m,r,np.pi,G,sigma0,dsigma0_dr,dsigma02_dr2,cs,dcs_dr,dcs2_dr2,omega,domega_dr,domega2_dr2,kappa,dkappa_dr,beta,gammap,theta)
                Y1,Y2,Y3,Y4,Y5,Y6,Y7,Y8,Y9,Y10,Y11,Y12,Y13,Y14,Y15,Y1w2,Y2w2,Y3w2,YBR1,YBR2,YBR3,YBR4,YBR5,YBR6,YBC1,YBC2,YBC3,YBC4,YBC5,YBC6,YBC7,YBR1w2,YBR2w2,YBC1w2,YBC2w2 = expand.call_s_8th_V1(nx,m,r,np.pi,G,sigma0,dsigma0_dr,dsigma02_dr2,cs,dcs_dr,dcs2_dr2,omega,domega_dr,domega2_dr2,kappa,dkappa_dr,beta,gammap,theta)
            elif expantion == "V0":
                Y1,Y2,Y3,Y4,Y5,Y6,Y7,Y8,Y9,Y10,Y11,Y12,Y13,Y14,Y15,Y1w2,Y2w2,Y3w2,YBR1,YBR2,YBR3,YBR4,YBR5,YBR6,YBC1,YBC2,YBC3,YBC4,YBC5,YBC6,YBC7,YBR1w2,YBR2w2,YBC1w2,YBC2w2 = expand.call_s_8th_V1(nx,m,r,np.pi,G,sigma0,dsigma0_dr,dsigma02_dr2,cs,dcs_dr,dcs2_dr2,omega,domega_dr,domega2_dr2,kappa,dkappa_dr,beta,gammap,theta)
                Z = [np.zeros(nx,dtype=complex),
                    np.zeros(nx,dtype=complex),
                    np.zeros(nx,dtype=complex),
                    np.zeros(nx,dtype=complex),
                    np.zeros(nx,dtype=complex),
                    np.zeros(nx,dtype=complex),
                    np.zeros(nx,dtype=complex),
                    np.zeros(nx,dtype=complex),
                    np.zeros(nx,dtype=complex)]
                
                Y2,Y3,Y6,Y7,Y8,Y9,Y10,Y11,Y12,Y13,Y14,Y15,Y2w2,Y3w2 = np.copy(Z),np.copy(Z),np.copy(Z),np.copy(Z),np.copy(Z),np.copy(Z),np.copy(Z),np.copy(Z),np.copy(Z),np.copy(Z),np.copy(Z),np.copy(Z),np.copy(Z),np.copy(Z)
                YBC2,YBC4,YBC5,YBC6 = np.copy(Z),np.copy(Z),np.copy(Z),np.copy(Z)
                YBR2,YBR4,YBR5,YBR6 = np.copy(Z),np.copy(Z),np.copy(Z),np.copy(Z)
                YBR2w2,YBC2w2 = np.copy(Z),np.copy(Z)

            elif expantion == "m0":
                Y1,Y2,Y3,Y4,Y5,Y6,Y7,Y8,Y9,Y10,Y11,Y12,Y13,Y14,Y15,Y1w2,Y2w2,Y3w2,YBR1,YBR2,YBR3,YBR4,YBR5,YBR6,YBC1,YBC2,YBC3,YBC4,YBC5,YBC6,YBC7,YBR1w2,YBR2w2,YBC1w2,YBC2w2 = expand.call_s_7th_m0(nx,m,r,np.pi,G,sigma0,dsigma0_dr,dsigma02_dr2,cs,dcs_dr,dcs2_dr2,omega,domega_dr,domega2_dr2,kappa,dkappa_dr,beta,gammap,theta)

    #Call Operator matrices
    I,D1,D2 = func.call_derivate(nx,r,spacing)
    
    #type_perturbation = 0 #h1+Psi1+Psi2
    #type_perturbation = 1 #h1
    #type_perturbation = 2 #h1+Psi1
    #type_perturbation = 3 #h1+Psi2
    #type_perturbation = 4 #Psi1+Psi2

    #Read Potentials Perturbaions
    
    if type_perturbation == 0 or type_perturbation == 4:
        J_Psi1 = np.fromfile("./folder_phi1/"+str(file_name)+".dat",dtype=complex).reshape(int(nx),int(nx))
        J_Psi2 = np.fromfile("./folder_phi2/"+str(file_name)+".dat",dtype=complex).reshape(int(nx),int(nx))
    elif type_perturbation == 1:
        J_Psi1 = np.zeros((nx,nx),dtype=complex)
        J_Psi2 = np.zeros((nx,nx),dtype=complex)
    elif type_perturbation == 2:
        J_Psi1 = np.fromfile("./folder_phi1/"+str(file_name)+".dat",dtype=complex).reshape(int(nx),int(nx))
        J_Psi2 = np.zeros((nx,nx),dtype=complex)
    elif type_perturbation == 3:
        J_Psi1 = np.zeros((nx,nx),dtype=complex)
        J_Psi2 = np.fromfile("./folder_phi2/"+str(file_name)+".dat",dtype=complex).reshape(int(nx),int(nx))

    #Enthlapy
    h1 = cs2/sigma0*I

    if type_perturbation == 4:
        h1 = 0*I

    print("Calculating Eigenvalues")
    if beta == None:
        if m == 0: 
            if   expantion == "VN": order = 4
            elif expantion == "DR": order = 2
        else:
            if   expantion == "VN": order = 5
            elif expantion == "DR": order = 3
            elif expantion == "AN": order = 5
        W_RC  = poli.call_W_5th(order,BC,nx,r,spacing,I,D1,D2,Y1,Y2,Y3,Y4,Y1w2,Y2w2,Y3w2,YBR1,YBR2,YBC1,YBC2,YBC3,YBR1w2,YBR2w2,YBC1w2,YBC2w2,h1,J_Psi1,J_Psi2,gammap,
                                YBT1,YBT2,YBT3)
               
    else:
        if m == 0:
            if   expantion == "V1" : order = 7
            elif expantion == "DR" : order = 3
            elif expantion == "DR2": order = 3

        else:
            if expantion == "V1" or expantion == "V0":
                order = 8
                W_RC  = poli.call_W_8th(order,BC,nx,r,spacing,I,D1,D2,Y1,Y2,Y3,Y4,Y5,Y6,Y7,Y8,Y9,Y10,Y11,Y12,Y13,Y14,Y15,Y1w2,Y2w2,Y3w2,YBR1,YBR2,YBR3,YBR4,YBR5,YBR6,YBC1,YBC2,YBC3,YBC4,YBC5,YBC6,YBC7,YBR1w2,YBR2w2,YBC1w2,YBC2w2,h1,J_Psi1,J_Psi2)

            elif expantion == "m0":    
                order = 7
                W_RC  = poli.call_W_8th(order,BC,nx,r,spacing,I,D1,D2,Y1,Y2,Y3,Y4,Y5,Y6,Y7,Y8,Y9,Y10,Y11,Y12,Y13,Y14,Y15,Y1w2,Y2w2,Y3w2,YBR1,YBR2,YBR3,YBR4,YBR5,YBR6,YBC1,YBC2,YBC3,YBC4,YBC5,YBC6,YBC7,YBR1w2,YBR2w2,YBC1w2,YBC2w2,h1,J_Psi1,J_Psi2)
        
        W_RC  = poli.call_W_8th(order,BC,nx,r,spacing,I,D1,D2,Y1,Y2,Y3,Y4,Y5,Y6,Y7,Y8,Y9,Y10,Y11,Y12,Y13,Y14,Y15,Y1w2,Y2w2,Y3w2,YBR1,YBR2,YBR3,YBR4,YBR5,YBR6,YBC1,YBC2,YBC3,YBC4,YBC5,YBC6,YBC7,YBR1w2,YBR2w2,YBC1w2,YBC2w2,h1,J_Psi1,J_Psi2)


    eigenvalues_inv,eigenvectors = poli.call_eig_inv(W_RC,nx,order,type_eigen)

    #exit()   
    #Save Matrix
    W_RC.tofile("./folder_W/"+str(file_name)+".dat")
    
    print("\n","Saved:","./folder_W/"+str(file_name)+".dat","\n")
    
    #Flter Eigenvalues
    #filter by domain
    
    allowed_eigenvalues  = []
    allowed_eigenvectors = []

    for i,eigenvalues_inv_i in enumerate(eigenvalues_inv):
        if m == 0:
            if -eigenvalues_inv_i.imag > 1e-10:
                allowed_eigenvalues.append(eigenvalues_inv_i)
                allowed_eigenvectors.append(eigenvectors[:nx,i])
        else:
            if eigenvalues_inv_i.real/m > np.min(omega) and eigenvalues_inv_i.real/m < np.max(omega) and -eigenvalues_inv_i.imag > 1e-10:
                allowed_eigenvalues.append(eigenvalues_inv_i)
                allowed_eigenvectors.append(eigenvectors[:nx,i])

    allowed_eigenvalues  = np.asarray(allowed_eigenvalues)
    allowed_eigenvectors = np.asarray(allowed_eigenvectors)
    
    print(allowed_eigenvalues.shape)
    
    if m == 0 and len(allowed_eigenvalues) != 0 :
        np.savetxt("./folder_eval/"+str(file_name)+".txt",np.asarray([np.real(allowed_eigenvalues),np.imag(allowed_eigenvalues)]).T)
    else:
        np.savetxt("./folder_eval/"+str(file_name)+".txt",np.asarray([np.real(allowed_eigenvalues)/m,np.imag(allowed_eigenvalues)]).T)
    
    allowed_eigenvectors_T = allowed_eigenvectors.T
    allowed_eigenvectors_out = np.empty((allowed_eigenvectors_T.shape[0], allowed_eigenvectors_T.shape[1]*2))
    allowed_eigenvectors_out[:,0::2] = allowed_eigenvectors_T.real
    allowed_eigenvectors_out[:,1::2] = allowed_eigenvectors_T.imag

    np.savetxt("./folder_evec/"+str(file_name)+".txt",allowed_eigenvectors_out)
    
    #Save Eigenvalues
    #np.savetxt("./folder_ev/"+str(file_name)+".txt",np.asarray([np.real(beta_RC)/m,np.imag(beta_RC)]).T)
    
    print("\n","Saved:","./folder_ev/"+str(file_name)+".txt","\n")
    
    #if beta == None:
    #    del Y1,Y2,Y3,Y4,Y1w2,Y2w2,Y3w2,YB1,YB2,YB3,YB1w2,YB2w2,h1
    #else:
    #    del Y1,Y2,Y3,Y4,Y5,Y6,Y7,Y8,Y9,Y10,Y11,Y12,Y13,Y14,Y15,Y1w2,Y2w2,Y3w2,YB1,YB2,YB3,YB4,YB5,YB6,YB7,YB1w2,YB2w2,h1
    
    gc.collect()    
    
    del r,sigma0,dsigma0_dr,dsigma02_dr2,cs,dcs_dr,dcs2_dr2,cs2,dcs2_dr,dcs22_dr2,omega,domega_dr,domega2_dr2,kappa,dkappa_dr,J_Psi1,J_Psi2,D1,D2,I#,beta_RC,W_RC
    del eigenvalues_inv,eigenvectors,allowed_eigenvalues,allowed_eigenvectors
    gc.collect()
    

    



