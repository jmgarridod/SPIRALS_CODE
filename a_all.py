import numpy as np
import matplotlib.pyplot as plt

import f_functions as func

import a_arrays
import a_matrix
import c_Qs

T,F   = True,False

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - #   
case  = "power"

if case == "bump":
    nx         = 200
    m          = 2.0
    rin        = 0.25
    rD         = 1.0
    spacing    = "lin"
    sigma_case = "bump" 
    #Ms         = 0.6
    Ms         = 1.0
    eta0       = 0.0
    gammap     = 1.0

    beta       = None ; expantion  = "VN"; theta      = 0.0
    
    type_perturbation,type_keplerian,type_eigen = 0,0,0

    BC         = "RC"
    
    Md = 0.3
    Qs = 3.0
    #Qs = 2.3
    #Md = 0.4
    #Md = 0.6
    #Qs = 2.272
    #Md = 0.66
    #Qs = 2.295

    p = None
    q = 0.6
  
elif case == "power":
    nx             = 1000
    m              = 5.0
    sigma_case     = "powerlaw"
    rin,rD,spacing = 1e0,1e1,"log"
    eta0,gammap    = 0.0,1.0
    #eta0,gammap    = 0.0,1.333

    BC = "RC"
    Ms = 1.0
    #Qs = 2.0
    #Ms,Md,Qs       = 1.0,0.2,1.667
    #Ms,Md,Qs       = 1.0,0.2,2.155
    #Ms,Md,Qs       = 1.0,0.2,5.898
    Ms,Md,Qs       = 1.0,0.2,5.046
    #
    
    type_perturbation,type_keplerian,type_eigen  = 0,0,0
    beta,theta,expantion = None,0.0,"VN"
    p = 1.0
    q = 0.6 #None
# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - #    
"""
[1.0, 2.164, 1.2] , #0
[0.5, 2.571, 1.2] , #1
[0.2, 3.021, 1.2] , #2
[1.0, 2.725, 1.5] , #3
[0.5, 3.223, 1.5] , #4
[0.2, 3.779, 1.5] , #5
[1.0, 3.698, 2.0] , #6
[0.5, 4.335, 2.0] , #7
[0.2, 5.049, 2.0] , #8
"""
run_1    = T
run_b    = F
run_H ,load_txt_H = F,F
try_Qs,save_txt_H = F,F

Md_l    = [0.2] ; Md_l.reverse()
Qmin_l  = [1.2]


##Qmin_l  = [1.1,1.2,1.4,1.6,2.0,2.5,3.0,3.5]
##Md_l    = [0.01,0.02,0.05,0.1,0.2,0.5,0.7,1.0] ; Md_l.reverse()
#Qmin_l  = [1.1,1.2,1.4,1.6,2.0,2.5,3.0,3.5]
#Md_l    = [0.01,0.02,0.05,0.1,0.2,0.3,0.4] ; Md_l.reverse()
#Qmin_l  = [1.27]
#Md_l    = [0.4] ; Md_l.reverse()

#Md_l    = [0.2,0.5,1.0] ; Md_l.reverse()
#Qmin_l  = [1.2,1.5,2.0]

#Md_l    = [0.2,0.5,1.0] ; Md_l.reverse()
#Qmin_l  = [1.2,1.5,2.0]
#Md_l    = [0.3] ; Md_l.reverse()
#Md_l    = [0.05,0.1,0.2,0.5] ; Md_l.reverse()
#Qmin_l  = [1.1,1.2,1.5,2.0,3.0]

#Md_l    = [0.05,0.2,0.5,1.0] ; Md_l.reverse()
#Qmin_l  = [1.1,1.2,1.5,2.0,3.0]

#Qmin_l  = [1.2]
# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - #    
print("- - - - - - - - - - - - - - - - - - - - - - - - - -")
H_l_teo = []

def run_all(nx,m,rin,rD,spacing,sigma_case,Ms,Md,Qs,eta0,gammap,beta,expantion,theta,BC,type_perturbation,type_keplerian,type_eigen,p,q,find_Qmin=0):
    file_name = func.call_fname(nx,m,rin,rD,spacing,sigma_case,Ms,Md,Qs,eta0,gammap,beta,expantion,theta,BC,type_perturbation,type_keplerian,type_eigen,p,q) ; print("\n",file_name,"\n")
    
    if try_Qs == True:
        Md_teo,Qs_teo,Qs_searched = c_Qs.run(nx,m,rin,rD,spacing,sigma_case,Ms,Md,Qs,file_name,eta0,gammap,beta,expantion,theta,BC,type_perturbation,type_keplerian,type_eigen,p,q,find_Qmin)   
        H_l_teo.append([float(Md_teo),Qs_teo,Qs_searched])
        
    if run_1 == T:
        a_arrays.run(nx,m,rin,rD,spacing,sigma_case,Ms,Md,Qs,file_name,eta0,gammap,beta,expantion,theta,BC,type_perturbation,type_keplerian,type_eigen,p,q)
        a_matrix.run(nx,m,rin,rD,spacing,sigma_case,Ms,Md,Qs,file_name,eta0,gammap,beta,expantion,theta,BC,type_perturbation,type_keplerian,type_eigen,p,q)
        
    if run_H == T:
        a_arrays.run(nx,m,rin,rD,spacing,sigma_case,Ms,Md,Qs,file_name,eta0,gammap,beta,expantion,theta,BC,type_perturbation,type_keplerian,type_eigen,p,q)
        a_matrix.run(nx,m,rin,rD,spacing,sigma_case,Ms,Md,Qs,file_name,eta0,gammap,beta,expantion,theta,BC,type_perturbation,type_keplerian,type_eigen,p,q)        

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - #    
if run_1 == True: run_all(nx,m,rin,rD,spacing,sigma_case,Ms,Md,Qs,eta0,gammap,beta,expantion,theta,BC,type_perturbation,type_keplerian,type_eigen,p,q)

if try_Qs == True:
    for find_Qmin in Qmin_l:
        for Md in Md_l:
            run_all(nx,m,rin,rD,spacing,sigma_case,Ms,Md,Qs,eta0,gammap,beta,expantion,theta,BC,type_perturbation,type_keplerian,type_eigen,p,q,find_Qmin)

if run_H == True:
        if load_txt_H == T:
            file_name_txt = func.call_fname(200,"x",rin,rD,spacing,sigma_case,Ms,"x","x",eta0,gammap,"x","x","x","x","x",type_keplerian,"x",p,q)
            H_l = np.loadtxt("./"+"model_"+str(file_name_txt)+".txt")

        for n_Hi,H in enumerate(H_l): 
            print(n_Hi,"/",len(H_l))
            Md,Qs = H[0],H[1]
            print(Md,Qs)
            if Qs == 0.0:
                print("- - - - -","\n","Qs = 0.0","\n","- - - - -")
                pass
            else:
                run_all(nx,m,rin,rD,spacing,sigma_case,Ms,Md,Qs,eta0,gammap,beta,expantion,theta,BC,type_perturbation,type_keplerian,type_eigen,p,q)

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - #
if try_Qs == True:
    print("Models\n")
    for i,H_l_teo_i in enumerate(H_l_teo):
        print(H_l_teo_i,", #"+str(i))

    if save_txt_H == T:
        H_l_teo = np.asarray(H_l_teo)
        file_name_txt = func.call_fname(200,"x",rin,rD,spacing,sigma_case,Ms,"x","x",eta0,gammap,"x","x","x","x","x",type_keplerian,"x",p,q)
        np.savetxt("./"+"model_"+str(file_name_txt)+".txt",np.asarray([H_l_teo[:,0],H_l_teo[:,1],H_l_teo[:,2]]).T)    
        print("./"+"model_"+str(file_name_txt)+".txt")

if run_b == True:
    for beta in beta_l: 
        run_all(nx,m,rin,rD,spacing,sigma_case,Ms,Md,Qs,eta0,gammap,beta,expantion,theta,BC,type_perturbation,type_keplerian,type_eigen,p,q)
