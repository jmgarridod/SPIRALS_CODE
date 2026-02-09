import numpy             as np

from scipy.special   import gamma as gammaf
from scipy.special   import factorial
from scipy.special   import hyp2f1
from scipy.integrate import quad

from tqdm import tqdm


def K_ij_m_F(ri,rj,m):
    alpha = np.min([ri,rj])/np.max([ri,rj])
    b_12  = gammaf(0.5+m)/gammaf(0.5)/factorial(m)*np.abs(alpha**(m))*hyp2f1(0.5,0.5+m,m+1,alpha**2)
    return alpha**(1/2)/np.sqrt(ri*rj)*b_12

def P_f_US(nx,n,ns,r,re,sigma0,G):

    phi0_l = []
    
    for i in tqdm(range(0,nx),desc=""):

        phi0_i = 0
        for j in range(0,nx):

            if i == j:
                r_a = re[i]
                r_b = r[i]
                r_c = re[i+1]
            
                
                #Sub division of ns close NC intervals
                h_ns_1  = (r_b-r_a)/(ns+1)
                h_ns_2  = (r_c-r_b)/(ns+1)

                r_ns_1 = []
                r_ns_2 = []

                for ns_i in range(0,ns+2):
                    r_ns_1.append(r_a + ns_i*h_ns_1)
                    r_ns_2.append(r_b + ns_i*h_ns_2)
                
                Kii = 0
                if ns > 0:
                    for ns_i in range(0,ns):
                        Kii += (np.sqrt(r[i]*r_ns_1[ns_i])  *K_ij_m_F(r[i],r_ns_1[ns_i]  ,0)+np.sqrt(r[i]*r_ns_1[ns_i+1])*K_ij_m_F(r[i],r_ns_1[ns_i+1],0))*(r_ns_1[ns_i+1]-r_ns_1[ns_i])/2
                        Kii += (np.sqrt(r[i]*r_ns_2[ns_i+1])*K_ij_m_F(r[i],r_ns_2[ns_i+1],0)+np.sqrt(r[i]*r_ns_2[ns_i+2])*K_ij_m_F(r[i],r_ns_2[ns_i+2],0))*(r_ns_2[ns_i+2]-r_ns_2[ns_i+1])/2
     
                #limits for open NC
                r_a_s = r_ns_1[ns]
                r_b_s = r_ns_1[-1] # or r_ns_2[0]
                r_c_s = r_ns_2[1]

                h_1 = (r_b_s-r_a_s)/(n+2)
                h_2 = (r_c_s-r_b_s)/(n+2)       

                r_1_l = []
                r_2_l = []

                for ii in range(0,n+1):
                    r_1_l.append(r_a_s + (ii + 1) * h_1)
                    r_2_l.append(r_b_s + (ii + 1) * h_2)

                n_coeff = [np.array([1])*2, #n=1 (mid-point)
                           np.array([1,1])*3/2, #n=2
                           np.array([2,-1,2])*4/3, #n=3
                           np.array([11,1,1,11])*5/24, #n=4
                           np.array([11,-14 ,26,-14,11])*6/20, #n=5
                           np.array([611,-453,562,562,-453,611])*7/1440, #n=6
                           np.array([460,-954,2196,-2459,2196,-954,460])*8/954 #n=7
                          ] 

                for ni in range(0,n+1):
                    
                    Kii += n_coeff[n][ni]*np.sqrt(r[i]*r_1_l[ni])*K_ij_m_F(r[i],r_1_l[ni],0)*h_1
                    Kii += n_coeff[n][ni]*np.sqrt(r[i]*r_2_l[ni])*K_ij_m_F(r[i],r_2_l[ni],0)*h_2
                
                dr   = (r_c - r_a)
                Kii /= r[i]*dr
                
                phi0_i += -2*np.pi*G*Kii*r[j]*sigma0[j]*dr
  
            else:

                Kij = K_ij_m_F(r[i],r[j],0)
                r_a = re[j]
                r_c = re[j+1]
                
                phi0_i += -2*np.pi*G*Kij*r[j]*sigma0[j]*(r_c-r_a)     
        
        phi0_l.append(phi0_i)

    return phi0_l

def K_I_0(phi, ri, rj,m, etai): return 1/(ri**2+rj**2-2*ri*rj*np.cos(phi)+etai**2*ri**2)**(1/2)
def K_I_1(phi, ri, rj,m, etai): return -(2*ri+2*ri*etai**2-2*rj*np.cos(phi))/2/(ri**2+rj**2-2*ri*rj*np.cos(phi)+etai**2*ri**2)**(3/2)
def K_I_2(phi, ri, rj,m, etai): return 3*(2*ri+2*ri*etai**2-2*rj*np.cos(phi))**2/4/(ri**2+rj**2-2*ri*rj*np.cos(phi)+etai**2*ri**2)**(5/2) -(2+2*etai**2)/2/(ri**2+rj**2-2*ri*rj*np.cos(phi)+etai**2*ri**2)**(3/2)
def K_I_3(phi, ri, rj,m, etai): return -15*(2*ri+2*ri*etai**2-2*rj*np.cos(phi))**3/8/(ri**2+rj**2-2*ri*rj*np.cos(phi)+etai**2*ri**2)**(7/2) + 9*(2+2*etai**2)*(2*ri+2*ri*etai**2-2*rj*np.cos(phi))/4/(ri**2+rj**2-2*ri*rj*np.cos(phi)+etai**2*ri**2)**(5/2)

def K_f_0(ri, rj, m,etai,order):
    if   order == 0: return quad(K_I_0, 0, np.pi, args=(ri,rj,m,etai))[0]/np.pi
    elif order == 1: return quad(K_I_1, 0, np.pi, args=(ri,rj,m,etai))[0]/np.pi
    elif order == 2: return quad(K_I_2, 0, np.pi, args=(ri,rj,m,etai))[0]/np.pi
    elif order == 3: return quad(K_I_3, 0, np.pi, args=(ri,rj,m,etai))[0]/np.pi

def P_f_S(nx,eta,order,G,r,re,sigma0):
    phi0_l = []

    for i in tqdm(range(0,nx),desc=""):
        phi0_i = 0
    
        for j in range(0,nx):
            
            Kij    = K_f_0(r[i],r[j],0,eta,order)
            r_a    = re[j]
            r_c    = re[j+1]

            phi0_i += -2*np.pi*G*Kij*r[j]*sigma0[j]*(r_c-r_a)
        
        phi0_l.append(phi0_i)
    
    phi0_l = np.asarray(phi0_l)
    
    return phi0_l

#- - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - #

def P1_f_US(nx,n,ns,m,quant,
            r,re,sigma0,G):
        
    phi1_M = np.zeros((nx,nx),dtype=complex)
    
    for i in tqdm(range(0,nx),desc=""):
        for j in range(0,nx):

            if i == j:
                r_a = re[i]
                r_b = r[i]
                r_c = re[i+1]
            
                
                #Sub division of ns close NC intervals
                h_ns_1  = (r_b-r_a)/(ns+1)
                h_ns_2  = (r_c-r_b)/(ns+1)

                r_ns_1 = []
                r_ns_2 = []

                for ns_i in range(0,ns+2):
                    r_ns_1.append(r_a + ns_i*h_ns_1)
                    r_ns_2.append(r_b + ns_i*h_ns_2)
                
                Kii = 0
                if ns > 0:
                    for ns_i in range(0,ns):
                        Kii += (np.sqrt(r[i]*r_ns_1[ns_i])  *K_ij_m_F(r[i],r_ns_1[ns_i]  ,m)+np.sqrt(r[i]*r_ns_1[ns_i+1])*K_ij_m_F(r[i],r_ns_1[ns_i+1],m))*(r_ns_1[ns_i+1]-r_ns_1[ns_i])/2
                        Kii += (np.sqrt(r[i]*r_ns_2[ns_i+1])*K_ij_m_F(r[i],r_ns_2[ns_i+1],m)+np.sqrt(r[i]*r_ns_2[ns_i+2])*K_ij_m_F(r[i],r_ns_2[ns_i+2],m))*(r_ns_2[ns_i+2]-r_ns_2[ns_i+1])/2
     
                #limits for open NC
                r_a_s = r_ns_1[ns]
                r_b_s = r_ns_1[-1] # or r_ns_2[0]
                r_c_s = r_ns_2[1]

                h_1 = (r_b_s-r_a_s)/(n+2)
                h_2 = (r_c_s-r_b_s)/(n+2)       

                r_1_l = []
                r_2_l = []

                for ii in range(0,n+1):
                    r_1_l.append(r_a_s + (ii + 1) * h_1)
                    r_2_l.append(r_b_s + (ii + 1) * h_2)

                n_coeff = [np.array([1])*2, #n=1 (mid-point)
                           np.array([1,1])*3/2, #n=2
                           np.array([2,-1,2])*4/3, #n=3
                           np.array([11,1,1,11])*5/24, #n=4
                           np.array([11,-14 ,26,-14,11])*6/20, #n=5
                           np.array([611,-453,562,562,-453,611])*7/1440, #n=6
                           np.array([460,-954,2196,-2459,2196,-954,460])*8/954 #n=7
                          ] 

                for ni in range(0,n+1):
                    
                    Kii += n_coeff[n][ni]*np.sqrt(r[i]*r_1_l[ni])*K_ij_m_F(r[i],r_1_l[ni],m)*h_1
                    Kii += n_coeff[n][ni]*np.sqrt(r[i]*r_2_l[ni])*K_ij_m_F(r[i],r_2_l[ni],m)*h_2
                
                dr   = (r_c - r_a) #esto es para i=j asi que dr(i)=dr(j)
                Kii /= r[i]*dr
                
                #Psi1 sigma1
                if quant == "Ps1"  : phi1_M[i,j] = -2*np.pi*G*Kii*(r[j])*dr

                #Psi1 for S
                elif quant == "PS" : phi1_M[i,j] = -2*np.pi*G*Kii*(r[j])*dr*sigma0[j]
                
                #V in sigma1
                elif quant == "Vs1": phi1_M[i,j] = -Kii*sigma0[j]/sigma0[i]*r[j]/r[i]*dr/sigma0[j]
                
                #V in S
                elif quant == "VS" : phi1_M[i,j] = -Kii*sigma0[j]/sigma0[i]*r[j]/r[i]*dr

  
            else:

                Kij = K_ij_m_F(r[i],r[j],m)
                r_a = re[j]
                r_c = re[j+1]
                dr  = (r_c-r_a)
                
                #Psi1 sigma1
                if quant == "Ps1"  : phi1_M[i,j] = -2*np.pi*G*Kij*(r[j])*dr

                #Psi1 for S
                elif quant == "PS" : phi1_M[i,j] = -2*np.pi*G*Kij*(r[j])*dr*sigma0[j]

                #V in sigma1
                elif quant == "Vs1": phi1_M[i,j] = -Kij*sigma0[j]/sigma0[i]*r[j]/r[i]*dr/sigma0[j]
                
                #V in S
                elif quant == "VS" : phi1_M[i,j] = -Kij*sigma0[j]/sigma0[i]*r[j]/r[i]*dr
                    
    return phi1_M

def K_I_0_1(phi, ri, rj,m, etai): 
    return np.cos(m*phi)/(ri**2+rj**2-2*ri*rj*np.cos(phi)+etai**2*ri**2)**(1/2)

def K_f_0_1(ri, rj, m,etai,order):
    if   order == 0: return quad(K_I_0_1, 0, np.pi, args=(ri,rj,m,etai))[0]/np.pi

def P1_f_S(nx,eta,m,order,
           G,re,r):
    phi1_M = np.zeros((nx,nx),dtype=complex)

    for i in tqdm(range(0,nx),desc=""):
        for j in range(0,nx):
            
            Kij    = K_f_0_1(r[i],r[j],m,eta,order)
            r_a    = re[j]
            r_c    = re[j+1]

            phi1_M[i,j] = -2*np.pi*G*Kij*r[j]*(r_c-r_a)
    
    return phi1_M

#- - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - #

def P2_f(nx,r,re,Ms,Md,sigma0,dsigma0_dr):

    phi2_M = np.zeros((nx,nx),dtype=complex)

    for i in tqdm(range(0,nx),desc=""):
        for j in range(0,nx):
        
            r_a    = re[j]
            r_c    = re[j+1]

            phi2_M[i,j] = np.pi/(Ms+Md)*r[i]*r[j]**2*(r_c-r_a)
            #G = 1.0
            #phi2_M[i,j] = 1.0/(Ms+Md)/2/G*r[j]**2*(r_c-r_a)*sigma0[j]/sigma0[i]
            
            #edge mode term
            #if j == nx-1:
                #phi2_M[i,j] += np.pi/(Ms+Md)*r[i]*r[j]**2*sigma0[j]/dsigma0_dr[j] 
    
    return phi2_M
