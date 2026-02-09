import numpy as np

from scipy.linalg    import eig
from scipy.linalg    import inv

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - #
# Non-Cooling
# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - #
def call_W_5th(order,BC,
              nx,r,spacing,
              I,D1,D2,
              Y1,Y2,Y3,Y4,Y1w2,Y2w2,Y3w2,YBR1,YBR2,YBC1,YBC2,YBC3,YBR1w2,YBR2w2,YBC1w2,YBC2w2,
              h1,J_Psi1,J_Psi2,
              gammap,
              YBT1,YBT2,YBT3):
    
    W   = np.zeros([order+1,nx,nx],dtype=complex)

    for i in range(0,order+1):
        L    = np.zeros([nx,nx],dtype=complex)
        BCR  = np.zeros([nx,nx],dtype=complex)
        BCC  = np.zeros([nx,nx],dtype=complex)
        
        BCTI  = np.zeros([nx,nx],dtype=complex)
        BCTO  = np.zeros([nx,nx],dtype=complex)
        
        if spacing == "log" :
            L += np.dot(np.dot(Y1[i]  *I/r**2,D2) - np.dot(Y1[i]  *I/r**2,D1) + np.dot(Y2[i]/r  *I,D1) + (Y3[i]+Y4[i])  *I,h1)      #Enthalpy
            L += np.dot(np.dot(Y1[i]  *I/r**2,D2) - np.dot(Y1[i]  *I/r**2,D1) + np.dot(Y2[i]/r  *I,D1) + (Y3[i]         *I),J_Psi1) #Potential
            L += np.dot(np.dot(Y1w2[i]*I/r**2,D2) - np.dot(Y1w2[i]*I/r**2,D1) + np.dot(Y2w2[i]/r*I,D1) + (Y3w2[i]       *I),J_Psi2) #Ind. Potential
            
            BCR += np.dot(np.dot(YBR1[i]/r  *I,D1) + (YBR2[i])  *I , h1)
            BCR += np.dot(np.dot(YBR1[i]/r  *I,D1) + (YBR2[i])  *I , J_Psi1)
            BCR += np.dot(np.dot(YBR1w2[i]/r*I,D1) + (YBR2w2[i])*I , J_Psi2)

            BCC += np.dot(np.dot(YBC1[i]/r  *I,D1) + (YBC2[i])  *I , h1)
            BCC += np.dot(np.dot(YBC1[i]/r  *I,D1) + (YBC2[i])  *I , J_Psi1)
            BCC += np.dot(np.dot(YBC1w2[i]/r*I,D1) + (YBC2w2[i])*I , J_Psi2)
            BCC -= YBC3[i]*I

            BCTI = np.dot(np.dot(YBT1[i]/r *I,D1) + (YBT2[i])  *I , h1)
            BCTO = np.dot(np.dot(YBT1[i]/r *I,D1) + (YBT3[i])  *I , h1)

    
        elif spacing == "lin" :
            L += np.dot(np.dot(Y1[i]  *I,D2) + np.dot(Y2[i]  *I,D1) + (Y3[i]+Y4[i])  *I,h1     ) #Enthalpy
            L += np.dot(np.dot(Y1[i]  *I,D2) + np.dot(Y2[i]  *I,D1) + (Y3[i]         *I),J_Psi1) #Potential
            L += np.dot(np.dot(Y1w2[i]*I,D2) + np.dot(Y2w2[i]*I,D1) + (Y3w2[i]       *I),J_Psi2) #Ind. Potential

            #Linear    
            BCR += np.dot(np.dot(YBR1[i]  *I,D1) + (YBR2[i])  *I , h1)
            BCR += np.dot(np.dot(YBR1[i]  *I,D1) + (YBR2[i])  *I , J_Psi1)
            BCR += np.dot(np.dot(YBR1w2[i]*I,D1) + (YBR2w2[i])*I , J_Psi2)

            BCC += np.dot(np.dot(YBC1[i]  *I,D1) + (YBC2[i])  *I , h1)
            BCC += np.dot(np.dot(YBC1[i]  *I,D1) + (YBC2[i])  *I , J_Psi1)
            BCC += np.dot(np.dot(YBC1w2[i]*I,D1) + (YBC2w2[i])*I , J_Psi2)
            BCC -= YBC3[i]*I
        
            BCTI = np.dot(np.dot(YBT1[i]*I,D1) + (YBT2[i])  *I , h1)
            BCTO = np.dot(np.dot(YBT1[i]*I,D1) + (YBT3[i])  *I , h1)

        if BC == "RC":
            L[0 ,:] = BCR[0 ,:]
            L[-1,:] = BCC[-1,:]
        
        elif BC == "RR":
            L[0 ,:] = BCR[0 ,:]
            L[-1,:] = BCR[-1,:]
        
        elif BC == "CC":
            L[0 ,:] = BCC[0 ,:]
            L[-1,:] = BCC[-1,:]
        
        elif BC == "TT":
            L[0 ,:] = BCTI[0 ,:]
            L[-1,:] = BCTO[-1,:]
        
        elif BC == "TR":
            L[0 ,:] = BCTI[0 ,:]
            L[-1,:] = BCR[-1,:]

        elif BC == "RT":
            L[0 ,:] = BCR[0 ,:]
            L[-1,:] = BCTO[-1,:]

        elif BC == "DD":
            for j in range(0,20):
                L[j ,:]    *= 10**(-0.3*j)
                L[-1-j ,:] *= 10**(-0.3*j)
        else:
            pass

        W[i] = L[:,:]

    return W

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - #
# Cooling
# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - #
def call_W_8th(order,BC,
               nx,r,spacing,
               I,D1,D2,
               Y1,Y2,Y3,Y4,Y5,Y6,Y7,Y8,Y9,Y10,Y11,Y12,Y13,Y14,Y15,Y1w2,Y2w2,Y3w2,
               YBR1,YBR2,YBR3,YBR4,YBR5,YBR6,
               YBC1,YBC2,YBC3,YBC4,YBC5,YBC6,YBC7,
               YBR1w2,YBR2w2,YBC1w2,YBC2w2,
               h1,J_Psi1,J_Psi2):
    
    W   = np.zeros([order+1,nx,nx],dtype=complex)

    for i in range(0,order+1):
        L    = np.zeros([nx,nx],dtype=complex)
        BCR  = np.zeros([nx,nx],dtype=complex)
        BCC  = np.zeros([nx,nx],dtype=complex)
                        
        if spacing == "log" :
            isothermal_approx = False

            if isothermal_approx == True:
                L += np.dot(np.dot((Y6[i]+Y7[i])/r  *I,D1),h1)
                L += np.dot((Y4[i]+Y9[i]+Y10[i]+Y14[i]+Y15[i])  *I,h1)
                BCR += np.dot(np.dot(YBR3[i]/r  *I,D1) + (YBR4[i]+YBR6[i])  *I , h1)
                BCC += np.dot(np.dot(YBC3[i]/r  *I,D1) + (YBC4[i]+YBC6[i])  *I , h1)

            else:
                L += np.dot(np.dot((Y6[i]+Y7[i]-Y8[i])/r  *I,D1),h1)
                L += np.dot((Y4[i]+Y9[i]+Y10[i]-Y11[i]+Y12[i]-Y13[i]+Y14[i]+Y15[i])  *I,h1)
                BCR += np.dot(np.dot(YBR3[i]/r  *I,D1) + (YBR4[i]-YBR5[i]+YBR6[i])  *I , h1)
                BCC += np.dot(np.dot(YBC3[i]/r  *I,D1) + (YBC4[i]-YBC5[i]+YBC6[i])  *I , h1)

            L += np.dot(np.dot(Y5[i]  *I/r**2,D2) - np.dot(Y5[i]  *I/r**2,D1),h1)
    
            L += np.dot(np.dot(Y1[i]  *I/r**2,D2) - np.dot(Y1[i]  *I/r**2,D1) + np.dot(Y2[i]/r  *I,D1) + (Y3[i]         *I),J_Psi1) #Potential
            L += np.dot(np.dot(Y1w2[i]*I/r**2,D2) - np.dot(Y1w2[i]*I/r**2,D1) + np.dot(Y2w2[i]/r*I,D1) + (Y3w2[i]       *I),J_Psi2) #Ind. Potential
            
            BCR += np.dot(np.dot(YBR1[i]/r  *I,D1) + (YBR2[i])  *I , J_Psi1)
            BCR += np.dot(np.dot(YBR1w2[i]/r*I,D1) + (YBR2w2[i])*I , J_Psi2)

            BCC += np.dot(np.dot(YBC1[i]/r  *I,D1) + (YBC2[i])  *I , J_Psi1)
            BCC += np.dot(np.dot(YBC1w2[i]/r*I,D1) + (YBC2w2[i])*I , J_Psi2)
            BCC -= YBC7[i]*I

        elif spacing == "lin":
            L += np.dot(np.dot((Y6[i]+Y7[i]-Y8[i])*I,D1),h1)
            L += np.dot((Y4[i]+Y9[i]+Y10[i]-Y11[i]+Y12[i]-Y13[i]+Y14[i]+Y15[i])  *I,h1)
            L += np.dot(np.dot(Y5[i]*I,D2),h1)
    
            L += np.dot(np.dot(Y1[i]  *I,D2) + np.dot(Y2[i]  *I,D1) + (Y3[i]  *I),J_Psi1) #Potential
            L += np.dot(np.dot(Y1w2[i]*I,D2) + np.dot(Y2w2[i]*I,D1) + (Y3w2[i]*I),J_Psi2) #Ind. Potential
            
            BCR += np.dot(np.dot(YBR3[i]  *I,D1) + (YBR4[i]-YBR5[i]+YBR6[i])  *I , h1)
            BCR += np.dot(np.dot(YBR1[i]  *I,D1) + (YBR2[i])  *I , J_Psi1)
            BCR += np.dot(np.dot(YBR1w2[i]*I,D1) + (YBR2w2[i])*I , J_Psi2)

            BCC += np.dot(np.dot(YBC3[i]  *I,D1) + (YBC4[i]-YBC5[i]+YBC6[i])  *I , h1)
            BCC += np.dot(np.dot(YBC1[i]  *I,D1) + (YBC2[i])  *I , J_Psi1)
            BCC += np.dot(np.dot(YBC1w2[i]*I,D1) + (YBC2w2[i])*I , J_Psi2)
            BCC -= YBC7[i]*I

        if BC == "RC":
            L[0 ,:] = BCR[0 ,:]
            L[-1,:] = BCC[-1,:]

        elif BC == "RR":
            L[0 ,:] = BCR[0 ,:]
            L[-1,:] = BCR[-1,:]
        else:
            pass
            
        W[i] = L[:,:]

    return W

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - #
# Linear Problem
# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - #
def call_eig_inv(W,nx,order,type_eigen):
    I  = np.identity(nx,dtype=complex)
    Z  = np.zeros((nx,nx),dtype=complex)

    if   order == 5:
        T = np.block([  [-W[0], Z, Z, Z, Z],
                        [  Z  , I, Z, Z, Z],
                        [  Z  , Z, I, Z, Z],
                        [  Z  , Z, Z, I, Z],
                        [  Z  , Z, Z, Z, I]])

        Y = np.block([  [W[1] , Z, Z, Z, I],
                        [W[5] , Z, Z, Z, Z],
                        [W[4] , I, Z, Z, Z],
                        [W[3] , Z, I, Z, Z],
                        [W[2] , Z, Z, I, Z]])
         
    elif order == 2:
        T = np.block([  [-W[0], Z ],
                        [  Z  , I ]])

        Y = np.block([  [W[1] , I ],
                        [W[2] , Z ]])
        
    elif order == 3:
        T = np.block([  [-W[0], Z, Z],
                        [  Z  , I, Z],
                        [  Z  , Z, I]])

        Y = np.block([  [W[1] , Z, I],
                        [W[3] , Z, Z],
                        [W[2] , I, Z]])

    elif order == 4:
        T = np.block([  [-W[0], Z, Z, Z],
                        [  Z  , I, Z, Z],
                        [  Z  , Z, I, Z],
                        [  Z  , Z, Z, I]])

        Y = np.block([  [W[1] , Z, Z, I],
                        [W[4] , Z, Z, Z],
                        [W[3] , I, Z, Z],
                        [W[2] , Z, I, Z]]) 
        
    elif order == 6:
        T = np.block([  [-W[0], Z, Z, Z, Z, Z],
                        [  Z  , I, Z, Z, Z, Z],
                        [  Z  , Z, I, Z, Z, Z],
                        [  Z  , Z, Z, I, Z, Z],
                        [  Z  , Z, Z, Z, I, Z],
                        [  Z  , Z, Z, Z, Z, I]])

        Y = np.block([  [W[1] , Z, Z, Z, Z, I],
                        [W[6] , Z, Z, Z, Z, Z],
                        [W[5] , I, Z, Z, Z, Z],
                        [W[4] , Z, I, Z, Z, Z],
                        [W[3] , Z, Z, I, Z, Z],
                        [W[2] , Z, Z, Z, I, Z]])       
        
    elif order == 7:
        T = np.block([  [-W[0], Z, Z, Z, Z, Z, Z],
                        [  Z  , I, Z, Z, Z, Z, Z],
                        [  Z  , Z, I, Z, Z, Z, Z],
                        [  Z  , Z, Z, I, Z, Z, Z],
                        [  Z  , Z, Z, Z, I, Z, Z],
                        [  Z  , Z, Z, Z, Z, I, Z],
                        [  Z  , Z, Z, Z, Z, Z, I]])

        Y = np.block([  [W[1] , Z, Z, Z, Z, Z, I],
                        [W[7] , Z, Z, Z, Z, Z, Z],
                        [W[6] , I, Z, Z, Z, Z, Z],
                        [W[5] , Z, I, Z, Z, Z, Z],
                        [W[4] , Z, Z, I, Z, Z, Z],
                        [W[3] , Z, Z, Z, I, Z, Z],
                        [W[2] , Z, Z, Z, Z, I, Z]])

    elif order == 8:
        T = np.block([  [-W[0], Z, Z, Z, Z, Z, Z, Z],
                        [  Z  , I, Z, Z, Z, Z, Z, Z],
                        [  Z  , Z, I, Z, Z, Z, Z, Z],
                        [  Z  , Z, Z, I, Z, Z, Z, Z],
                        [  Z  , Z, Z, Z, I, Z, Z, Z],
                        [  Z  , Z, Z, Z, Z, I, Z, Z],
                        [  Z  , Z, Z, Z, Z, Z, I, Z],
                        [  Z  , Z, Z, Z, Z, Z, Z, I]])

        Y = np.block([  [W[1] , Z, Z, Z, Z, Z, Z, I],
                        [W[8] , Z, Z, Z, Z, Z, Z, Z],
                        [W[7] , I, Z, Z, Z, Z, Z, Z],
                        [W[6] , Z, I, Z, Z, Z, Z, Z],
                        [W[5] , Z, Z, I, Z, Z, Z, Z],
                        [W[4] , Z, Z, Z, I, Z, Z, Z],
                        [W[3] , Z, Z, Z, Z, I, Z, Z],
                        [W[2] , Z, Z, Z, Z, Z, I, Z]])

    elif order == 9:
        T = np.block([  [-W[0], Z, Z, Z, Z, Z, Z, Z, Z],
                        [  Z  , I, Z, Z, Z, Z, Z, Z, Z],
                        [  Z  , Z, I, Z, Z, Z, Z, Z, Z],
                        [  Z  , Z, Z, I, Z, Z, Z, Z, Z],
                        [  Z  , Z, Z, Z, I, Z, Z, Z, Z],
                        [  Z  , Z, Z, Z, Z, I, Z, Z, Z],
                        [  Z  , Z, Z, Z, Z, Z, I, Z, Z],
                        [  Z  , Z, Z, Z, Z, Z, Z, I, Z],
                        [  Z  , Z, Z, Z, Z, Z, Z, Z, I]])

        Y = np.block([  [W[1] , Z, Z, Z, Z, Z, Z, Z, I],
                        [W[9] , Z, Z, Z, Z, Z, Z, Z, Z],
                        [W[8] , I, Z, Z, Z, Z, Z, Z, Z],
                        [W[7] , Z, I, Z, Z, Z, Z, Z, Z],
                        [W[6] , Z, Z, I, Z, Z, Z, Z, Z],
                        [W[5] , Z, Z, Z, I, Z, Z, Z, Z],
                        [W[4] , Z, Z, Z, Z, I, Z, Z, Z],
                        [W[3] , Z, Z, Z, Z, Z, I, Z, Z],
                        [W[2] , Z, Z, Z, Z, Z, Z, I, Z]])
        
    if   type_eigen == 0:
        T_inv = inv(T)
        eigenvalues, eigenvectors = eig(T_inv @ Y)
        beta = 1.0/eigenvalues
    
    elif type_eigen == 1:
        Y_inv = inv(Y)
        eigenvalues, eigenvectors = eig(T @ Y_inv)
        beta = eigenvalues

    return beta,eigenvectors
