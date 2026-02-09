import numpy as np

#Extension Sin Cooling, m>1
def call_s_5th(nx,m,r,pl,G,
               s,ds_dr,ds2_dr2,
               cs,dcs_dr,dcs2_dr2,
               o,do_dr,
               k,dk_dr):
       
       Y1 = [(m**3*o**3-m*k**2*o)/(k**3),
       (k**2-3*m**2*o**2)/(k**3),
       (3*m*o)/(k**3),
       -(1)/(k**3),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex)]

       Y2 = [-(-m**3*r*o**3*ds_dr+2*m**3*r*s*o**2*do_dr+m**3*(-s)*o**3-2*m*r*k*s*o*dk_dr+m*r*k**2*o*ds_dr+m*k**2*s*o)/(r*k**3*s),
       -(3*m**2*r*o**2*ds_dr-4*m**2*r*s*o*do_dr+3*m**2*s*o**2+2*r*k*s*dk_dr-r*k**2*ds_dr-k**2*s)/(r*k**3*s),
       -(-3*m*r*o*ds_dr+2*m*r*s*do_dr-3*m*s*o)/(r*k**3*s),
       -(r*ds_dr+s)/(r*k**3*s),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex)]

       Y3 = [(m*(m**4*(-s)*o**3+m**2*k**2*s*o+2*m**2*r*o**3*ds_dr-2*m**2*r*s*o**2*do_dr+4*r*k*s*o*dk_dr-2*r*k**2*o*ds_dr-2*r*k**2*s*do_dr))/(r**2*k**3*s),
       (m*(3*m**3*s*o**2-m*k**2*s-4*m*r*o**2*ds_dr))/(r**2*k**3*s),
       (m*(-3*m**2*s*o+2*r*o*ds_dr+2*r*s*do_dr))/(r**2*k**3*s),
       (m**2)/(r**2*k**3),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex)]

       Y4 = [-(-m**5*o**5+2*m**3*k**2*o**3-m*k**4*o)/(k**3*cs**2),
       -(5*m**4*o**4-6*m**2*k**2*o**2+k**4)/(k**3*cs**2),
       -(6*m*k**2*o-10*m**3*o**3)/(k**3*cs**2),
       -(10*m**2*o**2-2*k**2)/(k**3*cs**2),
       (5*m*o)/(k**3*cs**2),
       -(1)/(k**3*cs**2)]

       Y1w2 = [np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex),
       (m**3*o**3-m*k**2*o)/(k**3),
       (k**2-3*m**2*o**2)/(k**3),
       (3*m*o)/(k**3),
       -(1)/(k**3)]

       Y2w2 = [np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex),
       -(-m**3*r*o**3*ds_dr+2*m**3*r*s*o**2*do_dr+m**3*(-s)*o**3-2*m*r*k*s*o*dk_dr+m*r*k**2*o*ds_dr+m*k**2*s*o)/(r*k**3*s),
       -(3*m**2*r*o**2*ds_dr-4*m**2*r*s*o*do_dr+3*m**2*s*o**2+2*r*k*s*dk_dr-r*k**2*ds_dr-k**2*s)/(r*k**3*s),
       -(-3*m*r*o*ds_dr+2*m*r*s*do_dr-3*m*s*o)/(r*k**3*s),
       -(r*ds_dr+s)/(r*k**3*s)]

       Y3w2 = [np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex),
       (m*(m**4*(-s)*o**3+m**2*k**2*s*o+2*m**2*r*o**3*ds_dr-2*m**2*r*s*o**2*do_dr+4*r*k*s*o*dk_dr-2*r*k**2*o*ds_dr-2*r*k**2*s*do_dr))/(r**2*k**3*s),
       (m*(3*m**3*s*o**2-m*k**2*s-4*m*r*o**2*ds_dr))/(r**2*k**3*s),
       (m*(-3*m**2*s*o+2*r*o*ds_dr+2*r*s*do_dr))/(r**2*k**3*s),
       (m**2)/(r**2*k**3)]

       YBC1 = [-m**3*o**3,
       3*m**2*o**2,
       -3*m*o,
       np.ones(nx,dtype=complex),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex)]

       YBC2 = [-(2*m**3*o**3)/(r),
       (4*m**2*o**2)/(r),
       -(2*m*o)/(r),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex)]

       YBC3 = [(m**3*k**2*o**3-m**5*o**5)/(ds_dr),
       (5*m**4*o**4-3*m**2*k**2*o**2)/(ds_dr),
       (3*m*k**2*o-10*m**3*o**3)/(ds_dr),
       (10*m**2*o**2-k**2)/(ds_dr),
       -(5*m*o)/(ds_dr),
       (1)/(ds_dr)]
 
       YBC1w2 = [np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex),
       -m**3*o**3,
       3*m**2*o**2,
       -3*m*o,
       np.ones(nx,dtype=complex)]

       YBC2w2 = [np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex),
       -(2*m**3*o**3)/(r),
       (4*m**2*o**2)/(r),
       -(2*m*o)/(r),
       np.zeros(nx,dtype=complex)]
       
       YBR1   = np.copy(YBC1)
       YBR2   = np.copy(YBC2)

       YBR1w2 = np.copy(YBC1w2)
       YBR2w2 = np.copy(YBC2w2)
       
       if m >1 :
              YBR1 = [-m**5*o**5,
              5*m**4*o**4,
              -10*m**3*o**3,
              10*m**2*o**2,
              -5*m*o,
              np.ones(nx,dtype=complex)]

              YBR2 = [-(2*m**5*o**5)/(r),
              (8*m**4*o**4)/(r),
              -(12*m**3*o**3)/(r),
              (8*m**2*o**2)/(r),
              -(2*m*o)/(r),
              np.zeros(nx,dtype=complex)]

       return Y1,Y2,Y3,Y4,Y1w2,Y2w2,Y3w2,YBR1,YBR2,YBC1,YBC2,YBC3,YBR1w2,YBR2w2,YBC1w2,YBC2w2

def call_s_5th_TBC(nx,m,r,pl,G,
                   s,ds_dr,ds2_dr2,
                   cs,dcs_dr,dcs2_dr2,
                   o,do_dr,
                   k,dk_dr):
     
     YBT1 = [np.ones(nx,dtype=complex),
             np.zeros(nx,dtype=complex),
             np.zeros(nx,dtype=complex),
             np.zeros(nx,dtype=complex),
             np.zeros(nx,dtype=complex),
             np.zeros(nx,dtype=complex)]
     
     YBTK1 = [ds_dr/s + 1j*np.abs((np.pi*G*s/cs**2*(1+np.sqrt(np.complex128(1-(cs*k/(np.pi*G*s))**2*(1-m**2)))))),
             np.zeros(nx,dtype=complex),
             np.zeros(nx,dtype=complex),
             np.zeros(nx,dtype=complex),
             np.zeros(nx,dtype=complex),
             np.zeros(nx,dtype=complex)]       
     
     YBTK2 = [ds_dr/s + 1j*np.abs((np.pi*G*s/cs**2*(1-m*o/k*(cs*k/(np.pi*G*s))))),
             1j*np.pi*G*s/cs**2*(cs*k/(np.pi*G*s))/k,
             np.zeros(nx,dtype=complex),
             np.zeros(nx,dtype=complex),
             np.zeros(nx,dtype=complex),
             np.zeros(nx,dtype=complex)]       

     return YBT1,YBTK1,YBTK2

#Extension Sin Cooling, m>1 and DR H!=0
def call_s_3th_DR(nx,m,r,pl,G,
                  s,ds_dr,ds2_dr2,
                  cs,dcs_dr,dcs2_dr2,
                  o,do_dr,
                  k,dk_dr):

       Z = [np.zeros(nx,dtype=complex),
            np.zeros(nx,dtype=complex),
            np.zeros(nx,dtype=complex),
            np.zeros(nx,dtype=complex)]
       
       Y1 = [-m*o,
       np.ones(nx,dtype=complex),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex)]

       Y2 = np.copy(Z)
       Y3 = np.copy(Z)

       Y4 = [(m*k**2*o-m**3*o**3)/(cs**2),
       (3*m**2*o**2-k**2)/(cs**2),
       -(3*m*o)/(cs**2),
       (1)/(cs**2)]

       Y1w2 = [np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex),
       -m*o,
       np.ones(nx,dtype=complex)]

       Y2w2 = np.copy(Z)

       Y3w2 = np.copy(Z)

       YBC1 = [-m*o,
       np.ones(nx,dtype=complex),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex)]

       YBC2 = [-(2*m*o)/(r),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex)]

       YBC3 = [(m*k**2*o-m**3*o**3)/(ds_dr),
       (3*m**2*o**2-k**2)/(ds_dr),
       -(3*m*o)/(ds_dr),
       (1)/(ds_dr)]

       YBC1w2 = [np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex),
       -m*o,
       np.ones(nx,dtype=complex)]

       YBC2w2 = [np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex),
       -(2*m*o)/(r),
       np.zeros(nx,dtype=complex)]

       YBR1   = np.copy(YBC1)
       YBR2   = np.copy(YBC2)

       YBR1w2 = np.copy(YBC1w2)
       YBR2w2 = np.copy(YBC2w2)
       
       return Y1,Y2,Y3,Y4,Y1w2,Y2w2,Y3w2,YBR1,YBR2,YBC1,YBC2,YBC3,YBR1w2,YBR2w2,YBC1w2,YBC2w2

def call_s_5th_T1(nx,m,r,pl,G,
                  s,ds_dr,ds2_dr2,
                  cs,dcs_dr,dcs2_dr2,
                  o,do_dr,
                  k,dk_dr):

       Z = [np.zeros(nx,dtype=complex),
            np.zeros(nx,dtype=complex),
            np.zeros(nx,dtype=complex),
            np.zeros(nx,dtype=complex),
            np.zeros(nx,dtype=complex),
            np.zeros(nx,dtype=complex)]
       
       Y1 = [(m**3*o**3-m*k**2*o)/(k**3),
       (k**2-3*m**2*o**2)/(k**3),
       (3*m*o)/(k**3),
       -(1)/(k**3),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex)]
       
       Y2 = [-(-m**3*r*o**3*ds_dr+2*m**3*r*s*o**2*do_dr+m**3*(-s)*o**3-2*m*r*k*s*o*dk_dr+m*r*k**2*o*ds_dr+m*k**2*s*o)/(r*k**3*s),
       -(3*m**2*r*o**2*ds_dr-4*m**2*r*s*o*do_dr+3*m**2*s*o**2+2*r*k*s*dk_dr-r*k**2*ds_dr-k**2*s)/(r*k**3*s),
       -(-3*m*r*o*ds_dr+2*m*r*s*do_dr-3*m*s*o)/(r*k**3*s),
       -(r*ds_dr+s)/(r*k**3*s),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex)]
       
       #B
       """
       Y3 = [(m*(m**4*(-s)*o**3+m**2*k**2*s*o+2*m**2*r*o**3*ds_dr-2*m**2*r*s*o**2*do_dr+4*r*k*s*o*dk_dr-2*r*k**2*o*ds_dr-2*r*k**2*s*do_dr))/(r**2*k**3*s),
       (m*(3*m**3*s*o**2-m*k**2*s-4*m*r*o**2*ds_dr))/(r**2*k**3*s),
       (m*(-3*m**2*s*o+2*r*o*ds_dr+2*r*s*do_dr))/(r**2*k**3*s),
       (m**2)/(r**2*k**3),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex)]
       """

       #B1+B21 = B1 + T1
       Y3 = [(m**2*(-m**3*o**3+m*k**2*o-4*m*r*o**2*do_dr))/(r**2*k**3),
       (m**2*(3*m**2*o**2-k**2+4*r*o*do_dr))/(r**2*k**3),
       -(3*m**3*o)/(r**2*k**3),
       (m**2)/(r**2*k**3),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex)]
       
       Y2 = np.copy(Z)
       #Y3 = np.copy(Z)

       Y4 = [-(-m**5*o**5+2*m**3*k**2*o**3-m*k**4*o)/(k**3*cs**2),
       -(5*m**4*o**4-6*m**2*k**2*o**2+k**4)/(k**3*cs**2),
       -(6*m*k**2*o-10*m**3*o**3)/(k**3*cs**2),
       -(10*m**2*o**2-2*k**2)/(k**3*cs**2),
       (5*m*o)/(k**3*cs**2),
       -(1)/(k**3*cs**2)]

       Y1w2 = [np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex),
       (m**3*o**3-m*k**2*o)/(k**3),
       (k**2-3*m**2*o**2)/(k**3),
       (3*m*o)/(k**3),
       -(1)/(k**3)]

       Y2w2 = [np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex),
       -(-m**3*r*o**3*ds_dr+2*m**3*r*s*o**2*do_dr+m**3*(-s)*o**3-2*m*r*k*s*o*dk_dr+m*r*k**2*o*ds_dr+m*k**2*s*o)/(r*k**3*s),
       -(3*m**2*r*o**2*ds_dr-4*m**2*r*s*o*do_dr+3*m**2*s*o**2+2*r*k*s*dk_dr-r*k**2*ds_dr-k**2*s)/(r*k**3*s),
       -(-3*m*r*o*ds_dr+2*m*r*s*do_dr-3*m*s*o)/(r*k**3*s),
       -(r*ds_dr+s)/(r*k**3*s)]

       Y3w2 = [np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex),
       (m*(m**4*(-s)*o**3+m**2*k**2*s*o+2*m**2*r*o**3*ds_dr-2*m**2*r*s*o**2*do_dr+4*r*k*s*o*dk_dr-2*r*k**2*o*ds_dr-2*r*k**2*s*do_dr))/(r**2*k**3*s),
       (m*(3*m**3*s*o**2-m*k**2*s-4*m*r*o**2*ds_dr))/(r**2*k**3*s),
       (m*(-3*m**2*s*o+2*r*o*ds_dr+2*r*s*do_dr))/(r**2*k**3*s),
       (m**2)/(r**2*k**3)]

       YBC1 = [-m**3*o**3,
       3*m**2*o**2,
       -3*m*o,
       np.ones(nx,dtype=complex),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex)]

       YBC2 = [-(2*m**3*o**3)/(r),
       (4*m**2*o**2)/(r),
       -(2*m*o)/(r),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex)]

       YBC3 = [(m**3*k**2*o**3-m**5*o**5)/(ds_dr),
       (5*m**4*o**4-3*m**2*k**2*o**2)/(ds_dr),
       (3*m*k**2*o-10*m**3*o**3)/(ds_dr),
       (10*m**2*o**2-k**2)/(ds_dr),
       -(5*m*o)/(ds_dr),
       (1)/(ds_dr)]
 
       YBC1w2 = [np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex),
       -m**3*o**3,
       3*m**2*o**2,
       -3*m*o,
       np.ones(nx,dtype=complex)]

       YBC2w2 = [np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex),
       -(2*m**3*o**3)/(r),
       (4*m**2*o**2)/(r),
       -(2*m*o)/(r),
       np.zeros(nx,dtype=complex)]
       
       YBR1   = np.copy(YBC1)
       YBR2   = np.copy(YBC2)

       YBR1w2 = np.copy(YBC1w2)
       YBR2w2 = np.copy(YBC2w2)
 
       return Y1,Y2,Y3,Y4,Y1w2,Y2w2,Y3w2,YBR1,YBR2,YBC1,YBC2,YBC3,YBR1w2,YBR2w2,YBC1w2,YBC2w2

#Extension con Cooling, m>1
def call_s_8th_V1(nx,m,r,pl,G,
                  s,ds_dr,ds2_dr2,
                  cs,dcs_dr,dcs2_dr2,
                  o,do_dr,do2_dr2,
                  k,dk_dr,
                  b,f,th):

       Y1 = [(-b**3*m**6*o**6-3*1j*b**2*m**5*o**6+b**3*m**4*k**2*o**4+3*b*m**4*o**6+3*1j*b**2*m**3*k**2*o**4+1j*m**3*o**6-3*b*m**2*k**2*o**4-1j*m*k**2*o**4)/(b**3*k**3),
       (6*b**3*m**5*o**5+15*1j*b**2*m**4*o**5-4*b**3*m**3*k**2*o**3-12*b*m**3*o**5-9*1j*b**2*m**2*k**2*o**3-3*1j*m**2*o**5+6*b*m*k**2*o**3+1j*k**2*o**3)/(b**3*k**3),
       (-15*b**3*m**4*o**4-30*1j*b**2*m**3*o**4+6*b**3*m**2*k**2*o**2+18*b*m**2*o**4+9*1j*b**2*m*k**2*o**2+3*1j*m*o**4-3*b*k**2*o**2)/(b**3*k**3),
       (20*b**3*m**3*o**3+30*1j*b**2*m**2*o**3-4*b**3*m*k**2*o-12*b*m*o**3-3*1j*b**2*k**2*o-1j*o**3)/(b**3*k**3),
       (-15*b**3*m**2*o**2-15*1j*b**2*m*o**2+b**3*k**2+3*b*o**2)/(b**3*k**3),
       (6*b**3*m*o+3*1j*b**2*o)/(b**3*k**3),
       -(1)/(k**3),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex)]

       Y2 = [-(b**3*m**6*r*o**6*ds_dr-2*b**3*m**6*r*s*o**5*do_dr+b**3*m**6*s*o**6+3*1j*b**2*m**5*r*o**6*ds_dr-6*1j*b**2*m**5*r*s*o**5*do_dr+3*1j*b**2*m**5*s*o**6+2*b**3*m**4*r*k*s*o**4*dk_dr-b**3*m**4*r*k**2*o**4*ds_dr-b**3*m**4*k**2*s*o**4-3*b*m**4*r*o**6*ds_dr+6*b*m**4*r*s*o**5*do_dr-3*b*m**4*s*o**6+6*1j*b**2*m**3*r*k*s*o**4*dk_dr-3*1j*b**2*m**3*r*k**2*o**4*ds_dr-3*1j*b**2*m**3*k**2*s*o**4-1j*m**3*r*o**6*ds_dr+2*1j*m**3*r*s*o**5*do_dr-1j*m**3*s*o**6-6*b*m**2*r*k*s*o**4*dk_dr+3*b*m**2*r*k**2*o**4*ds_dr+3*b*m**2*k**2*s*o**4-2*1j*m*r*k*s*o**4*dk_dr+1j*m*r*k**2*o**4*ds_dr+1j*m*k**2*s*o**4)/(b**3*r*k**3*s),
       -(-6*b**3*m**5*r*o**5*ds_dr+10*b**3*m**5*r*s*o**4*do_dr-6*b**3*m**5*s*o**5-15*1j*b**2*m**4*r*o**5*ds_dr+24*1j*b**2*m**4*r*s*o**4*do_dr-15*1j*b**2*m**4*s*o**5-8*b**3*m**3*r*k*s*o**3*dk_dr+4*b**3*m**3*r*k**2*o**3*ds_dr+4*b**3*m**3*k**2*s*o**3+12*b*m**3*r*o**5*ds_dr-18*b*m**3*r*s*o**4*do_dr+12*b*m**3*s*o**5-18*1j*b**2*m**2*r*k*s*o**3*dk_dr+9*1j*b**2*m**2*r*k**2*o**3*ds_dr+9*1j*b**2*m**2*k**2*s*o**3+3*1j*m**2*r*o**5*ds_dr-4*1j*m**2*r*s*o**4*do_dr+3*1j*m**2*s*o**5+12*b*m*r*k*s*o**3*dk_dr-6*b*m*r*k**2*o**3*ds_dr-6*b*m*k**2*s*o**3+2*1j*r*k*s*o**3*dk_dr-1j*r*k**2*o**3*ds_dr-1j*k**2*s*o**3)/(b**3*r*k**3*s),
       -(15*b**3*m**4*r*o**4*ds_dr-20*b**3*m**4*r*s*o**3*do_dr+15*b**3*m**4*s*o**4+30*1j*b**2*m**3*r*o**4*ds_dr-36*1j*b**2*m**3*r*s*o**3*do_dr+30*1j*b**2*m**3*s*o**4+12*b**3*m**2*r*k*s*o**2*dk_dr-6*b**3*m**2*r*k**2*o**2*ds_dr-6*b**3*m**2*k**2*s*o**2-18*b*m**2*r*o**4*ds_dr+18*b*m**2*r*s*o**3*do_dr-18*b*m**2*s*o**4+18*1j*b**2*m*r*k*s*o**2*dk_dr-9*1j*b**2*m*r*k**2*o**2*ds_dr-9*1j*b**2*m*k**2*s*o**2-3*1j*m*r*o**4*ds_dr+2*1j*m*r*s*o**3*do_dr-3*1j*m*s*o**4-6*b*r*k*s*o**2*dk_dr+3*b*r*k**2*o**2*ds_dr+3*b*k**2*s*o**2)/(b**3*r*k**3*s),
       -(-20*b**3*m**3*r*o**3*ds_dr+20*b**3*m**3*r*s*o**2*do_dr-20*b**3*m**3*s*o**3-30*1j*b**2*m**2*r*o**3*ds_dr+24*1j*b**2*m**2*r*s*o**2*do_dr-30*1j*b**2*m**2*s*o**3-8*b**3*m*r*k*s*o*dk_dr+4*b**3*m*r*k**2*o*ds_dr+4*b**3*m*k**2*s*o+12*b*m*r*o**3*ds_dr-6*b*m*r*s*o**2*do_dr+12*b*m*s*o**3-6*1j*b**2*r*k*s*o*dk_dr+3*1j*b**2*r*k**2*o*ds_dr+3*1j*b**2*k**2*s*o+1j*r*o**3*ds_dr+1j*s*o**3)/(b**3*r*k**3*s),
       -(15*b**3*m**2*r*o**2*ds_dr-10*b**3*m**2*r*s*o*do_dr+15*b**3*m**2*s*o**2+15*1j*b**2*m*r*o**2*ds_dr-6*1j*b**2*m*r*s*o*do_dr+15*1j*b**2*m*s*o**2+2*b**3*r*k*s*dk_dr-b**3*r*k**2*ds_dr-b**3*k**2*s-3*b*r*o**2*ds_dr-3*b*s*o**2)/(b**3*r*k**3*s),
       -(-6*b**3*m*r*o*ds_dr+2*b**3*m*r*s*do_dr-6*b**3*m*s*o-3*1j*b**2*r*o*ds_dr-3*1j*b**2*s*o)/(b**3*r*k**3*s),
       -(b**3*r*ds_dr+b**3*s)/(b**3*r*k**3*s),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex)]

       Y3 = [(m*(b**3*m**7*s*o**6+3*1j*b**2*m**6*s*o**6-b**3*m**5*k**2*s*o**4-2*b**3*m**5*r*o**6*ds_dr+2*b**3*m**5*r*s*o**5*do_dr-3*b*m**5*s*o**6-3*1j*b**2*m**4*k**2*s*o**4-6*1j*b**2*m**4*r*o**6*ds_dr+6*1j*b**2*m**4*r*s*o**5*do_dr-1j*m**4*s*o**6-4*b**3*m**3*r*k*s*o**4*dk_dr+2*b**3*m**3*r*k**2*o**4*ds_dr+2*b**3*m**3*r*k**2*s*o**3*do_dr+3*b*m**3*k**2*s*o**4+6*b*m**3*r*o**6*ds_dr-6*b*m**3*r*s*o**5*do_dr-12*1j*b**2*m**2*r*k*s*o**4*dk_dr+6*1j*b**2*m**2*r*k**2*o**4*ds_dr+6*1j*b**2*m**2*r*k**2*s*o**3*do_dr+1j*m**2*k**2*s*o**4+2*1j*m**2*r*o**6*ds_dr-2*1j*m**2*r*s*o**5*do_dr+12*b*m*r*k*s*o**4*dk_dr-6*b*m*r*k**2*o**4*ds_dr-6*b*m*r*k**2*s*o**3*do_dr+4*1j*r*k*s*o**4*dk_dr-2*1j*r*k**2*o**4*ds_dr-2*1j*r*k**2*s*o**3*do_dr))/(b**3*r**2*k**3*s),
       (m*(-6*b**3*m**6*s*o**5-15*1j*b**2*m**5*s*o**5+4*b**3*m**4*k**2*s*o**3+10*b**3*m**4*r*o**5*ds_dr-6*b**3*m**4*r*s*o**4*do_dr+12*b*m**4*s*o**5+9*1j*b**2*m**3*k**2*s*o**3+24*1j*b**2*m**3*r*o**5*ds_dr-12*1j*b**2*m**3*r*s*o**4*do_dr+3*1j*m**3*s*o**5+12*b**3*m**2*r*k*s*o**3*dk_dr-6*b**3*m**2*r*k**2*o**3*ds_dr-6*b**3*m**2*r*k**2*s*o**2*do_dr-6*b*m**2*k**2*s*o**3-18*b*m**2*r*o**5*ds_dr+6*b*m**2*r*s*o**4*do_dr+24*1j*b**2*m*r*k*s*o**3*dk_dr-12*1j*b**2*m*r*k**2*o**3*ds_dr-12*1j*b**2*m*r*k**2*s*o**2*do_dr-1j*m*k**2*s*o**3-4*1j*m*r*o**5*ds_dr-12*b*r*k*s*o**3*dk_dr+6*b*r*k**2*o**3*ds_dr+6*b*r*k**2*s*o**2*do_dr))/(b**3*r**2*k**3*s),
       (m*(15*b**3*m**5*s*o**4+30*1j*b**2*m**4*s*o**4-6*b**3*m**3*k**2*s*o**2-20*b**3*m**3*r*o**4*ds_dr+4*b**3*m**3*r*s*o**3*do_dr-18*b*m**3*s*o**4-9*1j*b**2*m**2*k**2*s*o**2-36*1j*b**2*m**2*r*o**4*ds_dr-3*1j*m**2*s*o**4-12*b**3*m*r*k*s*o**2*dk_dr+6*b**3*m*r*k**2*o**2*ds_dr+6*b**3*m*r*k**2*s*o*do_dr+3*b*m*k**2*s*o**2+18*b*m*r*o**4*ds_dr+6*b*m*r*s*o**3*do_dr-12*1j*b**2*r*k*s*o**2*dk_dr+6*1j*b**2*r*k**2*o**2*ds_dr+6*1j*b**2*r*k**2*s*o*do_dr+2*1j*r*o**4*ds_dr+2*1j*r*s*o**3*do_dr))/(b**3*r**2*k**3*s),
       (m*(-20*b**3*m**4*s*o**3-30*1j*b**2*m**3*s*o**3+4*b**3*m**2*k**2*s*o+20*b**3*m**2*r*o**3*ds_dr+4*b**3*m**2*r*s*o**2*do_dr+12*b*m**2*s*o**3+3*1j*b**2*m*k**2*s*o+24*1j*b**2*m*r*o**3*ds_dr+12*1j*b**2*m*r*s*o**2*do_dr+1j*m*s*o**3+4*b**3*r*k*s*o*dk_dr-2*b**3*r*k**2*o*ds_dr-2*b**3*r*k**2*s*do_dr-6*b*r*o**3*ds_dr-6*b*r*s*o**2*do_dr))/(b**3*r**2*k**3*s),
       (m*(15*b**3*m**3*s*o**2+15*1j*b**2*m**2*s*o**2-b**3*m*k**2*s-10*b**3*m*r*o**2*ds_dr-6*b**3*m*r*s*o*do_dr-3*b*m*s*o**2-6*1j*b**2*r*o**2*ds_dr-6*1j*b**2*r*s*o*do_dr))/(b**3*r**2*k**3*s),
       (m*(-6*b**3*m**2*s*o-3*1j*b**2*m*s*o+2*b**3*r*o*ds_dr+2*b**3*r*s*do_dr))/(b**3*r**2*k**3*s),
       (m**2)/(r**2*k**3),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex)]

       Y4 = [-(b**3*m**8*o**8+3*1j*b**2*m**7*o**8-2*b**3*m**6*k**2*o**6-3*b*m**6*o**8-6*1j*b**2*m**5*k**2*o**6-1j*m**5*o**8+b**3*m**4*k**4*o**4+6*b*m**4*k**2*o**6+3*1j*b**2*m**3*k**4*o**4+2*1j*m**3*k**2*o**6-3*b*m**2*k**4*o**4-1j*m*k**4*o**4)/(b**3*k**3*cs**2),
       -(-8*b**3*m**7*o**7-21*1j*b**2*m**6*o**7+12*b**3*m**5*k**2*o**5+18*b*m**5*o**7+30*1j*b**2*m**4*k**2*o**5+5*1j*m**4*o**7-4*b**3*m**3*k**4*o**3-24*b*m**3*k**2*o**5-9*1j*b**2*m**2*k**4*o**3-6*1j*m**2*k**2*o**5+6*b*m*k**4*o**3+1j*k**4*o**3)/(b**3*k**3*cs**2),
       -(28*b**3*m**6*o**6+63*1j*b**2*m**5*o**6-30*b**3*m**4*k**2*o**4-45*b*m**4*o**6-60*1j*b**2*m**3*k**2*o**4-10*1j*m**3*o**6+6*b**3*m**2*k**4*o**2+36*b*m**2*k**2*o**4+9*1j*b**2*m*k**4*o**2+6*1j*m*k**2*o**4-3*b*k**4*o**2)/(b**3*k**3*cs**2),
       -(-56*b**3*m**5*o**5-105*1j*b**2*m**4*o**5+40*b**3*m**3*k**2*o**3+60*b*m**3*o**5+60*1j*b**2*m**2*k**2*o**3+10*1j*m**2*o**5-4*b**3*m*k**4*o-24*b*m*k**2*o**3-3*1j*b**2*k**4*o-2*1j*k**2*o**3)/(b**3*k**3*cs**2),
       -(70*b**3*m**4*o**4+105*1j*b**2*m**3*o**4-30*b**3*m**2*k**2*o**2-45*b*m**2*o**4-30*1j*b**2*m*k**2*o**2-5*1j*m*o**4+b**3*k**4+6*b*k**2*o**2)/(b**3*k**3*cs**2),
       -(-56*b**3*m**3*o**3-63*1j*b**2*m**2*o**3+12*b**3*m*k**2*o+18*b*m*o**3+6*1j*b**2*k**2*o+1j*o**3)/(b**3*k**3*cs**2),
       -(28*b**3*m**2*o**2+21*1j*b**2*m*o**2-2*b**3*k**2-3*b*o**2)/(b**3*k**3*cs**2),
       -(-8*b**3*m*o-3*1j*b**2*o)/(b**3*k**3*cs**2),
       -(1)/(k**3*cs**2)]

       Y5 = [(b**3*f*(-m**6)*o**6-2*1j*b**2*f*m**5*o**6-1j*b**2*th*m**5*o**6+b**3*f*m**4*k**2*o**4+b*f*m**4*o**6+2*b*th*m**4*o**6+2*1j*b**2*f*m**3*k**2*o**4+1j*b**2*th*m**3*k**2*o**4+1j*th*m**3*o**6-b*f*m**2*k**2*o**4-2*b*th*m**2*k**2*o**4-1j*th*m*k**2*o**4)/(b**3*f*k**3),
       (6*b**3*f*m**5*o**5+10*1j*b**2*f*m**4*o**5+5*1j*b**2*th*m**4*o**5-4*b**3*f*m**3*k**2*o**3-4*b*f*m**3*o**5-8*b*th*m**3*o**5-6*1j*b**2*f*m**2*k**2*o**3-3*1j*b**2*th*m**2*k**2*o**3-3*1j*th*m**2*o**5+2*b*f*m*k**2*o**3+4*b*th*m*k**2*o**3+1j*th*k**2*o**3)/(b**3*f*k**3),
       (-15*b**3*f*m**4*o**4-20*1j*b**2*f*m**3*o**4-10*1j*b**2*th*m**3*o**4+6*b**3*f*m**2*k**2*o**2+6*b*f*m**2*o**4+12*b*th*m**2*o**4+6*1j*b**2*f*m*k**2*o**2+3*1j*b**2*th*m*k**2*o**2+3*1j*th*m*o**4-b*f*k**2*o**2-2*b*th*k**2*o**2)/(b**3*f*k**3),
       (20*b**3*f*m**3*o**3+20*1j*b**2*f*m**2*o**3+10*1j*b**2*th*m**2*o**3-4*b**3*f*m*k**2*o-4*b*f*m*o**3-8*b*th*m*o**3-2*1j*b**2*f*k**2*o-1j*b**2*th*k**2*o-1j*th*o**3)/(b**3*f*k**3),
       (-15*b**3*f*m**2*o**2-10*1j*b**2*f*m*o**2-5*1j*b**2*th*m*o**2+b**3*f*k**2+b*f*o**2+2*b*th*o**2)/(b**3*f*k**3),
       (6*b**3*f*m*o+2*1j*b**2*f*o+1j*b**2*th*o)/(b**3*f*k**3),
       -(1)/(k**3),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex)]

       Y6 = [-(b**3*f*m**6*r*o**6*ds_dr-2*b**3*f*m**6*r*s*o**5*do_dr+b**3*f*m**6*s*o**6+2*1j*b**2*f*m**5*r*o**6*ds_dr-4*1j*b**2*f*m**5*r*s*o**5*do_dr+2*1j*b**2*f*m**5*s*o**6+1j*b**2*th*m**5*r*o**6*ds_dr-2*1j*b**2*th*m**5*r*s*o**5*do_dr+1j*b**2*th*m**5*s*o**6+2*b**3*f*m**4*r*k*s*o**4*dk_dr-b**3*f*m**4*r*k**2*o**4*ds_dr-b**3*f*m**4*k**2*s*o**4-b*f*m**4*r*o**6*ds_dr+2*b*f*m**4*r*s*o**5*do_dr-b*f*m**4*s*o**6-2*b*th*m**4*r*o**6*ds_dr+4*b*th*m**4*r*s*o**5*do_dr-2*b*th*m**4*s*o**6+4*1j*b**2*f*m**3*r*k*s*o**4*dk_dr-2*1j*b**2*f*m**3*r*k**2*o**4*ds_dr-2*1j*b**2*f*m**3*k**2*s*o**4+2*1j*b**2*th*m**3*r*k*s*o**4*dk_dr-1j*b**2*th*m**3*r*k**2*o**4*ds_dr-1j*b**2*th*m**3*k**2*s*o**4-1j*th*m**3*r*o**6*ds_dr+2*1j*th*m**3*r*s*o**5*do_dr-1j*th*m**3*s*o**6-2*b*f*m**2*r*k*s*o**4*dk_dr+b*f*m**2*r*k**2*o**4*ds_dr+b*f*m**2*k**2*s*o**4-4*b*th*m**2*r*k*s*o**4*dk_dr+2*b*th*m**2*r*k**2*o**4*ds_dr+2*b*th*m**2*k**2*s*o**4-2*1j*th*m*r*k*s*o**4*dk_dr+1j*th*m*r*k**2*o**4*ds_dr+1j*th*m*k**2*s*o**4)/(b**3*f*r*k**3*s),
       -(-6*b**3*f*m**5*r*o**5*ds_dr+10*b**3*f*m**5*r*s*o**4*do_dr-6*b**3*f*m**5*s*o**5-10*1j*b**2*f*m**4*r*o**5*ds_dr+16*1j*b**2*f*m**4*r*s*o**4*do_dr-10*1j*b**2*f*m**4*s*o**5-5*1j*b**2*th*m**4*r*o**5*ds_dr+8*1j*b**2*th*m**4*r*s*o**4*do_dr-5*1j*b**2*th*m**4*s*o**5-8*b**3*f*m**3*r*k*s*o**3*dk_dr+4*b**3*f*m**3*r*k**2*o**3*ds_dr+4*b**3*f*m**3*k**2*s*o**3+4*b*f*m**3*r*o**5*ds_dr-6*b*f*m**3*r*s*o**4*do_dr+4*b*f*m**3*s*o**5+8*b*th*m**3*r*o**5*ds_dr-12*b*th*m**3*r*s*o**4*do_dr+8*b*th*m**3*s*o**5-12*1j*b**2*f*m**2*r*k*s*o**3*dk_dr+6*1j*b**2*f*m**2*r*k**2*o**3*ds_dr+6*1j*b**2*f*m**2*k**2*s*o**3-6*1j*b**2*th*m**2*r*k*s*o**3*dk_dr+3*1j*b**2*th*m**2*r*k**2*o**3*ds_dr+3*1j*b**2*th*m**2*k**2*s*o**3+3*1j*th*m**2*r*o**5*ds_dr-4*1j*th*m**2*r*s*o**4*do_dr+3*1j*th*m**2*s*o**5+4*b*f*m*r*k*s*o**3*dk_dr-2*b*f*m*r*k**2*o**3*ds_dr-2*b*f*m*k**2*s*o**3+8*b*th*m*r*k*s*o**3*dk_dr-4*b*th*m*r*k**2*o**3*ds_dr-4*b*th*m*k**2*s*o**3+2*1j*th*r*k*s*o**3*dk_dr-1j*th*r*k**2*o**3*ds_dr-1j*th*k**2*s*o**3)/(b**3*f*r*k**3*s),
       -(15*b**3*f*m**4*r*o**4*ds_dr-20*b**3*f*m**4*r*s*o**3*do_dr+15*b**3*f*m**4*s*o**4+20*1j*b**2*f*m**3*r*o**4*ds_dr-24*1j*b**2*f*m**3*r*s*o**3*do_dr+20*1j*b**2*f*m**3*s*o**4+10*1j*b**2*th*m**3*r*o**4*ds_dr-12*1j*b**2*th*m**3*r*s*o**3*do_dr+10*1j*b**2*th*m**3*s*o**4+12*b**3*f*m**2*r*k*s*o**2*dk_dr-6*b**3*f*m**2*r*k**2*o**2*ds_dr-6*b**3*f*m**2*k**2*s*o**2-6*b*f*m**2*r*o**4*ds_dr+6*b*f*m**2*r*s*o**3*do_dr-6*b*f*m**2*s*o**4-12*b*th*m**2*r*o**4*ds_dr+12*b*th*m**2*r*s*o**3*do_dr-12*b*th*m**2*s*o**4+12*1j*b**2*f*m*r*k*s*o**2*dk_dr-6*1j*b**2*f*m*r*k**2*o**2*ds_dr-6*1j*b**2*f*m*k**2*s*o**2+6*1j*b**2*th*m*r*k*s*o**2*dk_dr-3*1j*b**2*th*m*r*k**2*o**2*ds_dr-3*1j*b**2*th*m*k**2*s*o**2-3*1j*th*m*r*o**4*ds_dr+2*1j*th*m*r*s*o**3*do_dr-3*1j*th*m*s*o**4-2*b*f*r*k*s*o**2*dk_dr+b*f*r*k**2*o**2*ds_dr+b*f*k**2*s*o**2-4*b*th*r*k*s*o**2*dk_dr+2*b*th*r*k**2*o**2*ds_dr+2*b*th*k**2*s*o**2)/(b**3*f*r*k**3*s),
       -(-20*b**3*f*m**3*r*o**3*ds_dr+20*b**3*f*m**3*r*s*o**2*do_dr-20*b**3*f*m**3*s*o**3-20*1j*b**2*f*m**2*r*o**3*ds_dr+16*1j*b**2*f*m**2*r*s*o**2*do_dr-20*1j*b**2*f*m**2*s*o**3-10*1j*b**2*th*m**2*r*o**3*ds_dr+8*1j*b**2*th*m**2*r*s*o**2*do_dr-10*1j*b**2*th*m**2*s*o**3-8*b**3*f*m*r*k*s*o*dk_dr+4*b**3*f*m*r*k**2*o*ds_dr+4*b**3*f*m*k**2*s*o+4*b*f*m*r*o**3*ds_dr-2*b*f*m*r*s*o**2*do_dr+4*b*f*m*s*o**3+8*b*th*m*r*o**3*ds_dr-4*b*th*m*r*s*o**2*do_dr+8*b*th*m*s*o**3-4*1j*b**2*f*r*k*s*o*dk_dr+2*1j*b**2*f*r*k**2*o*ds_dr+2*1j*b**2*f*k**2*s*o-2*1j*b**2*th*r*k*s*o*dk_dr+1j*b**2*th*r*k**2*o*ds_dr+1j*b**2*th*k**2*s*o+1j*th*r*o**3*ds_dr+1j*th*s*o**3)/(b**3*f*r*k**3*s),
       -(15*b**3*f*m**2*r*o**2*ds_dr-10*b**3*f*m**2*r*s*o*do_dr+15*b**3*f*m**2*s*o**2+10*1j*b**2*f*m*r*o**2*ds_dr-4*1j*b**2*f*m*r*s*o*do_dr+10*1j*b**2*f*m*s*o**2+5*1j*b**2*th*m*r*o**2*ds_dr-2*1j*b**2*th*m*r*s*o*do_dr+5*1j*b**2*th*m*s*o**2+2*b**3*f*r*k*s*dk_dr-b**3*f*r*k**2*ds_dr-b**3*f*k**2*s-b*f*r*o**2*ds_dr-b*f*s*o**2-2*b*th*r*o**2*ds_dr-2*b*th*s*o**2)/(b**3*f*r*k**3*s),
       -(-6*b**3*f*m*r*o*ds_dr+2*b**3*f*m*r*s*do_dr-6*b**3*f*m*s*o-2*1j*b**2*f*r*o*ds_dr-2*1j*b**2*f*s*o-1j*b**2*th*r*o*ds_dr-1j*b**2*th*s*o)/(b**3*f*r*k**3*s),
       -(b**3*f*r*ds_dr+b**3*f*s)/(b**3*f*r*k**3*s),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex)]

       Y7 = [np.zeros(nx,dtype=complex),
       (2*(f-th)*do_dr*(-1j*b*m**4*o**4+m**3*o**4+1j*b*m**2*k**2*o**2-m*k**2*o**2))/(b**2*f*k**3),
       (2*(f-th)*do_dr*(4*1j*b*m**3*o**3-3*m**2*o**3-2*1j*b*m*k**2*o+k**2*o))/(b**2*f*k**3),
       (2*(f-th)*do_dr*(-6*1j*b*m**2*o**2+3*m*o**2+1j*b*k**2))/(b**2*f*k**3),
       (2*(f-th)*do_dr*(-o+4*1j*b*m*o))/(b**2*f*k**3),
       -(2*1j*(f-th)*do_dr)/(b*f*k**3),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex)]

       Y8 = [(1j*(f-th)*o*ds_dr*(-b**2*m**5*o**5-2*1j*b*m**4*o**5+b**2*m**3*k**2*o**3+m**3*o**5+2*1j*b*m**2*k**2*o**3-m*k**2*o**3))/(b**3*f*k**3*s),
       (1j*(f-th)*o*ds_dr*(5*b**2*m**4*o**4+8*1j*b*m**3*o**4-3*b**2*m**2*k**2*o**2-3*m**2*o**4-4*1j*b*m*k**2*o**2+k**2*o**2))/(b**3*f*k**3*s),
       (1j*(f-th)*o*ds_dr*(-10*b**2*m**3*o**3-12*1j*b*m**2*o**3+3*b**2*m*k**2*o+3*m*o**3+2*1j*b*k**2*o))/(b**3*f*k**3*s),
       (1j*(f-th)*o*ds_dr*(10*b**2*m**2*o**2+8*1j*b*m*o**2-b**2*k**2-o**2))/(b**3*f*k**3*s),
       (1j*(f-th)*o*ds_dr*(-5*b**2*m*o-2*1j*b*o))/(b**3*f*k**3*s),
       (1j*(f-th)*o*ds_dr)/(b*f*k**3*s),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex)]

       Y9 = [(m*(b**3*f*s*o**6*m**7+2*1j*b**2*f*s*o**6*m**6+1j*b**2*th*s*o**6*m**6-b*f*s*o**6*m**5-2*b*th*s*o**6*m**5-b**3*f*k**2*s*o**4*m**5-2*r*b**3*f*o**6*ds_dr*m**5+2*r*b**3*f*s*o**5*do_dr*m**5-1j*th*s*o**6*m**4-2*1j*b**2*f*k**2*s*o**4*m**4-1j*b**2*th*k**2*s*o**4*m**4-4*1j*r*b**2*f*o**6*ds_dr*m**4-2*1j*r*b**2*th*o**6*ds_dr*m**4+4*1j*r*b**2*f*s*o**5*do_dr*m**4+2*1j*r*b**2*th*s*o**5*do_dr*m**4+b*f*k**2*s*o**4*m**3+2*b*th*k**2*s*o**4*m**3-4*r*b**3*f*k*s*o**4*dk_dr*m**3+2*r*b*f*o**6*ds_dr*m**3+4*r*b*th*o**6*ds_dr*m**3+2*r*b**3*f*k**2*o**4*ds_dr*m**3-2*r*b*f*s*o**5*do_dr*m**3-4*r*b*th*s*o**5*do_dr*m**3+2*r*b**3*f*k**2*s*o**3*do_dr*m**3+1j*th*k**2*s*o**4*m**2-8*1j*r*b**2*f*k*s*o**4*dk_dr*m**2-4*1j*r*b**2*th*k*s*o**4*dk_dr*m**2+2*1j*r*th*o**6*ds_dr*m**2+4*1j*r*b**2*f*k**2*o**4*ds_dr*m**2+2*1j*r*b**2*th*k**2*o**4*ds_dr*m**2-2*1j*r*th*s*o**5*do_dr*m**2+4*1j*r*b**2*f*k**2*s*o**3*do_dr*m**2+2*1j*r*b**2*th*k**2*s*o**3*do_dr*m**2+4*r*b*f*k*s*o**4*dk_dr*m+8*r*b*th*k*s*o**4*dk_dr*m-2*r*b*f*k**2*o**4*ds_dr*m-4*r*b*th*k**2*o**4*ds_dr*m-2*r*b*f*k**2*s*o**3*do_dr*m-4*r*b*th*k**2*s*o**3*do_dr*m+4*1j*r*th*k*s*o**4*dk_dr-2*1j*r*th*k**2*o**4*ds_dr-2*1j*r*th*k**2*s*o**3*do_dr))/(r**2*b**3*f*k**3*s),
       (m*(-6*b**3*f*m**6*s*o**5-10*1j*b**2*f*m**5*s*o**5-5*1j*b**2*th*m**5*s*o**5+4*b**3*f*m**4*k**2*s*o**3+10*b**3*f*m**4*r*o**5*ds_dr-6*b**3*f*m**4*r*s*o**4*do_dr+4*b*f*m**4*s*o**5+8*b*th*m**4*s*o**5+6*1j*b**2*f*m**3*k**2*s*o**3+16*1j*b**2*f*m**3*r*o**5*ds_dr-8*1j*b**2*f*m**3*r*s*o**4*do_dr+3*1j*b**2*th*m**3*k**2*s*o**3+8*1j*b**2*th*m**3*r*o**5*ds_dr-4*1j*b**2*th*m**3*r*s*o**4*do_dr+3*1j*th*m**3*s*o**5+12*b**3*f*m**2*r*k*s*o**3*dk_dr-6*b**3*f*m**2*r*k**2*o**3*ds_dr-6*b**3*f*m**2*r*k**2*s*o**2*do_dr-2*b*f*m**2*k**2*s*o**3-6*b*f*m**2*r*o**5*ds_dr+2*b*f*m**2*r*s*o**4*do_dr-4*b*th*m**2*k**2*s*o**3-12*b*th*m**2*r*o**5*ds_dr+4*b*th*m**2*r*s*o**4*do_dr+16*1j*b**2*f*m*r*k*s*o**3*dk_dr-8*1j*b**2*f*m*r*k**2*o**3*ds_dr-8*1j*b**2*f*m*r*k**2*s*o**2*do_dr+8*1j*b**2*th*m*r*k*s*o**3*dk_dr-4*1j*b**2*th*m*r*k**2*o**3*ds_dr-4*1j*b**2*th*m*r*k**2*s*o**2*do_dr-1j*th*m*k**2*s*o**3-4*1j*th*m*r*o**5*ds_dr-4*b*f*r*k*s*o**3*dk_dr+2*b*f*r*k**2*o**3*ds_dr+2*b*f*r*k**2*s*o**2*do_dr-8*b*th*r*k*s*o**3*dk_dr+4*b*th*r*k**2*o**3*ds_dr+4*b*th*r*k**2*s*o**2*do_dr))/(b**3*f*r**2*k**3*s),
       (m*(15*b**3*f*m**5*s*o**4+20*1j*b**2*f*m**4*s*o**4+10*1j*b**2*th*m**4*s*o**4-6*b**3*f*m**3*k**2*s*o**2-20*b**3*f*m**3*r*o**4*ds_dr+4*b**3*f*m**3*r*s*o**3*do_dr-6*b*f*m**3*s*o**4-12*b*th*m**3*s*o**4-6*1j*b**2*f*m**2*k**2*s*o**2-24*1j*b**2*f*m**2*r*o**4*ds_dr-3*1j*b**2*th*m**2*k**2*s*o**2-12*1j*b**2*th*m**2*r*o**4*ds_dr-3*1j*th*m**2*s*o**4-12*b**3*f*m*r*k*s*o**2*dk_dr+6*b**3*f*m*r*k**2*o**2*ds_dr+6*b**3*f*m*r*k**2*s*o*do_dr+b*f*m*k**2*s*o**2+6*b*f*m*r*o**4*ds_dr+2*b*f*m*r*s*o**3*do_dr+2*b*th*m*k**2*s*o**2+12*b*th*m*r*o**4*ds_dr+4*b*th*m*r*s*o**3*do_dr-8*1j*b**2*f*r*k*s*o**2*dk_dr+4*1j*b**2*f*r*k**2*o**2*ds_dr+4*1j*b**2*f*r*k**2*s*o*do_dr-4*1j*b**2*th*r*k*s*o**2*dk_dr+2*1j*b**2*th*r*k**2*o**2*ds_dr+2*1j*b**2*th*r*k**2*s*o*do_dr+2*1j*th*r*o**4*ds_dr+2*1j*th*r*s*o**3*do_dr))/(b**3*f*r**2*k**3*s),
       (m*(-20*b**3*f*m**4*s*o**3-20*1j*b**2*f*m**3*s*o**3-10*1j*b**2*th*m**3*s*o**3+4*b**3*f*m**2*k**2*s*o+20*b**3*f*m**2*r*o**3*ds_dr+4*b**3*f*m**2*r*s*o**2*do_dr+4*b*f*m**2*s*o**3+8*b*th*m**2*s*o**3+2*1j*b**2*f*m*k**2*s*o+16*1j*b**2*f*m*r*o**3*ds_dr+8*1j*b**2*f*m*r*s*o**2*do_dr+1j*b**2*th*m*k**2*s*o+8*1j*b**2*th*m*r*o**3*ds_dr+4*1j*b**2*th*m*r*s*o**2*do_dr+1j*th*m*s*o**3+4*b**3*f*r*k*s*o*dk_dr-2*b**3*f*r*k**2*o*ds_dr-2*b**3*f*r*k**2*s*do_dr-2*b*f*r*o**3*ds_dr-2*b*f*r*s*o**2*do_dr-4*b*th*r*o**3*ds_dr-4*b*th*r*s*o**2*do_dr))/(b**3*f*r**2*k**3*s),
       (m*(15*b**3*f*m**3*s*o**2+10*1j*b**2*f*m**2*s*o**2+5*1j*b**2*th*m**2*s*o**2-b**3*f*m*k**2*s-10*b**3*f*m*r*o**2*ds_dr-6*b**3*f*m*r*s*o*do_dr-b*f*m*s*o**2-2*b*th*m*s*o**2-4*1j*b**2*f*r*o**2*ds_dr-4*1j*b**2*f*r*s*o*do_dr-2*1j*b**2*th*r*o**2*ds_dr-2*1j*b**2*th*r*s*o*do_dr))/(b**3*f*r**2*k**3*s),
       (m*(-6*b**3*f*m**2*s*o-2*1j*b**2*f*m*s*o-1j*b**2*th*m*s*o+2*b**3*f*r*o*ds_dr+2*b**3*f*r*s*do_dr))/(b**3*f*r**2*k**3*s),
       (m**2)/(r**2*k**3),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex)]

       Y10 = [np.zeros(nx,dtype=complex),
       ((f-th)*do_dr*(-1j*b*m**4*r*o**4*ds_dr+2*1j*b*m**4*r*s*o**3*do_dr-1j*b*m**4*s*o**4+m**3*r*o**4*ds_dr-2*m**3*r*s*o**3*do_dr+m**3*s*o**4-2*1j*b*m**2*r*k*s*o**2*dk_dr+1j*b*m**2*r*k**2*o**2*ds_dr+1j*b*m**2*k**2*s*o**2+2*m*r*k*s*o**2*dk_dr-m*r*k**2*o**2*ds_dr-m*k**2*s*o**2))/(b**2*f*r*k**3*s),
       ((f-th)*do_dr*(4*1j*b*m**3*r*o**3*ds_dr-6*1j*b*m**3*r*s*o**2*do_dr+4*1j*b*m**3*s*o**3-3*m**2*r*o**3*ds_dr+4*m**2*r*s*o**2*do_dr-3*m**2*s*o**3+4*1j*b*m*r*k*s*o*dk_dr-2*1j*b*m*r*k**2*o*ds_dr-2*1j*b*m*k**2*s*o-2*r*k*s*o*dk_dr+r*k**2*o*ds_dr+k**2*s*o))/(b**2*f*r*k**3*s),
       ((f-th)*do_dr*(-6*1j*b*m**2*r*o**2*ds_dr+6*1j*b*m**2*r*s*o*do_dr-6*1j*b*m**2*s*o**2+3*m*r*o**2*ds_dr-2*m*r*s*o*do_dr+3*m*s*o**2-2*1j*b*r*k*s*dk_dr+1j*b*r*k**2*ds_dr+1j*b*k**2*s))/(b**2*f*r*k**3*s),
       ((f-th)*do_dr*(4*1j*b*m*r*o*ds_dr-2*1j*b*m*r*s*do_dr+4*1j*b*m*s*o-r*o*ds_dr-s*o))/(b**2*f*r*k**3*s),
       ((f-th)*do_dr*(-1j*b*r*ds_dr-1j*b*s))/(b**2*f*r*k**3*s),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex)]

       Y11 = [(1j*(f-th)*o*ds_dr*(-b**2*m**5*r*o**5*ds_dr+2*b**2*m**5*r*s*o**4*do_dr-b**2*m**5*s*o**5-2*1j*b*m**4*r*o**5*ds_dr+4*1j*b*m**4*r*s*o**4*do_dr-2*1j*b*m**4*s*o**5-2*b**2*m**3*r*k*s*o**3*dk_dr+b**2*m**3*r*k**2*o**3*ds_dr+b**2*m**3*k**2*s*o**3+m**3*r*o**5*ds_dr-2*m**3*r*s*o**4*do_dr+m**3*s*o**5-4*1j*b*m**2*r*k*s*o**3*dk_dr+2*1j*b*m**2*r*k**2*o**3*ds_dr+2*1j*b*m**2*k**2*s*o**3+2*m*r*k*s*o**3*dk_dr-m*r*k**2*o**3*ds_dr-m*k**2*s*o**3))/(b**3*f*r*k**3*s**2),
       (1j*(f-th)*o*ds_dr*(5*b**2*m**4*r*o**4*ds_dr-8*b**2*m**4*r*s*o**3*do_dr+5*b**2*m**4*s*o**4+8*1j*b*m**3*r*o**4*ds_dr-12*1j*b*m**3*r*s*o**3*do_dr+8*1j*b*m**3*s*o**4+6*b**2*m**2*r*k*s*o**2*dk_dr-3*b**2*m**2*r*k**2*o**2*ds_dr-3*b**2*m**2*k**2*s*o**2-3*m**2*r*o**4*ds_dr+4*m**2*r*s*o**3*do_dr-3*m**2*s*o**4+8*1j*b*m*r*k*s*o**2*dk_dr-4*1j*b*m*r*k**2*o**2*ds_dr-4*1j*b*m*k**2*s*o**2-2*r*k*s*o**2*dk_dr+r*k**2*o**2*ds_dr+k**2*s*o**2))/(b**3*f*r*k**3*s**2),
       (1j*(f-th)*o*ds_dr*(-10*b**2*m**3*r*o**3*ds_dr+12*b**2*m**3*r*s*o**2*do_dr-10*b**2*m**3*s*o**3-12*1j*b*m**2*r*o**3*ds_dr+12*1j*b*m**2*r*s*o**2*do_dr-12*1j*b*m**2*s*o**3-6*b**2*m*r*k*s*o*dk_dr+3*b**2*m*r*k**2*o*ds_dr+3*b**2*m*k**2*s*o+3*m*r*o**3*ds_dr-2*m*r*s*o**2*do_dr+3*m*s*o**3-4*1j*b*r*k*s*o*dk_dr+2*1j*b*r*k**2*o*ds_dr+2*1j*b*k**2*s*o))/(b**3*f*r*k**3*s**2),
       (1j*(f-th)*o*ds_dr*(10*b**2*m**2*r*o**2*ds_dr-8*b**2*m**2*r*s*o*do_dr+10*b**2*m**2*s*o**2+8*1j*b*m*r*o**2*ds_dr-4*1j*b*m*r*s*o*do_dr+8*1j*b*m*s*o**2+2*b**2*r*k*s*dk_dr-b**2*r*k**2*ds_dr-b**2*k**2*s-r*o**2*ds_dr-s*o**2))/(b**3*f*r*k**3*s**2),
       (1j*(f-th)*o*ds_dr*(-5*b**2*m*r*o*ds_dr+2*b**2*m*r*s*do_dr-5*b**2*m*s*o-2*1j*b*r*o*ds_dr-2*1j*b*s*o))/(b**3*f*r*k**3*s**2),
       (1j*(f-th)*o*ds_dr*(b**2*r*ds_dr+b**2*s))/(b**3*f*r*k**3*s**2),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex)]

       Y12 = [-(2*1j*m*(f-th)*o**2*ds_dr*(b**2*m**4*o**4+2*1j*b*m**3*o**4-b**2*m**2*k**2*o**2-m**2*o**4-2*1j*b*m*k**2*o**2+k**2*o**2))/(b**3*f*r*k**3*s),
       -(2*1j*m*(f-th)*o**2*ds_dr*(-4*b**2*m**3*o**3-6*1j*b*m**2*o**3+2*b**2*m*k**2*o+2*m*o**3+2*1j*b*k**2*o))/(b**3*f*r*k**3*s),
       -(2*1j*m*(f-th)*o**2*ds_dr*(6*b**2*m**2*o**2+6*1j*b*m*o**2-b**2*k**2-o**2))/(b**3*f*r*k**3*s),
       -(2*1j*m*(f-th)*o**2*ds_dr*(-4*b**2*m*o-2*1j*b*o))/(b**3*f*r*k**3*s),
       -(2*1j*m*(f-th)*o**2*ds_dr)/(b*f*r*k**3*s),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex)]

       Y13 = [-(1j*(f-th)*o*(ds_dr**2-s*ds2_dr2)*(-b**2*m**5*o**5-2*1j*b*m**4*o**5+b**2*m**3*k**2*o**3+m**3*o**5+2*1j*b*m**2*k**2*o**3-m*k**2*o**3))/(b**3*f*k**3*s**2),
       -(1j*(f-th)*o*(ds_dr**2-s*ds2_dr2)*(5*b**2*m**4*o**4+8*1j*b*m**3*o**4-3*b**2*m**2*k**2*o**2-3*m**2*o**4-4*1j*b*m*k**2*o**2+k**2*o**2))/(b**3*f*k**3*s**2),
       -(1j*(f-th)*o*(ds_dr**2-s*ds2_dr2)*(-10*b**2*m**3*o**3-12*1j*b*m**2*o**3+3*b**2*m*k**2*o+3*m*o**3+2*1j*b*k**2*o))/(b**3*f*k**3*s**2),
       -(1j*(f-th)*o*(ds_dr**2-s*ds2_dr2)*(10*b**2*m**2*o**2+8*1j*b*m*o**2-b**2*k**2-o**2))/(b**3*f*k**3*s**2),
       -(1j*(f-th)*o*(-5*b**2*m*o-2*1j*b*o)*(ds_dr**2-s*ds2_dr2))/(b**3*f*k**3*s**2),
       -(1j*(f-th)*o*(ds_dr**2-s*ds2_dr2))/(b*f*k**3*s**2),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex)]

       Y14 = [np.zeros(nx,dtype=complex),
       ((f-th)*ds_dr*do_dr*(-1j*b*m**4*o**4+m**3*o**4+1j*b*m**2*k**2*o**2-m*k**2*o**2))/(b**2*f*k**3*s),
       ((f-th)*ds_dr*do_dr*(4*1j*b*m**3*o**3-3*m**2*o**3-2*1j*b*m*k**2*o+k**2*o))/(b**2*f*k**3*s),
       ((f-th)*ds_dr*do_dr*(-6*1j*b*m**2*o**2+3*m*o**2+1j*b*k**2))/(b**2*f*k**3*s),
       ((f-th)*ds_dr*do_dr*(-o+4*1j*b*m*o))/(b**2*f*k**3*s),
       -(1j*(f-th)*ds_dr*do_dr)/(b*f*k**3*s),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex)]

       Y15 = [np.zeros(nx,dtype=complex),
       -(1j*(f-th)*(b*m**4*o**4*do2_dr2-2*b*m**4*o**3*do_dr**2+1j*m**3*o**4*do2_dr2-2*1j*m**3*o**3*do_dr**2-b*m**2*k**2*o**2*do2_dr2+2*b*m**2*k**2*o*do_dr**2-1j*m*k**2*o**2*do2_dr2+2*1j*m*k**2*o*do_dr**2))/(b**2*f*k**3),
       -(1j*(f-th)*(-4*b*m**3*o**3*do2_dr2+6*b*m**3*o**2*do_dr**2-3*1j*m**2*o**3*do2_dr2+6*1j*m**2*o**2*do_dr**2+2*b*m*k**2*o*do2_dr2-2*b*m*k**2*do_dr**2+1j*k**2*o*do2_dr2-2*1j*k**2*do_dr**2))/(b**2*f*k**3),
       -(1j*(f-th)*(6*b*m**2*o**2*do2_dr2-6*b*m**2*o*do_dr**2+3*1j*m*o**2*do2_dr2-6*1j*m*o*do_dr**2-b*k**2*do2_dr2))/(b**2*f*k**3),
       -(1j*(f-th)*(-4*b*m*o*do2_dr2+2*b*m*do_dr**2-1j*o*do2_dr2+2*1j*do_dr**2))/(b**2*f*k**3),
       -(1j*(f-th)*do2_dr2)/(b*f*k**3),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex)]

       Y1w2 = [np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex),
       (-b**3*m**6*o**6-3*1j*b**2*m**5*o**6+b**3*m**4*k**2*o**4+3*b*m**4*o**6+3*1j*b**2*m**3*k**2*o**4+1j*m**3*o**6-3*b*m**2*k**2*o**4-1j*m*k**2*o**4)/(b**3*k**3),
       (6*b**3*m**5*o**5+15*1j*b**2*m**4*o**5-4*b**3*m**3*k**2*o**3-12*b*m**3*o**5-9*1j*b**2*m**2*k**2*o**3-3*1j*m**2*o**5+6*b*m*k**2*o**3+1j*k**2*o**3)/(b**3*k**3),
       (-15*b**3*m**4*o**4-30*1j*b**2*m**3*o**4+6*b**3*m**2*k**2*o**2+18*b*m**2*o**4+9*1j*b**2*m*k**2*o**2+3*1j*m*o**4-3*b*k**2*o**2)/(b**3*k**3),
       (20*b**3*m**3*o**3+30*1j*b**2*m**2*o**3-4*b**3*m*k**2*o-12*b*m*o**3-3*1j*b**2*k**2*o-1j*o**3)/(b**3*k**3),
       (-15*b**3*m**2*o**2-15*1j*b**2*m*o**2+b**3*k**2+3*b*o**2)/(b**3*k**3),
       (6*b**3*m*o+3*1j*b**2*o)/(b**3*k**3),
       -(1)/(k**3)]

       Y2w2 = [np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex),
       -(b**3*m**6*r*o**6*ds_dr-2*b**3*m**6*r*s*o**5*do_dr+b**3*m**6*s*o**6+3*1j*b**2*m**5*r*o**6*ds_dr-6*1j*b**2*m**5*r*s*o**5*do_dr+3*1j*b**2*m**5*s*o**6+2*b**3*m**4*r*k*s*o**4*dk_dr-b**3*m**4*r*k**2*o**4*ds_dr-b**3*m**4*k**2*s*o**4-3*b*m**4*r*o**6*ds_dr+6*b*m**4*r*s*o**5*do_dr-3*b*m**4*s*o**6+6*1j*b**2*m**3*r*k*s*o**4*dk_dr-3*1j*b**2*m**3*r*k**2*o**4*ds_dr-3*1j*b**2*m**3*k**2*s*o**4-1j*m**3*r*o**6*ds_dr+2*1j*m**3*r*s*o**5*do_dr-1j*m**3*s*o**6-6*b*m**2*r*k*s*o**4*dk_dr+3*b*m**2*r*k**2*o**4*ds_dr+3*b*m**2*k**2*s*o**4-2*1j*m*r*k*s*o**4*dk_dr+1j*m*r*k**2*o**4*ds_dr+1j*m*k**2*s*o**4)/(b**3*r*k**3*s),
       -(-6*b**3*m**5*r*o**5*ds_dr+10*b**3*m**5*r*s*o**4*do_dr-6*b**3*m**5*s*o**5-15*1j*b**2*m**4*r*o**5*ds_dr+24*1j*b**2*m**4*r*s*o**4*do_dr-15*1j*b**2*m**4*s*o**5-8*b**3*m**3*r*k*s*o**3*dk_dr+4*b**3*m**3*r*k**2*o**3*ds_dr+4*b**3*m**3*k**2*s*o**3+12*b*m**3*r*o**5*ds_dr-18*b*m**3*r*s*o**4*do_dr+12*b*m**3*s*o**5-18*1j*b**2*m**2*r*k*s*o**3*dk_dr+9*1j*b**2*m**2*r*k**2*o**3*ds_dr+9*1j*b**2*m**2*k**2*s*o**3+3*1j*m**2*r*o**5*ds_dr-4*1j*m**2*r*s*o**4*do_dr+3*1j*m**2*s*o**5+12*b*m*r*k*s*o**3*dk_dr-6*b*m*r*k**2*o**3*ds_dr-6*b*m*k**2*s*o**3+2*1j*r*k*s*o**3*dk_dr-1j*r*k**2*o**3*ds_dr-1j*k**2*s*o**3)/(b**3*r*k**3*s),
       -(15*b**3*m**4*r*o**4*ds_dr-20*b**3*m**4*r*s*o**3*do_dr+15*b**3*m**4*s*o**4+30*1j*b**2*m**3*r*o**4*ds_dr-36*1j*b**2*m**3*r*s*o**3*do_dr+30*1j*b**2*m**3*s*o**4+12*b**3*m**2*r*k*s*o**2*dk_dr-6*b**3*m**2*r*k**2*o**2*ds_dr-6*b**3*m**2*k**2*s*o**2-18*b*m**2*r*o**4*ds_dr+18*b*m**2*r*s*o**3*do_dr-18*b*m**2*s*o**4+18*1j*b**2*m*r*k*s*o**2*dk_dr-9*1j*b**2*m*r*k**2*o**2*ds_dr-9*1j*b**2*m*k**2*s*o**2-3*1j*m*r*o**4*ds_dr+2*1j*m*r*s*o**3*do_dr-3*1j*m*s*o**4-6*b*r*k*s*o**2*dk_dr+3*b*r*k**2*o**2*ds_dr+3*b*k**2*s*o**2)/(b**3*r*k**3*s),
       -(-20*b**3*m**3*r*o**3*ds_dr+20*b**3*m**3*r*s*o**2*do_dr-20*b**3*m**3*s*o**3-30*1j*b**2*m**2*r*o**3*ds_dr+24*1j*b**2*m**2*r*s*o**2*do_dr-30*1j*b**2*m**2*s*o**3-8*b**3*m*r*k*s*o*dk_dr+4*b**3*m*r*k**2*o*ds_dr+4*b**3*m*k**2*s*o+12*b*m*r*o**3*ds_dr-6*b*m*r*s*o**2*do_dr+12*b*m*s*o**3-6*1j*b**2*r*k*s*o*dk_dr+3*1j*b**2*r*k**2*o*ds_dr+3*1j*b**2*k**2*s*o+1j*r*o**3*ds_dr+1j*s*o**3)/(b**3*r*k**3*s),
       -(15*b**3*m**2*r*o**2*ds_dr-10*b**3*m**2*r*s*o*do_dr+15*b**3*m**2*s*o**2+15*1j*b**2*m*r*o**2*ds_dr-6*1j*b**2*m*r*s*o*do_dr+15*1j*b**2*m*s*o**2+2*b**3*r*k*s*dk_dr-b**3*r*k**2*ds_dr-b**3*k**2*s-3*b*r*o**2*ds_dr-3*b*s*o**2)/(b**3*r*k**3*s),
       -(-6*b**3*m*r*o*ds_dr+2*b**3*m*r*s*do_dr-6*b**3*m*s*o-3*1j*b**2*r*o*ds_dr-3*1j*b**2*s*o)/(b**3*r*k**3*s),
       -(b**3*r*ds_dr+b**3*s)/(b**3*r*k**3*s)]

       Y3w2 = [np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex),
       (m*(b**3*m**7*s*o**6+3*1j*b**2*m**6*s*o**6-b**3*m**5*k**2*s*o**4-2*b**3*m**5*r*o**6*ds_dr+2*b**3*m**5*r*s*o**5*do_dr-3*b*m**5*s*o**6-3*1j*b**2*m**4*k**2*s*o**4-6*1j*b**2*m**4*r*o**6*ds_dr+6*1j*b**2*m**4*r*s*o**5*do_dr-1j*m**4*s*o**6-4*b**3*m**3*r*k*s*o**4*dk_dr+2*b**3*m**3*r*k**2*o**4*ds_dr+2*b**3*m**3*r*k**2*s*o**3*do_dr+3*b*m**3*k**2*s*o**4+6*b*m**3*r*o**6*ds_dr-6*b*m**3*r*s*o**5*do_dr-12*1j*b**2*m**2*r*k*s*o**4*dk_dr+6*1j*b**2*m**2*r*k**2*o**4*ds_dr+6*1j*b**2*m**2*r*k**2*s*o**3*do_dr+1j*m**2*k**2*s*o**4+2*1j*m**2*r*o**6*ds_dr-2*1j*m**2*r*s*o**5*do_dr+12*b*m*r*k*s*o**4*dk_dr-6*b*m*r*k**2*o**4*ds_dr-6*b*m*r*k**2*s*o**3*do_dr+4*1j*r*k*s*o**4*dk_dr-2*1j*r*k**2*o**4*ds_dr-2*1j*r*k**2*s*o**3*do_dr))/(b**3*r**2*k**3*s),
       (m*(-6*b**3*m**6*s*o**5-15*1j*b**2*m**5*s*o**5+4*b**3*m**4*k**2*s*o**3+10*b**3*m**4*r*o**5*ds_dr-6*b**3*m**4*r*s*o**4*do_dr+12*b*m**4*s*o**5+9*1j*b**2*m**3*k**2*s*o**3+24*1j*b**2*m**3*r*o**5*ds_dr-12*1j*b**2*m**3*r*s*o**4*do_dr+3*1j*m**3*s*o**5+12*b**3*m**2*r*k*s*o**3*dk_dr-6*b**3*m**2*r*k**2*o**3*ds_dr-6*b**3*m**2*r*k**2*s*o**2*do_dr-6*b*m**2*k**2*s*o**3-18*b*m**2*r*o**5*ds_dr+6*b*m**2*r*s*o**4*do_dr+24*1j*b**2*m*r*k*s*o**3*dk_dr-12*1j*b**2*m*r*k**2*o**3*ds_dr-12*1j*b**2*m*r*k**2*s*o**2*do_dr-1j*m*k**2*s*o**3-4*1j*m*r*o**5*ds_dr-12*b*r*k*s*o**3*dk_dr+6*b*r*k**2*o**3*ds_dr+6*b*r*k**2*s*o**2*do_dr))/(b**3*r**2*k**3*s),
       (m*(15*b**3*m**5*s*o**4+30*1j*b**2*m**4*s*o**4-6*b**3*m**3*k**2*s*o**2-20*b**3*m**3*r*o**4*ds_dr+4*b**3*m**3*r*s*o**3*do_dr-18*b*m**3*s*o**4-9*1j*b**2*m**2*k**2*s*o**2-36*1j*b**2*m**2*r*o**4*ds_dr-3*1j*m**2*s*o**4-12*b**3*m*r*k*s*o**2*dk_dr+6*b**3*m*r*k**2*o**2*ds_dr+6*b**3*m*r*k**2*s*o*do_dr+3*b*m*k**2*s*o**2+18*b*m*r*o**4*ds_dr+6*b*m*r*s*o**3*do_dr-12*1j*b**2*r*k*s*o**2*dk_dr+6*1j*b**2*r*k**2*o**2*ds_dr+6*1j*b**2*r*k**2*s*o*do_dr+2*1j*r*o**4*ds_dr+2*1j*r*s*o**3*do_dr))/(b**3*r**2*k**3*s),
       (m*(-20*b**3*m**4*s*o**3-30*1j*b**2*m**3*s*o**3+4*b**3*m**2*k**2*s*o+20*b**3*m**2*r*o**3*ds_dr+4*b**3*m**2*r*s*o**2*do_dr+12*b*m**2*s*o**3+3*1j*b**2*m*k**2*s*o+24*1j*b**2*m*r*o**3*ds_dr+12*1j*b**2*m*r*s*o**2*do_dr+1j*m*s*o**3+4*b**3*r*k*s*o*dk_dr-2*b**3*r*k**2*o*ds_dr-2*b**3*r*k**2*s*do_dr-6*b*r*o**3*ds_dr-6*b*r*s*o**2*do_dr))/(b**3*r**2*k**3*s),
       (m*(15*b**3*m**3*s*o**2+15*1j*b**2*m**2*s*o**2-b**3*m*k**2*s-10*b**3*m*r*o**2*ds_dr-6*b**3*m*r*s*o*do_dr-3*b*m*s*o**2-6*1j*b**2*r*o**2*ds_dr-6*1j*b**2*r*s*o*do_dr))/(b**3*r**2*k**3*s),
       (m*(-6*b**3*m**2*s*o-3*1j*b**2*m*s*o+2*b**3*r*o*ds_dr+2*b**3*r*s*do_dr))/(b**3*r**2*k**3*s),
       (m**2)/(r**2*k**3)]


       YBC1 = [(b**2*m**6*o**6+2*1j*b*m**5*o**6-m**4*o**6)/(b**2),
       (-6*b**2*m**5*o**5-10*1j*b*m**4*o**5+4*m**3*o**5)/(b**2),
       (15*b**2*m**4*o**4+20*1j*b*m**3*o**4-6*m**2*o**4)/(b**2),
       (-20*b**2*m**3*o**3-20*1j*b*m**2*o**3+4*m*o**3)/(b**2),
       (15*b**2*m**2*o**2+10*1j*b*m*o**2-o**2)/(b**2),
       (-6*b**2*m*o-2*1j*b*o)/(b**2),
       np.ones(nx,dtype=complex),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex)]

       YBC2 = [(2*m*o*(b**2*m**5*o**5+2*1j*b*m**4*o**5-m**3*o**5))/(b**2*r),
       (2*m*o*(-5*b**2*m**4*o**4-8*1j*b*m**3*o**4+3*m**2*o**4))/(b**2*r),
       (2*m*o*(10*b**2*m**3*o**3+12*1j*b*m**2*o**3-3*m*o**3))/(b**2*r),
       (2*m*o*(-10*b**2*m**2*o**2-8*1j*b*m*o**2+o**2))/(b**2*r),
       (2*m*o*(5*b**2*m*o+2*1j*b*o))/(b**2*r),
       -(2*m*o)/(r),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex)]

       YBC3 = [(b**2*f*m**6*o**6+1j*b*f*m**5*o**6+1j*b*th*m**5*o**6-th*m**4*o**6)/(b**2*f),
       (-6*b**2*f*m**5*o**5-5*1j*b*f*m**4*o**5-5*1j*b*th*m**4*o**5+4*th*m**3*o**5)/(b**2*f),
       (15*b**2*f*m**4*o**4+10*1j*b*f*m**3*o**4+10*1j*b*th*m**3*o**4-6*th*m**2*o**4)/(b**2*f),
       (-20*b**2*f*m**3*o**3-10*1j*b*f*m**2*o**3-10*1j*b*th*m**2*o**3+4*th*m*o**3)/(b**2*f),
       (15*b**2*f*m**2*o**2+5*1j*b*f*m*o**2+5*1j*b*th*m*o**2-th*o**2)/(b**2*f),
       (-6*b**2*f*m*o-1j*b*f*o-1j*b*th*o)/(b**2*f),
       np.ones(nx,dtype=complex),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex)]

       YBC4 = [(2*m*o*(b**2*f*m**5*o**5+1j*b*f*m**4*o**5+1j*b*th*m**4*o**5-th*m**3*o**5))/(b**2*f*r),
       (2*m*o*(-5*b**2*f*m**4*o**4-4*1j*b*f*m**3*o**4-4*1j*b*th*m**3*o**4+3*th*m**2*o**4))/(b**2*f*r),
       (2*m*o*(10*b**2*f*m**3*o**3+6*1j*b*f*m**2*o**3+6*1j*b*th*m**2*o**3-3*th*m*o**3))/(b**2*f*r),
       (2*m*o*(-10*b**2*f*m**2*o**2-4*1j*b*f*m*o**2-4*1j*b*th*m*o**2+th*o**2))/(b**2*f*r),
       (2*m*o*(5*b**2*f*m*o+1j*b*f*o+1j*b*th*o))/(b**2*f*r),
       -(2*m*o)/(r),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex)]

       YBC5 = [(1j*(f-th)*o*ds_dr*(b*m**5*o**5+1j*m**4*o**5))/(b**2*f*s),
       (1j*(f-th)*o*ds_dr*(-5*b*m**4*o**4-4*1j*m**3*o**4))/(b**2*f*s),
       (1j*(f-th)*o*ds_dr*(10*b*m**3*o**3+6*1j*m**2*o**3))/(b**2*f*s),
       (1j*(f-th)*o*ds_dr*(-10*b*m**2*o**2-4*1j*m*o**2))/(b**2*f*s),
       (1j*(f-th)*o*ds_dr*(5*b*m*o+1j*o))/(b**2*f*s),
       -(1j*(f-th)*o*ds_dr)/(b*f*s),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex)]

       YBC6 = [np.zeros(nx,dtype=complex),
       (1j*m**4*(f-th)*o**4*do_dr)/(b*f),
       -(4*1j*m**3*(f-th)*o**3*do_dr)/(b*f),
       (6*1j*m**2*(f-th)*o**2*do_dr)/(b*f),
       -(4*1j*m*(f-th)*o*do_dr)/(b*f),
       (1j*(f-th)*do_dr)/(b*f),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex)]

       YBC7 = [(b**2*m**8*o**8+2*1j*b*m**7*o**8-b**2*m**6*k**2*o**6-m**6*o**8-2*1j*b*m**5*k**2*o**6+m**4*k**2*o**6)/(b**2*ds_dr),
       (-8*b**2*m**7*o**7-14*1j*b*m**6*o**7+6*b**2*m**5*k**2*o**5+6*m**5*o**7+10*1j*b*m**4*k**2*o**5-4*m**3*k**2*o**5)/(b**2*ds_dr),
       (28*b**2*m**6*o**6+42*1j*b*m**5*o**6-15*b**2*m**4*k**2*o**4-15*m**4*o**6-20*1j*b*m**3*k**2*o**4+6*m**2*k**2*o**4)/(b**2*ds_dr),
       (-56*b**2*m**5*o**5-70*1j*b*m**4*o**5+20*b**2*m**3*k**2*o**3+20*m**3*o**5+20*1j*b*m**2*k**2*o**3-4*m*k**2*o**3)/(b**2*ds_dr),
       (70*b**2*m**4*o**4+70*1j*b*m**3*o**4-15*b**2*m**2*k**2*o**2-15*m**2*o**4-10*1j*b*m*k**2*o**2+k**2*o**2)/(b**2*ds_dr),
       (-56*b**2*m**3*o**3-42*1j*b*m**2*o**3+6*b**2*m*k**2*o+6*m*o**3+2*1j*b*k**2*o)/(b**2*ds_dr),
       (28*b**2*m**2*o**2+14*1j*b*m*o**2-b**2*k**2-o**2)/(b**2*ds_dr),
       (-8*b**2*m*o-2*1j*b*o)/(b**2*ds_dr),
       (1)/(ds_dr)]

       YBC1w2 = [np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex),
       (b**2*m**6*o**6+2*1j*b*m**5*o**6-m**4*o**6)/(b**2),
       (-6*b**2*m**5*o**5-10*1j*b*m**4*o**5+4*m**3*o**5)/(b**2),
       (15*b**2*m**4*o**4+20*1j*b*m**3*o**4-6*m**2*o**4)/(b**2),
       (-20*b**2*m**3*o**3-20*1j*b*m**2*o**3+4*m*o**3)/(b**2),
       (15*b**2*m**2*o**2+10*1j*b*m*o**2-o**2)/(b**2),
       (-6*b**2*m*o-2*1j*b*o)/(b**2),
       np.ones(nx,dtype=complex)]

       YBC2w2 = [np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex),
       (2*m*o*(b**2*m**5*o**5+2*1j*b*m**4*o**5-m**3*o**5))/(b**2*r),
       (2*m*o*(-5*b**2*m**4*o**4-8*1j*b*m**3*o**4+3*m**2*o**4))/(b**2*r),
       (2*m*o*(10*b**2*m**3*o**3+12*1j*b*m**2*o**3-3*m*o**3))/(b**2*r),
       (2*m*o*(-10*b**2*m**2*o**2-8*1j*b*m*o**2+o**2))/(b**2*r),
       (2*m*o*(5*b**2*m*o+2*1j*b*o))/(b**2*r),
       -(2*m*o)/(r),
       np.zeros(nx,dtype=complex)]

       YBR1 = np.copy(YBC1) 
       YBR2 = np.copy(YBC2) 
       YBR3 = np.copy(YBC3) 
       YBR4 = np.copy(YBC4) 
       YBR5 = np.copy(YBC5) 
       YBR6 = np.copy(YBC6) 

       YBR1w2 = np.copy(YBC1w2)
       YBR2w2 = np.copy(YBC2w2)

       if m>1:
              YBR1 = [(b**2*m**8*o**8+2*1j*b*m**7*o**8-m**6*o**8)/(b**2),
              (-8*b**2*m**7*o**7-14*1j*b*m**6*o**7+6*m**5*o**7)/(b**2),
              (28*b**2*m**6*o**6+42*1j*b*m**5*o**6-15*m**4*o**6)/(b**2),
              (-56*b**2*m**5*o**5-70*1j*b*m**4*o**5+20*m**3*o**5)/(b**2),
              (70*b**2*m**4*o**4+70*1j*b*m**3*o**4-15*m**2*o**4)/(b**2),
              (-56*b**2*m**3*o**3-42*1j*b*m**2*o**3+6*m*o**3)/(b**2),
              (28*b**2*m**2*o**2+14*1j*b*m*o**2-o**2)/(b**2),
              (-8*b**2*m*o-2*1j*b*o)/(b**2),
              np.ones(nx,dtype=complex)]

              YBR2 = [(2*m*o*(b**2*m**7*o**7+2*1j*b*m**6*o**7-m**5*o**7))/(b**2*r),
              (2*m*o*(-7*b**2*m**6*o**6-12*1j*b*m**5*o**6+5*m**4*o**6))/(b**2*r),
              (2*m*o*(21*b**2*m**5*o**5+30*1j*b*m**4*o**5-10*m**3*o**5))/(b**2*r),
              (2*m*o*(-35*b**2*m**4*o**4-40*1j*b*m**3*o**4+10*m**2*o**4))/(b**2*r),
              (2*m*o*(35*b**2*m**3*o**3+30*1j*b*m**2*o**3-5*m*o**3))/(b**2*r),
              (2*m*o*(-21*b**2*m**2*o**2-12*1j*b*m*o**2+o**2))/(b**2*r),
              (2*m*o*(7*b**2*m*o+2*1j*b*o))/(b**2*r),
              -(2*m*o)/(r),
              np.zeros(nx,dtype=complex)]

              YBR3 = [(b**2*f*m**8*o**8+1j*b*f*m**7*o**8+1j*b*th*m**7*o**8-th*m**6*o**8)/(b**2*f),
              (-8*b**2*f*m**7*o**7-7*1j*b*f*m**6*o**7-7*1j*b*th*m**6*o**7+6*th*m**5*o**7)/(b**2*f),
              (28*b**2*f*m**6*o**6+21*1j*b*f*m**5*o**6+21*1j*b*th*m**5*o**6-15*th*m**4*o**6)/(b**2*f),
              (-56*b**2*f*m**5*o**5-35*1j*b*f*m**4*o**5-35*1j*b*th*m**4*o**5+20*th*m**3*o**5)/(b**2*f),
              (70*b**2*f*m**4*o**4+35*1j*b*f*m**3*o**4+35*1j*b*th*m**3*o**4-15*th*m**2*o**4)/(b**2*f),
              (-56*b**2*f*m**3*o**3-21*1j*b*f*m**2*o**3-21*1j*b*th*m**2*o**3+6*th*m*o**3)/(b**2*f),
              (28*b**2*f*m**2*o**2+7*1j*b*f*m*o**2+7*1j*b*th*m*o**2-th*o**2)/(b**2*f),
              (-8*b**2*f*m*o-1j*b*f*o-1j*b*th*o)/(b**2*f),
              np.ones(nx,dtype=complex)]

              YBR4 = [(2*m*o*(b**2*f*m**7*o**7+1j*b*f*m**6*o**7+1j*b*th*m**6*o**7-th*m**5*o**7))/(b**2*f*r),
              (2*m*o*(-7*b**2*f*m**6*o**6-6*1j*b*f*m**5*o**6-6*1j*b*th*m**5*o**6+5*th*m**4*o**6))/(b**2*f*r),
              (2*m*o*(21*b**2*f*m**5*o**5+15*1j*b*f*m**4*o**5+15*1j*b*th*m**4*o**5-10*th*m**3*o**5))/(b**2*f*r),
              (2*m*o*(-35*b**2*f*m**4*o**4-20*1j*b*f*m**3*o**4-20*1j*b*th*m**3*o**4+10*th*m**2*o**4))/(b**2*f*r),
              (2*m*o*(35*b**2*f*m**3*o**3+15*1j*b*f*m**2*o**3+15*1j*b*th*m**2*o**3-5*th*m*o**3))/(b**2*f*r),
              (2*m*o*(-21*b**2*f*m**2*o**2-6*1j*b*f*m*o**2-6*1j*b*th*m*o**2+th*o**2))/(b**2*f*r),
              (2*m*o*(7*b**2*f*m*o+1j*b*f*o+1j*b*th*o))/(b**2*f*r),
              -(2*m*o)/(r),
              np.zeros(nx,dtype=complex)]

              YBR5 = [(1j*(f-th)*o*ds_dr*(b*m**7*o**7+1j*m**6*o**7))/(b**2*f*s),
              (1j*(f-th)*o*ds_dr*(-7*b*m**6*o**6-6*1j*m**5*o**6))/(b**2*f*s),
              (1j*(f-th)*o*ds_dr*(21*b*m**5*o**5+15*1j*m**4*o**5))/(b**2*f*s),
              (1j*(f-th)*o*ds_dr*(-35*b*m**4*o**4-20*1j*m**3*o**4))/(b**2*f*s),
              (1j*(f-th)*o*ds_dr*(35*b*m**3*o**3+15*1j*m**2*o**3))/(b**2*f*s),
              (1j*(f-th)*o*ds_dr*(-21*b*m**2*o**2-6*1j*m*o**2))/(b**2*f*s),
              (1j*(f-th)*o*ds_dr*(7*b*m*o+1j*o))/(b**2*f*s),
              -(1j*(f-th)*o*ds_dr)/(b*f*s),
              np.zeros(nx,dtype=complex)]

              YBR6 = [np.zeros(nx,dtype=complex),
              (1j*m**6*(f-th)*o**6*do_dr)/(b*f),
              -(6*1j*m**5*(f-th)*o**5*do_dr)/(b*f),
              (15*1j*m**4*(f-th)*o**4*do_dr)/(b*f),
              -(20*1j*m**3*(f-th)*o**3*do_dr)/(b*f),
              (15*1j*m**2*(f-th)*o**2*do_dr)/(b*f),
              -(6*1j*m*(f-th)*o*do_dr)/(b*f),
              (1j*(f-th)*do_dr)/(b*f),
              np.zeros(nx,dtype=complex)]
       
       return Y1,Y2,Y3,Y4,Y5,Y6,Y7,Y8,Y9,Y10,Y11,Y12,Y13,Y14,Y15,Y1w2,Y2w2,Y3w2,YBR1,YBR2,YBR3,YBR4,YBR5,YBR6,YBC1,YBC2,YBC3,YBC4,YBC5,YBC6,YBC7,YBR1w2,YBR2w2,YBC1w2,YBC2w2

# Non-Cooling, m = 0, DR
def call_s_2th_m0_DR(nx,m,r,pl,G,
                     s,ds_dr,ds2_dr2,
                     cs,dcs_dr,dcs2_dr2,
                     o,do_dr,
                     k,dk_dr):

       Z = [np.zeros(nx,dtype=complex),
            np.zeros(nx,dtype=complex),
            np.zeros(nx,dtype=complex)]
       
       Y1 = [np.ones(nx,dtype=complex),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex)]

       Y2 = np.copy(Z)

       Y3 = np.copy(Z)

       Y4 = [-(k**2)/(cs**2),
       np.zeros(nx,dtype=complex),
       (1)/(cs**2)]

       Y1w2 = np.copy(Z)

       Y2w2 = np.copy(Z)

       Y3w2 = np.copy(Z)

       YBC1 = [np.ones(nx,dtype=complex),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex)]

       YBC2 = np.copy(Z)

       YBC3 = [-(k**2)/(ds_dr),
       np.zeros(nx,dtype=complex),
       (1)/(ds_dr)]

       YBC1w2 = np.copy(Z)
       YBC2w2 = np.copy(Z)

       YBR1   = np.copy(YBC1)
       YBR2   = np.copy(YBC2)

       YBR1w2 = np.copy(YBC1w2)
       YBR2w2 = np.copy(YBC2w2)

       return Y1,Y2,Y3,Y4,Y1w2,Y2w2,Y3w2,YBR1,YBR2,YBC1,YBC2,YBC3,YBR1w2,YBR2w2,YBC1w2,YBC2w2

# Cooling, m = 0, DR
def call_s_3th_m0_DR(nx,m,r,pl,G,
                     s,ds_dr,ds2_dr2,
                     cs,dcs_dr,dcs2_dr2,
                     o,do_dr,do2_dr2,
                     k,dk_dr,
                     b,f,th):
       
       Z = [np.zeros(nx,dtype=complex),
            np.zeros(nx,dtype=complex),
            np.zeros(nx,dtype=complex),
            np.zeros(nx,dtype=complex)]
       
       Y1 = [f*o,
       1j*b*f*np.ones(nx,dtype=complex),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex)]

       Y2 = np.copy(Z)

       Y3 = np.copy(Z)

       Y4 = [-(f*k**2*o)/(cs**2),
       -(1j*b*f*k**2)/(cs**2),
       (f*o)/(cs**2),
       (1j*b*f)/(cs**2)]

       Y5 = [th*o,
       1j*b*f*np.ones(nx,dtype=complex),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex)]

       Y6  = np.copy(Z)
       Y7  = np.copy(Z)
       Y8  = np.copy(Z)
       Y9  = np.copy(Z)
       Y10 = np.copy(Z)
       Y11 = np.copy(Z)
       Y12 = np.copy(Z)
       Y13 = np.copy(Z)
       Y14 = np.copy(Z)
       Y15 = np.copy(Z)

       Y1w2 = np.copy(Z)
       Y2w2 = np.copy(Z)
       Y3w2 = np.copy(Z)

       YBC1 = [f*o,
       1j*b*f*np.ones(nx,dtype=complex),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex)]

       YBC2 = np.copy(Z)

       YBC3 = [th*o,
       1j*b*f*np.ones(nx,dtype=complex),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex)]

       YBC4 = np.copy(Z)

       YBC5 = np.copy(Z)

       YBC6 = np.copy(Z)

       YBC7 = [-(f*k**2*o)/(ds_dr),
       -(1j*b*f*k**2)/(ds_dr),
       (f*o)/(ds_dr),
       (1j*b*f)/(ds_dr)]

       YBC1w2 = np.copy(Z)

       YBC2w2 = np.copy(Z)

       YBR1   = np.copy(YBC1)
       YBR2   = np.copy(YBC2)
       YBR3   = np.copy(YBC3)
       YBR4   = np.copy(YBC4)
       YBR5   = np.copy(YBC5)
       YBR6   = np.copy(YBC6)

       YBR1w2 = np.copy(YBC1w2)
       YBR2w2 = np.copy(YBC2w2)

       return Y1,Y2,Y3,Y4,Y5,Y6,Y7,Y8,Y9,Y10,Y11,Y12,Y13,Y14,Y15,Y1w2,Y2w2,Y3w2,YBR1,YBR2,YBR3,YBR4,YBR5,YBR6,YBC1,YBC2,YBC3,YBC4,YBC5,YBC6,YBC7,YBR1w2,YBR2w2,YBC1w2,YBC2w2

# Cooling, m = 0, DR2
def call_s_3th_m0_DR2(nx,m,r,pl,G,
                     s,ds_dr,ds2_dr2,
                     cs,dcs_dr,dcs2_dr2,
                     o,do_dr,do2_dr2,
                     k,dk_dr,
                     b,f,th):
       
       Z = [np.zeros(nx,dtype=complex),
            np.zeros(nx,dtype=complex),
            np.zeros(nx,dtype=complex),
            np.zeros(nx,dtype=complex)]
       
       Y1 = [-(1j*o)/(b),
       np.ones(nx,dtype=complex),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex)]

       Y2 = np.copy(Z)
       Y3 = np.copy(Z)

       Y4 = [(1j*k**2*o)/(b*cs**2),
       -(k**2)/(cs**2),
       -(1j*o)/(b*cs**2),
       (1)/(cs**2)]

       Y5 = [-(1j*th*o)/(b*f),
       np.ones(nx,dtype=complex),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex)]

       Y6  = np.copy(Z)
       Y7  = np.copy(Z)
       Y8  = np.copy(Z)
       Y9  = np.copy(Z)
       Y10 = np.copy(Z)
       Y11 = np.copy(Z)
       Y12 = np.copy(Z)
       Y13 = np.copy(Z)
       Y14 = np.copy(Z)
       Y15 = np.copy(Z)

       Y1w2 = np.copy(Z)
       Y2w2 = np.copy(Z)
       Y3w2 = np.copy(Z)

       YBC1 = [-(1j*o)/(b),
       np.ones(nx,dtype=complex),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex)]

       YBC2 = np.copy(Z)

       YBC3 = [-(1j*th*o)/(b*f),
       np.ones(nx,dtype=complex),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex)]

       YBC4 = np.copy(Z)
       YBC5 = np.copy(Z)
       YBC6 = np.copy(Z)
  
       YBC7 = [(1j*k**2*o)/(b*ds_dr),
       -(k**2)/(ds_dr),
       -(1j*o)/(b*ds_dr),
       (1)/(ds_dr)]

       YBC1w2 = np.copy(Z)
       YBC2w2 = np.copy(Z)

       YBR1   = np.copy(YBC1)
       YBR2   = np.copy(YBC2)
       YBR3   = np.copy(YBC3)
       YBR4   = np.copy(YBC4)
       YBR5   = np.copy(YBC5)
       YBR6   = np.copy(YBC6)

       YBR1w2 = np.copy(YBC1w2)
       YBR2w2 = np.copy(YBC2w2)

       return Y1,Y2,Y3,Y4,Y5,Y6,Y7,Y8,Y9,Y10,Y11,Y12,Y13,Y14,Y15,Y1w2,Y2w2,Y3w2,YBR1,YBR2,YBR3,YBR4,YBR5,YBR6,YBC1,YBC2,YBC3,YBC4,YBC5,YBC6,YBC7,YBR1w2,YBR2w2,YBC1w2,YBC2w2

# Non-Cooling, m = 0, VN
def call_s_4th_m0(nx,m,r,pl,G,
                  s,ds_dr,ds2_dr2,
                  cs,dcs_dr,dcs2_dr2,
                  o,do_dr,
                  k,dk_dr):
       
       Z = [np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex)]

       Y1 = [np.ones(nx,dtype=complex),
       np.zeros(nx,dtype=complex),
       -(1)/(k**2),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex)]

       Y2 = [(-2*r*k*s*dk_dr+r*k**2*ds_dr+k**2*s)/(r*k**2*s),
       np.zeros(nx,dtype=complex),
       (-r*ds_dr-s)/(r*k**2*s),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex),]

       Y3 = np.copy(Z)

       Y4 = [-(k**2)/(cs**2),
       np.zeros(nx,dtype=complex),
       (2)/(cs**2),
       np.zeros(nx,dtype=complex),
       -(1)/(k**2*cs**2)]

       Y1w2 = np.copy(Z)

       Y2w2 = np.copy(Z)

       Y3w2 = np.copy(Z)

       YBC1 = [np.ones(nx,dtype=complex),
       np.zeros(nx,dtype=complex),
       -(1)/(k**2),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex)]

       YBC2 = np.copy(Z)

       YBC3 = [-(k**2)/(ds_dr),
       np.zeros(nx,dtype=complex),
       (2)/(ds_dr),
       np.zeros(nx,dtype=complex),
       -(1)/(k**2*ds_dr)]

       YBC1w2 = np.copy(Z)

       YBC2w2 = np.copy(Z)

       YBR1   = np.copy(YBC1)
       YBR2   = np.copy(YBC2)

       YBR1w2 = np.copy(YBC1w2)
       YBR2w2 = np.copy(YBC2w2)

       return Y1,Y2,Y3,Y4,Y1w2,Y2w2,Y3w2,YBR1,YBR2,YBC1,YBC2,YBC3,YBR1w2,YBR2w2,YBC1w2,YBC2w2

# Cooling, m = 0, VN
def call_s_7th_m0(nx,m,r,pl,G,
                  s,ds_dr,ds2_dr2,
                  cs,dcs_dr,dcs2_dr2,
                  o,do_dr,do2_dr2,
                  k,dk_dr,
                  b,f,th):
       
       Z = [np.zeros(nx,dtype=complex),
            np.zeros(nx,dtype=complex),
            np.zeros(nx,dtype=complex),
            np.zeros(nx,dtype=complex),
            np.zeros(nx,dtype=complex),
            np.zeros(nx,dtype=complex),
            np.zeros(nx,dtype=complex),
            np.zeros(nx,dtype=complex)]
       
       Y1 = [f**3*o**3,
       3*1j*b*f**3*o**2,
       f**3*(-3*b**2*o-(o**3)/(k**2)),
       f**3*(-1j*b**3-(3*1j*b*o**2)/(k**2)),
       (3*b**2*f**3*o)/(k**2),
       (1j*b**3*f**3)/(k**2),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex)]

       Y2 = [-(f**3*(2*r*k*s*o**3*dk_dr-r*k**2*o**3*ds_dr-k**2*s*o**3))/(r*k**2*s),
       -(f**3*(6*1j*b*r*k*s*o**2*dk_dr-3*1j*b*r*k**2*o**2*ds_dr-3*1j*b*k**2*s*o**2))/(r*k**2*s),
       -(f**3*(-6*b**2*r*k*s*o*dk_dr+3*b**2*r*k**2*o*ds_dr+3*b**2*k**2*s*o+r*o**3*ds_dr+s*o**3))/(r*k**2*s),
       -(f**3*(-2*1j*b**3*r*k*s*dk_dr+1j*b**3*r*k**2*ds_dr+1j*b**3*k**2*s+3*1j*b*r*o**2*ds_dr+3*1j*b*s*o**2))/(r*k**2*s),
       -(f**3*(-3*b**2*r*o*ds_dr-3*b**2*s*o))/(r*k**2*s),
       -(f**3*(-1j*b**3*r*ds_dr-1j*b**3*s))/(r*k**2*s),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex)]

       Y3 = np.copy(Z)

       Y4 = [-(f**3*k**2*o**3)/(cs**2),
       -(3*1j*b*f**3*k**2*o**2)/(cs**2),
       -(f**3*(-3*b**2*k**4*o-2*k**2*o**3))/(k**2*cs**2),
       -(f**3*(-1j*b**3*k**4-6*1j*b*k**2*o**2))/(k**2*cs**2),
       -(f**3*(6*b**2*k**2*o+o**3))/(k**2*cs**2),
       -(f**3*(2*1j*b**3*k**2+3*1j*b*o**2))/(k**2*cs**2),
       (3*b**2*f**3*o)/(k**2*cs**2),
       (1j*b**3*f**3)/(k**2*cs**2)]

       Y5 = [f**2*th*o**3,
       f**2*(1j*b*f*o**2+2*1j*b*th*o**2),
       f**2*(-2*b**2*f*o-b**2*th*o-(th*o**3)/(k**2)),
       f**2*(-1j*b**3*f-(1j*b*f*o**2)/(k**2)-(2*1j*b*th*o**2)/(k**2)),
       f**2*((2*b**2*f*o)/(k**2)+(b**2*th*o)/(k**2)),
       (1j*b**3*f**3)/(k**2),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex)]

       Y6 = [(f**2*(-2*th*r*k*s*o**3*dk_dr+th*r*k**2*o**3*ds_dr+th*k**2*s*o**3))/(r*k**2*s),
       (f**2*(-2*1j*b*f*r*k*s*o**2*dk_dr+1j*b*f*r*k**2*o**2*ds_dr+1j*b*f*k**2*s*o**2-4*1j*b*th*r*k*s*o**2*dk_dr+2*1j*b*th*r*k**2*o**2*ds_dr+2*1j*b*th*k**2*s*o**2))/(r*k**2*s),
       (f**2*(4*b**2*f*r*k*s*o*dk_dr-2*b**2*f*r*k**2*o*ds_dr-2*b**2*f*k**2*s*o+2*b**2*th*r*k*s*o*dk_dr-b**2*th*r*k**2*o*ds_dr-b**2*th*k**2*s*o-th*r*o**3*ds_dr-th*s*o**3))/(r*k**2*s),
       (f**2*(2*1j*b**3*f*r*k*s*dk_dr-1j*b**3*f*r*k**2*ds_dr-1j*b**3*f*k**2*s-1j*b*f*r*o**2*ds_dr-1j*b*f*s*o**2-2*1j*b*th*r*o**2*ds_dr-2*1j*b*th*s*o**2))/(r*k**2*s),
       (f**2*(2*b**2*f*r*o*ds_dr+2*b**2*f*s*o+b**2*th*r*o*ds_dr+b**2*th*s*o))/(r*k**2*s),
       (f**2*(1j*b**3*f*r*ds_dr+1j*b**3*f*s))/(r*k**2*s),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex)]

       Y7 = [np.zeros(nx,dtype=complex),
       -2*1j*b*f**2*(f-th)*o*do_dr,
       2*b**2*f**2*(f-th)*do_dr,
       (2*1j*b*f**2*(f-th)*o*do_dr)/(k**2),
       -(2*b**2*f**2*(f-th)*do_dr)/(k**2),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex)]

       Y8 = [(f**2*(f-th)*o**3*ds_dr)/(s),
       (2*1j*b*f**2*(f-th)*o**2*ds_dr)/(s),
       (f**2*(f-th)*o*ds_dr*(-b**2*k**2-o**2))/(k**2*s),
       -(2*1j*b*f**2*(f-th)*o**2*ds_dr)/(k**2*s),
       (b**2*f**2*(f-th)*o*ds_dr)/(k**2*s),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex)]

       Y9 = np.copy(Z)

       Y10 = [np.zeros(nx,dtype=complex),
       -(b*f**2*(f-th)*do_dr*(-2*1j*r*k*s*o*dk_dr+1j*r*k**2*o*ds_dr+1j*k**2*s*o))/(r*k**2*s),
       -(b*f**2*(f-th)*do_dr*(2*b*r*k*s*dk_dr-b*r*k**2*ds_dr-b*k**2*s))/(r*k**2*s),
       -(b*f**2*(f-th)*do_dr*(-1j*r*o*ds_dr-1j*s*o))/(r*k**2*s),
       -(b*f**2*(f-th)*do_dr*(b*r*ds_dr+b*s))/(r*k**2*s),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex)]

       Y11 = [(f**2*(f-th)*o*ds_dr*(-2*r*k*s*o**2*dk_dr+r*k**2*o**2*ds_dr+k**2*s*o**2))/(r*k**2*s**2),
       (f**2*(f-th)*o*ds_dr*(-4*1j*b*r*k*s*o*dk_dr+2*1j*b*r*k**2*o*ds_dr+2*1j*b*k**2*s*o))/(r*k**2*s**2),
       (f**2*(f-th)*o*ds_dr*(2*b**2*r*k*s*dk_dr-b**2*r*k**2*ds_dr-b**2*k**2*s-r*o**2*ds_dr-s*o**2))/(r*k**2*s**2),
       (f**2*(f-th)*o*ds_dr*(-2*1j*b*r*o*ds_dr-2*1j*b*s*o))/(r*k**2*s**2),
       (f**2*(f-th)*o*ds_dr*(b**2*r*ds_dr+b**2*s))/(r*k**2*s**2),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex)]

       Y12 = np.copy(Z)

       Y13 = [-(f**2*(f-th)*o**3*(ds_dr**2-s*ds2_dr2))/(s**2),
       -(2*1j*b*f**2*(f-th)*o**2*(ds_dr**2-s*ds2_dr2))/(s**2),
       -(f**2*(f-th)*o*(-b**2*k**2-o**2)*(ds_dr**2-s*ds2_dr2))/(k**2*s**2),
       (2*1j*b*f**2*(f-th)*o**2*(ds_dr**2-s*ds2_dr2))/(k**2*s**2),
       -(b**2*f**2*(f-th)*o*(ds_dr**2-s*ds2_dr2))/(k**2*s**2),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex)]

       Y14 = [np.zeros(nx,dtype=complex),
       -(1j*b*f**2*(f-th)*o*ds_dr*do_dr)/(s),
       (b**2*f**2*(f-th)*ds_dr*do_dr)/(s),
       (1j*b*f**2*(f-th)*o*ds_dr*do_dr)/(k**2*s),
       -(b**2*f**2*(f-th)*ds_dr*do_dr)/(k**2*s),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex)]

       Y15 = [np.zeros(nx,dtype=complex),
       (b*f**2*(f-th)*(2*1j*k**2*do_dr**2-1j*k**2*o*do2_dr2))/(k**2),
       b**2*f**2*(f-th)*do2_dr2,
       (b*f**2*(f-th)*(1j*o*do2_dr2-2*1j*do_dr**2))/(k**2),
       -(b**2*f**2*(f-th)*do2_dr2)/(k**2),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex)]

       Y1w2 = np.copy(Z)
       Y2w2 = np.copy(Z)
       Y3w2 = np.copy(Z)

       YBC1 = [f**2*o**2,
       2*1j*b*f**2*o,
       f**2*(-b**2-(o**2)/(k**2)),
       -(2*1j*b*f**2*o)/(k**2),
       (b**2*f**2)/(k**2),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex)]

       YBC2 = np.copy(Z)

       YBC3 = [f*th*o**2,
       f*(1j*b*f*o+1j*b*th*o),
       f*(-b**2*f-(th*o**2)/(k**2)),
       f*(-(1j*b*f*o)/(k**2)-(1j*b*th*o)/(k**2)),
       (b**2*f**2)/(k**2),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex)]

       YBC4 = np.copy(Z)

       YBC5 = [(f*(f-th)*o**2*ds_dr)/(s),
       (1j*b*f*(f-th)*o*ds_dr)/(s),
       -(f*(f-th)*o**2*ds_dr)/(k**2*s),
       -(1j*b*f*(f-th)*o*ds_dr)/(k**2*s),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex)]

       YBC6 = [np.zeros(nx,dtype=complex),
       -1j*b*f*(f-th)*do_dr,
       np.zeros(nx,dtype=complex),
       (1j*b*f*(f-th)*do_dr)/(k**2),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex),
       np.zeros(nx,dtype=complex)]

       YBC7 = [-(f**2*k**2*o**2)/(ds_dr),
       -(2*1j*b*f**2*k**2*o)/(ds_dr),
       (b**2*f**2*k**4+2*f**2*k**2*o**2)/(k**2*ds_dr),
       (4*1j*b*f**2*o)/(ds_dr),
       (-2*b**2*f**2*k**2-f**2*o**2)/(k**2*ds_dr),
       -(2*1j*b*f**2*o)/(k**2*ds_dr),
       (b**2*f**2)/(k**2*ds_dr),
       np.zeros(nx,dtype=complex)]


       YBC1w2 = np.copy(Z)
       YBC2w2 = np.copy(Z)

       YBR1   = np.copy(YBC1)
       YBR2   = np.copy(YBC2)
       YBR3   = np.copy(YBC3)
       YBR4   = np.copy(YBC4)
       YBR5   = np.copy(YBC5)
       YBR6   = np.copy(YBC6)

       YBR1w2 = np.copy(YBC1w2)
       YBR2w2 = np.copy(YBC2w2)

       return Y1,Y2,Y3,Y4,Y5,Y6,Y7,Y8,Y9,Y10,Y11,Y12,Y13,Y14,Y15,Y1w2,Y2w2,Y3w2,YBR1,YBR2,YBR3,YBR4,YBR5,YBR6,YBC1,YBC2,YBC3,YBC4,YBC5,YBC6,YBC7,YBR1w2,YBR2w2,YBC1w2,YBC2w2
