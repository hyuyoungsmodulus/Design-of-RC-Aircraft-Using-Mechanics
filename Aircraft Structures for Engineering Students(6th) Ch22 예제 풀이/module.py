from math import *


def fuselage_stringer_design(stringer_num, stringer_area,fuselage_cross_section_circumference,skin_thickness, M, Torque, Sy):
    fuselage_cross_section_radius=fuselage_cross_section_circumference/(2*pi)
    
   
    #yr 
    yr={}
    for i in range(1+stringer_num//4, stringer_num+1, stringer_num//2):
        yr["y"+str(i)]=0
    for i in range(1, stringer_num+1, stringer_num//2):
        yr["y"+str(i)]=fuselage_cross_section_radius
    n=1
    for j in range(stringer_num//4,0,-1):
        for i in range(j, stringer_num+1, stringer_num//2):
            yr["y"+str(i)]=fuselage_cross_section_radius*sin(n*(2*pi)/stringer_num)
        n=n+1
    m=1
    for j in range(2+stringer_num//4+stringer_num//2,stringer_num+1,1):
        for i in range(j, 0, -stringer_num//2):
            yr["y"+str(i)]=fuselage_cross_section_radius*sin(m*(2*pi)/stringer_num)
        m=m+1
    for i in range(stringer_num//4+2,stringer_num//4+stringer_num//2+1,1):
        yr["y"+str(i)]=-yr["y"+str(i)]

   
    #Boom Areas
        booms={}
        for i in range(stringer_num):
            booms["B"+str(i+1)]=stringer_area
        for i in range(2,stringer_num,1):
                if i!=((stringer_num//4)+1) and i!=((stringer_num//4)+1)+(stringer_num//2):
                    booms["B"+str(i)]=(booms["B"+str(i)])+((skin_thickness*(fuselage_cross_section_circumference/stringer_num))/(6))*(2+(((yr["y"+str(i+1)]))/((yr["y"+str(i)]))))+((skin_thickness*(fuselage_cross_section_circumference/stringer_num))/(6))*(2+((yr["y"+str(i-1)]))/((yr["y"+str(i)])))
        
        booms["B"+str(1)]=(booms["B"+str(1)])+((skin_thickness*(fuselage_cross_section_circumference/stringer_num))/(6))*(2+(((yr["y"+str(2)]))/((yr["y"+str(1)]))))+((skin_thickness*(fuselage_cross_section_circumference/stringer_num))/(6))*(2+((yr["y"+str(stringer_num)]))/((yr["y"+str(1)])))
        booms["B"+str(stringer_num)]=(booms["B"+str(stringer_num)])+((skin_thickness*(fuselage_cross_section_circumference/stringer_num))/(6))*(2+(((yr["y"+str(1)]))/((yr["y"+str(stringer_num)]))))+((skin_thickness*(fuselage_cross_section_circumference/stringer_num))/(6))*(2+((yr["y"+str(stringer_num-1)]))/((yr["y"+str(stringer_num)])))

    
    #Direct Stresse
    global I
    
    I=0
    for i in range(1, stringer_num+1,1):
        I+=booms["B"+str(i)]*(yr["y"+str(i)]**2)
    stresses={}
    for i in range(stringer_num):
        stresses[str(i+1)]=(M*yr["y"+str(i+1)])/I
    print(stresses)
    print(booms)
        
   
    #Shear Flow
    qb={}
    qb["1"]=0
    for i in range(2, stringer_num+1, 1):
        qb[str(i)] = 0 
        for j in range(2, i+1, 1):
            qb[str(i)]=qb[str(i)]+(-Sy/I)*booms["B"+str(j)]*yr["y"+str(j)]
    
    y={}
    for i in range(1, (stringer_num//4)+1, 1):
        y[str(i)]=yr["y"+str(i)]-yr["y"+str(i+1)]

    coeff_q21=0
    for i in range(1,(stringer_num//4)+1,1):
    #coeff_q21 = 4 * (y["1"] + y["2"] + y["3"] + y["4"])
        coeff_q21=coeff_q21+y[str(i)]
    coeff_q21=coeff_q21*4

    const_sum=0
    for i in range(2,(stringer_num//4)+1,1):
        const_sum=const_sum+y[str(i)]*(-qb[str(i)])
    const_sum=const_sum*4
    q21 = (Sy - const_sum) / coeff_q21

    q={}
    for i in range(1, stringer_num+1, 1):
        q[i]=-float(qb[str(i)])+float(q21)
    torque_q=(Torque)/(2*((fuselage_cross_section_radius)**2)*pi)
    for i in range(1, stringer_num+1, 1):
        q[i]=q[i]+torque_q
    print(q)
    print(max(stresses.values(), key=abs))
    print(max(q.values(), key=abs))