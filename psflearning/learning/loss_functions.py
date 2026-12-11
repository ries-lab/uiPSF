"""
Copyright (c) 2022      Ries Lab, EMBL, Heidelberg, Germany
All rights reserved     

@author: Sheng Liu, Jonas Hellgoth
"""

import torch

import numpy as np


def _min0(x):
    """min(x, 0) for tensors and plain numbers."""
    if isinstance(x, torch.Tensor):
        return torch.clamp(x, max=0)
    return torch.as_tensor(np.minimum(x, 0), dtype=torch.float32)


def mse_real(model,data,variables=None,mu=None,w=None):
    mydiff = model-data
    mydiff = mydiff[:,1:-1]
    data = data[:,1:-1]
    model = model[:,1:-1]
    mse_norm1 = torch.mean(torch.square(mydiff)) / torch.mean(data) 
    mse_norm2 = torch.mean(torch.sum(torch.square(mydiff),dim=(-3,-2,-1)) / torch.amax(torch.square(data),dim=(-3,-2,-1)))/data.shape[-3]*200

    LL = (model-data-data*torch.log(model)+data*torch.log(data))
    LL = torch.mean(LL[torch.isfinite(LL)])

    f = variables[3]  
    gxymean = torch.mean(torch.abs(variables[4]))   
    bg = variables[1]
    intensity = variables[2]
    s = torch.sum(torch.square(f[0]-f[1])+torch.square(f[-1]-f[-2]))
   
    dfz = torch.square(torch.diff(f, n = 1, dim=-3))
    dfz = torch.sum(dfz)
   
    Imin = torch.sum(torch.square(_min0(f)))
    bgmin = torch.sum(torch.square(_min0(bg)))
    intensitymin = torch.sum(torch.square(_min0(intensity)))
    fsz = f.shape
    ccz = fsz[0]//2
    #wd = torch.minimum(cc,10)
    # g0 = f
    # g = g0[:,1:-1,1:-1]
    # Imin1 = torch.sum(torch.square(g0))-torch.sum(torch.square(g))
    
    # Inorm = torch.abs(torch.sum(f))
    Inorm = torch.mean(torch.square(torch.sum(f,dim=(-1,-2))-torch.sum(f)/fsz[0]))

    loss = mse_norm1*w[0] + mse_norm2*w[1] + w[2]*dfz + s*w[3] + w[4]*Imin*mu + bgmin*w[5]*mu  + intensitymin*w[6]*mu + Inorm*w[7] + gxymean*w[8]
    #loss = LL*w[0] + w[2]*dfz + s*w[3] + w[4]*Imin*mu + bgmin*w[5]*mu  + intensitymin*w[6]*mu + Inorm*w[7]*mu + gxymean*w[8]

    return loss

    
def mse_real_4pi(model,data,variables=None,mu=None,w=None):
    mydiff = model-data
    mydiff = mydiff[:,:,1:-1]
    data = data[:,:,1:-1]
    mse_norm1 = torch.mean(torch.square(mydiff)) / torch.mean(data) 
    #mse_norm = torch.mean(torch.sum(torch.square(mydiff),dim=(-3,-2,-1)) / torch.amax(torch.square(data),dim=(-3,-2,-1)))*10
    mse_norm2 = torch.mean(torch.sum(torch.square(mydiff),dim=(-3,-2,-1)) / torch.amax(torch.square(data),dim=(-3,-2,-1)))/data.shape[-3]*200

    f = variables[4]    
    bg = variables[1] 
    intensity = variables[2]
    gxymean = torch.mean(torch.abs(variables[-1]))   

    s = torch.sum(torch.square(f[0]-f[1])+torch.square(f[-1]-f[-2]))
    fsz = f.shape
    Areal = variables[5]
    Aimg = variables[6]
    A = torch.complex(Areal,Aimg)

    dfz = torch.square(torch.diff(f, n = 1, dim=-3))+torch.square(torch.diff(Areal, n = 1, dim=-3))+torch.square(torch.diff(Aimg, n = 1, dim=-3))
    dfz = torch.sum(dfz)

    s1 = torch.sum(torch.square(Areal[0]-Areal[1])+torch.square(Areal[-1]-Areal[-2]))
    s2 = torch.sum(torch.square(Aimg[0]-Aimg[1])+torch.square(Aimg[-1]-Aimg[-2]))
    Imin = torch.sum(torch.square(_min0(f-2*torch.abs(A))))
    bgmin = torch.sum(torch.square(_min0(bg)))
    intensitymin = torch.sum(torch.square(_min0(intensity)))
    Inorm = torch.mean(torch.square(torch.sum(f,dim=(-1,-2))-torch.sum(f)/fsz[0]))
    loss = mse_norm1*w[0] + mse_norm2*w[1] + w[2]*dfz + (s+s1+s2)*w[3] + w[4]*Imin*mu + bgmin*mu*w[5] + intensitymin*w[6]*mu + Inorm*w[7]*mu + gxymean*w[8]
  
    return loss


def mse_real_4pi_All(model,data,loss_func,variables=None,mu=None,w=None, psfnorm=None):
    varsize = len(variables)
    var = [None]*(varsize-1)
    loss = 0.0
    for i in range(0,model.shape[0]):
        for j in range(1,varsize-1):
            var[j] = variables[j][i]
        var[0] = variables[0]
        if psfnorm:
            loss += loss_func(model[i],data[i],var,mu,w,psfnorm[i])
        else:
            loss += loss_func(model[i],data[i],var,mu,w)
    
    return loss

def mse_real_All(model,data,loss_func,variables=None,mu=None,w=None, psfnorm=None):
    varsize = len(variables)
    var = [None]*(varsize-1)
    loss = 0.0
    for i in range(0,model.shape[0]):
        for j in range(1,varsize-1):
            var[j] = variables[j][i]
        var[0] = variables[0]
        if psfnorm:
            loss += loss_func(model[i],data[i],var,mu,w,psfnorm[i])
        else:
            loss += loss_func(model[i],data[i],var,mu,w)
    
    return loss



def mse_real_pupil(model,data,variables=None,mu=None,w=None, psfnorm=1.0):
    mydiff = model-data

    mse_norm1 = torch.mean(torch.square(mydiff)) / torch.mean(data) 
    
    mse_norm2 = torch.mean(torch.sum(torch.square(mydiff),dim=(-3,-2,-1)) / torch.amax(torch.square(data),dim=(-3,-2,-1)))/data.shape[-3]*200


    #LL = (model-data*torch.log(model))
    LL = (model-data-data*torch.log(model)+data*torch.log(data))
    


    LL = torch.mean(LL[torch.isfinite(LL)]) 
    pupilR = variables[3]    
    pupilI = variables[4] 
    bg = variables[1]
    intensity = variables[2]
    gxymean = torch.mean(torch.abs(variables[-1]))   
    Inorm = torch.square(_min0(psfnorm-0.97))

    dfxy1 = torch.sum(torch.square(torch.diff(pupilI, n = 1, dim=-1)))+ torch.sum(torch.square(torch.diff(pupilI, n = 1, dim=-2)))
    dfxy2 = torch.sum(torch.square(torch.diff(pupilR, n = 1, dim=-1)))+ torch.sum(torch.square(torch.diff(pupilR, n = 1, dim=-2)))
    dfxy = dfxy2

 
    bgmin = torch.sum(torch.square(_min0(bg)))
    intensitymin = torch.sum(torch.square(_min0(intensity)))
   

    #loss = mse_norm1*w[0] + mse_norm2*w[1] + bgmin*w[5]*mu  + intensitymin*w[6]*mu + dfxy*w[2] 
    loss = LL*w[0] + bgmin*w[5]*mu  + intensitymin*w[6]*mu + dfxy*w[2] + gxymean*w[8] + Inorm*w[7]

    return loss



def mse_pupil_4pi(model,data,variables=None,mu=None,w=None,psfnorm=[1.0,1.0]):
    mydiff = model-data
    mse_norm1 = torch.mean(torch.square(mydiff)) / torch.mean(data)     
    mse_norm2 = torch.mean(torch.sum(torch.square(mydiff),dim=(-3,-2,-1)) / torch.amax(torch.square(data),dim=(-3,-2,-1)))/data.shape[-3]*200

    #LL = (model-data*torch.log(model))
    LL = (model-data-data*torch.log(model)+data*torch.log(data))

    LL = torch.mean(LL[torch.isfinite(LL)]) 

    pupilR1 = variables[4]    
    pupilI1 = variables[5] 
    pupilR2 = variables[6]    
    pupilI2 = variables[7] 
    bg = variables[1]
    intensity = variables[2]
    alpha = variables[9]
    wavelength = variables[10]
    gxymean = torch.mean(torch.abs(variables[-1]))   

    Inorm = torch.square(_min0(psfnorm[0]-0.97)) + torch.square(_min0(psfnorm[1]-0.97))

    dfxy1 = torch.sum(torch.square(torch.diff(pupilI1, n = 1, dim=-1)))+ torch.sum(torch.square(torch.diff(pupilI1, n = 1, dim=-2)))
    dfxy2 = torch.sum(torch.square(torch.diff(pupilR1, n = 1, dim=-1)))+ torch.sum(torch.square(torch.diff(pupilR1, n = 1, dim=-2)))
    dfxy3 = torch.sum(torch.square(torch.diff(pupilI2, n = 1, dim=-1)))+ torch.sum(torch.square(torch.diff(pupilI2, n = 1, dim=-2)))
    dfxy4 = torch.sum(torch.square(torch.diff(pupilR2, n = 1, dim=-1)))+ torch.sum(torch.square(torch.diff(pupilR2, n = 1, dim=-2)))
    dfxy = dfxy2+dfxy4
 
    bgmin = torch.sum(torch.square(_min0(bg)))
    intensitymin = torch.sum(torch.square(_min0(intensity)))
    alphamin = torch.sum(torch.square(_min0(alpha)))

    #loss = mse_norm1*w[0] + mse_norm2*w[1] + bgmin*w[5]*mu  + intensitymin*w[6]*mu + dfxy*w[2] + alphamin*w[4]*mu
    loss = LL*w[0] + bgmin*w[5]*mu  + intensitymin*w[6]*mu + dfxy*w[2] + alphamin*w[4]*mu + gxymean*w[8] + Inorm*w[7]

    return loss



def mse_real_zernike(model,data,variables=None,mu=None,w=None):
    mydiff = model-data

    mse_norm1 = torch.mean(torch.square(mydiff)) / torch.mean(data)     
    mse_norm2 = torch.mean(torch.sum(torch.square(mydiff),dim=(-3,-2,-1)) / torch.amax(torch.square(data),dim=(-3,-2,-1)))/data.shape[-3]*200

    #LL = (model-data*torch.log(model))
    LL = (model-data-data*torch.log(model)+data*torch.log(data))

    LL = torch.mean(LL[torch.isfinite(LL)])

    bg = variables[1]
    intensity = variables[2]
    zcoeff = variables[3]
    wavelength = variables[5]
    gxymean = torch.mean(torch.abs(variables[-1]))   
    
    bgmin = torch.sum(torch.square(_min0(bg)))
    intensitymin = torch.sum(torch.square(_min0(intensity)))
    g1 = torch.sum(torch.square(zcoeff[0][1:]))
    g2 = torch.sum(torch.square(zcoeff[1]))

    #loss = mse_norm1*w[0] + mse_norm2*w[1] + bgmin*w[5]*mu  + intensitymin*w[6]*mu + (g1+g2)*w[2]
    loss = LL*w[0] +  bgmin*w[5]*mu  + intensitymin*w[6]*mu + gxymean*w[8]

    return loss


def mse_zernike_4pi(model,data,variables=None,mu=None,w=None):
    mydiff = model-data

    mse_norm1 = torch.mean(torch.square(mydiff)) / torch.mean(data)     
    mse_norm2 = torch.mean(torch.sum(torch.square(mydiff),dim=(-3,-2,-1)) / torch.amax(torch.square(data),dim=(-3,-2,-1)))/data.shape[-3]*200

    #LL = (model-data*torch.log(model))
    LL = (model-data-data*torch.log(model)+data*torch.log(data))

    LL = torch.mean(LL[torch.isfinite(LL)]) 
    bg = variables[1]
    intensity = variables[2]
    intensity_phase = variables[3]
    zcoeff1 = variables[4]
    zcoeff2 = variables[5]
    alpha = variables[7]
    wavelength = variables[8]
    posd = variables[9]
    gxymean = torch.mean(torch.abs(variables[-1]))   

    bgmin = torch.sum(torch.square(_min0(bg)))
    intensitymin = torch.sum(torch.square(_min0(intensity)))
    alphamin = torch.sum(torch.square(_min0(alpha)))

    g1 = torch.sum(torch.abs(zcoeff1[1][1:]))
    g2 = torch.sum(torch.abs(zcoeff1[0][1:]))*2 + torch.sum(torch.abs(zcoeff2[0][1:]))*2
    g3 = torch.sum(torch.abs(zcoeff2[1][1:]))
    g4 = torch.sum(torch.square(posd))*2

    #loss = mse_norm1*w[0] + mse_norm2*w[1] + bgmin*w[5]*mu  + intensitymin*w[6]*mu + alphamin*w[4]*mu + (g1+g2)*w[2]
    loss = LL*w[0] + bgmin*w[5]*mu  + intensitymin*w[6]*mu + alphamin*w[4]*mu + gxymean*w[8]

    return loss

def mse_zernike_4pi_smlm(model,data,variables=None,mu=None,w=None):
    mydiff = model-data

    mse_norm1 = torch.mean(torch.square(mydiff)) / torch.mean(data)     
    mse_norm2 = torch.mean(torch.sum(torch.square(mydiff),dim=(-2,-1)) / torch.amax(torch.square(data),dim=(-2,-1)))*200

    #LL = (model-data*torch.log(model))
    LL = (model-data-data*torch.log(model)+data*torch.log(data))

    LL = torch.mean(LL[torch.isfinite(LL)]) 
    bg = variables[1]
    intensity = variables[2]
    intensity_phase = variables[3]
    zcoeff1 = variables[6]
    zcoeff2 = variables[7]
    alpha = variables[8]
    zpos = variables[0][:,0,...]
    stagepos = variables[4]
    sampleheight = variables[5]

    bgmin = torch.sum(torch.square(_min0(bg)))
    intensitymin = torch.sum(torch.square(_min0(intensity)))
    alphamin = torch.sum(torch.square(_min0(alpha)))
    zmin = torch.mean(torch.square(_min0(zpos))) + torch.mean(torch.square(_min0(stagepos))) + torch.mean(torch.square(_min0(sampleheight)))

    g1 = torch.sum(torch.abs(zcoeff1[1][1:]))
    g2 = torch.sum(torch.abs(zcoeff1[0][1:]))*2 + torch.sum(torch.abs(zcoeff2[0][1:]))*2
    g3 = torch.sum(torch.abs(zcoeff2[1][1:]))

    #loss = mse_norm1*w[0] + mse_norm2*w[1] + bgmin*w[5]*mu  + intensitymin*w[6]*mu + alphamin*w[4]*mu + (g1+g2)*w[2]
    loss = LL*w[0] + bgmin*w[5]*mu  + intensitymin*w[6]*mu + alphamin*w[4]*mu +zmin*w[4]*mu

    return loss

def mse_real_zernike_FD(model,data,variables=None,mu=None,w=None):
    mydiff = model-data

    mse_norm1 = torch.mean(torch.square(mydiff)) / torch.mean(data)     
    mse_norm2 = torch.mean(torch.sum(torch.square(mydiff),dim=(-3,-2,-1)) / torch.amax(torch.square(data),dim=(-3,-2,-1)))/data.shape[-3]*200

    #LL = (model-data*torch.log(model))
    LL = (model-data-data*torch.log(model)+data*torch.log(data))

    LL = torch.mean(LL[torch.isfinite(LL)])

    bg = variables[1]
    intensity = variables[2]
    gxymean = torch.mean(torch.abs(variables[-1]))   

    bgmin = torch.sum(torch.square(_min0(bg)))
    intensitymin = torch.sum(torch.square(_min0(intensity)))

    Zmap = variables[3]
    dfxy = torch.sum(torch.square(torch.diff(Zmap, n = 1, dim=-1)))+ torch.sum(torch.square(torch.diff(Zmap, n = 1, dim=-2)))
    #loss = mse_norm1*w[0] + mse_norm2*w[1] + bgmin*w[5]*mu  + intensitymin*w[6]*mu + dfxy*w[2] 
    loss = LL*w[0] + bgmin*w[5]*mu  + intensitymin*w[6]*mu + dfxy*w[2] + gxymean*w[8]

    return loss

def mse_real_zernike_IMM(model,data,variables=None,mu=None,w=None):
    mydiff = model-data

    mse_norm1 = torch.mean(torch.square(mydiff)) / torch.mean(data)     
    mse_norm2 = torch.mean(torch.sum(torch.square(mydiff),dim=(-3,-2,-1)) / torch.amax(torch.square(data),dim=(-3,-2,-1)))/data.shape[-3]*200

    #LL = (model-data*torch.log(model))
    LL = (model-data-data*torch.log(model)+data*torch.log(data))

    LL = torch.mean(LL[torch.isfinite(LL)])

    bg = variables[1]
    intensity = variables[2]
    gxymean = torch.mean(torch.abs(variables[-1]))   

    bgmin = torch.sum(torch.square(_min0(bg)))
    intensitymin = torch.sum(torch.square(_min0(intensity)))
    zpos = variables[0][:,1,...]
    zmin = torch.mean(torch.square(_min0(zpos)))

    Zmap = variables[3]
    dfz = torch.sum(torch.square(torch.diff(Zmap, n = 1, dim=-1)))
    #loss = mse_norm1*w[0] + mse_norm2*w[1] + bgmin*w[5]*mu  + intensitymin*w[6]*mu + dfxy*w[2] 
    loss = LL*w[0] + bgmin*w[5]*mu  + intensitymin*w[6]*mu + dfz*w[2] + gxymean*w[8]+ zmin*w[4]*mu

    return loss

def mse_real_zernike_FD_smlm(model,data,variables=None,mu=None,w=None):
    mydiff = model-data

    mse_norm1 = torch.mean(torch.square(mydiff)) / torch.mean(data)     
    mse_norm2 = torch.mean(torch.mean(torch.square(mydiff),dim=(-2,-1)) / torch.amax(torch.square(data),dim=(-2,-1)))*200
    LL = (model-data-data*torch.log(model)+data*torch.log(data))
    LL = torch.mean(LL[torch.isfinite(LL)])

    bg = variables[1]
    intensity = variables[2]
    stagepos = variables[5]
    zpos = variables[0][:,0,...]
    bgmin = torch.mean(torch.square(_min0(bg)))
    zmin = torch.mean(torch.square(_min0(zpos))) + torch.mean(torch.square(_min0(stagepos)))
    intensitymin = torch.mean(torch.square(_min0(intensity)))

    Zmap = variables[3]
    dfxy = torch.sum(torch.square(torch.diff(Zmap, n = 1, dim=-1)))+ torch.sum(torch.square(torch.diff(Zmap, n = 1, dim=-2)))

    #loss = mse_norm1*w[0] + mse_norm2*w[1] + bgmin*w[5]*mu  + intensitymin*w[6]*mu
    loss = LL*w[0]  + bgmin*w[5]*mu  + intensitymin*w[6]*mu + dfxy*w[2] + zmin*w[4]*mu
    
    return loss

def mse_real_zernike_smlm(model,data,variables=None,mu=None,w=None):
    mydiff = model-data

    mse_norm1 = torch.mean(torch.square(mydiff)) / torch.mean(data)     
    mse_norm2 = torch.mean(torch.mean(torch.square(mydiff),dim=(-2,-1)) / torch.amax(torch.square(data),dim=(-2,-1)))*200
    LL = (model-data-data*torch.log(model)+data*torch.log(data))
    LL = torch.mean(LL[torch.isfinite(LL)])

    bg = variables[1]
    intensity = variables[2]
    zcoeff = variables[3]
    stagepos = variables[5]
    zpos = variables[0][:,0,...]
    bgmin = torch.mean(torch.square(_min0(bg)))
    zmin = torch.mean(torch.square(_min0(zpos))) + torch.mean(torch.square(_min0(stagepos)))
    mse_stage = torch.mean(torch.square(stagepos))
    mse_stagetilt = torch.mean(torch.square(variables[6]))
    intensitymin = torch.mean(torch.square(_min0(intensity)))

    g1 = torch.sum(torch.square(zcoeff[0][1:]))
    g2 = torch.sum(torch.square(zcoeff[1]))

    #loss = mse_norm1*w[0] + mse_norm2*w[1] + bgmin*w[5]*mu  + intensitymin*w[6]*mu
    loss = LL*w[0]  + bgmin*w[5]*mu  + intensitymin*w[6]*mu + (g1+g2)*w[2] + zmin*w[4]*mu + mse_stage*w[7] + mse_stagetilt*0.0
    
    return loss

def mse_real_zernike_smlm_multi(model,data,variables=None,mu=None,w=None):
    """Loss for regions with several emitters (PSFZernikeBased_vector_smlm_multi).
    Same terms as mse_real_zernike_smlm; positions are (regions, emitters, 3), the
    background is a plane (offset, y slope, x slope) and its lowest corner is kept
    non-negative. Unused emitter slots hold positive z and intensity, so the
    penalties ignore them."""
    LL = (model-data-data*torch.log(model)+data*torch.log(data))
    LL = torch.mean(LL[torch.isfinite(LL)])

    bg = variables[1]
    intensity = variables[2]
    zcoeff = variables[3]
    stagepos = variables[5]
    zpos = variables[0][...,0]
    bgcorner = bg[:,0]-torch.abs(bg[:,1])-torch.abs(bg[:,2])
    bgmin = torch.mean(torch.square(_min0(bgcorner)))
    zmin = torch.mean(torch.square(_min0(zpos))) + torch.mean(torch.square(_min0(stagepos)))
    mse_stage = torch.mean(torch.square(stagepos))
    intensitymin = torch.mean(torch.square(_min0(intensity)))

    g1 = torch.sum(torch.square(zcoeff[0][1:]))
    g2 = torch.sum(torch.square(zcoeff[1]))

    loss = LL*w[0]  + bgmin*w[5]*mu  + intensitymin*w[6]*mu + (g1+g2)*w[2] + zmin*w[4]*mu + mse_stage*w[7]
    return loss

def mse_real_pupil_smlm(model,data,variables=None,mu=None,w=None,psfnorm=1.0):
    mydiff = model-data

    mse_norm1 = torch.mean(torch.square(mydiff)) / torch.mean(data)     
    mse_norm2 = torch.mean(torch.mean(torch.square(mydiff),dim=(-2,-1)) / torch.amax(torch.square(data),dim=(-2,-1)))*200
    LL = (model-data-data*torch.log(model)+data*torch.log(data))
    LL = torch.mean(LL[torch.isfinite(LL)])

    bg = variables[1]
    intensity = variables[2]
    pupilR = variables[3]    
    pupilI = variables[4] 
    stagepos = variables[6]
    zpos = variables[0][:,0,...]
    bgmin = torch.mean(torch.square(_min0(bg)))
    zmin = torch.mean(torch.square(_min0(zpos))) + torch.mean(torch.square(_min0(stagepos)))
    intensitymin = torch.mean(torch.square(_min0(intensity)))
    Inorm = torch.square(_min0(psfnorm-0.97))

    dfxy1 = torch.sum(torch.square(torch.diff(pupilI, n = 1, dim=-1)))+ torch.sum(torch.square(torch.diff(pupilI, n = 1, dim=-2)))
    dfxy2 = torch.sum(torch.square(torch.diff(pupilR, n = 1, dim=-1)))+ torch.sum(torch.square(torch.diff(pupilR, n = 1, dim=-2)))
    dfxy = dfxy2

    #mu = np.min([mu,1.0e30])
    #loss = mse_norm1*w[0] + mse_norm2*w[1] + bgmin*w[5]*mu  + intensitymin*w[6]*mu
    loss = LL*w[0]  + bgmin*w[5]*mu  + intensitymin*w[6]*mu + dfxy*w[2] + zmin*w[4]*mu + Inorm*w[7]
    
    return loss