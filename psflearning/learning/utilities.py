
"""
Copyright (c) 2022      Ries Lab, EMBL, Heidelberg, Germany
All rights reserved     Heintzmann Lab, Friedrich-Schiller-University Jena, Germany

@author: Rainer Heintzmann, Sheng Liu, Jonas Hellgoth
"""

import torch
import torch.nn.functional as F
import numpy as np
import scipy as sp
from math import factorial 
#from . import imagetools as nip
import numbers
from scipy import ndimage
import scipy.fft as fft
from scipy.ndimage import gaussian_filter
defaultTFDataType="float32"
defaultTFCpxDataType="complex64"

#%%
# PyTorch backend. All model tensors live on DEVICE in float32 / complex64.

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def totensor(x, dtype=None):
    """Convert numpy arrays / scalars to a tensor on DEVICE (tensors are moved, not copied).
    Complex numpy input becomes complex64, real input float32, unless dtype is given."""
    if isinstance(x, torch.Tensor):
        x = x.to(DEVICE)
        return x if dtype is None else x.to(dtype)
    x = np.asarray(x)
    if dtype is None:
        if np.iscomplexobj(x):
            dtype = torch.complex64
        elif x.dtype == np.bool_:
            dtype = torch.bool
        elif np.issubdtype(x.dtype, np.integer):
            dtype = torch.int64
        else:
            dtype = torch.float32
    return torch.as_tensor(x, device=DEVICE).to(dtype)


def tonumpy(x):
    """Detach a tensor (or pass through numpy / scalars) and return a numpy array."""
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def complex_(re, im=None):
    """Real tensor(s) -> complex64 tensor, like tf.complex(re, 0.0)."""
    re = totensor(re)
    if im is None:
        im = torch.zeros_like(re)
    return torch.complex(re, totensor(im))


def fft3d(tfin):
    d = (-3, -2, -1)
    return torch.fft.fftshift(torch.fft.fftn(torch.fft.fftshift(tfin, dim=d), dim=d), dim=d)

def ifft3d(tfin):
    d = (-3, -2, -1)
    return torch.fft.ifftshift(torch.fft.ifftn(torch.fft.ifftshift(tfin, dim=d), dim=d), dim=d)

def fft2d(tfin):
    d = (-2, -1)
    return torch.fft.fftshift(torch.fft.fft2(torch.fft.fftshift(tfin, dim=d), dim=d), dim=d)

def ifft2d(tfin):
    d = (-2, -1)
    return torch.fft.ifftshift(torch.fft.ifft2(torch.fft.ifftshift(tfin, dim=d), dim=d), dim=d)



def binsum(x, bin):
    """Sum bin x bin pixel blocks of the last two dims, like tf.nn.convolution with a ones
    kernel, strides=bin and padding='SAME' (output size ceil(L/bin), extra padding after)."""
    if bin == 1:
        return x
    H, W = x.shape[-2], x.shape[-1]
    ph = max((-(-H//bin)-1)*bin + bin - H, 0)
    pw = max((-(-W//bin)-1)*bin + bin - W, 0)
    lead = x.shape[:-2]
    x = x.reshape((-1, 1, H, W))
    x = F.pad(x, (pw//2, pw-pw//2, ph//2, ph-ph//2))
    k = torch.ones((1, 1, bin, bin), dtype=x.dtype, device=x.device)
    y = F.conv2d(x, k, stride=bin)
    return y.reshape(lead + y.shape[-2:])


def psf2cspline_np(psf):
    # calculate A
    A = np.zeros((64, 64))
    for i in range(1, 5):
        dx = (i-1)/3
        for j in range(1, 5):
            dy = (j-1)/3
            for k in range(1, 5):
                dz = (k-1)/3
                for l in range(1, 5):
                    for m in range(1, 5):
                        for n in range(1, 5):
                            A[(i-1)*16+(j-1)*4+k - 1, (l-1)*16+(m-1)*4+n - 1] = dx**(l-1) * dy**(m-1) * dz**(n-1)
    
    # upsample psf with factor of 3
    psf_up = ndimage.zoom(psf, 3.0, mode='grid-constant', grid_mode=True)[1:-1, 1:-1, 1:-1]
    A = np.float32(A)
    coeff = calsplinecoeff(A,psf,psf_up)
    return coeff


def calsplinecoeff(A,psf,psf_up):
    # calculate cspline coefficients
    coeff = np.zeros((64, psf.shape[0]-1, psf.shape[1]-1, psf.shape[2]-1))
    for i in range(coeff.shape[1]):
        for j in range(coeff.shape[2]):
            for k in range(coeff.shape[3]):
                temp = psf_up[i*3 : 3*(i+1)+1, j*3 : 3*(j+1)+1, k*3 : 3*(k+1)+1]
                #x = sp.linalg.solve(A, temp.reshape(64))
                x = sp.linalg.solve(A,temp.flatten())
                coeff[:, i, j, k] = x

    return coeff

def nl2noll(n,l):
    mm = abs(l)
    j = n * (n + 1) / 2 + 1 + max(0, mm - 1)
    if ((l > 0) & (np.mod(n, 4) >= 2)) | ((l < 0) & (np.mod(n, 4) <= 1)):
       j = j + 1
    
    return np.int32(j)

def noll2nl(j):
    n = np.ceil((-3 + np.sqrt(1 + 8*j)) / 2)
    l = j - n * (n + 1) / 2 - 1
    if np.mod(n, 2) != np.mod(l, 2):
       l = l + 1
    
    if np.mod(j, 2) == 1:
       l= -l
    
    return np.int32(n),np.int32(l)

def radialpoly(n,m,rho):
    if m==0:
        g = np.sqrt(n+1)
    else:
        g = np.sqrt(2*n+2)
    r = np.zeros(rho.shape)
    for k in range(0,(n-m)//2+1):
        coeff = g*((-1)**k)*factorial(n-k)/factorial(k)/factorial((n+m)//2-k)/factorial((n-m)//2-k)
        p = rho**(n-2*k)
        r += coeff*p

    return r

def genZern1(n_max,xsz):
    Nk = (n_max+1)*(n_max+2)//2
    Z = np.ones((Nk,xsz,xsz))
    pkx = 2/xsz
    xrange = np.linspace(-xsz/2+0.5,xsz/2-0.5,xsz)
    [xx,yy] = np.meshgrid(xrange,xrange)
    rho = np.lib.scimath.sqrt((xx*pkx)**2+(yy*pkx)**2)
    phi = np.arctan2(yy,xx)

    for j in range(0,Nk):
        [n,l] = noll2nl(j+1)
        m = np.abs(l)
        r = radialpoly(n,m,rho)
        if l<0:
            Z[j] = r*np.sin(phi*m)
        else:
            Z[j] = r*np.cos(phi*m)
    return Z




def prechirpz1(kpixelsize,pixelsize_x,pixelsize_y,N,M):
    krange = np.linspace(-N/2+0.5,N/2-0.5,N,dtype=np.float32)
    [xxK,yyK] = np.meshgrid(krange,krange)
    xrange = np.linspace(-M/2+0.5,M/2-0.5,M,dtype=np.float32)
    [xxR,yyR] = np.meshgrid(xrange,xrange)
    a = 1j*np.pi*kpixelsize
    A = np.exp(a*(pixelsize_x*xxK*xxK+pixelsize_y*yyK*yyK))
    C = np.exp(a*(pixelsize_x*xxR*xxR+pixelsize_y*yyR*yyR))

    brange = np.linspace(-(N+M)/2+1,(N+M)/2-1,N+M-1,dtype=np.float32)
    [xxB,yyB] = np.meshgrid(brange,brange)
    B = np.exp(-a*(pixelsize_x*xxB*xxB+pixelsize_y*yyB*yyB))
    Bh = np.fft.fft2(B)

    return np.complex64(A),np.complex64(Bh),np.complex64(C)


def cztfunc1(datain,param):
    A = totensor(param[0])
    Bh = totensor(param[1])
    C = totensor(param[2])
    datain = totensor(datain, torch.complex64)
    N = A.shape[0]
    L = Bh.shape[0]
    M = C.shape[0]

    # zero-pad the last two dimensions from N to L
    Apad = F.pad(A*datain/N, (0, L-N, 0, L-N))
    Ah = torch.fft.fft2(Apad)
    cztout = torch.fft.ifft2(Ah*Bh/L)
    dataout = C*cztout[...,-M:,-M:]

    return dataout

def _pad_same(x, kernelsize, value=0.0):
    """Pad the trailing len(kernelsize) dims like TensorFlow's 'same' padding
    (for even kernels the extra pixel goes after)."""
    pad = []
    for k in reversed(kernelsize):
        pad += [(k-1)//2, k//2]
    return F.pad(x, pad, value=value)


def extractROI(images,roisize, sigma, poolsize, thresh,rawImg):
    imagesize = images.shape
    with torch.no_grad():
        if len(sigma) == 2:
            conv2d, max_pool_2d, conv_uniform = gen_layers(imagesize,sigma,poolsize,roisize)
            coords = find_peaks(images,conv2d,max_pool_2d,conv_uniform,thresh,roisize)
            rois = crop_rois(rawImg,coords,roisize)
        elif len(sigma) == 3:
            conv3d, max_pool_3d, conv_uniform = gen_layers_3d(imagesize,sigma,poolsize,roisize)
            coords = find_peaks_3d(images,conv3d,max_pool_3d,conv_uniform,thresh,roisize)
            rois = crop_rois(rawImg,coords,roisize)

    return rois,coords


def gen_layers_3d(imagesize,sigma,poolsize,roisize):
    # gaussian difference convolution
    kernelsize = tuple(int(k) for k in np.array(sigma)*3+1)
    kernel = np.zeros(kernelsize)
    cc = np.array(kernelsize)//2
    kernel[cc[0],cc[1],cc[2]] = 1
    kernel = gaussian_filter(kernel, list(np.array(sigma)*0.75))-gaussian_filter(kernel, sigma)
    k1 = totensor(kernel).reshape((1,1)+kernelsize)
    conv3d = lambda x: F.conv3d(_pad_same(x, kernelsize), k1)

    # max pooling, stride 1, 'same'
    ps = tuple(int(p) for p in poolsize)
    max_pool_3d = lambda x: F.max_pool3d(_pad_same(x, ps, value=-float('inf')), ps, stride=1)

    # uniform convolution
    rs = tuple(int(r) for r in roisize)
    k2 = torch.ones((1,1)+rs, device=DEVICE)
    conv_uniform = lambda x: F.conv3d(_pad_same(x, rs), k2)

    return conv3d, max_pool_3d, conv_uniform

def find_peaks_3d(imgin,conv3d,max_pool_3d,conv_uniform,thresh,roisize):
    # apply gaussian difference filter
    img = totensor(np.asarray(imgin, dtype=np.float32))[:, None]
    imgconv = conv3d(img)
    # apply max pooling
    imgmax = max_pool_3d(imgconv)
    # find local maxima
    mask = imgmax == imgconv
    locmax = mask.float() * imgconv
    thresh = np.quantile(tonumpy(locmax[mask]),1-1e-3) * thresh
    locmax1 = (locmax > thresh).float()
    coords = torch.nonzero(locmax1 > 0)
    coords = tonumpy(coords)[:, [0,2,3,4]]
    # remove peaks at the image border
    sz = roisize
    mask = (coords[:,-3]-sz[-3]//2 >=0) & (coords[:,-3]-sz[-3]//2+sz[-3] <= imgin.shape[-3]) & (coords[:,-2]-sz[-2]//2 >=0) & (coords[:,-2]-sz[-2]//2+sz[-2] <= imgin.shape[-2]) & (coords[:,-1]-sz[-1]//2 >=0) & (coords[:,-1]-sz[-1]//2+sz[-1] <= imgin.shape[-1])
    coords = coords[mask]

    return coords

def gen_layers(imagesize,sigma,poolsize,roisize):
    # gaussian difference convolution
    kernelsize = tuple(int(k) for k in np.array(sigma)*3+1)
    kernel = np.zeros(kernelsize)
    cc = np.array(kernelsize)//2
    kernel[cc[0],cc[1]] = 1
    kernel = gaussian_filter(kernel, list(np.array(sigma)*0.75))-gaussian_filter(kernel, sigma)
    k1 = totensor(kernel).reshape((1,1)+kernelsize)
    conv2d = lambda x: F.conv2d(_pad_same(x, kernelsize), k1)

    # max pooling, stride 1, 'same'
    ps = tuple(int(p) for p in poolsize)
    max_pool_2d = lambda x: F.max_pool2d(_pad_same(x, ps, value=-float('inf')), ps, stride=1)

    # uniform convolution over twice the roi size
    rs = tuple(int(r) for r in np.int64(np.array(roisize)*2.0))
    k2 = torch.ones((1,1)+rs, device=DEVICE)
    conv_uniform = lambda x: F.conv2d(_pad_same(x, rs), k2)

    return conv2d, max_pool_2d, conv_uniform

def find_peaks(imgin,conv2d,max_pool_2d,conv_uniform,thresh,roisize):
    # apply gaussian difference filter
    img = totensor(np.asarray(imgin, dtype=np.float32))[:, None]
    imgconv = conv2d(img)
    # apply max pooling
    imgmax = max_pool_2d(imgconv)
    # find local maxima
    mask = imgmax == imgconv
    locmax = mask.float() * imgconv
    thresh = np.quantile(tonumpy(locmax[mask]),1-1e-3) * thresh
    # remove overlapping peaks
    locmax1 = (locmax > thresh).float()
    locmaxf = conv_uniform(locmax1)
    locmax1 = locmaxf*locmax1
    coords = torch.nonzero((locmax1>0)&(locmax1<2))
    coords = tonumpy(coords)[:, [0,2,3]]
    # remove peaks at the image border
    sz = roisize
    mask = (coords[:,1]-sz[0]//2 >=0) & (coords[:,1]-sz[0]//2+sz[0] <= imgin.shape[-2]) & (coords[:,2]-sz[1]//2 >=0) & (coords[:,2]-sz[1]//2+sz[1] <= imgin.shape[-1])
    coords = coords[mask]

    return coords
    

def crop_rois(imgin,coords,sz):
    if len(sz)>2:

        rois = np.zeros((coords.shape[0],)+tuple(sz))
        for k,cor in enumerate(coords):
            rois[k] = imgin[cor[0],...,cor[-3]-sz[-3]//2:cor[-3]-sz[-3]//2+sz[-3],cor[-2]-sz[-2]//2:cor[-2]-sz[-2]//2+sz[-2],cor[-1]-sz[-1]//2:cor[-1]-sz[-1]//2+sz[-1]]
    else:
        rois = np.zeros((coords.shape[0],)+(imgin[0,...,0,0].shape)+tuple(sz))
        for k,cor in enumerate(coords):
            rois[k] = imgin[cor[0],...,cor[-2]-sz[-2]//2:cor[-2]-sz[-2]//2+sz[-2],cor[-1]-sz[-1]//2:cor[-1]-sz[-1]//2+sz[-1]]

    return rois
