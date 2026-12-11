"""
Copyright (c) 2022      Ries Lab, EMBL, Heidelberg, Germany
All rights reserved     

@author: Jonas Hellgoth, Sheng Liu
"""

from abc import ABCMeta, abstractmethod
import time

import numpy as np
import scipy as sp
import scipy.optimize as optimize
import torch
from . import utilities as im
import sys
import tkinter as tk
from tkinter import messagebox as mbox

class OptimizerABC:
    """
    Abstract base class for optimizers. It ensures consistency and compatability between Fitters and Optimizers.
    Core function is 'minimize' which is called by the fitter. The rest is handled by the optimizer.
    Allows to use different PyTorch optimizers and also the L-BFGS-B optimizer from scipy.
    Is basically a wraper around those optimizers to call them similarly in the Fitter.
    Defines an interface for other optimizers (basically the minimize function) that self-made optimizers must fulfill.
    """

    __metaclass__ = ABCMeta

    def __init__(self, maxiter, options, kwargs) -> None:
        self.maxiter = maxiter

        self.print_step_size = np.max((np.round(self.maxiter / 10).astype(np.int32),20))
        self.print_width = len(str(self.print_step_size))

        self.history = [['step', 'time', 'loss']]

        self.objective = None
        self.variables = None
        self.weight = None
        self.rate = 1.1
        self.mu = 1
        self.opt = self.create_actual_optimizer(options, kwargs)

    @abstractmethod
    def create_actual_optimizer(self, options):
        """
        Here the actual underlying optimizer should be created.
        """
        raise NotImplementedError("You need to implement a 'create_actual_optimizer' method in your optimizer class.")

    def minimize(self, objective, variables, varinfo=None, pbar=None):
        """
        Adapts the given variables in a way that minimizes the given objective.
        Returns the new state of the variables after the optimization.
        """
        variables = [im.totensor(np.asarray(v, dtype=np.float32)).requires_grad_(True) for v in variables]
        opt = self.opt(variables)

        for step in range(self.maxiter):
            start = time.time()
            opt.zero_grad()
            loss = objective(variables, self.mu)
            loss.backward()
            opt.step()
            if pbar is not None:
                pbar.postfix[-1]['loss'] = loss.item()
                pbar.update(1)
            self.update_history(step+1, time.time()-start, loss.item())

        result_variables = [im.tonumpy(variable) for variable in variables]

        return result_variables

    def objective_wrapper_for_optimizer(self):
        """
        Wrapper around the actual objective. Needed since TensorFLow optimizer
        can only optimize a function that takes no arguments and returns a loss.
        """
        return self.objective(self.variables)

    def write_output(self, step, loss, do_anyway=False):
        """
        Writes output to the console in a nicely formatted way.
        Used to show user the progress of the optimization.
        """
        # TODO: one could caluclate an estimate how long the optimization still takes
        self.print_step_size =  np.max((np.round(self.maxiter / 10).astype(np.int32),20))
        if (step % self.print_step_size == 0) or do_anyway:
            #tf.print(f"[{step:5}/{self.maxiter}]  loss={loss:>8.2f} ")
            print("step:",step,"loss:",float(loss))
        return

    def update_history(self, step, time, loss):
        """
        Save information of each iteration to the history.
        This history can be later used to analyze the efficiency of the optimization.
        """
        self.history.append([step, time, loss])
        return

def _torch_optimizer(cls, **kw):
    """Returns a factory params -> torch optimizer (variables are created in minimize)."""
    return lambda params: cls(params, **kw)


class Adadelta(OptimizerABC):
    """
    Wrapper around PyTorch's Adadelta optimizer.
    """
    def __init__(self, maxiter, learning_rate=0.001, rho=0.95, epsilon=1e-07, **kwargs) -> None:
        self._kw = dict(lr=learning_rate, rho=rho, eps=epsilon, **kwargs)
        super().__init__(maxiter, {}, {})

    def create_actual_optimizer(self, options, kwargs):
        return _torch_optimizer(torch.optim.Adadelta, **self._kw)


class Adagrad(OptimizerABC):
    """
    Wrapper around PyTorch's Adagrad optimizer.
    """
    def __init__(self, maxiter, learning_rate=0.001, initial_accumulator_value=0.1, epsilon=1e-07, **kwargs) -> None:
        self._kw = dict(lr=learning_rate, initial_accumulator_value=initial_accumulator_value, eps=epsilon, **kwargs)
        super().__init__(maxiter, {}, {})

    def create_actual_optimizer(self, options, kwargs):
        return _torch_optimizer(torch.optim.Adagrad, **self._kw)


class Adam(OptimizerABC):
    """
    Wrapper around PyTorch's Adam optimizer.
    """
    def __init__(self, maxiter, learning_rate=0.001, beta_1=0.9, beta_2=0.999, epsilon=1e-07, amsgrad=False, **kwargs) -> None:
        self._kw = dict(lr=learning_rate, betas=(beta_1, beta_2), eps=epsilon, amsgrad=amsgrad, **kwargs)
        super().__init__(maxiter, {}, {})

    def create_actual_optimizer(self, options, kwargs):
        return _torch_optimizer(torch.optim.Adam, **self._kw)


class Adamax(OptimizerABC):
    """
    Wrapper around PyTorch's Adamax optimizer.
    """
    def __init__(self, maxiter, learning_rate=0.001, beta_1=0.9, beta_2=0.999, epsilon=1e-07, **kwargs) -> None:
        self._kw = dict(lr=learning_rate, betas=(beta_1, beta_2), eps=epsilon, **kwargs)
        super().__init__(maxiter, {}, {})

    def create_actual_optimizer(self, options, kwargs):
        return _torch_optimizer(torch.optim.Adamax, **self._kw)


class Nadam(OptimizerABC):
    """
    Wrapper around PyTorch's NAdam optimizer.
    """
    def __init__(self, maxiter, learning_rate=0.001, beta_1=0.9, beta_2=0.999, epsilon=1e-07, **kwargs) -> None:
        self._kw = dict(lr=learning_rate, betas=(beta_1, beta_2), eps=epsilon, **kwargs)
        super().__init__(maxiter, {}, {})

    def create_actual_optimizer(self, options, kwargs):
        return _torch_optimizer(torch.optim.NAdam, **self._kw)


class RMSprop(OptimizerABC):
    """
    Wrapper around PyTorch's RMSprop optimizer.
    """
    def __init__(self, maxiter, learning_rate=0.001, rho=0.9, momentum=0.0, epsilon=1e-07, centered=False, **kwargs) -> None:
        self._kw = dict(lr=learning_rate, alpha=rho, momentum=momentum, eps=epsilon, centered=centered, **kwargs)
        super().__init__(maxiter, {}, {})

    def create_actual_optimizer(self, options, kwargs):
        return _torch_optimizer(torch.optim.RMSprop, **self._kw)


class SGD(OptimizerABC):
    """
    Wrapper around PyTorch's SGD optimizer.
    """
    def __init__(self, maxiter, learning_rate=0.01, momentum=0.0, nesterov=False, **kwargs) -> None:
        self._kw = dict(lr=learning_rate, momentum=momentum, nesterov=nesterov, **kwargs)
        super().__init__(maxiter, {}, {})

    def create_actual_optimizer(self, options, kwargs):
        return _torch_optimizer(torch.optim.SGD, **self._kw)


class L_BFGS_B(OptimizerABC):
    """
    Wrapper around scipys L-BFGS-B optimizer.
    There is not L-BFGS-B optimizer available in TensorFlow.
    """
    # this is the type of optimizer Rainer used
    # alternatve would be optimizer.lbfgs_minimize from tensorflow-probability
    # this works similar but seemed to be slower

    # the problem with the scipy (and also the tensorflow-probability) implementation is that
    # they can only handle 1D tensors/arrays, therefore we must flatten our variables,
    # save shapes and lengths and reshape them again in objective
    # this is similar to https://gist.github.com/piyueh/712ec7d4540489aad2dcfb80f9a54993
    # right now this works fine
    def __init__(self, maxiter, gtol=1e-10, **kwargs) -> None:
        options = locals().copy()
        del options['self']
        del options['kwargs']
        del options['__class__']
        super().__init__(maxiter, options, kwargs)

        self.step = 0
        self.status = None # to access final output from outside

        self.shapes = []
        self.lengths = []
        self.dtypes = []

    def create_actual_optimizer(self, options, kwargs):
        """
        Implemented to allow to inherit from ABC. Is just a placeholder in this case since
        the scipy API does only provide a function not a real optimizer object.
        Used to adapt the options to fit the scipy API.
        """
        self.options = {**options, **kwargs}
        return None

    def minimize(self, objective, variables,varinfo,pbar):
        """
        Adapts the given variables in a way that minimizes the given objective.
        Returns the new state of the variables after the optimization.
        ABC overwritten since optimization works a bit different for the scipy optimizer.
        """
        self.objective = objective
        self.step = 0
        init_var = self.flatten_variables(variables)
        self.options['maxiter'] = self.maxiter
        start_time = pbar.postfix[-1]['time']
        self.mu = 1
        # optional box bounds: bounds_fn(variables) gives, per variable, None or (lower, upper)
        # arrays of the variable's shape (+-inf where unbounded)
        bounds = None
        bounds_fn = getattr(self, 'bounds_fn', None)
        if bounds_fn is not None:
            per_var = bounds_fn(variables)
            if any(b is not None for b in per_var):
                lo = [np.full(np.size(v), -np.inf) if b is None else np.asarray(b[0], np.float64).ravel() for v, b in zip(variables, per_var)]
                hi = [np.full(np.size(v), np.inf) if b is None else np.asarray(b[1], np.float64).ravel() for v, b in zip(variables, per_var)]
                bounds = optimize.Bounds(np.concatenate(lo), np.concatenate(hi))
                init_var = np.clip(init_var, bounds.lb, bounds.ub)
        result = optimize.minimize(fun=self.objective_wrapper_for_optimizer, x0=init_var, args=(varinfo,pbar,start_time), jac=True, method='L-BFGS-B', bounds=bounds, options=self.options)
        
        #self.write_output(self.maxiter, result.fun, True)
        
        self.status = result

        result_var = result.x
        variables = self.reshape_variables_np(result_var)
        return variables

    def flatten_variables(self, variables):
        """
        Flattens and concatenates a list of variables to one large vector. Needed since
        L-BFGS-B optimizer implementation can only handle vectors. Shapes and lengths
        of varibales are saved as attributes for later reconstruction.
        """
        flat_variables = []
        self.shapes = []
        self.lengths = []
        self.dtypes = []
        # at one point we were experimenting with complex tensors
        # but there was no optimizer available that can handle complex tensors/arrays
        # therefore we switched back to float32
        # so dtypes and casting are actually not needed anymore
        # but left active since they do no harm and may be useful in the future

        for variable in variables:
            shape = variable.shape
            self.shapes.append(shape)
            self.lengths.append(int(np.prod(shape)))
            self.dtypes.append(variable.dtype)
            flat_variables.append(variable.flatten())

        return np.concatenate(flat_variables)

    def reshape_variables_np(self, var):
        """
        Reconstructs/reshapes the current state of the variables from the current guess
        of the optimizer (var vector). Called for final reconstruction and therefore
        implemented with numpy.
        """
        variables = []
        idx_count = 0

        for i, (shape, length, dtype) in enumerate(zip(self.shapes, self.lengths, self.dtypes)):
            variable = var[idx_count : idx_count+length]
            variables.append(np.reshape(variable, shape).astype(dtype)) # dtypes probably not needed anymore (see above)
            idx_count += length

        return variables

    def reshape_variables_tf(self, var):
        """
        Reconstructs/reshapes the current state of the variables from the current guess
        of the optimizer (var vector). Called in each iteration of the optimization
        and therefore implemented with torch (name kept for compatibility).
        """
        variables = [None] * len(self.shapes)
        idx_count = 0

        for i, (shape, length, dtype) in enumerate(zip(self.shapes, self.lengths, self.dtypes)):
            variable = var[idx_count : idx_count+length]
            variables[i] = torch.reshape(variable, tuple(shape))
            idx_count += length

        return variables

    def objective_wrapper_for_optimizer(self, var,varinfo, pbar,start_time):
        """
        Wrapper around the actual objective. This is needed since the L-BFGS-B implementation is based
        on Fortran code that needs double precision (float64) whereas the torch
        model works with single precision (float32).
        """
        var = im.totensor(np.asarray(var, dtype=np.float32))
        loss, grad = self.objective_wrapper_for_gradient(var,varinfo,pbar,start_time)
        return [np.real(im.tonumpy(t)).astype(np.float64) for t in (loss, grad)]

    def objective_wrapper_for_gradient(self, var, varinfo,pbar,start_time=None):
        """
        Evaluates the objective in batches of rois and returns the total loss and the gradient
        with respect to the flattened variable vector. Per-roi ('Nfit') variables get the
        gradient of their own batch, shared variables the batch-size weighted sum.
        """
        
        loss = 0.0
        Np = len(self.shapes)
        Nfit = self.shapes[0][0]
        start = time.time()
        grad = [None]*Np
        batchsize = self.batch_size
        variables = self.reshape_variables_tf(var)
        ind = list(np.int32(np.linspace(0,Nfit,Nfit//batchsize+2)))
        var1 = [None]*Np
        for i in range(len(ind)-1):
            for k in range(Np):
                if varinfo[k]['type']=='Nfit':
                    if varinfo[k]['id']==0:
                        var1[k] = variables[k][ind[i]:ind[i+1]]
                    elif varinfo[k]['id']==1:
                        var1[k] = variables[k][:,ind[i]:ind[i+1]]
                else:
                    var1[k] = variables[k]
                    if i == 0:
                        grad[k] = 0.0
                # leaf copies, so gradients are taken with respect to this batch only
                var1[k] = var1[k].detach().clone().requires_grad_(True)

            loss1 = self.objective(var1,self.mu,ind[i:i+2])
            w1 = var1[0].shape[0]/Nfit
            loss = loss + loss1.detach()*w1   
            grad1 = torch.autograd.grad(loss1, var1, allow_unused=True)
            grad1 = [torch.zeros_like(v) if g is None else g for g, v in zip(grad1, var1)]

            for k in range(Np):
                if varinfo[k]['type']=='Nfit':
                    if grad[k] is None:
                        grad[k] = grad1[k]
                    else:
                        grad[k] = torch.cat((grad[k],grad1[k]),dim=varinfo[k]['id'])
                else:
                    grad[k] = grad[k]+grad1[k]*w1


        pbar.postfix[-1]['loss'] = float(loss)
        pbar.postfix[-1]['time'] = start_time +pbar._time()-pbar.start_t
        pbar.update(1)
        self.update_history(self.step+1, time.time()-start, float(loss))
        self.step += 1
        gradvec = torch.cat([torch.reshape(g,[-1]) for g in grad])
        
        self.mu*=self.rate
        self.mu = np.min([1e7,self.mu])
        return loss, gradvec
        
