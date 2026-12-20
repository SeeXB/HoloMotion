"""Capture forward/backward kernels, keeping optimizer checks eager."""

import torch
from torch import nn


class Backward:
    """Replay a fixed-shape batch with live parameter and input tensors.

    Gradients get fresh storage during capture. PPO may detach that storage
    between calls, so restore all captured gradient references on replay.
    """

    def __init__(self, fn, *models):
        self.fn = fn
        self.models = models
        self.params = tuple(p for model in models for p in model.parameters())
        self.graph = None
        self.calls = 0

    def _backward(self, args):
        for p in self.params:
            p.grad = None
        loss, *stats = self.fn(*args)
        loss.backward()
        return tuple(x.detach() for x in (loss, *stats))

    def __call__(self, *inputs):
        if not inputs[0].is_cuda:
            return self._backward(inputs)
        if self.graph is None:
            if not self.calls:
                self.stream = torch.cuda.Stream(device=inputs[0].device)
            if self.calls < 2:
                self.calls += 1
                current = torch.cuda.current_stream()
                self.stream.wait_stream(current)
                with torch.cuda.stream(self.stream):
                    results = self._backward(inputs)
                current.wait_stream(self.stream)
                return results
            self.args = tuple(x.detach().clone() for x in inputs)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=self.stream):
                self.results = self._backward(self.args)
            self.grads = tuple(p.grad for p in self.params)
        for x, src in zip(self.args, inputs, strict=True):
            if x.shape != src.shape or x.dtype != src.dtype:
                raise ValueError("CUDA Graph input shape or dtype changed")
            x.copy_(src)
        self.graph.replay()
        for p, g in zip(self.params, self.grads, strict=True):
            p.grad = g
        return tuple(y.clone() for y in self.results)


def apply_grad(model, opt):
    norm = nn.utils.clip_grad_norm_(
        model.parameters(), 1.0, error_if_nonfinite=True
    )
    opt.step()
    return norm
