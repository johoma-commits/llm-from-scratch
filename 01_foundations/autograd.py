"""
A minimal autograd engine — the Value class tracks a computational graph
as you do ordinary arithmetic, then walks it backward to compute gradients.

This IS backpropagation. There's no separate "backprop algorithm" bolted on;
backprop is just reverse-mode autodiff applied via the chain rule, one
local derivative at a time. Read Value.backward() closely — that's the
entire idea condensed into ~15 lines.
"""

import math


class Value:
    """Stores a scalar value and its gradient, and remembers how it was made."""

    def __init__(self, data, _children=(), _op=""):
        self.data = data
        self.grad = 0.0
        # internal bookkeeping for autograd graph construction
        self._backward = lambda: None  # how to propagate gradient to children
        self._prev = set(_children)
        self._op = _op  # the op that produced this node, for debugging/graphviz

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), "+")

        def _backward():
            # d(out)/d(self) = 1, d(out)/d(other) = 1  -> chain rule just passes grad through
            self.grad += 1.0 * out.grad
            other.grad += 1.0 * out.grad

        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), "*")

        def _backward():
            # d(out)/d(self) = other.data, d(out)/d(other) = self.data
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad

        out._backward = _backward
        return out

    def __pow__(self, other):
        assert isinstance(other, (int, float)), "only supporting int/float powers for now"
        out = Value(self.data**other, (self,), f"**{other}")

        def _backward():
            self.grad += (other * self.data ** (other - 1)) * out.grad

        out._backward = _backward
        return out

    def tanh(self):
        x = self.data
        t = (math.exp(2 * x) - 1) / (math.exp(2 * x) + 1)
        out = Value(t, (self,), "tanh")

        def _backward():
            # d(tanh)/dx = 1 - tanh(x)^2
            self.grad += (1 - t**2) * out.grad

        out._backward = _backward
        return out

    def relu(self):
        out = Value(0 if self.data < 0 else self.data, (self,), "ReLU")

        def _backward():
            self.grad += (out.data > 0) * out.grad

        out._backward = _backward
        return out

    def backward(self):
        # Topologically sort the graph so we process each node only after
        # every node that depends on it has already propagated its gradient.
        topo = []
        visited = set()

        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)

        build_topo(self)

        # seed the gradient at the output: d(out)/d(out) = 1
        self.grad = 1.0
        for node in reversed(topo):
            node._backward()

    # --- convenience operators (built from the primitives above) ---
    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + (-other)

    def __radd__(self, other):
        return self + other

    def __rmul__(self, other):
        return self * other

    def __truediv__(self, other):
        return self * other**-1

    def __repr__(self):
        return f"Value(data={self.data:.4f}, grad={self.grad:.4f})"


if __name__ == "__main__":
    # Worked example: a tiny expression, differentiated by hand-checkable math,
    # then verified by the engine. This mirrors the Backpropagation concept page.
    #
    #   a = 2.0, b = -3.0, c = 10.0
    #   e = a * b
    #   d = e + c
    #   f = -2.0
    #   L = d * f
    #
    # dL/da, dL/db, dL/dc, dL/dd, dL/de, dL/df computed automatically below.

    a = Value(2.0)
    b = Value(-3.0)
    c = Value(10.0)
    e = a * b
    d = e + c
    f = Value(-2.0)
    L = d * f

    L.backward()

    print(f"L.data = {L.data}")  # -8.0
    print(f"dL/da  = {a.grad}")  # 6.0   (= b.data * f.data)
    print(f"dL/db  = {b.grad}")  # -4.0  (= a.data * f.data)
    print(f"dL/dc  = {c.grad}")  # -2.0  (= f.data)
    print(f"dL/dd  = {d.grad}")  # -2.0  (= f.data)
    print(f"dL/de  = {e.grad}")  # -2.0  (= f.data, since d = e + c)
    print(f"dL/df  = {f.grad}")  # 4.0   (= d.data)
