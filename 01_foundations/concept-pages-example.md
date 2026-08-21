# Concept: Autograd Engine

**Intuition**

Every value you compute — `a * b`, then `+ c`, then multiplied by something else — is a node in a graph, and every arithmetic operation is an edge. An autograd engine's only job is to remember that graph as you build it (forward pass), then walk it backward applying the chain rule at each edge to figure out how much every input contributed to the final output (backward pass). You never write "the gradient formula" for your whole network by hand — you write the local derivative for *one* operation at a time (`+`, `*`, `tanh`, ...), and the engine chains them together automatically. This is the entire trick behind training every neural net, from a 2-neuron toy to a 70B-parameter model.

**Math**

For a node $out = f(x_1, ..., x_n)$, each parent $x_i$ accumulates gradient via the chain rule:

$$\frac{\partial L}{\partial x_i} = \frac{\partial L}{\partial out} \cdot \frac{\partial out}{\partial x_i}$$

For addition, $\frac{\partial out}{\partial x_i} = 1$ — gradient just passes through unchanged.
For multiplication $out = x_1 \cdot x_2$, $\frac{\partial out}{\partial x_1} = x_2$ — each input's gradient is scaled by the *other* input's value.

**Built on →**
- Derivatives & the Chain Rule
- Computational Graphs

**Used by →**
- Backpropagation
- Neurons, Layers, MLPs
- (transitively) everything in Tiers 2–7

**Code:** [`01_foundations/autograd.py`](../01_foundations/autograd.py) — the `Value` class

**Paper / source:** Karpathy's micrograd (the pedagogical ancestor of this whole wiki)

---

# Concept: Backpropagation

**Intuition**

Backpropagation isn't a separate algorithm bolted onto neural nets — it's just the autograd engine's backward pass, applied to the specific graph a neural network happens to form (layers of weighted sums and nonlinearities). The name refers to the *direction* gradients travel: forward, data flows from inputs to the loss; backward, the gradient of the loss flows from the output back toward every weight, telling each one "if you increase slightly, the loss goes up/down by this much." The `backward()` method in the autograd engine does exactly this, generically, for any graph — a neural net is just one particular shape of graph.

The one non-obvious piece is *why* you need a topological sort before propagating: a node's gradient isn't complete until every node that used it downstream has already contributed its share. Process nodes in the wrong order and you propagate a partial, wrong gradient.

**Math**

For the worked example in `autograd.py`:

$$e = a \cdot b, \quad d = e + c, \quad L = d \cdot f$$

Backprop computes, in reverse order:

$$\frac{\partial L}{\partial d} = f, \quad \frac{\partial L}{\partial f} = d$$
$$\frac{\partial L}{\partial e} = \frac{\partial L}{\partial d} \cdot \frac{\partial d}{\partial e} = f \cdot 1 = f, \qquad \frac{\partial L}{\partial c} = \frac{\partial L}{\partial d} \cdot 1 = f$$
$$\frac{\partial L}{\partial a} = \frac{\partial L}{\partial e} \cdot b = f \cdot b, \qquad \frac{\partial L}{\partial b} = \frac{\partial L}{\partial e} \cdot a = f \cdot a$$

Each step only ever needs a **local** derivative (of one op) and the gradient already accumulated one step downstream — that's the whole algorithm, applied recursively.

**Built on →**
- Autograd Engine
- Derivatives & the Chain Rule

**Used by →**
- Training Dynamics
- Optimizers (SGD → Adam)
- Every training loop in Tiers 2+

**Code:** [`01_foundations/autograd.py`](../01_foundations/autograd.py) — see `Value.backward()` and the `if __name__ == "__main__"` worked example, which you can run directly:

```bash
python3 01_foundations/autograd.py
```

**Paper / source:** Rumelhart, Hinton & Williams (1986), "Learning representations by back-propagating errors" — worth linking as a `Paper` object even though the modern framing (autograd on a graph) is cleaner than the original notation.
