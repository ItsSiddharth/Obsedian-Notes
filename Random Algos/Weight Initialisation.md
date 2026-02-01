**Objective of Weight Initialization**
At a high level, we want to:
- **Keep the scale of signals (activations and gradients) stable** as they propagate forward and backward through layers.
- Prevent gradients from **vanishing** (becoming too small) or **exploding** (becoming too large).
- Help the network **start training efficiently**.

**Where the Formulas Come From**
This is how a single neuron looks like  
$z=∑_{i=1} ^{n_{in}}​​w_i​x_i​+b$ 
where:
- $x_i$​ are the inputs from the previous layer.
- $w_i$​ are the weights connecting to these inputs.
- b is the bias.
- $n_{in}$​ is the number of input connections (or neurons in the previous layer).

To simplify the initial derivation, let's assume:

- **Zero Mean Inputs and Weights:** $E[x_i​]=0$ and $E[w_i​]=0$. This is a common assumption for simplification and often achieved in practice by normalization or using activation functions that are centered around zero.
- **Independent Inputs and Weights:** $x_i$​ and $w_j$​ are independent for all $i,j$. Also, $w_i$​ are independent of $w_j$​ for $i!=j$, and $x_i$​ are independent of $x_j$​ for $i!=j$.
- **Zero Bias:** b=0. While biases exist, they only shift the mean, not the variance, so we can ignore them for variance calculations.

Given these assumptions, the variance of z is:
$Var(z)=Var(∑_{i=1}^{n_{in}}​​w_i​x_i​)$
Using the property that for independent random variables A and B, $Var(A+B)=Var(A)+Var(B)$:
$Var(z)=∑_{i=1}^{n_{in}}​​Var(w_i​x_i​)$

Now, we use another variance property: for independent random variables A and B, $Var(AB)=E[A^2]E[B^2]−(E[A]E[B])^2$. Since we assumed $E[A]=0$ and $E[B]=0$, this simplifies to $Var(AB)=E[A^2]E[B^2]$. Also, for a zero-mean variable, $Var(A)=E[A^2]−(E[A])^2=E[A^2]$. So, $Var(AB)=Var(A)Var(B)$.

Applying this to $Var(w_i​x_i​)$:
$Var(w_i​x_i​)=Var(w_i​)Var(x_i​)$

Substituting this back into the sum:
$Var(z)=∑_{i=1}^{n_{in}}​​Var(w_i​)Var(x_i​)$

Assuming that all inputs xi​ come from the same distribution with variance Var(x) and all weights wi​ come from the same distribution with variance Var(w):
$Var(z)=∑_{i=1}^{n_{in}}​​Var(w)Var(x)$
$Var(z)=n_{in}​⋅Var(w)⋅Var(x)$

We want Var(output) ≈ Var(input). So that the signal neither explodes nor vanishes.

1. **Random Normal Initialisation**
- W ~ N(mean, std) -> Common choice: `mean = 0`, std = 0.01
##### Pros:
- Simple
##### Cons:
- Doesn’t account for the number of input/output units.
- Can lead to vanishing or exploding gradients in deep networks.


2. **Xavier Initialisation**
Designed for tanh/sigmoid activations. Keeps the variance of activations the same across layers.
For a layer with `n_in` inputs and `n_out` outputs:
**W ~ N(0, sqrt(2 / (n_in + n_out)))**
If you care about both forward and backward signal flow (like with sigmoid/tanh), then:
$Var(w)≈2/(n_{in}+n_{out})Var(w) ≈ 2 / (n_{in} + n_{out}) Var(w)≈2/(n_{i​n}+n_{o​ut})$

3. **He Initialization (Kaiming Initialization)**
Designed for ReLU, LeakyReLU and its variants. Keeps variance consistent for ReLU’s half-zeroed behavior. Specifically designed for ReLU activations. Since ReLU roughly halves the variance because the underlying assumption is half the neurons are negative and get clipped off. To maintain output variance equal to input variance, we need to multiply
$n_{in}​⋅Var(w)⋅Var(x)⋅0.5=Var(x)$ (assuming input variance is also halved after ReLU from previous layer)
This implies $0.5⋅n_{in}​⋅Var(w)=1$, or $Var(w)=​2/n_{in}​$
**W ~ N(0, sqrt(2 / n_in))**

```python
import numpy as np

def random_normal_init(n_in, n_out, mean=0.0, std=0.01):
    return np.random.normal(loc=mean, scale=std, size=(n_out, n_in))

def xavier_init(n_in, n_out):
    std = np.sqrt(2.0 / (n_in + n_out))
    return np.random.normal(0.0, std, size=(n_out, n_in))

def he_init(n_in, n_out):
    std = np.sqrt(2.0 / n_in)
    return np.random.normal(0.0, std, size=(n_out, n_in))

# Example layer dimensions
n_in, n_out = 3, 2

np.random.seed(42)  # for reproducibility

# Initializations
W_random = random_normal_init(n_in, n_out)
W_xavier = xavier_init(n_in, n_out)
W_he = he_init(n_in, n_out)

# Print results
print("Random Normal Init:\n", W_random)
print("\nXavier Init:\n", W_xavier)
print("\nHe Init:\n", W_he)
```