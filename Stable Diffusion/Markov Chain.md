A **Markov chain** is a mathematical system that undergoes transitions from one state to another within a finite or countable number of possible states. The key property of a Markov chain is the **Markov property**, which states that the future state depends only on the present state and not on the sequence of states that preceded it

### **Markov Chain in Diffusion Models (Mathematical Form)**

In a diffusion model, the forward process can be expressed as:

$q(xt∣x_{t−1})=\mathcal{N}(x_t; \sqrt{1 - \beta_t} x_{t-1}, \beta_t I)q(xt​∣x_{t−1}​)$
where:
- $x_t$​ is the data at time step $t$.
- $x_{t-1}$ is the data at the previous time step.
- $\beta_t$ is the noise variance added at each step.
- The transition follows a **Gaussian distribution**, ensuring the process is Markovian.

The reverse process, which the model learns, follows:

$pθ(x_{t−1}∣x_t)=N(x_{t-1}​;μθ​(x_t​,t),Σθ​(x_t​,t))$

where $\mu_\theta$​ and $Σ_\theta$​ are learned parameters.