#### Absolute and Relative Positional Encoding
- **Absolute positional Encoding**: These are fixed vectors that are added to the embedding of a token to represent its absolute position in a sentence. It deals with **one token** at a time. 
- **Relative positional Encoding**: Here the we deal with 2 tokens at a time and it tells the attention mechanism the distance between the 2 words involved are. So given **two tokens** we create a vector representation for them.

- Simple rotational mechanics for a vector is defined as 
![[rotational_mechanics.png]]
So if we have a vector v0 and we want to know the way to move it by theta then this corresponding R matrix performs this operation to find the resultant vector.
#### Rotary Positional Embeddings (RoPE) in Transformers

Modern deep learning models use **Rotary Positional Embeddings (RoPE)** to encode relative position information into token embeddings.  
Instead of absolute positional embeddings, RoPE represents positions as **angles in a 2D space**.

#### **Mathematical Formulation:**

Each token embedding $x$ is represented as a complex number:

$x = x_r + i x_i​$

Then, it is **rotated** by a learned $\theta$:

$x′= e^{i\theta} x = (\cos\theta + i\sin\theta)(x_r + i x_i)$

Expanding:

$x′=xr​cosθ−xi​sinθ+i(xr​sinθ+xi​cosθ)$

which is equivalent to applying the **2D rotation matrix**:

$\begin{bmatrix} \cos\theta & -\sin\theta \\ \sin\theta & \cos\theta \end{bmatrix}$

on $(x_r, x_i)$.

- Now the embedding space is `n-dimensional`, i.e., the distance between 2 embeddings can be measured by an angle. For eg:- The original attention paper suggested an embedding layer of 512 dimensional embeddings.
![[Rotational_matrix_for_n-dim.png]]
This matrix is **sparse**(has too many 0's). To counter this we create a better way to represent this matrix so that we dont have to do a lot of computation since we know they are gonna be zero anyways.
- The computational efficient realization of rotary matrix looks like this 
![[efficient_rotary_matrix.png]]
Given a token with embedding vector x, and the position m of the token inside the sentence.
Nothing to learn for the network. We compute them once and then use it whenever required.

#### Code
![[RoPE_code.png]]

#### Long-term decay
- The authors calculated an `upper bound` for the inner product by varying the distance between 2 tokens and proved that it decays with the growth of the relative distance. This means the intensity of the relationship between the 2 tokens encoded with rotary positional embeddings will be numerically smaller as the distance between then grows.
- ![[RoPE_long_term_decay.png]]

**_Note_**: Rotary positional embeddings are only applied to the query and keys but not the values. The rotary embeddings are applied after the vector q and k have been multiplied by the W matrix in attention mechanism, while in normal transformers it is done before.