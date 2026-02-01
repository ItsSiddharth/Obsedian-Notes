#### What is an autoencoder?
![[Autoencoder.png]]
This is essentially a compression model, with the bottleneck layers being a compressed feature representation of the input data representation.

- The problem with vanilla autoencoder is it just learn a mapping between any input image and its compressed representation. It doesn't learn any semantic meaning, e.g, if we give a cat and a zebra as input it just learns a mapping without any semantic meaning and their compressed feature vectors might end up very similar/nearby.

**A VaE learns a "latent space" representation which can then be used as tool that shows how similar or far away are the inputs. Hence it is compression with semantic knowledge**

#### How to use the latent vector
- If we sample data from a latent vector then we can see that we can use this data to generate new data that is semantically similar to the latent vector. (Think from stable diffusion point of view)
- This can also be used very effectively for retrieving information from datasets.

### Math behind VaE
[[Expected Value of Random Number]] Chain rule of Probability & [[Bayes' Theorem]]
![[VaE/Assets/VaE_math.png]]

##### [[Kullback-Leibler Divergence]]
- Popularly known as KL-Divergence
- This is used to measure distance between 2 probability distributions

![[VaE_math 1.png]]
![[VAE_Analogy.png]]
- So if we somehow maximise the **ELBO** term then we can Maximise the log probability.
![[VaE_math_1.png]]

- When we want to **maximize** something we essentially take the gradient and adjust the weights of the model so they move **along the gradient** direction.
- When we want to **minimize** something, we take the gradient and adjust the weights of the model so they move **against the gradient** direction.
![[Reparameterization_trick.png]]

##### Loss function for VaE
![[VaE_loss.png]]
![[VaE_Loss_Derivation.png]]