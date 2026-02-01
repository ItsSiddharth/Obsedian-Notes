- The core idea of stable diffusion is to learn a data distribution and be able to sample from the distribution to create something that is not present in the distribution.
- Why do we need to learn a distribution? 
`Say we have to create a know the Age distribution of a group of people and we know the height distribution of the same group. A(40, 30^2) and H(120, 100^2). Now if we take out 2 randomly sampled points from the distribution, we might end up with someone of age 3 and height 100. This is kinda impossible in real life. So what we really need is a joint probaility distribution of age and height and many other factors. In diffusion models the image pixels act as entries to the joint probability distribution and allows us to learn these distributions.
`
- Since we going to learn a distribution, we can marginalize it and be able to set boundary conditions etc.

![[Diffusion_basics1.png]]
![[Diffusion_basics2.png]]
The forward process of adding noise is a simple [[Markov Chain]]
So the reverse process is $p_\theta(X_{t-1}|X_{t}):=\mathcal{N}(X_{t-1};\mu_\theta(X_t, t), Σ_\theta(X_t, t))$ 

The mean $\mu_\theta(X_t, t)$ and variance $Σ_\theta(X_t, t)$ are what we are trying to learn by using a neural network

The [[Variational Autoencoder]] will learn the parameters of the latent space $p_\theta(X_0)$ 
We use the **Evidence Lower Bound** (ELBO) to train this model.
![[training_sd.png]]
- Here at given timestep t and the noisy image we find how much noise $epsilon$ was added at that timestep. This is the ELBO. We do gradient descent on this to maximise ELBO.
![[sampling_basics.png]]

- The job of predicting this noise is given to a U-net. So this net takes in an image, and timestep and returns how much noise is there in the image. Now we can give a prompt/ conditioning signal as well as an input. This gives the model more information to remove noise. When we train the model, we can use a probability to choose whether or not to give the prompt. This means the model will learn to work both with and without the prompt.
- This concept of choosing to give the prompt at times and not choosing to give the prompt at times is called **classifier-free guidance**. 

So, $output = w*(output_{conditioned}-output_{unconditioned})+output_{unconditioned}$
where w is a weight that indicates how much we want the model to pay attention to the conditioning signal(prompt).

#### Latent Diffusion Model
- Stable Diffusion is a latent diffusion model, in which we dont learn the distribution p(x) of our dataset of images, but rather, the distribution of a latent representation of our data by using a Variational Autoencoder.
- This allows us to reduce the computation we need to perform the steps needed to generate a sample, because each data will not be represented by a 512x512 image, but its latent representation, which is 64 x 64.

#### How Text-to-Image works
![[pipeline_sd_t2i.png]]
- We take a sample of random noise and pass it to a VaE which returns a compressed vector representation.
- We take the text guidance/ prompt and pass that to a text encoder like CLiP and retrieve the vector representation.
- Now the vector representations of the image and prompt are passed to the U-net along with the time embeddings.
- The U-net returns a vector representation which indicates how much noise is to be removed. 
- The scheduler removes the noise and passes it back to the U-net with a new timestep.
- This process is repeated for multiple timesteps.
- Now we take the final output of the U-net. This latent vector is passed to a decoder and then we get the final output image.

#### How Image-to-Image works
![[pipeline_sd_i2i.png]]
- We take an input image which will act like a starting point instead of random noise.
- We add some noise to the latent representation.
- The more noise we add, the more freedom the U-net has to make changes to the image.
- Now when we send this noisy image along with the text guidance.
- The model will remove noise in a certain way where we can make slight modifications to the image.


### How In-Painting works
![[pipeline_sd_inpaint.png]]
- When the model returns an output representation of the noisy input image, we replace every other part of the image with the actual input image other than the part that needs to be edited.
- This in a way fools the model into thinking that it came up with the image on its own.