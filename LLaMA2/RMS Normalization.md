#### Small Summary on need for Normalization
- When we stack a bunch of layers in a NN. For ease of understanding lets take a bunch of Linear layers. Now we can think of inout to each neuron as output of previous linear.
- Now if the previous layer weights have changed drastically because of weight updation during gradient descent, the next layer will suddenly have a drastically different input coming in. So it will be forced to re-adjust its own weights drastically in turn at the next step of gradient descent.
- This is called **Internal Covariate Shift**. We need to avoid this.
- So we convert the output distribution of the layer to a standard normal distribution by applying layer normalization.
### RMS Norm
- Re-centering and re-scaling invariance is what leads to [[LayerNormalization]] being so successful. Re-centering allows the model to be insensitive to shift noises on both input and weight. Re-scaling keeps the output representation intact when inputs and weights are randomly scaled. Re-centering is the numerator and re-scaling is the denominator in LayerNorm.
- The paper of RMS Norm claims that the re-scaling is what truly causes Layernorm to work rather than re-centering. So how can we avoid this `mean` calculation and create a new way to just use the variance and scale the layer.
- RMS Norm simply focuses on re-scaling invariance and regularizes the summed inputs simply according to Root Mean Square (RMS)
![[RMSNorm.png]]
- This implies when the mean=0, RMSNorm = LayerNorm

#### Code
![[rmsnorm_code.png]]