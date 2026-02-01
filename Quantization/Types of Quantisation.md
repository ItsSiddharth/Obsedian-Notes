![[Pasted image 20250427105446.png]]

##### Formula for Asymmetric Quantization
![[Pasted image 20250427105822.png]]
##### Formula for Symmetric Quantization
![[Pasted image 20250427105905.png]]


#### How this works in a Neural Net
- Lets take a simple example of a linear layer. 
- Y = W(X) + B
- W is 8-bit quantised, X is 8-bit quantised, B is 32-bit quantised because X and W are being multiplied and it is not necessary that the result of the multiplication is also 8-bit. 
- Once we get the output we can observe it over a few iterations to find out what the highest and lowest numbers are and then de-quantise the output Y so that we can bring it back to the original float form.

#### How to choose $\alpha$ and $\beta$ ?
![[Pasted image 20250427112112.png]]
![[Pasted image 20250427113626.png]]
- Lets see how it works in convolution:
![[Pasted image 20250427113713.png]]
If we try to have a single range for all the channels then there will be a lot of wasted range since its not necessary that all channels have the same alpha and beta.
So in cases like that it is much easier to have separate ranges for each channel.