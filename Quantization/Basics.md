- LLaMA 2 smallest model is 7B params.
- If every param is 32-bit then we need $(7*10^9*32)/(8*10^9)$ = 28GB to store the parameter on disk.
- Performing 3x6 is much easier than performing 1.21x2.897
- Quantization aims to perform just this by converting floating point numbers to integers. This way the model can be compressed to smaller memory.
- This can also speed up computation, consume lesser energy and lesser memory consumption.

[[Data Representation in the CPU or GPU]]

The whole idea is to convert floating point numbers to integers so that we can perform operations faster and at the same time save memory as well.

![[Pasted image 20250427105310.png]]As you can see the numbers are not exactly reconstructed to be the same as before. This is referred to as the error in quantisation.