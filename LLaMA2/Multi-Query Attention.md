
1. A main bottleneck when it comes to GPUs is that it is really fast in terms of computation but it is super slow when it comes to reading and writing. 

```Eg: NVIDIA A100 can perform 19.5 TFLOPs while having a memory bandwidth of 2TB/s. This means the bottleneck is not how many operations we perform, but how much data transfer our operation need, and that depends on the size and quantity of tensors involved in our calculations. Computing the same operation on the same tensor **N** times may be faster than computing the same operation on N different tensors, even if they have the same size, this is because the GPU may need to move the tensors around.```

2.  So to solve this the goal should not be to optimize the number of operations we do, but also to minimize the memory access/transfers that we perform.
![[mha_with_kv_cache.png]]

So we need to use Multi-query attention with [[KV-Cache]]
![[mqa_with_kv.png]]
- Essentially we remove the head dimension from $K$ and $V$ and use heads only in $Q$. This means every head in Query interacts with the same Key and Value.
- But doing this reduces the number of parameters in the model and does slightly reduce the benchmark numbers of the model. But the performance gains outweigh the benchmark numbers while looking at this from an overall optimization point of view.

The approach used in the models by LLaMA creates copies of the heads of **Keys** and **Values** to match the number of heads of **Queries**. 
![[repeat_kv.png]]
