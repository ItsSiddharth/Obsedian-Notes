![[Umar_Jamil_Attn.png]]
Credit: Umar Jamil Attention is all you need Tutorial
[Youtube Channel](https://www.youtube.com/@umarjamilai) [Video Link](https://www.youtube.com/watch?v=bCz4OMemCcA) 

A very precise description of how Multi-head Self-Attention works.

### What are the things this block should achieve?
1. Take the input embedding as input
2. Split the Q, K and V matrices into multiple heads
3. Calculate the attention score (`Q*K^T`)/sqrt(dimension_of_head)
4. Perform the Attention operation.
5. return the attention output and the attention scores

### Code
![[Self_attn_code.png]]