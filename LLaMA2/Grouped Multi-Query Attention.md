- This is the method used in LLaMA
![[grouped_multiquery_attn.png]]

- In [[Multi-Query Attention]] we have multiple heads for Query and single heads for Keys and Values.
- In Grouped Multi-Query attention we group the different heads in Query and then each group there is a different head of Key and Query connected to it.

![[grouped-mq-attn-code.png]]