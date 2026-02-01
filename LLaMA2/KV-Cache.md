- The model runs in an auto-regressive style where it predicts one token at a time. This token is then appended to the input sequence to form the new input sequence and given to the model. Now we repeat this process until the \[EOS] token is given out by the model.
- Since a large chunk of the input that goes into the model is something the model already knows, since the model gave out that certain output which got appended to the input and became the new input.
- The main goal of **KV-caching** is to see if there is a way to perform less computation on a token that it has already seen **during inference**

![[KV-cache_exp.png]]

#### How is KV-Cache done?
1. Normally while performing $Q*K^T$ we keep appending the new token to Q and K and V at every time step after every new prediction. 
2. Now here there is a lot of redundant calculations that happen. Anyways we are interested only in the last attention score since only that is going into the MLP for predicting the new token.
3. To prevent this in KV-cache we just append the tokens into $K$ and $V$ and not Q at every timestep. This in turn returns a single attention score rather than a stack of obsolete scores where anyway we will use only the last score.
![[example_kv_cache.png]]

![[kv_cache_code1.png]]
![[kv_cache_code2.png]]