#### Strategy for next token prediction
1. Greedy
2. Beam Search
3. Temperature
4. Random Sampling
5. Top K
6. Top P

#### What are logits ?
![[logits_theory.png]]

### Greedy
- Just choose the token with the highest probability and append the token to the model and give it back to the model for predicting the next token.
- But if the first token happens to be the wrong one, the its very likely that the next one will be wrong as well.
- Easy to implement.
- Performs poorly in practise.

### Beam Search
Say we use Beam search with k=2.
- We use top 2 tokens with highest probability score. 
![[beam_search.png]]
- Here we can see that since we check the outputs for both the highest and second highest token. The cumulative probability will be much higher for one than the other.
- Now we keep the the "confidence" path alive and kill the "pizza" path.
- Now we take the top 2 under the confidence path and continue with that.
- The inference time is higher than greedy search but it preforms much better than


#### Temperature
- The idea is to scale the logits before applying the softmax.
- A low temperature makes the model more confident, since the gap between low and high probabilities increases.
- A high temperature makes the model less confident, since the gap between the low and high probabilities reduces.

#### Random Sampling
- We sample from a random distribution that is output from the softmax.
- Lets say the output of softmax is **\[0.1206, 0.731, 0.8063]** 
- The first token will be chosen with a probability of 12.06%, the second with a probability of 7.31% and the last one with a probability of 80.63%
- Ofc course this means there is a small chance that we select a token that is just way off.

#### Top K
- With TopK we sort the probabilities first and take the top-k entires in it. 
- Now we random sample from the new top-k entries with its probabilities can chances of selection.
- If the distribution is very skewed we might still end up selecting some bad token in the top-k

#### Top P
- With top P, we keep only the tokens with highest probability, such that their cumulative probability is greater than or equal to the parameter P. This way we get more tokens from the distributions that are more "flat" and less tokens for distributions with a very few prominent modes.
#### LLaMA official paper uses Top P
