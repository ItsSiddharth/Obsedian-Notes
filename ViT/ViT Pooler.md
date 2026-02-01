### This is a NN that pools the representations
- We "pool" the model by simply taking the hidden state corresponding to the first token.
- The ViT Pooler **extracts the representation of the first token** (at index `0`) from the input `hidden_states`.
- In **Transformer-based models**, the first token often corresponds to a **CLS (classification) token**. In ViT, this token is typically used to summarize global information from the entire input image.
- This approach is inspired by **BERT-style** models, where the first token is used for downstream classification tasks.
- This hidden_state then goes through a `Linear` Layer for refined feature representation.
- This is followed up with a `tanh` activation function.

### Code
![[ViT-Pooler_code.png]]