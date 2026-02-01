- The `cls_token` is a learnable embedding used to gather global information from an image.
- In a ViT, an image is split into **fixed-size patches**, each of which is linearly embedded into a vector representation.
- These patch embeddings are fed into a Transformer model, which processes them via self-attention.
- However, Transformers do not inherently produce a single output for classification.
- To address this, a special **classification token (`cls_token`)** is prepended to the sequence of patch embeddings. This token interacts with other tokens through self-attention and gathers global information about the image.
- At the final layer, the output corresponding to the `cls_token` is passed to an MLP head for classification.
- The initialization as `torch.zeros` is just a starting point; it gets updated during training.

![[ViTEmbedding.png]]

So we use the class we just build [[Patch Embeddings]] to create a final ViT input embedding by attaching this `cls_token` to it.

- Positional Embedding is a simple 0 initialised tensor (`torch.zeros`) of dimension (1, patches+1, hidden_emb_dims)
*Note* : patches + 1 is so that we take care of the cls token as well. Since it needs a positional embedding of its own
### Code
![[Pos_embb_clas_token_code.png]]
