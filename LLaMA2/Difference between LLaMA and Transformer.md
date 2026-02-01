![[Diff_llama_and_transformer.png]]

- Encoder only model.
- No positional Encoding, instead Rotary Positional Encoding in Q&K.
- Introducing grouped Multi-Query Attention.
- Using SwiGLU instead of ReLU.
- RMS norm in place of Simple [[LayerNormalization]]