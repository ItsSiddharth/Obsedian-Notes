![[ViT/Assets/ViT-Model.png]]

### Things to implement in this block
- This module encompasses all the building blocks we have made till now.
- It takes a pre-processed image and creates the [[Patch Embeddings]]
- It then combines this with [[Positional Embeddings, Class Token + Patch Embeddings]] 
- Passes this to the sequence of [[ViT Encoder]] 
- Applies [[ViT Pooler]] to this and returns the **Pooled outputs**

### Code
![[ViT-Model_code.png]]