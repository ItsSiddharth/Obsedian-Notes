 - Essentially for all practical purposes this **block** needs to convert an input from
- (B, C, H, W) --> (B, Embedding_Dim, H, W) --> (B, H×W, Embedding_Dim)

![[Patch_emb.png]]

- An image in read in Pytorch as (B, C, H, W)
- First we apply a **2D Convolution** to convert the channel length to Embedding_Dim
- (B, C, H, W) --> (B, Embedding_Dim, h, w)
- A transformer need something that looks like tokens

So if we collapse the height and width channels together then we can create a set of tokens.

This can be achieved by performing a 
- **.flatten** and then we can just **.transpose** the 2nd and 3rd Dimension.
- (B, Embedding_Dim, h, w) --> (B, Embedding_Dim, hxw) --> (B, h×w, Embedding_Dim)
### Code
![[Patch_embb_code.png]]
