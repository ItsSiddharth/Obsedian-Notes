![[ViT-Block.png]]

- This block stacks a bunch of [[ViT Block]]'s together while having 1 [[ViT Block]] as an input block
- These blocks will keep passing the outputs to each other.
- We can choose to return a dictionary with
	1. Final Output
	2. Output of all ViT Blocks
	3. Attention Scores of each ViT Block
### Code
![[ViT-Encoder_code.png]]

