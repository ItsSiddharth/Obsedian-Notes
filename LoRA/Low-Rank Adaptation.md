![[LoRA-basic.png]]

- Here we only back propagate through the broken down matrix and not the original matrix.
- Less parameters to train and store.
- Faster backpropagation.
- Pre-trained models have a low "intrinsic dimension" and can still learn efficiently despite a random projection to a smaller subspace.
- Matrix decomposition is a simple Singular Value Decomposition ([[SVD]]).

### Fundamental building blocks for LoRA
- Setting rank, alpha and other hyper parameters.
- Deciding how to split the certain weight into higher dimensions.
- For Linear layers it is much more straight forward than `conv` or `attn` layers.
- Using `torch.nn.utils.parametrize` to change the computation logic of the certain layer where lora is applied.
- This modified class of layer should have a bool `enable` which can be set to `True` or `False` that can dictate the use of LoRA weights or go back to original model.
- This modified class should have parameters with the string `lora` in the name. We can use this to freeze all the other parameters in the model that don't have `lora` in the name.
- Freeze all params in the model without `lora` in the name.
 ![[freezing_non_lora.png]]
 - Train the model like how you would normally with the non-lora params frozen.
 - Use `enable` parameter to control whether to use the `lora` weights for inference or normal weights.


#### Different type of LoRA
1. [[Lora for Linear Layers]]
2. [[Lora for Convolution Layers]]
3. [[Lora for Attention Layers]]