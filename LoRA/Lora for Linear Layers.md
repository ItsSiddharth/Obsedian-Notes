- Using a simple network for MNIST classification.
![[Linear_Network_Model.png]]
- While testing lets say Classification results of the category '4' needs to be improved for the same network.
- Declaring LoRA replacement layer for all Linear Layers.
![[LoRAParametrization.png]]
- `torch.nn.utils.parametrize` is used to to replace the weight propagation of the default `Linear` layer
- Defining function to enable/disable lora.
![[enable_diable_lora.png]]
- Parameters introduced by LoRA in the Linear layer
![[Params_LoRA.png]]
- Freezing non-LoRA layers for finetuning
![[Freeze_non_LoRA.png]]
- Train the model with the normal functions
![[Impact_of_LoRA.png]]