
Authors took inspiration from NLP, where the next token prediction task is used for downstream tasks via prompt engineering. The *promptable segmentation task*, then is to return a *valid* segmentation mask given any prompt. The requirements of a "valid" mask simply means that even when a prompt is ambiguous and could refer to multiple objects, the output should be a reasonable mask for at least one of those objects.

#### Model Architecture
![[SAM_arch.png]]

- Image Encoder: MAE(masked autoencoder) pre-trained ViT, minimally adapted to process high resolution inputs. The image encoder runs once per image and can be applied prior to prompting the model.
![[MAE_arch.png]]
- This allows you to preserve the original dimensionality of the image without having to save all the parts of the data.
- Prompt Encoder: We have 2 sets of prompts: *sparse*(points, boxes, text) and *dense*(masks). We represent points and boxes by positional encodings summed with learned embeddings for each prompt type and free-form text with an off-the-shelf text encoder from CLiP. Dense prompts(i.e., masks) are embedded using convolutions and summed element-wise with the image embedding.
1. Sparse prompts are mapped to 256-dim vector. A point is represented as the sum of 2 positional encoding of the points location and one of the two learned embeddings that indicate if the point is either in foreground or background.
2. A box is represented by an embedding pair:
		1. The positional encoding of its top-left corner summed with a learned embedding representing "top-left corner"
		2. The same structure but using a learned embedding indicating "bottom-right corner"
3. To represent free-form text we use the text encoder from CLiP.

#### Mask Decoder
Mask is referred to as Dense prompt in the SAM model.
- They have a spatial correspondence with the image. We input masks at a 4x lower-res than the input image, then downscale an additional 4x using 2 2x2, stride-2 conv with output channels 4 and 16. A final 1x1 convolution maps the channel dimension to 256. Each layer is separated by GELU activations and layer normalization.
- The mask and the image embeddings are added element-wise.
- If there is no mask prompt, a learned embedding representing "no mask" is added to each image embedding location. 

#### Positional Encodings
