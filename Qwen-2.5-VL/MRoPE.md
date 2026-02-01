MRoPE(MultiModal Rotary Positional Embedding) was introduces in Qwen-2-VL. Lets explore this. The RoPE in Qwen-2.5-VL is an extension and improvement of MRoPE.

Snippets from QWEN-2-VL paper

> This is achieved by deconstructing the original rotary embedding into three components: **temporal, height, and width**. For text inputs, these components utilize **identical position IDs**, making M-RoPE functionally equivalent to 1D-RoPE 

> When processing images, the temporalIDs of each visual token remain constant, while distinct IDs are assigned to the height and width components based on the token’s position in the image. For videos, which are treated as sequences of frames, the temporal ID increments for each frame, while the height and width components follow the same ID assignment pattern as images. In scenarios where the model’s input encompasses multiple modalities, position numbering for each modality is initialized by incrementing the maximum position ID of the preceding modality by one.

![[MRoPE.png]]

Docstring from huggingface code:
```markdown
Calculate the 3D rope index based on image and video's temporal, height and width in LLM.

Explanation:
Each embedding sequence contains vision embedding and text embedding or just contains text embedding.

For pure text embedding sequence, the rotary position embedding has no difference with modern LLMs.
Examples:
	input_ids: [T T T T T], here T is for text.
	temporal position_ids: [0, 1, 2, 3, 4]
	height position_ids: [0, 1, 2, 3, 4]
	width position_ids: [0, 1, 2, 3, 4]

For vision and text embedding sequence, we calculate 3D rotary position embedding for vision part and 1D rotary position embedding for text part.
Examples:
Temporal (Time): 3 patches, representing different segments of the video in time.
	- Height: 2 patches, dividing each frame vertically.
	- Width: 2 patches, dividing each frame horizontally.
	We also have some important parameters:
	- fps (Frames Per Second): The video's frame rate, set to 1. This means one frame is processed each second.
	- tokens_per_second: This is a crucial parameter. It dictates how many "time-steps" or "temporal tokens" are conceptually packed into a one-second interval of the video. In this case, we have 25 tokens per second. So each second of the video will be represented with 25 separate time points. It essentially defines the temporal granularity.
	- temporal_patch_size: The number of frames that compose one temporal patch. Here, it's 2 frames.
    - interval: The step size for the temporal position IDs, calculated as tokens_per_second * temporal_patch_size / fps. In this case, 25 * 2 / 1 = 50. This means that each temporal patch will be have a difference of 50 in the temporal position IDs.
    - input_ids: [V V V V V V V V V V V V T T T T T], here V is for vision.
	- vision temporal position_ids: [0, 0, 0, 0, 50, 50, 50, 50, 100, 100, 100, 100]
	- vision height position_ids: [0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1]
	- vision width position_ids: [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1]
	- text temporal position_ids: [101, 102, 103, 104, 105]
	- text height position_ids: [101, 102, 103, 104, 105]
	- text width position_ids: [101, 102, 103, 104, 105]
Here we calculate the text start position_ids as the max vision position_ids plus 1.
```

