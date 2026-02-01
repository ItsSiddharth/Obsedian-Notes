Major challenges faced by these model is the **quadratic computation complexity** associated with processing images of "Varying Sizes".

**Windowed Attention**:
1. Makes sure the the computation cost scaled "Linearly" with number of patches
2. 4 Layers use Full self-attention, all remaining use windowed attention with max window size of **112x112**(corresponding to 8x8 patches). Regions smaller than 112x112 are processed without padding, preserving their original resolution. 

**2D RoPE**:
1. 2D RoPE for images to capture spacial relationships and 3D RoPE to handle video inputs. 
2. 14x14 image patches as basic unit.
3. For video data, 2 consecutive frames are grouped together, significantly reducing the number of tokens fed to the model. By adapting a variable frame rates, the model can better capture temporal dynamics of video content.

- All Images are resized to closest multiple of 28 (so the factor 28 is what kinda helps the model generalise across different resolutions)

 >The key idea is to align the ViT more closely with the design principles of LLMs.

Training this new ViT on steroids has several stages:
1. CLIP Pre-training
2. Vision-Language Alignment
3. End-to-end finetuning
4. To make sure we can handle varying dimensions we employ "Dynamic Sampling at native resolutions".

The Positional embedding method used in this paper is called **"[[MRoPE]]"**. But it is an improvement of the MRoPE from the Qwen-2-VL paper.
