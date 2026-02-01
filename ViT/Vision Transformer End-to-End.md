![[ViT/Assets/ViT-Model.png]]
### Building blocks
1. [[LayerNormalization]]
2. [[Patch Embeddings]]
3. [[Positional Embeddings, Class Token + Patch Embeddings]]
4. [[ViTSelfAttention]]
5. [[ViT Block]]
6. [[ViT Encoder]]
7. [[ViT Pooler]]
8. [[ViT Model]]
9. [[ViT for Image Classification]]
10. [[DataLoader & ViT Image Preprocessing]]
11. [[Training Code]]

*Note*: This is a snapshot of what the config file looks like
![[config_file.png]]
- Once you put all the blocks together we have an all thats left is to run `train.py`.
- The configuration of the training-run can be changed using the `config_json.py` file.
**Important**: The [[DataLoader & ViT Image Preprocessing]] uses a very small set of images. 200 for train and 100 for test. This is to just verify whether the end-to-end pipeline runs properly. This should be changed back to the entire dataset or at least to a better chunk.

The training looks something like this
![[Training_example.png]]

![PyThOn LoGo](https://www.python.org/static/community_logos/python-logo-master-v3-TM.png "Python logo")
