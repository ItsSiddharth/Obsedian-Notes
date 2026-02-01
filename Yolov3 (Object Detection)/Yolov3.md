##### You only Look Once (YOLO)
- Yolo uses 75 convolution layers, with skip connections and upsampling layers. Pooling i snot used and a convolution with stride 2 is used to downsample the feature maps. This prevents loss of low-level features.
- Typically in object detection tasks, we use convolutions to learn features and then use a classifier regressor which makes a detection prediction. In Yolo the prediction is done by using a convolutional layer which uses 1x1 convolutions.
- Being a Fully Convolutional Network or FCN, YOLO is invariant to the size of the input image. However in practise we stick to one size.
- Since the output is a **feature map** as it is a product of a 1x1 convolution. 

#### Dimensions of Output Layer and How to Interpret it
- Depth-wise, we have **(Bx(5+C))** entries in the feature map. B represents the number of bounding boxes each cell can predict. Each of these B bounding boxes can specialise in detecting a certain kind of object. Each bounding box has 5 + C attributes.
- 5 + C attributes => centre coordinates, height, width, score to represent if object is present or not and C class confidences for each bounding box. Yolo v3 predicts 3 bounding boxes for every cell.

"**You expect each cell of the feature map to predict an object through one of it's bounding boxes if the centre of the object falls in the receptive field of that cell.**"
`This is how YOLO is trained, where only one bounding box is responsible for detecting any given object. First we must ascertain which of the cells this bounding box belongs to.`

The network downsamples the image by a factor called the "stride" of the network. So if the stride is 32 and the input image size is 416x416 will yield an output of size 13x13. So we divide the image into 13 x 13 cells.
![[basic_yolo.png]]

[[Anchor Boxes]] are used to represent the output layer.

#### Prediction across different scales

YOLO v3 makes prediction across 3 different scales. The detection layer is used to make detection at feature maps of 3 different sizes, having strides 32, 16, 8. For an input of size 416x416, we make detections on scale 13x13, 26x26, 52x52.

The network downsamples the input image until the first detection layer, where a detection is made using feature maps of a layer with stride 32.
 Further, layers are upsampled by a factor of 2 and concatenated with feature maps of a previous layers having identical feature map sizes. Another detection is now made at layer with stride 16. Upsampling and concatenation is repeated. Final detection is made at layer with stride 8.
At each scale, each cell predicts 3 bounding boxes using 3 anchors, making the total number of anchors used 9.
![[diff_scale_det.png]]
The authors report that this helps YOLO v3 get better at detecting small objects, a frequent complaint with the earlier versions of YOLO. Upsampling can help the network learn fine-grained features which are instrumental for detecting small objects.

#### Output Processing
For an image of size 416x416, YOLO predicts ((52x52) + (26x26) + (13x13))x3 = 10647 bounding boxes. Now we have to find a way to filter out the only the correct outputs.

1. Thresholding by object detection: We filter the boxes based on their objectness score.
2. Non-Maximum Suppression: NMS intends to solve the problem of multiple detections of the same image. 
