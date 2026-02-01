It might make sense to predict the width and height of the bounding box, but in practise, that leads to unstable gradients during training. Instead, most of the modern object detectors predict log-space transforms, or simply offsets to pre-defined default bounding boxes called anchors.

These transforms are then applied to the anchor boxes to obtain the prediction. Yolov3 has 3 anchor boxes and the bounding box responsible for the detection will be the one whose anchor has the highest IoU with the ground truth box.

How to make prediction after selecting the bounding box?
![[predictions_logic.png]]
_bx, by, bw, bh_ are the x,y center co-ordinates, width and height of our prediction. _tx, ty, tw, th_ is what the network outputs. _cx_ and _cy_ are the top-left co-ordinates of the grid. _pw_ and _ph_ are anchors dimensions for the box.

The sigmoid forces the predicted centre coordinates tx and ty to be between 0 and 1. This is done because YOLO is trained to predict coordinates relative to the top-left corner of the grid cell. Now this is normalised by the dimension of the grid which makes is lie between 0 and 1.

Anyways if this value goes beyond 1 or below 0 this indicates a different cell in the grid, and there is already another cell for that.

The model predicts **tw and th** as raw values, which can be **positive or negative**.
We use **exponential scaling (e^tw and e^th)** to avoid negative or zero values.
Then, the values are multiplied by **anchor box width (pw) and height (ph)**.

 Objectness score:  Represents the probability that an object is contained inside a bounding box. It should be nearly 1 for grid containing the centre of the object and the neighbouring grids. Whereas it will be almost 0 for the grids away form the object.

Class Confidences: Class confidences represent the probabilities of the detected object belonging to a particular class. Before v3 Yolo used a simple softmax, but now the authors have opted to use sigmoid instead. Since softmax assumes the classes are mutually exclusive. But if you have 2 classes like `woman` and `person` then this assumption does not hold true.
