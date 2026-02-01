##### A very Simple GNN
`NOTE: We donot update the connectivity of the graph in this example`
This GNN uses a separate multilayer perceptron (MLP) (or your favourite differentiable model) on each component of a graph; we call this a GNN layer. For each node vector, we apply the MLP and get back a learned node-vector. We do the same for each edge, learning a per-edge embedding, and also for the global-context vector, learning a single embedding for the entire graph.
![[Pasted image 20250529110427.png|600]]
As is common with neural networks modules or layers, we can stack these GNN layers together.
##### GNN Predictions by Pooling Information
Lets consider the case of binary classification, but this framework can easily be extended to the multi-class or regression case. If the task is to make binary predictions on nodes, and the graph already contains node information, the approach is straightforward — for each node embedding, apply a linear classifier.
![[Pasted image 20250529111344.png|600]]
However, it is not always so simple. For instance, you might have information in the graph stored in edges, but no information in nodes, but still need to make predictions on nodes. We need a way to collect information from edges and give them to nodes for prediction. We can do this by _pooling_. Pooling proceeds in two steps:
1. For each item to be pooled, _gather_ each of their embeddings and concatenate them into a matrix.
2. The gathered embeddings are then _aggregated_, usually via a sum operation.
![[Pasted image 20250529112334.png|300]]

So we end up with roughly 4 cases:
1. If we only have edge-level features, and are trying to predict binary node information, we can use pooling to route (or pass) information to where it needs to go.![[Pasted image 20250529113024.png|400]]
2. If we only have node-level features, and are trying to predict binary edge-level information![[Pasted image 20250529113054.png|400]]
3. If we only have node-level features, and need to predict a binary global property, we need to gather all available node information together and aggregate them. This is similar to _Global Average Pooling_ layers in CNNs. The same can be done for edges.![[Pasted image 20250529113225.png|400]]
4. The classification model $c$ can easily be replaced with any differentiable model, or adapted to multi-class classification using a generalized linear model.![[Pasted image 20250529113358.png|500]]

```Important Note
Note that in this simplest GNN formulation, we’re not using the connectivity of the graph at all inside the GNN layer. Each node is processed independently, as is each edge, as well as the global context. We only use connectivity when pooling information for prediction.
```


##### Passing Messages between Graphs
We could make more sophisticated predictions by using pooling within the GNN layer, in order to make our learned embeddings aware of graph connectivity. We can do this using **message passing**, where neighbouring nodes or edges exchange information and influence each other’s updated embeddings.