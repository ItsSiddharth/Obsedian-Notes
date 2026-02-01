#### Intro
- A graph represents the relations (_edges_) between a collection of entities (_nodes_).
![[Pasted image 20250529092755.png|300]] ![[Pasted image 20250529092819.png|300]]
![[Pasted image 20250529092832.png|300]]
- These Nodes and Edges are used to store information in the form of embeddings.
- So we can have Node, Edge and Global Embeddings.
![[Pasted image 20250529093451.png]]
- Two types of data that you might not think could be modeled as graphs are **images and text**.

`NOTE for below: In practice, this is not usually how text and images are encoded like below: these graph representations are redundant since all images and all text will have very regular structures. For instance, images have a banded structure in their adjacency matrix because all nodes (pixels) are connected in a grid. The adjacency matrix for text is just a diagonal line, because each word only connects to the prior word, and to the next one.`
##### Images as Graphs
We typically think of images as rectangular grids with image channels, representing them as arrays (e.g., 244x244x3 floats). Another way to think of images is as graphs with regular structure, where each pixel represents a node and is connected via an edge to adjacent pixels. Each non-border pixel has exactly 8 neighbours, and the information stored at each node is a 3-dimensional vector representing the RGB value of the pixel.

A way of visualizing the **"connectivity"** of a graph is through its _adjacency matrix_. We order the nodes, in this case each of 25 pixels in a simple 5x5 image of a smiley face, and fill a matrix of $n_{nodes} X n_{nodes}$ with an entry if two nodes share an edge. Note that each of these three representations below are different views of the same piece of data.
![[Pasted image 20250529094422.png|800]]
#### Text as Graphs
We can digitize text by associating indices to each character, word, or token, and representing text as a sequence of these indices. This creates a simple directed graph, where each character or index is a node and is connected via an edge to the node that follows it.
![[Pasted image 20250529094759.png|600]]

> In the real world, it will not be this uniform. Since every node can have a variable number of links and variable number of neighbours.

##### Examples of uneven Graphs which are more realistic:
**Molecules as graphs.** Molecules are the building blocks of matter, and are built of atoms and electrons in 3D space. All particles are interacting, but when a pair of atoms are stuck in a stable distance from each other, we say they share a covalent bond. Different pairs of atoms and bonds have different distances (e.g. single-bonds, double-bonds). It’s a very convenient and common abstraction to describe this 3D object as a graph, where nodes are atoms and edges are covalent bonds. 
![[Pasted image 20250529095508.png]]

**Social networks as graphs.** Social networks are tools to study patterns in collective behaviour of people, institutions and organizations. We can build a graph representing groups of people by modelling individuals as nodes, and their relationships as edges. Unlike image and text data, social networks do not have identical adjacency matrices.
###### Edges per node is called "Degree"

- There are three general types of prediction tasks on graphs
1. [[Graph Level Task]]
2. [[Node Level Task]]
3. [[Edge Level Task]]

#### Problems of using Adjacency matrices for GNNs
- Representing a graph’s connectivity is more complicated. Perhaps the most obvious choice would be to use an adjacency matrix, since this is easily tensorisable. However, this representation has a few drawbacks. Number of nodes in a graph can be on the order of millions, and the number of edges per node can be highly variable. Often, this leads to very sparse adjacency matrices, which are space-inefficient. Essentially a lot of zeros in the matrix which is not efficient. 
- Another problem is that there are many adjacency matrices that can encode the same connectivity, and there is no guarantee that these different matrices would produce the same result in a deep neural network (that is to say, they are not permutation invariant). This means there are multiple adjacency matrices which can describe the same set of relationships. 
![[Pasted image 20250529104240.png]]

#### Then how do we represent connections in a GNN?
One elegant and memory-efficient way of representing sparse matrices is as adjacency lists. These describe the connectivity of edge $e_k$ between nodes $n_i$ and $n_j$ as a tuple (i,j) in the k-th entry of an adjacency list. Since we expect the number of edges to be much lower than the number of entries for an adjacency matrix ($n^{2}_{nodes}$), we avoid computation and storage on the disconnected parts of the graph.
![[Pasted image 20250529104857.png]]

It should be noted that the figure uses scalar values per node/edge/global, but most practical tensor representations have vector graph attribute. Instead of a node tensor of size\[$n_{nodes}$] we will be dealing with node tensors of size \[$n_{nodes}\,,node_{dim}$]. Same for the other graph attributes.

**GNNs adopt a “graph-in, graph-out” architecture meaning that these model types accept a graph as input, with information loaded into its nodes, edges and global-context, and progressively transform these embeddings, without changing the connectivity of the input graph.**

