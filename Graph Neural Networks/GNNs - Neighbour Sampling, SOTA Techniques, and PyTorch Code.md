
## 🌟 Overview

This note summarizes our conversation on GNN architectures, focusing on:
- Why permutation invariance matters
- How to implement GNNs from scratch in PyTorch (no fancy libraries)
- Different neighbor sampling strategies
- State-of-the-art (SOTA) approaches and what makes them effective

---
## 🧩 Why GNNs Want Permutation Invariance

- Graphs have no canonical node order.
- A GNN must give the **same output** even if you reorder node indices.
- This is achieved by:
- **Permutation invariant functions** (e.g., sum, mean, max)
- Aggregating over neighbors, not fixed positions

Example:

```python

h_i' = σ(W_self * h_i + aggregate_j∈N(i)(W_neigh * h_j))

```

Where `aggregate` is invariant to neighbor ordering (sum, mean, max, attention).
---
## 🔨 GNN from Scratch (PyTorch Only)

### Step 1: Convert Images to Graphs
```python

import torch

  

def image_to_graph(image, patch_size=16):

C, H, W = image.shape

num_patches_h = H // patch_size

num_patches_w = W // patch_size

num_nodes = num_patches_h * num_patches_w

  

patches = image.unfold(1, patch_size, patch_size).unfold(2, patch_size, patch_size)

patches = patches.permute(1, 2, 0, 3, 4).reshape(-1, C, patch_size, patch_size)

node_features = patches.view(num_nodes, -1)

  

adj = torch.zeros(num_nodes, num_nodes)

for i in range(num_patches_h):

for j in range(num_patches_w):

idx = i * num_patches_w + j

neighbors = []

if i > 0: neighbors.append((i-1) * num_patches_w + j)

if i < num_patches_h - 1: neighbors.append((i+1) * num_patches_w + j)

if j > 0: neighbors.append(i * num_patches_w + (j-1))

if j < num_patches_w - 1: neighbors.append(i * num_patches_w + (j+1))

for n_idx in neighbors:

adj[idx, n_idx] = 1

return node_features, adj

```

### Step 2: Define Simple 2-Layer GNN + Classifier

```python

import torch.nn as nn

import torch.nn.functional as F

  

class SimpleGNNLayer(nn.Module):

def __init__(self, in_dim, out_dim):

super().__init__()

self.linear = nn.Linear(in_dim, out_dim)

  

def forward(self, node_features, adj):

adj_hat = adj + torch.eye(adj.size(0))

deg = adj_hat.sum(dim=1, keepdim=True)

adj_hat = adj_hat / deg.clamp(min=1)

agg_feats = adj_hat @ node_features

out = self.linear(agg_feats)

return F.relu(out)

  

class GNNBinaryClassifier(nn.Module):

def __init__(self, in_dim, hidden_dim):

super().__init__()

self.gnn1 = SimpleGNNLayer(in_dim, hidden_dim)

self.gnn2 = SimpleGNNLayer(hidden_dim, hidden_dim)

self.classifier = nn.Sequential(

nn.Linear(hidden_dim, hidden_dim),

nn.ReLU(),

nn.Linear(hidden_dim, 1)

)

  

def forward(self, node_features, adj):

h = self.gnn1(node_features, adj)

h = self.gnn2(h, adj)

graph_embedding = h.mean(dim=0)

out = self.classifier(graph_embedding)

return out.squeeze()

```

---
## ⚡ Alternate Neighbour Strategies
### 1️⃣ Sparse Edge List

```python

class SimpleGNNLayerSparse(nn.Module):

def __init__(self, in_dim, out_dim):

super().__init__()

self.linear = nn.Linear(in_dim, out_dim)

  

def forward(self, node_features, edge_index):

num_nodes = node_features.size(0)

agg_feats = torch.zeros_like(node_features)

src, tgt = edge_index

agg_feats.index_add_(0, tgt, node_features[src])

agg_feats += node_features

out = self.linear(agg_feats)

return F.relu(out)

```
### 2️⃣ k-Nearest Neighbors (k-NN)
```python

class SimpleGNNLayerKNN(nn.Module):

def __init__(self, in_dim, out_dim, k=5):

super().__init__()

self.linear = nn.Linear(in_dim, out_dim)

self.k = k

  

def forward(self, node_features):

norm_feats = F.normalize(node_features, p=2, dim=1)

sim_matrix = norm_feats @ norm_feats.t()

_, topk_indices = sim_matrix.topk(self.k + 1, dim=1)

agg_feats = torch.zeros_like(node_features)

for i in range(node_features.size(0)):

neighbors = topk_indices[i]

agg_feats[i] = node_features[neighbors].sum(dim=0)

out = self.linear(agg_feats)

return F.relu(out)

```
### 3️⃣ Attention-Based (No Explicit Adjacency)
```python

class SimpleGNNLayerAttention(nn.Module):

def __init__(self, in_dim, out_dim):

super().__init__()

self.linear_q = nn.Linear(in_dim, out_dim)

self.linear_k = nn.Linear(in_dim, out_dim)

self.linear_v = nn.Linear(in_dim, out_dim)

self.out_proj = nn.Linear(out_dim, out_dim)

  

def forward(self, node_features):

Q = self.linear_q(node_features)

K = self.linear_k(node_features)

V = self.linear_v(node_features)

attn_scores = (Q @ K.t()) / (K.size(-1) ** 0.5)

attn_weights = F.softmax(attn_scores, dim=1)

agg_feats = attn_weights @ V

out = self.out_proj(agg_feats)

return F.relu(out)

```

---
## 🚀 SOTA Techniques (2025 Landscape)


| Category | Example Models | Why Effective |

|---------------------|-----------------------|----------------------------------------------------|

| Sampling neighbors | GraphSAGE, FastGCN | Reduces local fan-out, scalable to large graphs |

| Attention neighbors | GAT, PNA | Learns neighbor importance, adaptive |

| Subgraph sampling | Cluster-GCN, GraphSAINT| Enables minibatch training on giant graphs |

| Transformer style | Graphormer, GT, SAN | Captures global context without hard edges |


### Popular Libraries & Stacks

- **PyTorch Geometric** → SAGE, GAT, GraphSAINT, Graphormer

- **DGL** → Similar stack, strong backend optimizations

- **Graphormer (DeepMind, Microsoft)** → SOTA on OGB leaderboard

- **HuggingFace Transformers** → Emerging graph transformers

- **Graph4NLP, GraphStorm** → Domain-specialized graph learning

---
