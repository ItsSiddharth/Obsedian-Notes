SMOTE stands for Synthetic Minority Over-sampling Technique.
## 🔹 **Step-by-Step Algorithm**

1. **For each** $x_i​∈Dmin​$:
    - Find k-nearest neighbours ${x_i^{(1)}, x_i^{(2)}, \dots, x_i^{(k)}}$among ${D}_{\text{min}}$
2. **Randomly select** n neighbours from the k-NN list (depending on how many synthetic samples needed).
3. **For each selected neighbour** $x_i^{(j)}$:
    - Generate:
        $x_{\text{new}} = x_i + \lambda \cdot (x_i^{(j)} - x_i), \quad \lambda \sim \mathcal{U}(0,1)$
4. **Add** $x_{new}$​ to $D_{min}$
Repeat until the desired class balance is achieved.

## 🔹 **Geometric Intuition**

This can be interpreted as **linear interpolation** between two vectors in feature space. Since you're generating points along the edges of a k-NN graph of the minority class, this:
- Introduces **new local density**
- Avoids overfitting that can come from naive oversampling (e.g., duplicating samples)
- Preserves **local structure** of the minority class

## 🔻 Problem: SMOTE in Overlapping Distributions

SMOTE **assumes** that minority class samples lie in a **clean, continuous manifold** that can be interpolated linearly without crossing into majority regions.

But in **real-world datasets**, especially when:
- Classes **overlap** in feature space    
- Data is **non-linearly separable**
- Minority class has **scattered or sparse representation**
...then **interpolating between two minority points can actually produce a synthetic sample that lands inside the majority class region** — which introduces **label noise**.