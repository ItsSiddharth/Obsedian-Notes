- Popularly known as KL-Divergence
- This is used to measure distance between 2 probability distributions
![[KL-Divergence.png]]
Properties:
1. Not Symmetric: This implies that the distance between P and Q is not the same as Q and P. (because log(p/q) != log(q/p))
2. Always $>=$ 0
3. It is equal to 0 only if P=Q

Consider two probability distributions:
- $P=(0.9,0.1)$
- $Q=(0.5,0.5)$

Computing KL divergences:

$DKL(P∥Q)=0.9log0.50.9​+0.1log0.50.1​≈0.36$ 
$DKL(Q∥P)=0.5log0.90.5​+0.5log0.10.5​≈0.67$

Since P is more concentrated (i.e., more certain) and Q is more spread out, it is costlier to use P to approximate Q than the other way around.


### **Conclusion**

KL-divergence is **not a true metric** because it is not symmetric and does not satisfy the triangle inequality. Instead, it measures the inefficiency of assuming one distribution when the true distribution is another.

For a symmetric alternative, some use the **Jensen-Shannon divergence**, which is defined as:

$$DJS(P∥Q)=1/2​DKL​(P∥M)+1/2​DKL​(Q∥M)$$

where $M=\frac{P + Q}{2}$​ is the mixture distribution.