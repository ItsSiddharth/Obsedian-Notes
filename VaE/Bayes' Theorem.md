## Bayes' Theorem

Bayes' Theorem is a fundamental result in probability theory that describes how to update our beliefs based on new evidence. It is widely used in statistics, machine learning, and decision-making under uncertainty.

### **Formula**
$$
P(H∣E)=P(E∣H)P(H)P(E)P(H | E) = \frac{P(E | H) P(H)}{P(E)}
$$
where:
$$P(H∣E)P(H | E) = Posterior\: probability (probability \: of \:hypothesis\: H \:given \: evidence \: E) $$
$$ P(E∣H)P(E | H) = Likelihood (probability\: of\: evidence\: E\: given\: hypothesis\: H) $$
$$ P(H)P(H) = Prior probability (initial \: belief \: about \: H \: before\: observing\: E) $$
$$ P(E)P(E) = Marginal\: probability\: of\: evidence\: E (normalizing\: factor) $$
### **Example**

Suppose a rare disease affects 1 in 1000 people (0.1% prevalence). A diagnostic test has:

- 99% sensitivity (detects disease when present)
- 95% specificity (correctly identifies a healthy person)

If a person tests positive, what is the probability they actually have the disease?

#### **Solution using Bayes' Theorem**

$$P(D∣T)=P(T∣D)P(D)P(T)P(D | T) = \frac{P(T | D) P(D)}{P(T)} $$

where:
- $P(D)=0.001P(D) = 0.001$ (prior probability of disease)
- $P(T∣D)=0.99P(T | D) = 0.99$ (sensitivity)
- $P(T∣¬D)=1−0.95=0.05P(T | \neg D) = 1 - 0.95 = 0.05$ (false positive rate)
- $P(¬D)=1−0.001=0.999P(\neg D) = 1 - 0.001 = 0.999$ (probability of not having the disease)

The total probability of testing positive:

$$P(T)=P(T∣D)P(D)+P(T∣¬D)P(¬D)P(T) = P(T | D) P(D) + P(T | \neg D) P(\neg D) $$

$P(T)=(0.99×0.001)+(0.05×0.999)P(T) = (0.99 \times 0.001) + (0.05 \times 0.999)$
$P(T)=0.00099+0.04995=0.05094P(T) = 0.00099 + 0.04995 = 0.05094$

Now, applying Bayes' Theorem:

$$
P(D∣T)= \frac{0.99 \times 0.001}{0.05094} = \frac{0.00099}{0.05094} \approx 0.0194
$$

So, the probability that a person actually has the disease given a positive test result is **only about 1.94%**, despite the test being highly sensitive and specific.

### **Applications of Bayes' Theorem**

- **Medical diagnosis** (e.g., false positives in tests)
- **Spam filtering** (Bayesian spam filters)
- **Machine learning** (Naïve Bayes classifier)
- **Risk assessment** (fraud detection, weather forecasting)
