# Expectation (or Expected Value)

The **expectation (or expected value)** of a random variable is a measure of its central tendency, similar to the mean in descriptive statistics. It provides the average outcome one would expect if an
experiment is repeated many times.

---

## Formula for Expectation

For a random variable \( X \), the expectation \( E[X] \) is defined differently based on whether \( X \) is discrete or continuous.

### 1. Discrete Random Variable

If ( X ) is a discrete random variable taking values $( x_1, x_2, \dots, x_n, \dots)$ with corresponding probabilities $( P(X = x_i) = p_i )$, the expectation is given by:

$$
E[X] = \sum_{i} x_i P(X = x_i) = \sum_{i} x_i p_i
$$

**Example:**

If \( X \) represents the outcome of rolling a fair 6-sided die, then:

$$
E[X] = 1 \cdot \frac{1}{6} + 2 \cdot \frac{1}{6} + 3 \cdot \frac{1}{6} + 4 \cdot \frac{1}{6} + 5 \cdot \frac{1}{6} + 6 \cdot \frac{1}{6} = \frac{21}{6} = 3.5
$$

### 2. Continuous Random Variable

If \( X \) is a continuous random variable with a probability density function (PDF) \( f(x) \), the expectation is given by:

$$
E[X] = \int_{-\infty}^{\infty} x f(x) \,dx
$$

where \( f(x) \) is the PDF of \( X \).

---

## Properties of Expectation

1. **Linearity of Expectation:**
   For any random variables \( X \) and \( Y \), and constants \( a \) and \( b \):
   $$
   E[aX + bY] = aE[X] + bE[Y]
   $$

2. **Expectation of a Constant:**
   The expectation of a constant \( c \) is the constant itself:
   $$
   E[c] = c
   $$

3. **Multiplication by Constants:**
   For any random variable \( X \) and constant \( a \):
   $$
   E[aX] = aE[X]
   $$

4. **Additivity:**
   For any two random variables \( X \) and \( Y \):
   $$
   E[X + Y] = E[X] + E[Y]
   $$

These properties make the expectation a powerful tool in probability theory, allowing for the calculation of expected values in complex scenarios by breaking them down into simpler components.