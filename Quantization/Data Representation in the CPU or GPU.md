- A bit string made up of n bits can represent upto $2^N$ distinct numbers.
- So 3-bits can represent a total of 8 distinct numbers.
- 8 bits(byte), 16 bits(short), 32 bits(int) and 64 bits(long).
- Most CPU represent numbers are 2's compliment, where the first bit is used to represent the sign of the number and the rest is for magnitude.

#### How does Python handle huge numbers?
- Python uses arbitrary big numbers by using the **BigNum** Arithmetic. Each number is stored as an array of digits in base $2^{30}$.
- Say you have a huge number like $2^{9999}$, if this is stored in base 10 digits, it would require an array of 3010 digits. But the same number in pythons base $2^{30}$ representation requires only 334 elements, where each element in a 32-bit unsigned integer. 