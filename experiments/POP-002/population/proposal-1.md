# A · Fixed-width integers

Scale finite inputs by 2¹⁴⁹. Use nine 32-bit limbs for signed inputs and
marginals, eighteen for shared products and decoded sums. Multiply magnitudes
with unsigned 64-bit carries. Round once, including subnormal and overflow
boundaries. Predict both gates pass. Six product vectors and one marginal
vector take 179,712 bytes. Sign conversion and carry errors are the main risks.
Any mismatch, changed control or sanitizer error rejects the proposal.
