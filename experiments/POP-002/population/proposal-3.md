# C · Dense signed radix 2²¹

Use 14 signed 32-bit input and marginal digits, 27 signed 64-bit product
digits and direct accumulation into both decoded outputs. Defer signed
carries until final rounding. Three product vectors and one marginal vector
take 270,336 bytes. Each convolution needs at most 196 digit products.
Predict both gates pass. Incorrect carry normalization or ties can break the
result. Reject any discrepancy, changed control or sanitizer failure.
