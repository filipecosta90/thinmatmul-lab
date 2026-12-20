# B · Sparse signed radix 2²³

Each finite input has at most two nonzero digits. Pre-add by concatenating
the signed digit lists. Each shared product then needs at most 16 digit
multiplications. Defer carries through marginal corrections and decoding.
Use 13 signed 64-bit marginal bins, 25 product bins and a single nearest-even
round. Four product vectors and column marginals take 347,136 bytes. Predict
both gates pass. Test negative carries and rounding boundaries. Reject any
mismatch, sanitizer failure or changed control.
