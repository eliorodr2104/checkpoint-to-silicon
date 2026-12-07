# Prints runtime/tech/expf.h's table: entry i = the bits of 2^(i/128) correctly rounded to double, minus i << 45 (the
# replica adds k << 45 for k = round(128 x / ln 2), so the exponent and the index share one integer add).
from decimal import Decimal, getcontext
import struct

getcontext().prec = 60
words = []
for i in range(128):
    bits = struct.unpack("<Q", struct.pack("<d", float(Decimal(2) ** (Decimal(i) / 128))))[0]
    words.append("0x%016x" % (bits - (i << 45)))
for i in range(0, 128, 4):
    print("    " + ", ".join(words[i:i + 4]) + ",")
