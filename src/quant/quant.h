// Weight quantization: block Hadamard rotation of the input dimension, GPTQ with affine codes per group of columns,
// and the bit-width allocation under a byte budget.
#pragma once

#include "../../runtime/expert_format.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

enum { QUANT_GROUP = 64, QUANT_MIN_BITS = 3, QUANT_MAX_BITS = 6, QUANT_WIDTHS = QUANT_MAX_BITS - QUANT_MIN_BITS + 1,
       QUANT_MAX_GROUPS = 512 };  // inputs up to 32768

// The rotation R of an input dimension n: block-diagonal normalized Hadamard (block = largest power of two up to 128
// dividing n) times fixed pseudo-random column signs. Orthogonal; the runtime applies R^T x as a fast transform.
struct rotation { size_t n, block; float *signs; };
struct rotation rotation_make(size_t n);
void rotation_free(struct rotation *rotation);
// Each row of x (count x n) becomes row R, in place.
void rotate_rows(const struct rotation *rotation, float *x, size_t count);
// Each row of x becomes row R^T, in place: undoes rotate_rows.
void unrotate_rows(const struct rotation *rotation, float *x, size_t count);
// h (n x n, symmetric) becomes R^T h R, in place.
void rotate_hessian(const struct rotation *rotation, double *h);

// Group headers. Each row has an FP16 unit; each group of QUANT_GROUP columns a scale code s (1..255) and a zero z
// (-127..127) in half steps: scale = s unit, offset = -(z / 2) scale, value = code scale + offset (the half steps cut
// the output error 2-4% against integer zeros, measured on the 0.5B). Two bytes per group instead of an
// FP16 offset and scale (4): measured on the 0.5B, the output error at equal bytes is 0.68-0.88x the FP16 headers'.
// header_round moves (offset, scale) to the nearest such pair; cover rounds the scale up so the grid keeps the range.
void header_round(float unit, float *offset, float *scale, bool cover);
// The units of the rows of w (rows x columns, as GPTQ will see it): the widest group's step at code 255, plus 10%.
float *header_units(const float *w, size_t rows, size_t columns, unsigned bits);

// What quantization needs from an input second moment h (columns x columns): rotated when rotation is not NULL (the
// prepared copy keeps the rotation), the upper Cholesky factor U of the damped inverse for GPTQ, h as floats with its
// group sums for the repair, and the inputs that are always zero. Prepared once per input, it serves every matrix and
// width quantized against that input. quant_prepare overwrites h.
struct prepared {
    size_t n;
    struct rotation rotation;  // signs NULL: no rotation
    float *u, *hf, *sums;      // n x n, n x n, n x n/QUANT_GROUP
    double *oo;                // the offset-offset block of the repair, (n/QUANT_GROUP)^2
    bool *dead;
    bool repair_identity;      // hf is exactly I in FP32, with its exact group sums
};
void quant_prepare(double *h, size_t columns, const struct rotation *rotation, struct prepared *prepared);
void quant_prepared_free(struct prepared *prepared);
// The quantizer experiments that are on (MODELC_TILED_CHOLESKY, MODELC_JOINT_REFINE, MODELC_COMPENSATE), NULL for none: the
// name versions the sensitivity and layer caches, so what one setting saved is not read under another. Per thread, valid
// until the next call.
const char *quant_factor_variant(void);
// Peak bytes quant_prepare holds for columns inputs (the prepared tables and the factorization's copy), and the bytes
// quantize_prepared allocates on the way for a rows x columns matrix: memory budgets (memory_workers).
size_t quant_prepare_bytes(size_t columns);
size_t quantize_prepared_bytes(size_t rows, size_t columns);
size_t quantize_table_bytes(size_t rows, size_t columns);  // workspace with one inner worker

// GPTQ of w (rows x columns, row-major, overwritten) against a prepared input: columns are quantized in order and each
// rounding error is pushed onto the columns not yet quantized; codes 0..2^bits-1 with representable headers of the row
// units, then the repair of the headers. values gets the FP16 values the codes stand for, in the original (unrotated)
// basis; packed (pack_bytes, or NULL) the codes of w R in the runtime's layout.
// MODELC_JOINT_REFINE=K (0 to 9, default 0: the bytes above): up to 4 bits, ternary included, K rounds that move the
// codes against the repaired headers and repair the headers again, in the same layout. No row's output error on h rises.
// Measured on the 0.5B with K = 1: the output error falls 3.6%, 2.4% and 2.0% at 2, 3 and 4 bits (2.6%, 1.6% and 1.3% on
// held-out inputs) for twice the time here; K = 2 adds 0.2-0.4%, more rounds at most 0.1%. With fewer samples than inputs
// in h the held-out error rises instead (0.4% at a quarter).
void quantize_prepared(float *w, size_t rows, const struct prepared *prepared, unsigned bits, float *values,
                       uint8_t *packed);
// The table format: per row an FP16 unit, per matrix one table of 2^bits integer levels in
// [-127, 127] (2-4 bits), value = unit x level, no group headers. Levels from an H-diagonal-weighted Lloyd-Max fit of the
// rows over their RMS; GPTQ against the table; least-squares refits of units and table with the codes fixed, the table
// scaled to a largest magnitude of 127 and rounded each time (the units take the scale), so the runtime multiplies
// the levels as int8 exactly (TBL/LUTI4, then SDOT/SMOPA). w (overwritten) and values as for quantize_prepared; packed
// (pack_bytes(rows, columns, QUANT_TABLE | bits), or NULL) gets the codes in the runtime's layout (3 or 4 bits); returns
// the output error in the rotated basis.
double quantize_table(float *w, size_t rows, const struct prepared *prepared, unsigned bits, float *values,
                      uint8_t *packed);
double table_bytes(uint64_t rows, uint64_t columns, unsigned bits);
// Table widths: QUANT_TABLE | bits, bits 3 or 4 (a widths file says "t3", "t4"); everything that takes a width
// (quantize_prepared, pack_bytes, unpack_matrix, quant_bytes, the runtime's struct weight) takes these too. Layout:
// TABLE_PREFIX bytes of int8 levels (2^bits, ascending, the rest 0) just before the rows, so a matrix's operand offset
// is its payload position + pack_prefix(bits); then panels of TABLE_PANEL rows (rows must be a multiple of it), each
// its 32 FP16 units (64 bytes), then
// - 4 bits (LUTI4's layout): per group of 64 columns and block of 4 columns, 64 bytes; nibble e (byte e / 2, low first)
//   is panel row e / 4, column e % 4 of the block. One 64-byte load is two SMOPA operands (LUTI4 segments 0 and 1:
//   rows 0-15, 16-31) and each 8 bytes are a 4-row x 4-column SDOT operand once looked up (TBL, ZIP).
// - 3 bits: per tile of 4 rows (8 per panel), per group, 96 bytes: pack_matrix's 3-bit fields of the 4 rows (crumbs,
//   then the plane) interleaved in 4-byte chunks, without the group header, so the NEON tile reads them as it reads
//   compact codes and one TBL turns 16 codes into their levels.
// Row bytes 2 + columns x bits / 8.
enum { QUANT_TABLE = 16, TABLE_PREFIX = 16, TABLE_PANEL = 32 };
static inline size_t pack_prefix(unsigned bits) { return bits & QUANT_TABLE ? TABLE_PREFIX : 0; }
// MODELC_TABLE=1: the allocator offers table widths and the sensitivity pass measures them (sensitivity tables of
// version 7). Off by default: 4-bit table codes decode at ~0.6x compact 4's rate per core and the
// 0.5B saves 0.8% at equal KL. Widths files may name table widths either way.
bool table_offered(void);
// quant_prepare and quantize_prepared in one: w and h are overwritten.
void quantize_matrix(float *w, size_t rows, size_t columns, double *h, unsigned bits, const struct rotation *rotation,
                     float *values, uint8_t *packed);

// Second moment x^T x / count of count rows of n inputs (the GPTQ Hessian), in double.
double *second_moment(const float *x, size_t count, size_t n);
// The same over chunks of rows: h = moment_new(n), moment_add per chunk (a float product per chunk, summed in double),
// then moment_scale by the total row count.
double *moment_new(size_t n);
void moment_add(double *h, const float *x, size_t count, size_t n);
void moment_scale(double *h, size_t n, size_t count);
// c (rows x n) += scale y^T x over count rows of y (rows wide) and x (n wide): what a least-squares fit of y on x reads.
void moment_cross(double *c, const float *y, const float *x, size_t count, size_t rows, size_t n, float scale);
// moment_add in two steps, for sums taken apart from their order: g (n x n floats) = x^T x, then h += g.
void moment_product(const float *x, size_t count, size_t n, float *g);
void moment_sum(double *h, const float *g, size_t n);
// The identity as a second moment: GPTQ then rounds to nearest (an embedding's inputs are one-hot).
double *identity_moment(size_t n);

// Error compensation (MODELC_COMPENSATE=1, default 0): before a matrix is quantized it moves to the least-squares answer
// that brings the quantized model's activations back to the original's, on the inputs it will really get (calibrate.c:
// whole layers; experts.c: an expert's down matrix, whose input moment then shrinks toward its own diagonal, not toward
// the other experts'). Closed form, no gradients; codes, layout and runtime are unchanged.
bool quant_compensate(void);
// Its solve: c (h + r I)^-1 (rows x n, malloc'd), from c = sum y x^T (rows x n) and h = sum x x^T (n x n) over the same
// `samples` rows, summed or averaged alike, both overwritten: the ridge regression of y on x. r = COMPENSATE_RIDGE
// (1 + n / samples) times h's mean diagonal, so few samples correct little.
#define COMPENSATE_RIDGE 0.3
float *ridge_solve(double *h, double *c, size_t n, size_t rows, double samples);
// w (rows x n) += w a: the matrix that reads x^ as w reads x, a (n x n) the regression of x - x^ on x^.
void compensate_read(float *w, size_t rows, size_t n, const float *a);

// The runtime's weight layout (interleaved tiles with compact headers). Per row: the FP16 unit; per row and group of
// 64 codes: the scale code and the zero, then the codes split in fields: 4 bits as nibbles (byte j: codes j and 32 + j), 2 bits as crumbs (byte j: codes j, 16 + j,
// 32 + j, 48 + j), 1 bit as a plane (byte j, bit 2i + h: code 16i + 8h + j). 6 = nibbles + crumbs of the high bits,
// 5 = nibbles + plane, 3 = crumbs + plane, 8 = bytes. Rows go in tiles of 4: per tile the 4 units, then per group the 4
// scale codes, the 4 zeros, then the 4 rows' fields interleaved in 4-byte chunks, so one 16-byte load feeds USDOT 4 rows
// x 4 columns.
size_t pack_bytes(size_t rows, size_t columns, unsigned bits);
// Widths below 2 for MoE experts: WIDTH_PRUNED has no codes (pack_bytes 0, the router never picks
// it); WIDTH_TERNARY is ternary in the 2-bit layout, codes 0..2 with the zero fixed at the middle (offset = -scale, the
// zero byte 2), so the 2-bit kernels run it unchanged (T2's values; T2 itself is not offered, Q2 dominates it at the
// same bytes). In the expert file a ternary expert is stored base-3 (T1, t1_pack): 1.75 bits per weight plus the row
// units, against 2.25 for the 2-bit layout; the runtime unpacks it on the read path into a 2-bit slot (t1_unpack).
// WIDTH_MX4 keeps an MXFP4 source's expert as the checkpoint stores it, lossless: per matrix rows x columns / 2 bytes of
// E2M1 pairs (the even column in the low nibble), then rows x columns / 32 E8M0 block scales, the source's bytes in
// order; unrotated, so its products read the unrotated input (runtime/tech/mx4.h).
enum { WIDTH_PRUNED = 0, WIDTH_TERNARY = 1, WIDTH_MX4 = 9 };
size_t t1_bytes(size_t rows, size_t columns);
void t1_pack(const uint8_t *packed, size_t rows, size_t columns, uint8_t *out);  // packed: the 2-bit layout
void t1_unpack(const uint8_t *in, size_t rows, size_t columns, uint8_t *packed);
void pack_matrix(const uint8_t *codes, const float *units, const float *offsets, const float *scales, size_t rows,
                 size_t columns, unsigned bits, uint8_t *out);

// The inverse of pack_matrix and quantize_prepared's last steps: the FP16 values packed codes stand for, unrotated
// (rotation NULL: none). Equal to quantize_prepared's values bit for bit.
void unpack_matrix(const uint8_t *packed, size_t rows, size_t columns, unsigned bits, const struct rotation *rotation,
                   float *values);
// The same packed matrix as its codes (rows x columns), units, and the offsets and scales its headers stand for.
void unpack_headers(const uint8_t *packed, size_t rows, size_t columns, unsigned bits, uint8_t *codes, float *units,
                    float *offsets, float *scales);
// Rows [first, first + count) of a packed matrix of any width as unpack_matrix gives them, bit for bit (an embedding
// row, a block of head rows): values is count x columns.
void unpack_rows(const uint8_t *packed, size_t first, size_t count, size_t columns, unsigned bits,
                 const struct rotation *rotation, float *values);
// values (rows x columns) = code x scale + offset per group, unrotated when rotation is not NULL, rounded to FP16.
void dequantize(const uint8_t *codes, const float *offsets, const float *scales, size_t rows, size_t columns,
                const struct rotation *rotation, float *values);
// With the codes fixed, the headers of a matrix that best map its inputs to target outputs: per row the offsets and
// scales minimizing sum over tokens |target - v x|^2, solved in closed form from h (the inputs' second moment, rotated,
// n x n) and cross (rows x n, rotated: target x^T), both means over the same tokens; then per row unit candidates, each
// rounded to the header grid and improved by a coordinate descent on it. A row keeps its headers unless that is better.
// objective (rows x 3, or NULL) gets per row the objective (without its constant) of the old headers, of the continuous
// refit and of the kept headers.
void refit_headers(const double *h, const float *cross, size_t n, size_t rows, const uint8_t *codes, float *units,
                   float *offsets, float *scales, double *objective);
// Bytes of a matrix at a width: the codes plus the two header bytes per group.
double quant_bytes(uint64_t elements, unsigned bits);

// Picks a width per matrix minimizing the summed cost (KL) under the byte budget: a Lagrangian sweep, then the leftover
// bytes go to the upgrades with the best cost saving per byte. cost and bytes are count x QUANT_WIDTHS (index bits -
// QUANT_MIN_BITS); bits gets the widths. Fails if even the smallest widths do not fit.
void allocate_bits(const double *cost, const double *bytes, size_t count, double budget, unsigned *bits);
// The same over any options per matrix (cost and bytes count x options): choice gets each matrix's option index.
void allocate(const double *cost, const double *bytes, size_t count, size_t options, double budget, unsigned *choice);
