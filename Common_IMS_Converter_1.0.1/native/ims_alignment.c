/* C interpolation kernels. The floating ABI retains NaN and multiplication
 * rules for callers using floating-point spectra. */
#include <stdint.h>
#include <stddef.h>
#include <math.h>
#if defined(_WIN32)
#define IMS_API __declspec(dllexport)
#else
#define IMS_API __attribute__((visibility("default")))
#endif

IMS_API const char *ims_alignment_version(void) {
    return "ims_alignment 0.8.0 ABI3";
}

static int fits(int64_t a, int64_t b, size_t item) {
    return a >= 0 && b >= 0 &&
        (b == 0 || (uint64_t)a <= SIZE_MAX / item / (uint64_t)b);
}

static int align_core(const void *values, int64_t rows, int64_t source_bins,
    const int64_t *indices, const void *weights, const uint8_t *valid,
    int64_t output_bins, int64_t taps, int32_t source_type, int32_t weight_type,
    void *out, int output_type) {
    if (rows < 0 || source_bins <= 0 || output_bins < 0 || taps <= 0 ||
        (source_type != 32 && source_type != 64) ||
        (weight_type != 32 && weight_type != 64)) return -1;
    if (!fits(rows, source_bins, source_type/8) || !fits(rows, output_bins, output_type/8) ||
        !fits(output_bins, taps, 8)) return -3;
    if (rows == 0 || output_bins == 0) return 0;
    if (!values || !indices || !weights || !valid || !out) return -1;
    /* Validate the entire index map before touching output. */
    for (int64_t j = 0; j < output_bins*taps; ++j)
        if (indices[j] < 0 || indices[j] >= source_bins) return -2;

    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t j = 0; j < output_bins; ++j) {
            double sum = 0.0;
            if (!valid[j]) sum = NAN;
            else for (int64_t t = 0; t < taps; ++t) {
                int64_t p = j*taps+t;
                int64_t source = r*source_bins+indices[p];
                if (source_type == 32 && weight_type == 32) {
                    /* NumPy multiplies these operands in float32 first. */
                    float product = ((const float *)values)[source] * ((const float *)weights)[p];
                    sum += (double)product;
                } else {
                    double v = source_type == 32 ? (double)((const float *)values)[source]
                                                  : ((const double *)values)[source];
                    double w = weight_type == 32 ? (double)((const float *)weights)[p]
                                                  : ((const double *)weights)[p];
                    sum += v*w;
                }
            }
            if (output_type == 64) ((double *)out)[r*output_bins+j] = sum;
            else ((float *)out)[r*output_bins+j] = (float)sum;
        }
    }
    return 0;
}

/* Preserve the legacy entry point and add an explicit double-output entry. */
IMS_API int ims_align_block(const void *values, int64_t rows, int64_t source_bins,
    const int64_t *indices, const void *weights, const uint8_t *valid,
    int64_t output_bins, int64_t taps, int32_t source_type, int32_t weight_type,
    float *out) {
    return align_core(values,rows,source_bins,indices,weights,valid,
        output_bins,taps,source_type,weight_type,out,32);
}

IMS_API int ims_align_block_f64(const void *values, int64_t rows, int64_t source_bins,
    const int64_t *indices, const void *weights, const uint8_t *valid,
    int64_t output_bins, int64_t taps, int32_t source_type, int32_t weight_type,
    double *out) {
    return align_core(values,rows,source_bins,indices,weights,valid,
        output_bins,taps,source_type,weight_type,out,64);
}

/* Round left + (right - left) * weight exactly for the binary64 weight.
 * A 53-bit significand times a 64-bit count difference fits in two limbs. */
static uint64_t interpolate_count(uint64_t left, uint64_t right, double weight) {
    if (weight == 0.0 || left == right) return left;
    if (weight == 1.0) return right;
    int exponent;
    uint64_t fraction = (uint64_t)ldexp(frexp(weight, &exponent), 53);
    int shift = 53 - exponent;
    if (shift > 128) return left;

    int rising = right > left;
    uint64_t delta = rising ? right - left : left - right;
    uint64_t a = (uint64_t)(uint32_t)delta * (uint32_t)fraction;
    uint64_t b = (delta >> 32) * (uint32_t)fraction + (a >> 32);
    uint64_t c = (uint64_t)(uint32_t)delta * (fraction >> 32) + (uint32_t)b;
    uint64_t high = (delta >> 32) * (fraction >> 32) + (b >> 32) + (c >> 32);
    uint64_t low = (c << 32) | (uint32_t)a;

    uint64_t whole, remainder, half;
    int extra = 0;
    if (shift < 64) {
        whole = (high << (64 - shift)) | (low >> shift);
        half = UINT64_C(1) << (shift - 1);
        remainder = low & (half * 2 - 1);
    } else if (shift == 64) {
        whole = high;
        half = UINT64_C(1) << 63;
        remainder = low;
    } else {
        int upper_shift = shift - 64;
        whole = upper_shift == 64 ? 0 : high >> upper_shift;
        half = UINT64_C(1) << (upper_shift - 1);
        remainder = high & (half * 2 - 1);
        extra = low != 0;
    }

    uint64_t rounded = rising ? left + whole : left - whole;
    if (remainder > half || (remainder == half && (extra || (rounded & 1))))
        rounded = rising ? rounded + 1 : rounded - 1;
    return rounded;
}

IMS_API int ims_resample_counts_u64(const uint64_t *values, size_t source_bins,
    const int64_t *left, const int64_t *right, const double *weights,
    const uint8_t *valid, size_t output_bins, uint64_t *out) {
    for (size_t j = 0; j < output_bins; ++j) {
        if (!valid[j]) { out[j] = 0; continue; }
        double weight = weights[j];
        if (left[j] < 0 || right[j] < 0 || (uint64_t)left[j] >= source_bins ||
            (uint64_t)right[j] >= source_bins || !(weight >= 0.0 && weight <= 1.0))
            return -1;
        out[j] = interpolate_count(values[left[j]], values[right[j]], weight);
    }
    return 0;
}
