/* Peak-preserving reduction for the spectrum aligner display. */
#include <math.h>
#include <stdint.h>
#include <stddef.h>

#ifdef _WIN32
#define IMS_API __declspec(dllexport)
#else
#define IMS_API __attribute__((visibility("default")))
#endif

/* Caller allocates two indices per group. Keep ties at the first sample. */
IMS_API size_t ims_spectrum_extrema(const double *values, size_t n, size_t block,
                                    intptr_t *indices) {
    if (!block) return 0;
    size_t written = 0;
    for (size_t start = 0; start < n;) {
        size_t end = start + (block < n - start ? block : n - start);
        double minimum = INFINITY, maximum = -INFINITY;
        size_t low = start, high = start;
        for (size_t i = start; i < end; ++i) {
            double value = values[i];
            if (!isfinite(value)) continue;
            if (value < minimum) { minimum = value; low = i; }
            if (value > maximum) { maximum = value; high = i; }
        }
        if (minimum != INFINITY) {
            indices[written++] = (intptr_t)(low < high ? low : high);
            indices[written++] = (intptr_t)(low < high ? high : low);
        }
        start = end;
    }
    return written;
}

IMS_API size_t ims_spectrum_extrema_u64(const uint64_t *values, const uint8_t *mask,
                                        size_t n, size_t block, intptr_t *indices) {
    if (!block) return 0;
    size_t written = 0;
    for (size_t start = 0; start < n;) {
        size_t end = start + (block < n - start ? block : n - start);
        size_t first = start;
        while (first < end && mask && mask[first]) ++first;
        if (first < end) {
            size_t low = first, high = first;
            for (size_t i = first + 1; i < end; ++i) {
                if (mask && mask[i]) continue;
                if (values[i] < values[low]) low = i;
                if (values[i] > values[high]) high = i;
            }
            indices[written++] = (intptr_t)(low < high ? low : high);
            indices[written++] = (intptr_t)(low < high ? high : low);
        }
        start = end;
    }
    return written;
}
