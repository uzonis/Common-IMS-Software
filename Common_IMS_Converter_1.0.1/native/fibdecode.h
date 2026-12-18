/* MSB-first Fibonacci coding. Each symbol encodes a uint64 count plus one. */
#ifndef IMS_FIBDECODE_H
#define IMS_FIBDECODE_H
#include <stdint.h>
#include <stddef.h>
#include <string.h>

static const uint64_t ims_fibonacci[] = {
    UINT64_C(1), UINT64_C(2), UINT64_C(3), UINT64_C(5),
    UINT64_C(8), UINT64_C(13), UINT64_C(21), UINT64_C(34),
    UINT64_C(55), UINT64_C(89), UINT64_C(144), UINT64_C(233),
    UINT64_C(377), UINT64_C(610), UINT64_C(987), UINT64_C(1597),
    UINT64_C(2584), UINT64_C(4181), UINT64_C(6765), UINT64_C(10946),
    UINT64_C(17711), UINT64_C(28657), UINT64_C(46368), UINT64_C(75025),
    UINT64_C(121393), UINT64_C(196418), UINT64_C(317811), UINT64_C(514229),
    UINT64_C(832040), UINT64_C(1346269), UINT64_C(2178309), UINT64_C(3524578),
    UINT64_C(5702887), UINT64_C(9227465), UINT64_C(14930352), UINT64_C(24157817),
    UINT64_C(39088169), UINT64_C(63245986), UINT64_C(102334155), UINT64_C(165580141),
    UINT64_C(267914296), UINT64_C(433494437), UINT64_C(701408733), UINT64_C(1134903170),
    UINT64_C(1836311903), UINT64_C(2971215073), UINT64_C(4807526976), UINT64_C(7778742049),
    UINT64_C(12586269025), UINT64_C(20365011074), UINT64_C(32951280099), UINT64_C(53316291173),
    UINT64_C(86267571272), UINT64_C(139583862445), UINT64_C(225851433717), UINT64_C(365435296162),
    UINT64_C(591286729879), UINT64_C(956722026041), UINT64_C(1548008755920), UINT64_C(2504730781961),
    UINT64_C(4052739537881), UINT64_C(6557470319842), UINT64_C(10610209857723), UINT64_C(17167680177565),
    UINT64_C(27777890035288), UINT64_C(44945570212853), UINT64_C(72723460248141), UINT64_C(117669030460994),
    UINT64_C(190392490709135), UINT64_C(308061521170129), UINT64_C(498454011879264), UINT64_C(806515533049393),
    UINT64_C(1304969544928657), UINT64_C(2111485077978050), UINT64_C(3416454622906707), UINT64_C(5527939700884757),
    UINT64_C(8944394323791464), UINT64_C(14472334024676221), UINT64_C(23416728348467685), UINT64_C(37889062373143906),
    UINT64_C(61305790721611591), UINT64_C(99194853094755497), UINT64_C(160500643816367088), UINT64_C(259695496911122585),
    UINT64_C(420196140727489673), UINT64_C(679891637638612258), UINT64_C(1100087778366101931), UINT64_C(1779979416004714189),
    UINT64_C(2880067194370816120), UINT64_C(4660046610375530309), UINT64_C(7540113804746346429), UINT64_C(12200160415121876738)
};

static int64_t ims_fib_decode(const uint8_t *buf, size_t len, int32_t count, uint64_t *out) {
    uint64_t value = 0;
    size_t n = 0, position = 0;
    unsigned digit = 0;
    int previous = 0, have_value = 0;
    while (position < len && n < (size_t)count) {
        /* An aligned run of 11 pairs represents four zeros per byte. */
        if (!digit && buf[position] == 255 && (size_t)count - n >= 4) {
            size_t start = position;
            size_t max_bytes = ((size_t)count - n) / 4;
            while (position < len && position - start < max_bytes && buf[position] == 255)
                ++position;
            size_t zeros = 4 * (position - start);
            memset(out + n, 0, zeros * sizeof *out);
            n += zeros;
            continue;
        }
        uint8_t byte = buf[position++];
        for (int shift = 7; shift >= 0; --shift) {
            int bit = (byte >> shift) & 1;
            if (bit && previous) {
                out[n++] = value;
                if (n == (size_t)count) {
                    if (byte & ((1u << shift) - 1u)) return -5;
                    break;
                }
                value = 0;
                digit = 0;
                previous = have_value = 0;
                continue;
            }
            if (digit >= sizeof ims_fibonacci / sizeof *ims_fibonacci) return -5;
            if (bit) {
                /* Subtract one at the first term, allowing a symbol of 2^64. */
                uint64_t term = ims_fibonacci[digit] - (have_value ? 0u : 1u);
                if (term > UINT64_MAX - value) return -5;
                value += term;
                have_value = 1;
            }
            previous = bit;
            ++digit;
        }
    }
    /* Older vendor streams include up to eight whole zero bytes after padding. */
    if (n == (size_t)count) {
        if (len - position > 8) return -5;
        while (position < len)
            if (buf[position++]) return -5;
    }
    return (int64_t)n;
}
#endif
