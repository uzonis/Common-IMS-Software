/* Native V3 file mapping, little-endian indexes, gzip and uint64 Fibonacci. */
#ifndef _WIN32
#define _FILE_OFFSET_BITS 64
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#else
#include <windows.h>
#endif
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "zlib.h"
#include "fibdecode.h"

#ifdef _WIN32
#define IMS_API __declspec(dllexport)
typedef wchar_t ims_path_char;
#else
#define IMS_API __attribute__((visibility("default")))
typedef char ims_path_char;
#endif
#define IMS_MAX_BINS (1u << 24)
#define IMS_MAX_COMPRESSED (128u << 20)
#define IMS_MAX_METADATA (256u << 20)

typedef struct {
    const uint8_t *data;
    size_t size;
} ims_file;

IMS_API ims_file *ims_open_file(const ims_path_char *path) {
    ims_file view = {NULL, 0};
#ifdef _WIN32
    HANDLE file = CreateFileW(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING,
                              FILE_ATTRIBUTE_NORMAL, NULL);
    if (file == INVALID_HANDLE_VALUE) return NULL;
    LARGE_INTEGER size;
    if (GetFileSizeEx(file, &size) && size.QuadPart > 0 && (uint64_t)size.QuadPart <= SIZE_MAX) {
        HANDLE mapping = CreateFileMappingW(file, NULL, PAGE_READONLY, 0, 0, NULL);
        if (mapping) {
            view.data = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0);
            view.size = (size_t)size.QuadPart;
            CloseHandle(mapping);
        }
    }
    CloseHandle(file);
#else
    int fd = open(path, O_RDONLY);
    if (fd < 0) return NULL;
    struct stat info;
    if (!fstat(fd, &info) && S_ISREG(info.st_mode) && info.st_size > 0
        && (uint64_t)info.st_size <= SIZE_MAX) {
        view.size = (size_t)info.st_size;
        void *mapping = mmap(NULL, view.size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (mapping != MAP_FAILED) view.data = mapping;
    }
    close(fd);
#endif
    if (!view.data) return NULL;
    ims_file *result = malloc(sizeof *result);
    if (result) {
        *result = view;
        return result;
    }
#ifdef _WIN32
    UnmapViewOfFile(view.data);
#else
    munmap((void *)view.data, view.size);
#endif
    return NULL;
}

IMS_API void ims_close_file(ims_file *file) {
    if (!file) return;
#ifdef _WIN32
    UnmapViewOfFile(file->data);
#else
    munmap((void *)file->data, file->size);
#endif
    free(file);
}

IMS_API uint64_t ims_file_size(const ims_file *file) { return file->size; }

IMS_API const uint8_t *ims_file_span(const ims_file *file, uint64_t start, uint64_t end) {
    return start < end && end <= file->size ? file->data + start : NULL;
}

static voidpf ims_alloc(voidpf opaque, uInt items, uInt size) {
    (void)opaque;
    return calloc(items, size);
}
static void ims_release(voidpf opaque, voidpf address) {
    (void)opaque;
    free(address);
}

/* Return inflated byte count or a negative status. Success transfers raw to caller. */
static int64_t inflate_member(const uint8_t *compressed, size_t comp_len, size_t limit,
                              int allow_tail, uint8_t **output) {
    if (!comp_len || comp_len > IMS_MAX_COMPRESSED) return -3;
    size_t capacity = limit < 65536u ? limit : 65536u;
    uint8_t *raw = malloc(capacity);
    if (!raw) return -2;
    z_stream stream = {0};
    stream.zalloc = ims_alloc;
    stream.zfree = ims_release;
    if (inflateInit2(&stream, 15 + 32) != Z_OK) { free(raw); return -1; }
    stream.next_in = (Bytef *)compressed;
    stream.avail_in = (uInt)comp_len;
    int64_t result = -1;
    for (;;) {
        if ((size_t)stream.total_out == capacity) {
            if (capacity == limit) { result = -3; break; }
            size_t next = capacity * 2u;
            if (next > limit) next = limit;
            uint8_t *grown = realloc(raw, next);
            if (!grown) { result = -2; break; }
            raw = grown;
            capacity = next;
        }
        stream.next_out = raw + stream.total_out;
        stream.avail_out = (uInt)(capacity - stream.total_out);
        int status = inflate(&stream, Z_NO_FLUSH);
        if (status == Z_STREAM_END) {
            if (allow_tail || stream.avail_in == 0) result = (int64_t)stream.total_out;
            break;
        }
        if (status != Z_OK) break;
    }
    inflateEnd(&stream);
    if (result < 0) free(raw);
    else *output = raw;
    return result;
}

IMS_API int64_t ims_read_metadata(const ims_file *file, uint8_t **output) {
    if (file->size > IMS_MAX_METADATA) return -3;
    if (file->size >= 2 && file->data[0] == 0x1f && file->data[1] == 0x8b)
        return inflate_member(file->data, file->size, IMS_MAX_METADATA, 0, output);
    *output = malloc(file->size);
    if (!*output) return -2;
    memcpy(*output, file->data, file->size);
    return (int64_t)file->size;
}

IMS_API void ims_free_buffer(void *buffer) { free(buffer); }

static uint64_t read_offset(const ims_file *index, size_t entry) {
    const uint8_t *p = index->data + entry * 8;
    uint64_t value = 0;
    for (unsigned i = 0; i < 8; ++i) value |= (uint64_t)p[i] << (8 * i);
    return value;
}

/* Return 1 if the last span may contain orphaned members, 0 if all spans are
 * exact, or a negative status if the index or duplicated suffix is invalid. */
IMS_API int ims_read_index(const ims_file *index, const ims_file *records,
                           size_t count, int spectrum, uint64_t *out) {
    size_t entries = index->size / 8;
    if (!count || index->size % 8 || entries < count || read_offset(index, 0) != 0)
        return -1;
    for (size_t i = 0; i < count; ++i) {
        out[i] = read_offset(index, i);
        if (out[i] >= records->size || (!spectrum && i && out[i] <= out[i - 1])) return -1;
    }
    out[count] = records->size;
    if (spectrum && entries > count &&
        (read_offset(index, count) == out[count - 1] ||
         (entries > count + 1 && read_offset(index, count) < out[count - 1]))) {
        size_t first = 0;
        uint64_t offset = read_offset(index, count);
        while (first < count && out[first] != offset) ++first;
        if (first == count) return -2;
        size_t period = count - first, extra = entries - count;
        if (extra % period) return -2;
        for (size_t i = 0; i < extra; ++i)
            if (read_offset(index, count + i) != out[first + i % period]) return -2;
        size_t copies = 1 + extra / period;
        size_t remaining = records->size - (size_t)offset;
        size_t span = remaining / copies;
        if (!span || remaining % copies || offset + span <= out[count - 1]) return -2;
        for (size_t i = 1; i < copies; ++i)
            if (memcmp(records->data + offset, records->data + offset + i * span, span))
                return -2;
        out[count] = offset + span;
        return 0;
    }
    if (spectrum && entries == count + 1) {
        out[count] = read_offset(index, count);
        if (out[count] > records->size) return -1;
        return 0;
    }
    if (!spectrum && entries != count) return -1;
    return spectrum;
}

IMS_API int64_t ims_decode_spectrum(const uint8_t *compressed, int64_t comp_len,
                                    int32_t count, uint64_t *out, int allow_tail) {
    if (!compressed || !out || comp_len <= 0 || count <= 0) return -4;
    if ((uint32_t)count > IMS_MAX_BINS || (uint64_t)comp_len > IMS_MAX_COMPRESSED) return -3;
    uint8_t *raw = NULL;
    /* A legal uint64 symbol uses at most 93 bits. Include legacy padding. */
    int64_t length = inflate_member(compressed, (size_t)comp_len,
                                    (size_t)count * 12u + 9u, allow_tail, &raw);
    if (length < 0) return length;
    int64_t result = ims_fib_decode(raw, (size_t)length, count, out);
    free(raw);
    return result;
}

IMS_API const char *ims_version(void) { return "ims_native 0.8.0 ABI3 (zlib " ZLIB_VERSION ")"; }
