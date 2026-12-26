// Optional CUDA 13 / nvCOMP 6 adapter. One instance per serial shard stage.
// No Python types cross this boundary. Only the compressed result is pinned.
#include <cuda_runtime.h>
#include <nvcomp/gzip.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
struct Unavailable : std::runtime_error {
    using std::runtime_error::runtime_error;
};

void check(cudaError_t status) {
    if (status == cudaSuccess) return;
    if (status == cudaErrorMemoryAllocation || status == cudaErrorNoDevice ||
        status == cudaErrorInsufficientDriver) {
        // A recovered allocation failure must not poison the next kernel check.
        cudaGetLastError();
        throw Unavailable(cudaGetErrorString(status));
    }
    throw std::runtime_error(cudaGetErrorString(status));
}

void check(nvcompStatus_t status) {
    if (status != nvcompSuccess) {
        throw std::runtime_error("nvCOMP gzip call failed with status " + std::to_string(status));
    }
}

template<class T, bool pinned = false>
struct Buffer {
    T* ptr = nullptr;
    size_t capacity = 0;
    Buffer() = default;
    Buffer(const Buffer&) = delete;
    ~Buffer() { clear(); }

    void clear() {
        if (ptr) {
            if constexpr (pinned) cudaFreeHost(ptr);
            else cudaFree(ptr);
        }
        ptr = nullptr;
        capacity = 0;
    }

    void reserve(size_t n) {
        if (n <= capacity) return;
        clear();
        if constexpr (pinned) check(cudaMallocHost(&ptr, n * sizeof(T)));
        else check(cudaMalloc(&ptr, n * sizeof(T)));
        capacity = n;
    }
};

struct Box { int32_t x, y, z, w, h, d; };
static_assert(sizeof(Box) == 6 * sizeof(int32_t));

__global__ void tile(const uint16_t* image, size_t nx, size_t ny, const Box* boxes,
                     size_t count, uint16_t* chunks, size_t stride) {
    // Each warp copies one X-contiguous row. Edge chunks have no padding.
    for (size_t i = blockIdx.y; i < count; i += gridDim.y) {
        Box b = boxes[i];
        int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
        for (; row < b.h * b.d; row += gridDim.x * (blockDim.x / 32)) {
            size_t start = ((b.z + row / b.h) * ny + b.y + row % b.h) * nx + b.x;
            for (int x = threadIdx.x % 32; x < b.w; x += 32)
                chunks[i * stride + row * b.w + x] = image[start + x];
        }
    }
}

struct Encoder {
    cudaStream_t stream = nullptr;
    Buffer<uint16_t> image, chunks;
    Buffer<Box> boxes;
    Buffer<void*> inputs, outputs;
    Buffer<size_t> sizes, lengths;
    Buffer<nvcompStatus_t> status;
    Buffer<unsigned char> compressed, scratch;
    Buffer<unsigned char, true> host;
    std::vector<void*> src, dst;
    std::vector<size_t> raw;
    std::vector<nvcompStatus_t> results;

    ~Encoder() {
        if (stream) {
            cudaStreamSynchronize(stream);
            cudaStreamDestroy(stream);
        }
    }

    void encode(const uint16_t* pixels, size_t nx, size_t ny, size_t nz,
                const Box* layout, size_t count, size_t limit, size_t* lengths_out) {
        if (!stream) {
            auto rc = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
            if (rc != cudaSuccess) throw Unavailable(cudaGetErrorString(rc));
        }
        raw.resize(count);
        for (size_t i = 0; i < count; ++i) {
            const auto& b = layout[i];
            if (b.x < 0 || b.y < 0 || b.z < 0 || b.w <= 0 || b.h <= 0 || b.d <= 0 ||
                size_t(b.x) + b.w > nx || size_t(b.y) + b.h > ny || size_t(b.z) + b.d > nz)
                throw std::runtime_error("invalid CloudVolume chunk bounds");
            raw[i] = size_t(b.w) * b.h * b.d * sizeof(uint16_t);
        }

        auto opts = nvcompBatchedGzipCompressDefaultOpts;
        opts.algorithm = 0;  // Entropy-only gzip, highest throughput.
        size_t max_bytes = *std::max_element(raw.begin(), raw.end());
        size_t pitch, temp;
        check(nvcompBatchedGzipCompressGetMaxOutputChunkSize(max_bytes, opts, &pitch));
        check(nvcompBatchedGzipCompressGetTempSize(count, max_bytes, opts, &temp,
                                                  nx * ny * nz * sizeof(uint16_t), stream));
        // Align each device slot even when every chunk is clipped.
        auto align = [](size_t bytes) { return (bytes + 255) & ~size_t(255); };
        pitch = align(pitch);
        size_t stride = align(max_bytes) / sizeof(uint16_t);
        image.reserve(nx * ny * nz);
        chunks.reserve(count * stride);
        compressed.reserve(count * pitch);
        scratch.reserve(std::max(temp, size_t(1)));
        boxes.reserve(count);
        inputs.reserve(count);
        outputs.reserve(count);
        sizes.reserve(count);
        lengths.reserve(count);
        status.reserve(count);
        src.resize(count);
        dst.resize(count);
        results.resize(count);
        for (size_t i = 0; i < count; ++i) {
            src[i] = chunks.ptr + i * stride;
            dst[i] = compressed.ptr + i * pitch;
        }

        auto upload = [&](auto* device, const auto* cpu, size_t n) {
            check(cudaMemcpyAsync(device, cpu, n * sizeof(*device), cudaMemcpyHostToDevice, stream));
        };
        upload(image.ptr, pixels, nx * ny * nz);
        upload(boxes.ptr, layout, count);
        upload(inputs.ptr, src.data(), count);
        upload(outputs.ptr, dst.data(), count);
        upload(sizes.ptr, raw.data(), count);
        tile<<<dim3(128, std::min(count, size_t(65535))), 256, 0, stream>>>(
            image.ptr, nx, ny, boxes.ptr, count, chunks.ptr, stride);
        check(cudaGetLastError());
        check(nvcompBatchedGzipCompressAsync(inputs.ptr, sizes.ptr, max_bytes, count, scratch.ptr, temp,
                                            outputs.ptr, lengths.ptr, opts, status.ptr, stream));
        check(cudaMemcpyAsync(lengths_out, lengths.ptr, count * sizeof(size_t), cudaMemcpyDeviceToHost, stream));
        check(cudaMemcpyAsync(results.data(), status.ptr, count * sizeof(nvcompStatus_t),
                              cudaMemcpyDeviceToHost, stream));
        check(cudaStreamSynchronize(stream));

        size_t total = 0;
        for (size_t i = 0; i < count; ++i) {
            check(results[i]);
            if (!lengths_out[i] || lengths_out[i] > pitch)
                throw std::runtime_error("invalid nvCOMP output length");
            if (lengths_out[i] > limit - total) throw Unavailable("pinned output exceeds the size limit");
            total += lengths_out[i];
        }
        // Reserve the actual compressed bytes, rounded up for reuse across shards.
        constexpr size_t block = 8 << 20;
        host.reserve(std::min(limit, ((total + block - 1) / block) * block));
        size_t offset = 0;
        for (size_t i = 0; i < count; ++i) {
            check(cudaMemcpyAsync(host.ptr + offset, dst[i], lengths_out[i], cudaMemcpyDeviceToHost, stream));
            offset += lengths_out[i];
        }
        check(cudaStreamSynchronize(stream));
    }
};
}  // namespace

extern "C" void* mct_gzip_create() { return new (std::nothrow) Encoder; }
extern "C" void mct_gzip_destroy(void* handle) { delete static_cast<Encoder*>(handle); }

// On success the host buffer is borrowed until the next encode or destroy.
// Drain outstanding copies before Python can release the input or metadata.
extern "C" int mct_gzip_encode(void* handle, const uint16_t* pixels,
        size_t nx, size_t ny, size_t nz, const int32_t* geometry, size_t count,
        size_t limit, size_t* lengths, unsigned char** host, char* error, size_t error_size) {
    if (!handle || !count) {
        std::snprintf(error, error_size, "closed encoder or empty chunk layout");
        return 2;
    }
    auto* encoder = static_cast<Encoder*>(handle);
    auto* layout = reinterpret_cast<const Box*>(geometry);
    try {
        encoder->encode(pixels, nx, ny, nz, layout, count, limit, lengths);
        *host = encoder->host.ptr;
        return 0;
    } catch (const std::exception& e) {
        if (encoder->stream) cudaStreamSynchronize(encoder->stream);
        std::snprintf(error, error_size, "%s", e.what());
        return dynamic_cast<const Unavailable*>(&e) ? 1 : 2;
    }
}
