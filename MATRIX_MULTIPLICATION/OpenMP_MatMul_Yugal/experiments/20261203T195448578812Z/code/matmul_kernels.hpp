#pragma once

#include "common.hpp"
#include <cstddef>

// Use multiply() below as the entry point.
// It resets C before calling any implementation.

// 1. Sequential baseline: one dot product per output.
inline void matmul_seq_ijk(
    const Matrix& a, const Matrix& b, Matrix& c, int n)
{
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j)
        {
            float sum = 0.0f;

            for (int k = 0; k < n; ++k)
            {
                sum +=
                    a[static_cast<std::size_t>(i) * n + k] *
                    b[static_cast<std::size_t>(k) * n + j];
            }

            c[static_cast<std::size_t>(i) * n + j] = sum;
        }
    }
}

// 2. Same arithmetic, with independent rows divided among threads.
inline void matmul_omp_ijk(
    const Matrix& a, const Matrix& b, Matrix& c, int n)
{
    #pragma omp parallel for default(none) \
        shared(a, b, c) firstprivate(n) schedule(static)
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j)
        {
            float sum = 0.0f;

            for (int k = 0; k < n; ++k)
            {
                sum +=
                    a[static_cast<std::size_t>(i) * n + k] *
                    b[static_cast<std::size_t>(k) * n + j];
            }

            c[static_cast<std::size_t>(i) * n + j] = sum;
        }
    }
}

// 3. Reordered loops: inner j accesses contiguous B and C elements.
inline void matmul_seq_ikj(
    const Matrix& a, const Matrix& b, Matrix& c, int n)
{
    for (int i = 0; i < n; ++i)
    {
        for (int k = 0; k < n; ++k)
        {
            const float value =
                a[static_cast<std::size_t>(i) * n + k];

            for (int j = 0; j < n; ++j)
            {
                c[static_cast<std::size_t>(i) * n + j] +=
                    value *
                    b[static_cast<std::size_t>(k) * n + j];
            }
        }
    }
}

// 4. Reordered loops with one thread owning each complete output row.
inline void matmul_omp_ikj(
    const Matrix& a, const Matrix& b, Matrix& c, int n)
{
    #pragma omp parallel for default(none) \
        shared(a, b, c) firstprivate(n) schedule(static)
    for (int i = 0; i < n; ++i)
    {
        for (int k = 0; k < n; ++k)
        {
            const float value =
                a[static_cast<std::size_t>(i) * n + k];

            for (int j = 0; j < n; ++j)
            {
                c[static_cast<std::size_t>(i) * n + j] +=
                    value *
                    b[static_cast<std::size_t>(k) * n + j];
            }
        }
    }
}

// 5. Sequential blocking.
// min() bounds handle dimensions not divisible by the tile size.
inline void matmul_blocked_seq(
    const Matrix& a, const Matrix& b, Matrix& c,
    int n, int tile)
{
    for (int ii = 0; ii < n; ii += tile)
    {
        for (int jj = 0; jj < n; jj += tile)
        {
            for (int kk = 0; kk < n; kk += tile)
            {
                for (int i = ii; i < std::min(ii + tile, n); ++i)
                {
                    for (int k = kk; k < std::min(kk + tile, n); ++k)
                    {
                        const float value =
                            a[static_cast<std::size_t>(i) * n + k];

                        for (int j = jj; j < std::min(jj + tile, n); ++j)
                        {
                            c[static_cast<std::size_t>(i) * n + j] +=
                                value *
                                b[static_cast<std::size_t>(k) * n + j];
                        }
                    }
                }
            }
        }
    }
}

// 6. Parallel blocking.
// Each ii iteration owns a disjoint group of complete output rows.
inline void matmul_blocked_omp(
    const Matrix& a, const Matrix& b, Matrix& c,
    int n, int tile)
{
    #pragma omp parallel for default(none) \
        shared(a, b, c) firstprivate(n, tile) schedule(static)
    for (int ii = 0; ii < n; ii += tile)
    {
        for (int jj = 0; jj < n; jj += tile)
        {
            for (int kk = 0; kk < n; kk += tile)
            {
                for (int i = ii; i < std::min(ii + tile, n); ++i)
                {
                    for (int k = kk; k < std::min(kk + tile, n); ++k)
                    {
                        const float value =
                            a[static_cast<std::size_t>(i) * n + k];

                        for (int j = jj; j < std::min(jj + tile, n); ++j)
                        {
                            c[static_cast<std::size_t>(i) * n + j] +=
                                value *
                                b[static_cast<std::size_t>(k) * n + j];
                        }
                    }
                }
            }
        }
    }
}

// Common entry point: reset the output and select the algorithm.
// The benchmark timer will include this reset for every method.
inline void multiply(
    const Matrix& a, const Matrix& b, Matrix& c,
    int n, int method, int tile)
{
    if (n <= 0 || tile <= 0 || method < 0 || method > 5)
    {
        throw std::runtime_error("Invalid multiplication configuration.");
    }

    std::fill(c.begin(), c.end(), 0.0f);

    switch (method)
    {
        case 0: matmul_seq_ijk(a, b, c, n); break;
        case 1: matmul_omp_ijk(a, b, c, n); break;
        case 2: matmul_seq_ikj(a, b, c, n); break;
        case 3: matmul_omp_ikj(a, b, c, n); break;
        case 4: matmul_blocked_seq(a, b, c, n, tile); break;
        case 5: matmul_blocked_omp(a, b, c, n, tile); break;
    }
}