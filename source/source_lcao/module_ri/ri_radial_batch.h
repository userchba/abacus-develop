#pragma once

#ifdef __CUDA
#include "source_base/module_device/device.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#endif

namespace RiRadial
{
bool enabled();

// The permuted ABF path has private tables. Select the existing CUDA
// quadrature independently of the exchange contraction backend.
inline bool cuda_enabled()
{
#ifdef __CUDA
    const char* batch = std::getenv("ABACUS_RI_BATCH");
    if (batch && std::strcmp(batch, "1") == 0 && base_device::DeviceContext::instance().get_device_id() >= 0)
    {
        std::fprintf(stdout, "RI batch CUDA: using private radial tables\n");
        return true;
    }
#endif
    return false;
}

// Both the value and derivative use Simpson weights on an odd, uniform mesh.
// dk / 3 and the angular prefactors are applied when unpacking the result.
inline double weight(int i, int count)
{
    if (i == 0 || i == count - 1)
    {
        return 1.0;
    }
    return i % 2 == 0 ? 2.0 : 4.0;
}

inline void pack_row(int n, int l, const double* k, const double* lower, const double* current,
                     const double* upper, double* values, double* slopes)
{
    const double factor = l / (l + 1.0);
    for (int i = 0; i < n; ++i)
    {
        values[i] = current[i];
        const double gradient = l == 0 ? upper[i] : upper[i] - factor * lower[i];
        slopes[i] = gradient * k[i];
    }
}
} // namespace RiRadial
