#ifndef ABACUS_LR_GAMMA_PAIR_PROJECTION_H
#define ABACUS_LR_GAMMA_PAIR_PROJECTION_H

#include "source_base/module_external/blas_connector.h"
#include "source_lcao/module_ri/gdla_exchange.h"

#if defined(__DDLA) && defined(__ROCM)
#include "gamma_project_ddla.h"
#include <cstdlib>
#include <cstring>
#include <type_traits>
#endif
#include <cstddef>
#include <vector>

namespace LR
{
namespace GammaProjection
{
// A GDLA rank owns a Cartesian product of atom rows and columns. Compress
// missing atom lines too, but leave holes within the rectangle at zero.
struct Axis
{
    explicit Axis(int atoms) : offset(atoms, -1) {}
    std::vector<int> offset;
    std::vector<int> indices;

    void append(int atom, int first, int count)
    {
        if (offset[atom] >= 0) return;
        offset[atom] = static_cast<int>(indices.size());
        for (int i = 0; i < count; ++i) indices.push_back(first + i);
    }

    template <typename T>
    std::vector<T> gather(const T* coefficients, int naos, int bands) const
    {
        const std::size_t size = indices.size();
        std::vector<T> packed(size * bands);
        for (int band = 0; band < bands; ++band)
        {
            const T* src = coefficients + static_cast<std::size_t>(band) * naos;
            T* dst = packed.data() + band * size;
            for (std::size_t i = 0; i < size; ++i) dst[i] = src[indices[i]];
        }
        return packed;
    }
};

// Project the directed contributions locally. Only the final MO matrix
// needs a reduction, including ranks on which the exchange map is empty.
template <typename T>
void project(const typename GdlaExchange<T>::Blocks& blocks, const int* first, int atoms, int naos,
             const T* left, int nleft, const T* right, int nright, double scale, T* result)
{
    using Blocks = typename GdlaExchange<T>::Blocks;
    Axis rows(atoms);
    Axis cols(atoms);
    for (const typename Blocks::value_type& row : blocks)
    {
        for (const typename Blocks::mapped_type::value_type& pair : row.second)
        {
            const int j = pair.first.first;
            rows.append(row.first, first[row.first], pair.second.shape[0]);
            cols.append(j, first[j], pair.second.shape[1]);
        }
    }
    const int m = static_cast<int>(rows.indices.size());
    const int n = static_cast<int>(cols.indices.size());
    if (!m || !n || !nleft || !nright) return;
    std::vector<T> h(static_cast<std::size_t>(m) * n);
    for (const typename Blocks::value_type& row : blocks)
    {
        const int start = rows.offset[row.first];
        for (const typename Blocks::mapped_type::value_type& pair : row.second)
        {
            const int col = cols.offset[pair.first.first];
            const RI::Tensor<T>& block = pair.second;
            for (std::size_t j = 0; j < block.shape[1]; ++j)
            {
                for (std::size_t i = 0; i < block.shape[0]; ++i)
                {
                    h[(col + j) * m + start + i] = block(i, j);
                }
            }
        }
    }
    const std::vector<T> l = cols.gather(left, naos, nleft);
    const std::vector<T> r = rows.gather(right, naos, nright);
#if defined(__DDLA) && defined(__ROCM)
    if constexpr (std::is_same<T, double>::value)
    {
        const char* request = std::getenv("ABACUS_LR_DDLA_PROJECT");
        if (request && std::strcmp(request, "1") == 0)
        {
            project_ddla(h, l, r, m, n, nleft, nright, scale, result);
            return;
        }
    }
#endif
    std::vector<T> tmp(static_cast<std::size_t>(m) * nleft);
    BlasConnector::gemm_cm('N', 'N', m, nleft, n, T(1), h.data(), m, l.data(), n, T(0), tmp.data(), m);
    BlasConnector::gemm_cm('T', 'N', nright, nleft, m, T(scale), r.data(), m, tmp.data(), m, T(0), result, nright);
}
} // namespace GammaProjection
} // namespace LR
#endif
