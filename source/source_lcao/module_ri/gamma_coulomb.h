#ifndef ABACUS_GAMMA_COULOMB_H
#define ABACUS_GAMMA_COULOMB_H

#include "lri_cv.h"
#include <algorithm>
#include <array>
#include <map>
#include <utility>
#include <vector>

namespace ExxLriDetail
{
// Match RI_Tools::cal_period's order. The first image may alias the integral
// cache or a different atom pair, so never accumulate into its shared buffer.
template <class T>
void add_gamma_image(RI::Tensor<T>& sum, const RI::Tensor<T>& image)
{
    sum = sum.empty() ? image : sum + image;
}

template <class T>
void add_gamma_image(std::array<RI::Tensor<T>, 3>& sum, const std::array<RI::Tensor<T>, 3>& image)
{
    for (int axis = 0; axis < 3; ++axis)
    {
        add_gamma_image(sum[axis], image[axis]);
    }
}

using GammaNeighbor = std::pair<int, std::array<int, 3>>;
template <class Block>
using GammaRows = std::map<int, std::map<GammaNeighbor, Block>>;

template <class Block>
void fold_gamma_rows(const GammaRows<Block>& batch, GammaRows<Block>& output)
{
    for (const typename GammaRows<Block>::value_type& row : batch)
    {
        std::map<GammaNeighbor, Block>& folded = output[row.first];
        for (const std::pair<const GammaNeighbor, Block>& item : row.second)
        {
            add_gamma_image(folded[{item.first.first, {0, 0, 0}}], item.second);
        }
    }
}

// Only for single-point Gamma with a single short-range channel. Preserve
// every local image until its contribution is added; screening and inter-rank
// reduction are still the consumers' responsibility. Raw image values needed
// for the three-centre fit can be regenerated from the radial tables.
template <class T>
void gamma_coulomb(LRI_CV<T>& cv, const UnitCell& cell, const std::vector<int>& rows,
                   const std::vector<GammaNeighbor>& neighbors, bool derivatives,
                   GammaRows<RI::Tensor<T>>& v, GammaRows<std::array<RI::Tensor<T>, 3>>& dv)
{
    constexpr std::size_t chunk = 4;
    for (std::size_t begin = 0; begin < rows.size(); begin += chunk)
    {
        const std::vector<int> batch(rows.begin() + begin, rows.begin() + std::min(begin + chunk, rows.size()));
        fold_gamma_rows(cv.cal_Vs(cell, batch, neighbors, {{"writable_Vws", true}}), v);
        cv.Vws.clear();
        if (derivatives)
        {
            fold_gamma_rows(cv.cal_dVs(cell, batch, neighbors, {{"writable_dVws", true}}), dv);
            cv.dVws.clear();
        }
    }
}
} // namespace ExxLriDetail
#endif
