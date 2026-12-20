#ifndef ABACUS_LR_GAMMA_TRANSFORM_DDLA_H
#define ABACUS_LR_GAMMA_TRANSFORM_DDLA_H
#include "gamma_project_ddla.h"
#include "source_base/parallel_blkcyc.h"
#include "source_base/parallel_reduce.h"
#include "source_base/parallel_common.h"
#include "source_base/timer.h"
#include <algorithm>
#include <climits>
#include <cstdlib>
#include <cstring>

namespace LR
{
namespace GammaTransform
{
using Matrix = std::vector<double>;

// Store the two narrow factors on the host, keeping the AO square distributed.
// The first nocc columns of C belong to the occupied space. Extract by global
// column index so the virtual window may begin inside a block.
inline Matrix collect(const double* values, const Parallel_Blkcyclic& layout, int m, int n)
{
    Matrix all(static_cast<std::size_t>(m) * n, 0.);
    for (int col = 0; col < layout.ncloc() && layout.icglb(col) < n; ++col)
    {
        const int start = m * layout.icglb(col);
        for (int row = 0; row < layout.nrloc(); ++row)
        {
            all[start + layout.irglb(row)] = values[col * layout.nrloc() + row];
        }
    }
    Parallel_Reduce::reduce_all(all.data(), all.size());
    return all;
}

inline Matrix select(const Matrix& all, int ld, int cols, const std::vector<int>& rows)
{
    Matrix packed(rows.size() * cols);
    for (int j = 0; j < cols; ++j)
    {
        for (std::size_t i = 0; i < rows.size(); ++i)
        {
            packed[j * rows.size() + i] = all[j * ld + rows[i]];
        }
    }
    return packed;
}

inline Matrix multiply(ddla::DdlaHandle_t handle, char a, char b, int m, int n, int k,
                       const double* left, const double* right)
{
    const std::size_t l = static_cast<std::size_t>(m) * k;
    const std::size_t r = static_cast<std::size_t>(n) * k;
    Matrix product(static_cast<std::size_t>(m) * n, 0.);
    if (!m || !n || !k) return product;
    ddla::vector<double> buf(handle, l + r + product.size());
    double* dl = buf.data();
    double* dr = dl + l;
    double* dst = dr + r;
    ddla::DDLA_CHECK(ddla::ddlaMemcpy(handle, dl, left, l * sizeof(double)));
    ddla::DDLA_CHECK(ddla::ddlaMemcpy(handle, dr, right, r * sizeof(double)));
    ddla::gemm(handle, a, b, m, n, k, 1., dl, a == 'N' ? m : k, dr, b == 'N' ? k : n, 0., dst, m);
    ddla::DDLA_CHECK(ddla::ddlaMemcpy(handle, product.data(), dst, product.size() * sizeof(double)));
    ddla::DDLA_CHECK(ddla::ddlaSynchronize(handle));
    return product;
}

inline Matrix combine(const Matrix& partial, int m, int n, const std::vector<int>& rows)
{
    Matrix all(static_cast<std::size_t>(m) * n, 0.);
    for (int j = 0; j < n; ++j)
    {
        for (std::size_t i = 0; i < rows.size(); ++i)
        {
            all[j * m + rows[i]] = partial[j * rows.size() + i];
        }
    }
    Parallel_Reduce::reduce_all(all.data(), all.size());
    return all;
}

inline bool transform(bool forward, const double* input, double* output, const double* c,
                      const Parallel_Blkcyclic& pc, const Parallel_Blkcyclic& px,
                      const Parallel_Blkcyclic& pa, int naos, int occ, int virt, double scale, bool add)
{
    const char* flag = std::getenv("ABACUS_LR_DDLA_TRANSFORM");
    if (!flag || std::strcmp(flag, "1") != 0
        || Parallel_Common::comm_size(pc.comm()) != Parallel_Common::comm_size(MPI_COMM_WORLD)
        || pc.ictxt() != pa.ictxt()
        || pc.ictxt() != px.ictxt() || pc.nb() != pa.nb() || pc.nrglb() != naos
        || pc.ncglb() < occ + virt || pa.nrglb() != naos || pa.ncglb() != naos
        || px.nrglb() != virt || px.ncglb() != occ || occ <= 0 || virt <= 0
        || naos <= 0 || naos > INT_MAX / naos || std::max(naos,virt) > INT_MAX / occ)
    {
        return false;
    }
    ModuleBase::timer::Scope timer("LR", forward ? "ddla_dm" : "ddla_ao");
    GammaProjection::LocalHandle ctx;
    ddla::DDLA_CHECK(ddla::ddlaInit(ctx.value, ddla::DdlaBackend::GPU));
    int devices = 0;
    ddla::DDLA_CHECK(ddla::ddlaGetDeviceCount(ctx.value, &devices));
    if (devices != 1) throw std::runtime_error("LR DDLA transform requires one visible GPU per rank");
    ddla::DDLA_CHECK(ddla::ddlaSetCommunication(ctx.value, ddla::DdlaCommunication::MPI));
    ddla::DDLA_CHECK(ddla::ddlaSet(ctx.value, MPI_COMM_SELF));
    std::vector<int> rows;
    std::vector<int> cols;
    std::vector<int> virtuals;
    for (int i = 0; i < pa.nrloc(); ++i) rows.push_back(pa.irglb(i));
    for (int i = 0; i < pa.ncloc(); ++i) cols.push_back(pa.icglb(i));
    int start = 0;
    for (int j = 0; j < pc.ncloc(); ++j)
    {
        const int v = pc.icglb(j) - occ;
        if (v < 0) ++start;
        else if (v < virt) virtuals.push_back(v);
    }
    const int nr = rows.size();
    const int nc = cols.size();
    const int nv = virtuals.size();
    const double* cv = nv && nr ? c + start * nr : nullptr;
    const Matrix co = select(collect(c, pc, naos, occ), naos, occ, cols);
    if (forward)
    {
        // (C_v X) C_o^T, with the occupied dimension as the internal index.
        const Matrix x = select(collect(input, px, virt, occ), virt, occ, virtuals);
        const Matrix y = multiply(ctx.value, 'N', 'N', nr, occ, nv, cv, x.data());
        const Matrix yr = select(combine(y, naos, occ, rows), naos, occ, rows);
        const Matrix dm = multiply(ctx.value, 'N', 'T', nr, nc, occ, yr.data(), co.data());
        for (std::size_t i = 0; i < dm.size(); ++i) output[i] = scale * dm[i];
    }
    else
    {
        // C_v^T (V C_o). Retain all directed entries of V.
        const Matrix y = multiply(ctx.value, 'N', 'N', nr, occ, nc, input, co.data());
        const Matrix yr = select(combine(y, naos, occ, rows), naos, occ, rows);
        const Matrix z = multiply(ctx.value, 'T', 'N', nv, occ, nr, cv, yr.data());
        const Matrix h = combine(z, virt, occ, virtuals);
        for (int j = 0; j < px.ncloc(); ++j)
        {
            for (int i = 0; i < px.nrloc(); ++i)
            {
                const int k = j * px.nrloc() + i;
                output[k] = (add ? output[k] : 0.) + scale * h[px.icglb(j) * virt + px.irglb(i)];
            }
        }
    }
    return true;
}
}
}
#endif
