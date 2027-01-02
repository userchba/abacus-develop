#include "source_estate/module_dm/density_matrix.h"
#include "source_estate/module_dm/dm_from_psi.h"

#include "gtest/gtest.h"
#include "source_base/matrix.h"
#include "source_base/vector3.h"
#include "source_basis/module_ao/parallel_orbitals.h"
#include "source_psi/psi.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <vector>

#ifdef __MPI
#include <mpi.h>
#endif

/************************************************
 *  unit test of module_dm/dm_from_psi.cpp
 ***********************************************/

/**
 * - Tested Functions:
 *   - module_dm::dm_from_psi() for both double (Gamma) and std::complex<double>
 *     (multi-k) wavefunctions against direct summation over all bands.
 *   - Trailing empty bands (zero weights) omitted from the GEMM inner dimension,
 *     an empty band between occupied bands, and an all-empty k-point that must
 *     still overwrite pre-existing nonzero entries in DensityMatrix.
 */

namespace
{

struct DmCase
{
    int nlocal;
    int nbands;
    int nb;
    int nk;
};

double scalar_from_key(const std::uint64_t key)
{
    const std::uint64_t mixed = (key * 6364136223846793005ULL + 1442695040888963407ULL) >> 33;
    return static_cast<double>(mixed) / static_cast<double>(1ULL << 31) - 1.0;
}

template <typename T>
T matrix_value(const std::uint64_t key);

template <>
double matrix_value<double>(const std::uint64_t key)
{
    return scalar_from_key(key);
}

template <>
std::complex<double> matrix_value<std::complex<double>>(const std::uint64_t key)
{
    return std::complex<double>(scalar_from_key(key), scalar_from_key(key + 17ULL));
}

template <typename T>
T wfc_value(const std::uint64_t ik, const std::uint64_t iband, const std::uint64_t ibasis)
{
    return matrix_value<T>((ik * 1000003ULL + iband) * 1000003ULL + ibasis);
}

double conjugate(const double x)
{
    return x;
}

std::complex<double> conjugate(const std::complex<double>& x)
{
    return std::conj(x);
}

void init_orbitals(Parallel_Orbitals& pv, const DmCase& dc)
{
#ifdef __MPI
    ASSERT_EQ(pv.para_2d().init(dc.nlocal, dc.nlocal, dc.nb, MPI_COMM_WORLD, false), 0);
    std::ofstream ofs_running;
    std::ofstream ofs_warning;
    ASSERT_EQ(pv.set_wfc_and_mo_sizes(dc.nbands, ofs_running, ofs_warning), 0);
    pv.set_wfc_and_mo_layouts(dc.nlocal, dc.nbands);
#else
    pv.para_2d().set_serial(dc.nlocal, dc.nlocal);
#endif
}

template <typename T>
psi::Psi<T> make_wfc(const Parallel_Orbitals& pv, const DmCase& dc)
{
    const int nrow = pv.para_2d().nrloc();
#ifdef __MPI
    const int ncol = pv.wfc_layout().ncloc();
#else
    const int ncol = dc.nbands;
#endif
    psi::Psi<T> wfc(dc.nk, ncol, nrow, nrow, true);
    for (int ik = 0; ik < dc.nk; ++ik)
    {
        wfc.fix_k(ik);
        T* block = wfc.get_pointer();
        for (int ib = 0; ib < ncol; ++ib)
        {
#ifdef __MPI
            const int iband_int = pv.wfc_layout().icglb(ib);
#else
            const int iband_int = ib;
#endif
            const std::uint64_t iband = static_cast<std::uint64_t>(iband_int);
            for (int iw = 0; iw < nrow; ++iw)
            {
#ifdef __MPI
                const int ibasis_int = pv.para_2d().irglb(iw);
#else
                const int ibasis_int = iw;
#endif
                const std::uint64_t ibasis = static_cast<std::uint64_t>(ibasis_int);
                const std::size_t idx = static_cast<std::size_t>(ib) * static_cast<std::size_t>(nrow) + iw;
                block[idx] = wfc_value<T>(static_cast<std::uint64_t>(ik), iband, ibasis);
            }
        }
    }
    return wfc;
}

// Band 1 and trailing bands are empty; k-point 2 has zero weight on every band.
ModuleBase::matrix make_wg(const DmCase& dc)
{
    ModuleBase::matrix wg(dc.nk, dc.nbands);
    for (int ik = 0; ik < dc.nk; ++ik)
    {
        const int occupied = (ik == 2) ? 0 : (dc.nbands / (ik + 2) + 1);
        for (int ib = 0; ib < dc.nbands; ++ib)
        {
            const bool is_occupied = (ib < occupied && ib != 1);
            wg(ik, ib) = is_occupied ? (2.0 - 2.0 * ib / dc.nbands) / (ik + 1) : 0.0;
        }
    }
    return wg;
}

template <typename T>
std::vector<T> summed_dmk(const Parallel_Orbitals& pv,
                          const DmCase& dc,
                          const ModuleBase::matrix& wg,
                          const int ik)
{
    const int nrow = pv.para_2d().nrloc();
    const int ncol = pv.para_2d().ncloc();
    std::vector<T> dmk(static_cast<std::size_t>(nrow) * static_cast<std::size_t>(ncol), T(0.0));
    for (int ib = 0; ib < dc.nbands; ++ib)
    {
        const double weight = wg(ik, ib);
        if (weight == 0.0)
        {
            continue;
        }
        for (int jl = 0; jl < ncol; ++jl)
        {
#ifdef __MPI
            const int jg_int = pv.para_2d().icglb(jl);
#else
            const int jg_int = jl;
#endif
            const T right = weight * conjugate(wfc_value<T>(static_cast<std::uint64_t>(ik),
                                                            static_cast<std::uint64_t>(ib),
                                                            static_cast<std::uint64_t>(jg_int)));
            for (int il = 0; il < nrow; ++il)
            {
#ifdef __MPI
                const int ig_int = pv.para_2d().irglb(il);
#else
                const int ig_int = il;
#endif
                const T left = wfc_value<T>(static_cast<std::uint64_t>(ik),
                                            static_cast<std::uint64_t>(ib),
                                            static_cast<std::uint64_t>(ig_int));
                const std::size_t idx = static_cast<std::size_t>(jl) * static_cast<std::size_t>(nrow) + il;
                dmk[idx] += left * right;
            }
        }
    }
    return dmk;
}

template <typename TK>
void check_case(const DmCase& dc)
{
    Parallel_Orbitals pv;
    init_orbitals(pv, dc);

    const std::vector<ModuleBase::Vector3<double>> kvec(dc.nk, ModuleBase::Vector3<double>(0.0, 0.0, 0.0));
    module_dm::DensityMatrix<TK, double> dm(&pv, 1, kvec, dc.nk, 1);

    const std::size_t block_size
        = static_cast<std::size_t>(pv.para_2d().nrloc()) * static_cast<std::size_t>(pv.para_2d().ncloc());
    for (int ik = 0; ik < dc.nk; ++ik)
    {
        TK* ptr = dm.get_dmk_ptr(ik);
        std::fill(ptr, ptr + block_size, TK(3.25));
    }

    const psi::Psi<TK> wfc = make_wfc<TK>(pv, dc);
    const ModuleBase::matrix wg = make_wg(dc);
    module_dm::dm_from_psi(&pv, wg, wfc, dm);

    double max_err = 0.0;
    for (int ik = 0; ik < dc.nk; ++ik)
    {
        const std::vector<TK> expected = summed_dmk<TK>(pv, dc, wg, ik);
        const TK* actual = dm.get_dmk_ptr(ik);
        for (std::size_t i = 0; i < block_size; ++i)
        {
            const double diff = std::abs(actual[i] - expected[i]);
            max_err = std::max(max_err, diff);
        }
    }
    const double tol = 1e-12 * dc.nbands;
    EXPECT_LT(max_err, tol);
}

} // namespace

TEST(DmFromPsiTest, RealSkipsTrailingEmptyBands)
{
    const DmCase dc{18, 12, 3, 3};
    check_case<double>(dc);
}

TEST(DmFromPsiTest, ComplexSkipsTrailingEmptyBands)
{
    const DmCase dc{18, 14, 3, 4};
    check_case<std::complex<double>>(dc);
}

int main(int argc, char** argv)
{
#ifdef __MPI
    MPI_Init(&argc, &argv);
#endif
    testing::InitGoogleTest(&argc, argv);
    const int result = RUN_ALL_TESTS();
#ifdef __MPI
    MPI_Finalize();
#endif
    return result;
}
