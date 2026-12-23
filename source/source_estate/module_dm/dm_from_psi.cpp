#include "dm_from_psi.h"

#include <algorithm>
#include <cassert>
#include <complex>
#include <cstddef>
#include <exception>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

#include "source_base/module_external/blas_connector.h"
#include "source_base/module_external/ddla_linalg.h"
#include "source_base/timer.h"
#include "source_base/tool_quit.h"
#include "source_psi/psi.h"

#ifdef __MPI
#include "source_base/module_external/blacs_connector.h"
#include "source_base/module_external/scalapack_connector.h"

#include <mpi.h>
#endif

#ifdef __DDLA
#include "source_base/module_external/ddla_context.h"
#include "source_base/module_external/ddla_device.h"

#include <ddla/ddla.h>
#endif

#if (defined(__ROCM) || defined(__CUDA)) && defined(__MPI)
#include "source_hamilt/module_hcontainer/hcontainer_fold.h"

#include <cmath>
#include <cstdio>
#include <limits>
#endif

namespace module_dm
{
namespace
{
/**
 * @brief Build the weighted left factor C W of the density matrix.
 *
 * The local-to-global band mapping is taken verbatim from the historical
 * cal_dm implementation: ib_global advances monotonically while scanning
 * ParaV->icloc(). A local band whose global index does not fall
 * into the columns of wg keeps the legacy factor 1.0 instead of 0.0.
 *
 * @param ParaV orbital distribution, provides icloc()
 * @param wg band weights for the current k-point
 * @param ik k-point index; wfc must already be fixed to it
 * @param wfc wavefunction block of the current k-point
 * @param wg_wfc preallocated buffer of the same (nbands_local, nbasis_local) shape
 */
template <typename TK>
void fill_weighted_wfc(const Parallel_Orbitals* ParaV,
                       const ModuleBase::matrix& wg,
                       const int ik,
                       const psi::Psi<TK>& wfc,
                       psi::Psi<TK>& wg_wfc)
{
    const int nbands_local = wfc.get_nbands();
    const int nbasis_local = wfc.get_nbasis();

    // Resolve every per-band factor first: the global-band scan is serial.
    std::vector<double> factor(nbands_local, 1.0);
    int ib_global = 0;
    for (int ib_local = 0; ib_local < nbands_local; ++ib_local)
    {
        while (ib_local != ParaV->para_2d().icloc(ib_global))
        {
            ++ib_global;
            if (ib_global >= wg.nc)
            {
                break;
            }
        }
        if (ib_global < wg.nc)
        {
            factor[ib_local] = wg(ik, ib_global);
        }
    }

    // Copy and weight the selected wavefunction block in one pass.
    // get_pointer() addresses the block selected by the caller's fix_k(); using the
    // three-argument operator() here would always address k-point block 0.
    const TK* wfc_block = wfc.get_pointer();
    TK* wg_wfc_block = wg_wfc.get_pointer();
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int ib_local = 0; ib_local < nbands_local; ++ib_local)
    {
        // nbands_local*nbasis_local is about 2.8e10 for the issue #8342 case,
        // so the row offset must not be computed in int.
        const std::size_t offset = static_cast<std::size_t>(ib_local)
                                 * static_cast<std::size_t>(nbasis_local);
        const double factor_ib = factor[ib_local];
        for (int iw = 0; iw < nbasis_local; ++iw)
        {
            wg_wfc_block[offset + iw] = factor_ib * wfc_block[offset + iw];
        }
    }
}

/**
 * @brief Number of leading bands that the GEMM of k-point ik has to include
 *
 * The bands behind the last nonzero weight are empty and add nothing to
 * C W C^H. At least one band is kept, so that the GEMM still overwrites its
 * output, and all of them when wg has fewer columns than there are bands (the
 * legacy factor 1.0 of fill_weighted_wfc()). Collective over the grid of ParaV.
 *
 * @param nbands number of bands of the wavefunctions, over all processes
 */
int bands_in_dm(const Parallel_Orbitals* ParaV, const ModuleBase::matrix& wg, const int ik, const int nbands)
{
    int count = nbands;
    while (nbands <= wg.nc && count > 1 && wg(ik, count - 1) == 0.0)
    {
        --count;
    }
#ifdef __MPI
    // The GEMM needs the same count everywhere, also if the weights differ by roundoff.
    MPI_Allreduce(MPI_IN_PLACE, &count, 1, MPI_INT, MPI_MAX, ParaV->para_2d().comm());
#else
    (void)ParaV;
#endif
    return count;
}

#ifdef __MPI
/**
 * @brief Distributed GEMM: P = (C W) C^H
 *
 * The column-major wavefunction has basis rows and band columns. psi1 is the
 * weighted C W and psi2 is C; real wavefunctions need only the transpose.
 *
 * @param nbands number of leading bands to include, see bands_in_dm()
 * @param ddla LibDDLA handle bound to the grid of the matrices, or nullptr for ScaLAPACK
 */
template <typename TK>
void gemm_dm(const psi::Psi<TK>& psi1,
             const psi::Psi<TK>& psi2,
             TK* dm_out,
             const int* desc_psi,
             const int* desc_dm,
             const int nbands,
             const ModuleBase::DdlaContext* ddla)
{
    const bool is_real = std::is_same<TK, double>::value;
    const std::string timer_name = is_real ? "pdgemm" : "pzgemm";
    ModuleBase::timer::start("dmk_from_psi", timer_name);
    const TK one = 1.0;
    const TK zero = 0.0;
    const char n_char = 'N';
    const char adjoint = is_real ? 'T' : 'C';
    const int nlocal = desc_dm[2];
    ModuleBase::ddla_linalg::gemm(ddla,
                                  n_char,
                                  adjoint,
                                  nlocal,
                                  nlocal,
                                  nbands,
                                  one,
                                  psi1.get_pointer(),
                                  desc_psi,
                                  psi2.get_pointer(),
                                  desc_psi,
                                  zero,
                                  dm_out,
                                  desc_dm);
    ModuleBase::timer::end("dmk_from_psi", timer_name);
}
#else
/**
 * @brief Serial column-major density-matrix product of the leading nbands bands.
 */
void gemm_dm(const psi::Psi<double>& psi1, const psi::Psi<double>& psi2, double* dm_out, const int nbands)
{
    const double one_float = 1.0;
    const double zero_float = 0.0;
    const int one_int = 1;
    const char n_char = 'N';
    const char t_char = 'T';
    const int nlocal = psi1.get_nbasis();
    BlasConnector::gemm_cm(n_char,
                           t_char,
                           nlocal,
                           nlocal,
                           nbands,
                           one_float,
                           psi1.get_pointer(),
                           nlocal,
                           psi2.get_pointer(),
                           nlocal,
                           zero_float,
                           dm_out,
                           nlocal);
}

void gemm_dm(const psi::Psi<std::complex<double>>& psi1,
             const psi::Psi<std::complex<double>>& psi2,
             std::complex<double>* dm_out,
             const int nbands)
{
    const std::complex<double> one_complex = {1.0, 0.0};
    const std::complex<double> zero_complex = {0.0, 0.0};
    const int one_int = 1;
    const char n_char = 'N';
    const char c_char = 'C';
    const int nlocal = psi1.get_nbasis();
    BlasConnector::gemm_cm(n_char,
                           c_char,
                           nlocal,
                           nlocal,
                           nbands,
                           one_complex,
                           psi1.get_pointer(),
                           nlocal,
                           psi2.get_pointer(),
                           nlocal,
                           zero_complex,
                           dm_out,
                           nlocal);
}
#endif

/**
 * @brief Fill the weighted wavefunction buffer and run the DM GEMM for one k-point
 *
 * @param wg_wfc reusable scratch buffer, shape (1, nbands_local, nbasis_local)
 * @param ddla LibDDLA handle for the GEMM, or nullptr for ScaLAPACK (unused in serial builds)
 */
template <typename TK>
void dmk_from_psi_impl(const Parallel_Orbitals* ParaV,
                      const ModuleBase::matrix& wg,
                      const int ik,
                      const psi::Psi<TK>& wfc,
                      TK* dmk_out,
                      psi::Psi<TK>& wg_wfc,
                      const ModuleBase::DdlaContext* ddla)
{
    wfc.fix_k(ik);
    fill_weighted_wfc(ParaV, wg, ik, wfc, wg_wfc);
#ifdef __MPI
    const int nbands = bands_in_dm(ParaV, wg, ik, ParaV->desc_wfc[3]);
    gemm_dm(wg_wfc, wfc, dmk_out, ParaV->desc_wfc, ParaV->para_2d().desc(), nbands, ddla);
#else
    (void)ddla;
    gemm_dm(wg_wfc, wfc, dmk_out, bands_in_dm(ParaV, wg, ik, wfc.get_nbands()));
#endif
}

/**
 * @brief Every k-point block of DM on the host path, see dm_from_psi()
 *
 * @param ddla LibDDLA handle for the GEMMs, or nullptr for ScaLAPACK
 */
template <typename TK, typename TR>
void dm_from_psi_impl(const Parallel_Orbitals* ParaV,
                      const ModuleBase::matrix& wg,
                      const psi::Psi<TK>& wfc,
                      DensityMatrix<TK, TR>& DM,
                      const ModuleBase::DdlaContext* ddla)
{
    const int nbands_local = wfc.get_nbands();
    const int nbasis_local = wfc.get_nbasis();

    // Allocate the weighted-wavefunction scratch once and reuse it for every k-point.
    psi::Psi<TK> wg_wfc(1, nbands_local, nbasis_local, nbasis_local, true);

    for (int ik = 0; ik < wfc.get_nk(); ++ik)
    {
        TK* dmk_pointer = DM.get_dmk_ptr(ik);
        dmk_from_psi_impl(ParaV, wg, ik, wfc, dmk_pointer, wg_wfc, ddla);
    }
}

#ifdef __MPI
template <typename TK>
using ResidentMatrix = ModuleBase::ddla_linalg::ResidentMatrix<TK>;

/**
 * @brief Band factors of every k-point, factor[ik * nbands + ib]
 *
 * wg(ik, ib), and the legacy factor 1.0 for a band beyond the columns of wg,
 * as fill_weighted_wfc() resolves them.
 */
std::vector<double> band_factors(const ModuleBase::matrix& wg, const int nks, const int nbands)
{
    std::vector<double> factor(static_cast<std::size_t>(nks) * nbands, 1.0);
    for (int ik = 0; ik < nks; ++ik)
    {
        for (int ib = 0; ib < nbands && ib < wg.nc; ++ib)
        {
            factor[static_cast<std::size_t>(ik) * nbands + ib] = wg(ik, ib);
        }
    }
    return factor;
}

/**
 * @brief weighted = wfc * diag(factor), in the backend of wfc
 *
 * The resident counterpart of fill_weighted_wfc(). factor holds the factors
 * of all nbands global bands, factor_backend the same values in the memory of
 * the context of wfc (equal to factor without a context).
 */
template <typename TK>
void weight_resident_wfc(const ResidentMatrix<TK>& wfc,
                         const double* factor,
                         const double* factor_backend,
                         ResidentMatrix<TK>& weighted)
{
    const int* desc = wfc.desc();
    const int nlocal = desc[2];
    const int nbands = desc[3];
    const ModuleBase::DdlaContext* ddla = wfc.context();
    if (ddla == nullptr)
    {
        int nprow = 0;
        int npcol = 0;
        int myrow = 0;
        int mycol = 0;
        Cblacs_gridinfo(desc[1], &nprow, &npcol, &myrow, &mycol);
        const int nrow = numroc_(&desc[2], &desc[4], &myrow, &desc[6], &nprow);
        const int ncol = numroc_(&desc[3], &desc[5], &mycol, &desc[7], &npcol);
        const int lld = desc[8];
        const int nb = desc[5];
        const TK* source = wfc.data();
        TK* target = weighted.data();
        for (int jl = 0; jl < ncol; ++jl)
        {
            // Global band of local column jl.
            const int ib = ((jl / nb) * npcol + (mycol - desc[7] + npcol) % npcol) * nb + jl % nb;
            const double factor_ib = factor[ib];
            const std::size_t offset = static_cast<std::size_t>(jl) * lld;
            for (int il = 0; il < nrow; ++il)
            {
                target[offset + il] = factor_ib * source[offset + il];
            }
        }
        return;
    }
#ifdef __DDLA
    const ddla::DdlaHandle_t& handle = ddla->handle();
    const char right = 'R';
    const int unit_stride = 1;
    ddla::pdgmm(handle, right, nlocal, nbands, wfc.data(), desc, factor_backend, unit_stride, weighted.data(), desc);
#else
    (void)nlocal;
    (void)nbands;
    (void)factor_backend;
    ModuleBase::WARNING_QUIT("module_dm::dm_from_psi", "ABACUS is built without LibDDLA support!");
#endif
}

/**
 * @brief Every k-point block of DM from wavefunctions in the memory of their backend
 *
 * dmk = weighted * wfc^H with weighted = wfc diag(wg), see gemm_dm(); only
 * dmk is copied to the host.
 */
template <typename TK, typename TR>
void dm_from_resident_impl(const Parallel_Orbitals* ParaV,
                           const ModuleBase::matrix& wg,
                           const std::vector<ResidentMatrix<TK>>& wfc,
                           DensityMatrix<TK, TR>& DM)
{
    assert(ParaV != nullptr);
    ModuleBase::TITLE("elecstate", "dm_from_psi");
    ModuleBase::timer::start("elecstate", "dm_from_psi");
    if (wfc.empty())
    {
        ModuleBase::timer::end("elecstate", "dm_from_psi");
        return;
    }
    const ModuleBase::DdlaContext* ddla = wfc[0].context();
    const int* desc_wfc = wfc[0].desc();
    const int* desc_dm = ParaV->para_2d().desc();
    const int nlocal = desc_dm[2];
    const int nbands = desc_wfc[3];
    const int nks = static_cast<int>(wfc.size());
    const std::vector<double> factor = band_factors(wg, nks, nbands);
    const double* factor_backend = factor.data();
    try
    {
#ifdef __DDLA
        // The band factors are copied to the handle's memory once; the host
        // copy stays alive until the last density-matrix block is copied back.
        std::unique_ptr<ddla::vector<double>> factor_device;
        if (ddla != nullptr)
        {
            factor_device.reset(new ddla::vector<double>(ddla->handle(), factor.size()));
            const std::size_t bytes = factor.size() * sizeof(double);
            ddla::DDLA_CHECK(ddla::ddlaMemcpy(ddla->handle(), factor_device->data(), factor.data(), bytes));
            factor_backend = factor_device->data();
        }
#endif
        ResidentMatrix<TK> weighted(ddla, desc_wfc);
        const std::string timer_name = std::is_same<TK, double>::value ? "pdgemm" : "pzgemm";
        for (int ik = 0; ik < nks; ++ik)
        {
            if (wfc[ik].context() != ddla || !std::equal(desc_wfc, desc_wfc + 9, wfc[ik].desc()))
            {
                ModuleBase::WARNING_QUIT("module_dm::dm_from_psi",
                                         "the wavefunctions of the k-points have different contexts or layouts");
            }
            const std::size_t offset = static_cast<std::size_t>(ik) * nbands;
            weight_resident_wfc(wfc[ik], factor.data() + offset, factor_backend + offset, weighted);

            TK* dmk_pointer = DM.get_dmk_ptr(ik);
            ResidentMatrix<TK> dmk(ddla, dmk_pointer, desc_dm, false);
            const char n_char = 'N';
            const char adjoint = std::is_same<TK, double>::value ? 'T' : 'C';
            const int nbands_dm = bands_in_dm(ParaV, wg, ik, nbands);
            ModuleBase::timer::start("dmk_from_psi", timer_name);
            ModuleBase::ddla_linalg::gemm(n_char, adjoint, nlocal, nlocal, nbands_dm, 1.0, weighted, wfc[ik], 0.0, dmk);
            ModuleBase::timer::end("dmk_from_psi", timer_name);
            dmk.copy_to_host(dmk_pointer);
        }
    }
    catch (const std::exception& e)
    {
        const std::string message = std::string("density matrix from resident wavefunctions failed: ") + e.what();
        ModuleBase::WARNING_QUIT("module_dm::dm_from_psi", message);
    }
    ModuleBase::timer::end("elecstate", "dm_from_psi");
}
#endif // __MPI
} // namespace

// for Gamma-Only case where DMK is double
void dm_from_psi(const Parallel_Orbitals* ParaV,
                const ModuleBase::matrix& wg,
                const psi::Psi<double>& wfc,
                module_dm::DensityMatrix<double, double>& DM)
{
    dm_from_psi(ParaV, wg, wfc, DM, nullptr);
}

void dm_from_psi(const Parallel_Orbitals* ParaV,
                const ModuleBase::matrix& wg,
                const psi::Psi<double>& wfc,
                module_dm::DensityMatrix<double, double>& DM,
                const ModuleBase::DdlaContext* ddla)
{
    assert(ParaV != nullptr);
    ModuleBase::TITLE("elecstate", "dm_from_psi");
    ModuleBase::timer::start("elecstate", "dm_from_psi");
    dm_from_psi_impl(ParaV, wg, wfc, DM, ddla);
    ModuleBase::timer::end("elecstate", "dm_from_psi");
}

#if (defined(__ROCM) || defined(__CUDA)) && defined(__MPI)
namespace
{
/**
 * @brief dm_from_psi on the GPU (ABACUS_GPU_FOLD=1)
 *
 * Every process gathers all eigenvectors whole (they are small next to D(k)) and then builds its
 * own block of every D(k) in one batched product. Returns false on every process, with D(k)
 * untouched, when any of them cannot.
 */
template <typename TR>
bool dm_from_psi_hip(const Parallel_Orbitals* pv,
                     const ModuleBase::matrix& wg,
                     const psi::Psi<std::complex<double>>& wfc,
                     module_dm::DensityMatrix<std::complex<double>, TR>& DM)
{
    using Z = std::complex<double>;
    const MPI_Comm comm = pv->para_2d().comm();
    int nproc = 1;
    MPI_Comm_size(comm, &nproc);
    const int nk = wfc.get_nk();
    const int n = pv->para_2d().nrglb();
    const int nb = pv->desc_wfc[3];
    const int nrow = wfc.get_nbasis();
    const int nband = wfc.get_nbands();
    int failed = nk == 0 || nb > wg.nc || nk > wg.nr || nrow != pv->para_2d().nrloc() || nband > pv->para_2d().ncloc()
                 || 2.0 * nk * n * nb > static_cast<double>(std::numeric_limits<int>::max());
    MPI_Allreduce(MPI_IN_PLACE, &failed, 1, MPI_INT, MPI_MAX, comm);
    if (failed)
    {
        return false;
    }

    // every process's rows (basis) and columns (bands) of the eigenvectors, and its values
    std::vector<int> mine(nrow + nband);
    for (int i = 0; i < nrow; ++i)
    {
        mine[i] = pv->para_2d().irglb(i);
    }
    for (int b = 0; b < nband; ++b)
    {
        mine[nrow + b] = pv->para_2d().icglb(b);
    }
    const int sizes[2] = {nrow, nband};
    std::vector<int> all_sizes(2 * nproc);
    MPI_Allgather(sizes, 2, MPI_INT, all_sizes.data(), 2, MPI_INT, comm);
    std::vector<int> index_count(nproc), index_begin(nproc, 0), value_count(nproc), value_begin(nproc, 0);
    for (int q = 0; q < nproc; ++q)
    {
        index_count[q] = all_sizes[2 * q] + all_sizes[2 * q + 1];
        value_count[q] = 2 * nk * all_sizes[2 * q] * all_sizes[2 * q + 1];
        if (q > 0)
        {
            index_begin[q] = index_begin[q - 1] + index_count[q - 1];
            value_begin[q] = value_begin[q - 1] + value_count[q - 1];
        }
    }
    std::vector<int> indices(index_begin.back() + index_count.back());
    MPI_Allgatherv(mine.data(), nrow + nband, MPI_INT, indices.data(), index_count.data(), index_begin.data(),
                   MPI_INT, comm);
    std::vector<Z> local(static_cast<size_t>(nk) * nband * nrow);
    for (int ik = 0; ik < nk; ++ik)
    {
        for (int b = 0; b < nband; ++b)
        {
            std::copy_n(&wfc(ik, b, 0), nrow, &local[(static_cast<size_t>(ik) * nband + b) * nrow]);
        }
    }
    std::vector<double> values(static_cast<size_t>(value_begin.back()) + value_count.back());
    MPI_Allgatherv(reinterpret_cast<double*>(local.data()), 2 * static_cast<int>(local.size()), MPI_DOUBLE,
                   values.data(), value_count.data(), value_begin.data(), MPI_DOUBLE, comm);
    std::vector<Z>().swap(local);

    // V_k (n x nb) of every k point, and the band weights
    std::vector<Z> v(static_cast<size_t>(nk) * n * nb, Z(0.0, 0.0));
    for (int q = 0; q < nproc; ++q)
    {
        const int qrow = all_sizes[2 * q];
        const int qband = all_sizes[2 * q + 1];
        const int* rows = &indices[index_begin[q]];
        const int* bands = rows + qrow;
        const Z* src = reinterpret_cast<const Z*>(values.data() + value_begin[q]);
        for (int ik = 0; ik < nk; ++ik)
        {
            for (int b = 0; b < qband; ++b)
            {
                if (bands[b] >= nb)
                {
                    continue;
                }
                Z* dst = &v[(static_cast<size_t>(ik) * nb + bands[b]) * n];
                const Z* column = src + (static_cast<size_t>(ik) * qband + b) * qrow;
                for (int r = 0; r < qrow; ++r)
                {
                    dst[rows[r]] = column[r];
                }
            }
        }
    }
    std::vector<double>().swap(values);
    std::vector<double> w(static_cast<size_t>(nk) * nb);
    for (int ik = 0; ik < nk; ++ik)
    {
        for (int b = 0; b < nb; ++b)
        {
            w[static_cast<size_t>(ik) * nb + b] = wg(ik, b);
        }
    }
    std::vector<int> rows(pv->para_2d().nrloc());
    std::vector<int> cols(pv->para_2d().ncloc());
    for (size_t i = 0; i < rows.size(); ++i)
    {
        rows[i] = pv->para_2d().irglb(static_cast<int>(i));
    }
    for (size_t j = 0; j < cols.size(); ++j)
    {
        cols[j] = pv->para_2d().icglb(static_cast<int>(j));
    }
    std::vector<Z*> out(nk);
    for (int ik = 0; ik < nk; ++ik)
    {
        out[ik] = DM.get_dmk_ptr(ik);
    }
    try
    {
        hamilt::FoldHip::density(v.data(), w.data(), n, nb, rows, cols, out);
    }
    catch (const std::exception& error)
    {
        std::fprintf(stderr, "%s\n", error.what());
        failed = 1;
    }
    MPI_Allreduce(MPI_IN_PLACE, &failed, 1, MPI_INT, MPI_MAX, comm);
    return !failed;
}
} // namespace
#endif

template <typename TR>
void dm_from_psi(const Parallel_Orbitals* ParaV,
                const ModuleBase::matrix& wg,
                const psi::Psi<std::complex<double>>& wfc,
                module_dm::DensityMatrix<std::complex<double>, TR>& DM)
{
    dm_from_psi(ParaV, wg, wfc, DM, nullptr);
}

template <typename TR>
void dm_from_psi(const Parallel_Orbitals* ParaV,
                const ModuleBase::matrix& wg,
                const psi::Psi<std::complex<double>>& wfc,
                module_dm::DensityMatrix<std::complex<double>, TR>& DM,
                const ModuleBase::DdlaContext* ddla)
{
    assert(ParaV != nullptr);
    ModuleBase::TITLE("elecstate", "dm_from_psi");
    ModuleBase::timer::start("elecstate", "dm_from_psi");
#if (defined(__ROCM) || defined(__CUDA)) && defined(__MPI)
    if (ddla == nullptr && hamilt::gpu_fold_enabled() && dm_from_psi_hip(ParaV, wg, wfc, DM))
    {
        static const int announced = std::fprintf(stdout, "GPU fold: dm_from_psi active\n");
        (void)announced;
        ModuleBase::timer::end("elecstate", "dm_from_psi");
        return;
    }
#endif
    dm_from_psi_impl(ParaV, wg, wfc, DM, ddla);

    ModuleBase::timer::end("elecstate", "dm_from_psi");
}

void dmk_from_psi(const Parallel_Orbitals* ParaV,
                 const ModuleBase::matrix& wg,
                 const int ik,
                 const psi::Psi<double>& wfc,
                 double* dmk_out)
{
    assert(ParaV != nullptr);
    assert(dmk_out != nullptr);
    assert(ik >= 0 && ik < wfc.get_nk());

    psi::Psi<double> wg_wfc(1, wfc.get_nbands(), wfc.get_nbasis(), wfc.get_nbasis(), true);
    dmk_from_psi_impl(ParaV, wg, ik, wfc, dmk_out, wg_wfc, nullptr);
}

void dmk_from_psi(const Parallel_Orbitals* ParaV,
                 const ModuleBase::matrix& wg,
                 const int ik,
                 const psi::Psi<std::complex<double>>& wfc,
                 std::complex<double>* dmk_out)
{
    assert(ParaV != nullptr);
    assert(dmk_out != nullptr);
    assert(ik >= 0 && ik < wfc.get_nk());

    psi::Psi<std::complex<double>> wg_wfc(1,
                                          wfc.get_nbands(),
                                          wfc.get_nbasis(),
                                          wfc.get_nbasis(),
                                          true);
    dmk_from_psi_impl(ParaV, wg, ik, wfc, dmk_out, wg_wfc, nullptr);
}

template void dm_from_psi(const Parallel_Orbitals* ParaV,
                         const ModuleBase::matrix& wg,
                         const psi::Psi<std::complex<double>>& wfc,
                         module_dm::DensityMatrix<std::complex<double>, std::complex<double>>& DM);
template void dm_from_psi(const Parallel_Orbitals* ParaV,
                         const ModuleBase::matrix& wg,
                         const psi::Psi<std::complex<double>>& wfc,
                         module_dm::DensityMatrix<std::complex<double>, double>& DM);
template void dm_from_psi(const Parallel_Orbitals* ParaV,
                         const ModuleBase::matrix& wg,
                         const psi::Psi<std::complex<double>>& wfc,
                         module_dm::DensityMatrix<std::complex<double>, std::complex<double>>& DM,
                         const ModuleBase::DdlaContext* ddla);
template void dm_from_psi(const Parallel_Orbitals* ParaV,
                         const ModuleBase::matrix& wg,
                         const psi::Psi<std::complex<double>>& wfc,
                         module_dm::DensityMatrix<std::complex<double>, double>& DM,
                         const ModuleBase::DdlaContext* ddla);
#ifdef __MPI
void dm_from_psi(const Parallel_Orbitals* ParaV,
                const ModuleBase::matrix& wg,
                const std::vector<ModuleBase::ddla_linalg::ResidentMatrix<double>>& wfc,
                module_dm::DensityMatrix<double, double>& DM)
{
    dm_from_resident_impl(ParaV, wg, wfc, DM);
}

template <typename TR>
void dm_from_psi(const Parallel_Orbitals* ParaV,
                const ModuleBase::matrix& wg,
                const std::vector<ModuleBase::ddla_linalg::ResidentMatrix<std::complex<double>>>& wfc,
                module_dm::DensityMatrix<std::complex<double>, TR>& DM)
{
    dm_from_resident_impl(ParaV, wg, wfc, DM);
}

template void dm_from_psi(const Parallel_Orbitals* ParaV,
                         const ModuleBase::matrix& wg,
                         const std::vector<ModuleBase::ddla_linalg::ResidentMatrix<std::complex<double>>>& wfc,
                         module_dm::DensityMatrix<std::complex<double>, std::complex<double>>& DM);
template void dm_from_psi(const Parallel_Orbitals* ParaV,
                         const ModuleBase::matrix& wg,
                         const std::vector<ModuleBase::ddla_linalg::ResidentMatrix<std::complex<double>>>& wfc,
                         module_dm::DensityMatrix<std::complex<double>, double>& DM);
#endif // __MPI
} // namespace module_dm
