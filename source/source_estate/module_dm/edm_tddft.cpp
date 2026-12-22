#include "edm_tddft.h"

#include "source_base/module_external/blas_connector.h"
#include "source_base/module_external/ddla_linalg.h"
#include "source_base/module_external/lapack_connector.h"
#include "source_base/module_external/scalapack_connector.h"
#include "source_base/timer.h"
#include "source_base/tool_quit.h"
#include "source_base/tool_title.h"

#include <cassert>
#include <vector>

namespace module_dm
{
void edm_tddft(const Parallel_Blkcyclic& layout,
               const ModuleBase::MatrixBlock<std::complex<double>>& h_mat,
               const ModuleBase::MatrixBlock<std::complex<double>>& s_mat,
               std::complex<double>* dmk,
               ModuleBase::ComplexMatrix& edmk)
{
    edm_tddft(layout, h_mat, s_mat, dmk, edmk, nullptr);
}

// use the original formula (Hamiltonian matrix) to calculate energy density matrix
void edm_tddft(const Parallel_Blkcyclic& layout,
               const ModuleBase::MatrixBlock<std::complex<double>>& h_mat,
               const ModuleBase::MatrixBlock<std::complex<double>>& s_mat,
               std::complex<double>* dmk,
               ModuleBase::ComplexMatrix& edmk,
               const ModuleBase::DdlaContext* ddla)
{
    ModuleBase::TITLE("elecstate", "edm_tddft");
    ModuleBase::timer::start("TD_Efficiency", "edm_tddft");

    // Scalapack getrf/getri/gemm/tranc below take the GLOBAL matrix
    // dimension; using a local row count would truncate the operations.
    const int nlocal = layout.nrglb();
    assert(nlocal >= 0);

#ifdef __MPI
    const int nloc = layout.size();
    const int ncol = layout.ncloc();
    const int nrow = layout.nrloc();

    edmk.create(ncol, nrow);
    if (ddla != nullptr)
    {
        using Complex = std::complex<double>;
        using ModuleBase::ddla_linalg::ResidentLU;
        using ModuleBase::ddla_linalg::ResidentMatrix;
        const int* desc = layout.desc();
        const Complex one(1.0, 0.0);
        const Complex zero(0.0, 0.0);
        const Complex half(0.5, 0.0);
        // left = Sinv * H, solved in place on a scratch copy of H.
        std::vector<Complex> h_copy(h_mat.p, h_mat.p + nloc);
        ResidentMatrix<Complex> left(ddla, h_copy.data(), desc, true);
        {
            std::vector<Complex> s_copy(s_mat.p, s_mat.p + nloc);
            ResidentMatrix<Complex> overlap(ddla, s_copy.data(), desc, true);
            const ResidentLU<Complex> factor(overlap);
            if (factor.info() != 0)
            {
                ModuleBase::WARNING_QUIT("module_dm::edm_tddft", "LibDDLA pgetrf found a singular S(k)");
            }
            factor.solve('L', nlocal, left);
        }
        // X = (Sinv * H) P, and the energy density matrix is (X + X^H) / 2.
        const Complex* density_host = dmk;
        const ResidentMatrix<Complex> density(ddla, density_host, desc);
        ResidentMatrix<Complex> product(ddla, desc);
        ModuleBase::ddla_linalg::gemm('N', 'N', nlocal, nlocal, nlocal, one, left, density, zero, product);
        ResidentMatrix<Complex> result(ddla, edmk.c, desc, false);
        ModuleBase::ddla_linalg::geadd('N', nlocal, nlocal, half, product, zero, result);
        ModuleBase::ddla_linalg::geadd('C', nlocal, nlocal, half, product, one, result);
        result.copy_to_host(edmk.c);
        ModuleBase::timer::end("TD_Efficiency", "edm_tddft");
        return;
    }
    std::vector<std::complex<double>> Sinv_vec(nloc);
    std::vector<std::complex<double>> tmp_vec(nloc);
    std::complex<double>* Sinv = Sinv_vec.data();
    std::complex<double>* tmp = tmp_vec.data();
    const int inc = 1;

    BlasConnector::copy(nloc, s_mat.p, inc, Sinv, inc);

    std::vector<int> ipiv(nloc, 0);
    int info = 0;
    const int one_int = 1;

    ScalapackConnector::getrf(nlocal, nlocal, Sinv, one_int, one_int, layout.desc(), ipiv.data(), &info);

    int lwork = -1;
    int liwork = -1;

    // if lwork == -1, then the size of work is (at least) of length 1.
    std::vector<std::complex<double>> work(1, 0);

    // if liwork = -1, then the size of iwork is (at least) of length 1.
    std::vector<int> iwork(1, 0);

    ScalapackConnector::getri(nlocal,
                              Sinv,
                              one_int,
                              one_int,
                              layout.desc(),
                              ipiv.data(),
                              work.data(),
                              &lwork,
                              iwork.data(),
                              &liwork,
                              &info);

    lwork = work[0].real();
    work.resize(lwork, 0);
    liwork = iwork[0];
    iwork.resize(liwork, 0);

    ScalapackConnector::getri(nlocal,
                              Sinv,
                              one_int,
                              one_int,
                              layout.desc(),
                              ipiv.data(),
                              work.data(),
                              &lwork,
                              iwork.data(),
                              &liwork,
                              &info);

    const char N_char = 'N';
    const std::complex<double> one_complex = {1.0, 0.0};
    const std::complex<double> zero_complex = {0.0, 0.0};
    const std::complex<double> half_complex = {0.5, 0.0};

    // tmp = Sinv * H
    ScalapackConnector::gemm(N_char,
                             N_char,
                             nlocal,
                             nlocal,
                             nlocal,
                             one_complex,
                             Sinv,
                             one_int,
                             one_int,
                             layout.desc(),
                             h_mat.p,
                             one_int,
                             one_int,
                             layout.desc(),
                             zero_complex,
                             tmp,
                             one_int,
                             one_int,
                             layout.desc());

    // X = (Sinv * H) P
    ScalapackConnector::gemm(N_char,
                             N_char,
                             nlocal,
                             nlocal,
                             nlocal,
                             one_complex,
                             tmp,
                             one_int,
                             one_int,
                             layout.desc(),
                             dmk,
                             one_int,
                             one_int,
                             layout.desc(),
                             zero_complex,
                             edmk.c,
                             one_int,
                             one_int,
                             layout.desc());

    // P H Sinv = X^H. PZTRANC needs a separate source for the distributed adjoint.
    BlasConnector::copy(nloc, edmk.c, inc, tmp, inc);
    ScalapackConnector::tranc(nlocal,
                              nlocal,
                              half_complex,
                              tmp,
                              one_int,
                              one_int,
                              layout.desc(),
                              half_complex,
                              edmk.c,
                              one_int,
                              one_int,
                              layout.desc());

#else
    // for serial version
    (void)ddla;
    edmk.create(layout.ncloc(), layout.nrloc());
    ModuleBase::ComplexMatrix Sinv(nlocal, nlocal);
    ModuleBase::ComplexMatrix Htmp(nlocal, nlocal);

    for (int i = 0; i < nlocal; i++)
    {
        for (int j = 0; j < nlocal; j++)
        {
            Htmp(i, j) = h_mat.p[i * nlocal + j];
            Sinv(i, j) = s_mat.p[i * nlocal + j];
        }
    }
    int INFO = 0;

    int lwork = 3 * nlocal - 1; // tmp
    std::vector<std::complex<double>> work_vec(lwork);
    std::complex<double>* work = work_vec.data();

    std::vector<int> ipiv_vec(nlocal);
    int* IPIV = ipiv_vec.data();

    LapackConnector::zgetrf(nlocal, nlocal, Sinv, nlocal, IPIV, &INFO);
    LapackConnector::zgetri(nlocal, Sinv, nlocal, IPIV, work, lwork, &INFO);
    // I just use ModuleBase::ComplexMatrix temporarily, and will change it
    // to std::complex<double>*
    ModuleBase::ComplexMatrix dmk_base(nlocal, nlocal);
    for (int i = 0; i < nlocal; i++)
    {
        for (int j = 0; j < nlocal; j++)
        {
            dmk_base(i, j) = dmk[i * nlocal + j];
        }
    }
    const ModuleBase::ComplexMatrix x = Sinv * Htmp * dmk_base;
    edmk = 0.5 * (x + ModuleBase::transpose(x, true));
#endif

    ModuleBase::timer::end("TD_Efficiency", "edm_tddft");
    return;
} // edm_tddft

} // namespace module_dm
