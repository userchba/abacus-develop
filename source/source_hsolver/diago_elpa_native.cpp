#include "diago_elpa_native.h"

#include "source_base/global_function.h"
#include "source_base/module_device/device.h"
#include "source_base/module_external/blas_connector.h"
#include "source_base/module_external/blacs_connector.h"
#include "source_base/omp_thread_guard.h"
#include "source_base/timer.h"
#include "source_base/tool_quit.h"
#include "source_hsolver/module_genelpa/elpa_new.h"
#include "source_hsolver/module_linalg/matrix_block_ops.h"
#include "omp.h"
#include <algorithm>
#include <complex>
#include <cstdlib>
#include <cstring>
#include <cstdio>

#include <stdexcept>
#include <string>
#include <vector>

namespace hsolver
{
#ifdef __MPI
namespace
{
#if (defined(__CUDA) && ELPA_WITH_NVIDIA_GPU_VERSION) \
    || (defined(__ROCM) && ELPA_WITH_AMD_GPU_VERSION && !ELPA_WITH_NVIDIA_GPU_VERSION && ELPA_API_VERSION >= 20241103)
void check_gpu_status(const char* operation, const int status, const int device_id)
{
    if (status != ELPA_OK)
    {
        // The driver aborts MPI on a rank-local exception. Finalizing here can hang peers in ELPA.
        throw std::runtime_error(std::string("DiagoElpaNative: ELPA ") + operation + " failed on GPU "
                                 + std::to_string(device_id) + " with status " + std::to_string(status));
    }
}

void configure_gpu(elpa_t handle, const int device_id)
{
    int status = ELPA_OK;
#if defined(__CUDA) && ELPA_WITH_NVIDIA_GPU_VERSION
    elpa_set(handle, "nvidia-gpu", 1, &status);
    check_gpu_status("nvidia-gpu", status, device_id);
    elpa_set(handle, "real_kernel", ELPA_2STAGE_REAL_NVIDIA_GPU, &status);
    check_gpu_status("real_kernel", status, device_id);
#else
    elpa_set(handle, "amd-gpu", 1, &status);
    check_gpu_status("amd-gpu", status, device_id);
#endif
    elpa_set(handle, "use_gpu_id", device_id, &status);
    check_gpu_status("use_gpu_id", status, device_id);
    status = elpa_setup_gpu(handle);
    check_gpu_status("elpa_setup_gpu", status, device_id);
}
#else
void configure_gpu(elpa_t, const int)
{
    throw std::runtime_error("DiagoElpaNative: no compatible ELPA GPU backend in this build");
}
#endif

// An ELPA object that solves on the GPU, and the layout it was set up for.
struct GpuHandle
{
    MPI_Comm comm; // a duplicate, because k-point pools free theirs after every SCF step
    std::vector<int> layout;
    elpa_t handle;
};

// elpa_setup_gpu() creates NCCL/RCCL communicators that elpa_deallocate() never
// destroys (ELPA 2026.02.001). With one object per solve, a Hygon DCU lost about
// 250 MiB in every solve. One object per layout is therefore kept until the
// program ends; a destructor would run after MPI_Finalize().
std::vector<GpuHandle> gpu_handles;

// The kept object for this communicator and layout, or nullptr. Collective over
// comm: the kept objects of one process group have the same order on all its
// processes, and an object is used only if the layout matches on each of them.
elpa_t find_gpu_handle(const MPI_Comm comm, const std::vector<int>& layout)
{
    for (const GpuHandle& kept: gpu_handles)
    {
        int relation = MPI_UNEQUAL;
        MPI_Comm_compare(comm, kept.comm, &relation);
        if (relation != MPI_IDENT && relation != MPI_CONGRUENT)
        {
            continue;
        }
        int same_layout = (kept.layout == layout) ? 1 : 0;
        MPI_Allreduce(MPI_IN_PLACE, &same_layout, 1, MPI_INT, MPI_MIN, comm);
        if (same_layout)
        {
            return kept.handle;
        }
    }
    return nullptr;
}

bool diag_real(const int, const int, const bool, const ModuleBase::MatrixBlock<double>&,
               const ModuleBase::MatrixBlock<double>&, psi::Psi<double>&, double*, MPI_Comm&)
{
    return false;
}

// At the Gamma point H and S have no imaginary part. The real solver then takes
// a quarter of the operations and half of the communication and memory.
bool diag_real(const int nlocal,
               const int nbands,
               const bool use_gpu,
               const ModuleBase::MatrixBlock<std::complex<double>>& h_mat,
               const ModuleBase::MatrixBlock<std::complex<double>>& s_mat,
               psi::Psi<std::complex<double>>& psi,
               double* eigenvalue,
               MPI_Comm& comm)
{
    const auto has_no_imaginary_part = [](const ModuleBase::MatrixBlock<std::complex<double>>& matrix) {
        return std::all_of(matrix.p, matrix.p + matrix.row * matrix.col,
                           [](const std::complex<double>& value) { return value.imag() == 0.0; });
    };
    int real = has_no_imaginary_part(h_mat) && has_no_imaginary_part(s_mat);
    MPI_Allreduce(MPI_IN_PLACE, &real, 1, MPI_INT, MPI_MIN, comm);
    if (!real)
    {
        return false;
    }
    const auto real_matrix = [](const ModuleBase::MatrixBlock<std::complex<double>>& matrix) {
        const std::size_t size = matrix.row * matrix.col;
        std::vector<double> upper(size);
        std::transform(matrix.p, matrix.p + size, upper.begin(),
                       [](const std::complex<double>& value) { return value.real(); });
        std::vector<double> full(size);
        copy_hermitian_upper(matrix.desc[2],
                             ModuleBase::MatrixBlock<double>{upper.data(), matrix.row, matrix.col, matrix.desc},
                             ModuleBase::MatrixBlock<double>{full.data(), matrix.row, matrix.col, matrix.desc});
        return full;
    };
    std::vector<double> h_real = real_matrix(h_mat);
    std::vector<double> s_real = real_matrix(s_mat);
    ModuleBase::MatrixBlock<double> h_block{h_real.data(), h_mat.row, h_mat.col, h_mat.desc};
    ModuleBase::MatrixBlock<double> s_block{s_real.data(), s_mat.row, s_mat.col, s_mat.desc};
    psi::Psi<double> psi_real(1, psi.get_nbands(), psi.get_nbasis(), psi.get_nbasis(), true);
    int overlap_factor = 0;
    DiagoElpaNative<double> solver(nlocal, nbands, use_gpu, overlap_factor);
    solver.diag_pool(h_block, s_block, psi_real, eigenvalue, comm);
    std::copy(psi_real.get_pointer(), psi_real.get_pointer() + psi_real.size(), psi.get_pointer());
    return true;
}
} // namespace

template <typename T>
MPI_Comm DiagoElpaNative<T>::setmpicomm()
{
    if (this->elpa_num_thread == -1)
    {
        return MPI_COMM_WORLD;
    }
    else
    {
        int _num = 0;
        MPI_Comm_size(MPI_COMM_WORLD, &_num);
        if (elpa_num_thread > _num || elpa_num_thread <= 0)
        {
            return MPI_COMM_WORLD;
        }
        else
        {
            lastmpinum++;
            int* _ranks = new int[elpa_num_thread];
            for (int i = 0; i < elpa_num_thread; i++)
            {
                _ranks[i] = (lastmpinum + i) % _num;
            }
            MPI_Group _tempgroup, _oldgroup;
            MPI_Comm_group(MPI_COMM_WORLD, &_oldgroup);
            MPI_Group_incl(_oldgroup, elpa_num_thread, _ranks, &_tempgroup);
            MPI_Comm _new_comm;
            MPI_Comm_create(MPI_COMM_WORLD, _tempgroup, &_new_comm);
            delete[] _ranks;
            return _new_comm;
        }
    }
}
#endif

#ifdef __MPI
template <typename T>
void DiagoElpaNative<T>::diag_pool(ModuleBase::MatrixBlock<T>& h_mat,
                                   ModuleBase::MatrixBlock<T>& s_mat,
                                   psi::Psi<T>& psi,
                                   Real* eigenvalue_in,
                                   MPI_Comm& comm)
{
    if (diag_real(this->nlocal, this->nbands, this->use_gpu, h_mat, s_mat, psi, eigenvalue_in, comm))
    {
        return;
    }
    bool accelerate = this->use_gpu;
#if defined(__ROCM) && ELPA_WITH_AMD_GPU_VERSION
    // Keep the device context available for grid integration and EXX.
    const char* cpu_only = std::getenv("ABACUS_ELPA_CPU");
    if (accelerate && cpu_only && std::strcmp(cpu_only, "1") == 0)
    {
        accelerate = false;
        static const bool reported = []() {
            std::fprintf(stdout, "ELPA using CPU (ABACUS_ELPA_CPU=1)\n");
            return true;
        }();
        (void)reported;
    }
#endif
    int device_id = -1;
    if (accelerate)
    {
        device_id = base_device::DeviceContext::instance().get_device_id();
        if (device_id < 0)
        {
            throw std::runtime_error("DiagoElpaNative: GPU requested before DeviceContext initialization");
        }
    }

    ModuleBase::timer::start("DiagoElpaNative", "elpa_solve");

    int nev = this->nbands;
    int narows = h_mat.row;
    int nacols = h_mat.col;

    int cblacs_ctxt = h_mat.desc[1];
    int nFull = h_mat.desc[2];
    int nblk = h_mat.desc[4];
    // cout<<"parameters are passed\n";
    int nprows, npcols, myprow, mypcol;

    Cblacs_gridinfo(cblacs_ctxt, &nprows, &npcols, &myprow, &mypcol);
    std::vector<Real> eigen(this->nlocal, 0.0);
    std::vector<T> eigenvectors(narows * nacols);

    // The complex LCAO matrices follow the LAPACK UPLO='U' convention: only
    // their upper triangles are guaranteed to contain the Hermitian matrix.
    // ELPA's native generalized solver consumes both triangles, so complete
    // private Hermitian copies before the solve.
    std::vector<T> h_work;
    std::vector<T> s_work;
    T* h_elpa = h_mat.p;
    T* s_elpa = s_mat.p;
    int decomposed_state = this->overlap_factor;
    if (!std::is_same<T, double>::value)
    {
        h_work.resize(narows * nacols);
        s_work.resize(narows * nacols);
        auto h_full = h_mat;
        auto s_full = s_mat;
        h_full.p = h_work.data();
        s_full.p = s_work.data();
        copy_hermitian_upper(nFull, h_mat, h_full);
        copy_hermitian_upper(nFull, s_mat, s_full);
        h_elpa = h_full.p;
        s_elpa = s_full.p;
        decomposed_state = 0;
    }

    if (elpa_init(20210430) != ELPA_OK)
    {
        fprintf(stderr, "Error: ELPA API version not supported");
    }

    // elpa_init(20210430);
    int success = 0;
#ifdef _OPENMP
    // Threaded BLAS also reads the calling task's OpenMP limit. Small local
    // blocks may scale poorly with the much larger team used for integrals.
    const ModuleBase::OmpThreadGuard restore_threads;
    int num_threads = omp_get_max_threads();
    const char* limit = std::getenv("ABACUS_ELPA_THREADS");
    if (limit)
    {
        char* end = nullptr;
        const long requested = std::strtol(limit, &end, 10);
        if (*end == '\0' && requested > 0 && requested < num_threads)
        {
            num_threads = static_cast<int>(requested);
            omp_set_num_threads(num_threads);
        }
    }
#else
    int num_threads = 1;
#endif
    const std::vector<int> layout
        = {nFull, nev, nblk, narows, nacols, nprows, npcols, myprow, mypcol, num_threads};
    elpa_t handle = accelerate ? find_gpu_handle(comm, layout) : nullptr;
    if (handle != nullptr)
    {
        // The same process grid may have a new BLACS context.
        elpa_set(handle, "blacs_context", (int)cblacs_ctxt, &success);
        if (success != ELPA_OK)
        {
            throw std::runtime_error("DiagoElpaNative: ELPA rejected the BLACS context of a kept GPU object");
        }
    }
    else
    {
        MPI_Comm handle_comm = comm;
        if (accelerate)
        {
            MPI_Comm_dup(comm, &handle_comm);
        }
        handle = elpa_allocate(&success);
        elpa_set(handle, "omp_threads", num_threads, &success);
        elpa_set(handle, "na", (int)nFull, &success);
        elpa_set(handle, "nev", (int)nev, &success);
        elpa_set(handle, "local_nrows", (int)narows, &success);
        elpa_set(handle, "local_ncols", (int)nacols, &success);
        elpa_set(handle, "nblk", (int)nblk, &success);
        elpa_set(handle, "mpi_comm_parent", (int)(MPI_Comm_c2f(handle_comm)), &success);
        elpa_set(handle, "process_row", (int)myprow, &success);
        elpa_set(handle, "process_col", (int)mypcol, &success);
        elpa_set(handle, "blacs_context", (int)cblacs_ctxt, &success);
        elpa_setup(handle);
        elpa_set(handle, "solver", ELPA_SOLVER_1STAGE, &success);
        // Older ELPA Cannon kernels divide by the local eigenvector column count.
        // Choose the ScaLAPACK path on every rank if any process column is empty.
        if (nev <= (npcols - 1) * nblk)
        {
            elpa_set(handle, "cannon_for_generalized", 0, &success);
        }
        if (accelerate)
        {
            configure_gpu(handle, device_id);
            gpu_handles.push_back({handle_comm, layout, handle});
        }
    }

    elpa_generalized_eigenvectors(handle,
                                  h_elpa,
                                  s_elpa,
                                  eigen.data(),
                                  eigenvectors.data(),
                                  decomposed_state,
                                  &success);
    if (success != ELPA_OK)
    {
        ModuleBase::WARNING_QUIT("DiagoElpaNative", "ELPA generalized eigensolver failed");
    }
    if (!accelerate)
    {
        elpa_deallocate(handle, &success);
    }
    elpa_uninit(&success);

    ModuleBase::timer::end("DiagoElpaNative", "elpa_solve");
    if (std::is_same<T, double>::value)
    {
        // for gamma only, the decomposed s_mat will be reused
        this->overlap_factor = 1;
    }
    else
    {
        // for k pointer, the decomposed s_mat can not be reused
        this->overlap_factor = 0;
    }

    const int inc = 1;
    BlasConnector::copy(this->nbands, eigen.data(), inc, eigenvalue_in, inc);
    const int size = psi.get_nbands() * psi.get_nbasis();
    BlasConnector::copy(size, eigenvectors.data(), inc, psi.get_pointer(), inc);
}
#endif

template <typename T>
void DiagoElpaNative<T>::diag(ModuleBase::MatrixBlock<T>& h_mat,
                              ModuleBase::MatrixBlock<T>& s_mat,
                              psi::Psi<T>& psi,
                              Real* eigenvalue_in)
{
    ModuleBase::TITLE("DiagoElpaNative", "diag");
#ifdef __MPI
    MPI_Comm COMM_DIAG = setmpicomm(); // set mpi_comm needed
    diag_pool(h_mat, s_mat, psi, eigenvalue_in, COMM_DIAG);
#else
    ModuleBase::WARNING_QUIT("DiagoElpaNative", "DiagoElpaNative only can be used with macro __MPI");
#endif
}

template class DiagoElpaNative<double>;
template class DiagoElpaNative<std::complex<double>>;

} // namespace hsolver
