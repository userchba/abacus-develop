#include "diago_prepare.h"
#include "source_base/module_device/device.h"
#include "source_base/module_external/blacs_connector.h"
#include "source_hsolver/diago_elpa_native.h"

#ifdef __ROCM
#include "source_hsolver/my_elpa.h"
#include <elpa/elpa_version.h>
#if ELPA_API_VERSION >= 20221101
#include <elpa/elpa_configured_options.h>
#endif
#include <cstdlib>
#include <cstring>
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

#include <gtest/gtest.h>
#include <algorithm>
#include <complex>
#include <stdexcept>
#include <string>
#include <tuple>

TEST(DiagoElpaNative, RejectsUninitializedGpuBeforeMatrixAccess)
{
    if (base_device::DeviceContext::instance().get_device_id() >= 0)
    {
        GTEST_SKIP() << "A preceding GPU test already initialized the process-wide device context.";
    }

    ModuleBase::MatrixBlock<double> h{};
    ModuleBase::MatrixBlock<double> s{};
    psi::Psi<double> psi;
    double eigenvalue = 0.0;
    hsolver::DiagoElpaNative<double> solver(1, 1, true);
    try
    {
        solver.diag(h, s, psi, &eigenvalue);
        FAIL() << "An uninitialized GPU must not reach the ELPA solve";
    }
    catch (const std::runtime_error& error)
    {
        const std::string message = error.what();
        EXPECT_NE(message.find("DeviceContext"), std::string::npos);
    }
}

// Matrices of the Gamma point, for which the solver uses real arithmetic.
void drop_imaginary_parts(DiagoPrepare<std::complex<double>>& dp)
{
    for (std::vector<std::complex<double>>* matrix: {&dp.h, &dp.s})
    {
        for (std::complex<double>& value: *matrix)
        {
            value = value.real();
        }
    }
}

template <typename T>
void DiagoPrepare<T>::diago_native_with_poisoned_lower(const bool use_gpu)
{
    this->pb2d();
    this->distribute_data();
    int nprows;
    int npcols;
    int myprow;
    int mypcol;
    BlacsConnector::gridinfo(
        icontxt,
        nprows,
        npcols,
        myprow,
        mypcol);
    for (int col = 0; col < hmtest.ncol; ++col)
    {
        const int global_col = (col / nb2d * npcols + mypcol) * nb2d + col % nb2d;
        for (int row = 0; row < hmtest.nrow; ++row)
        {
            const int global_row = (row / nb2d * nprows + myprow) * nb2d + row % nb2d;
            if (global_row > global_col)
            {
                const int index = row + col * hmtest.nrow;
                h_local[index] = T(123.0 + global_row + global_col);
                s_local[index] = T(0.0);
            }
        }
    }
    hmtest.h_local = h_local;
    hmtest.s_local = s_local;
    ModuleBase::MatrixBlock<T> h_mat;
    ModuleBase::MatrixBlock<T> s_mat;
    hmtest.matrix(h_mat, s_mat);
    hsolver::DiagoElpaNative<T> solver(nlocal, nbands, use_gpu);
    solver.diag(
        h_mat,
        s_mat,
        psi,
        e_solver.data());
    EXPECT_EQ(hmtest.h_local, h_local);
    EXPECT_EQ(hmtest.s_local, s_local);
    // A second solve must not reuse an in-place decomposition of the
    // private overlap copy or alter the caller's matrix storage.
    solver.diag(
        h_mat,
        s_mat,
        psi,
        e_solver.data());
    EXPECT_EQ(hmtest.h_local, h_local);
    EXPECT_EQ(hmtest.s_local, s_local);
}

class DiagoElpaNativeUpperTest : public ::testing::TestWithParam<std::tuple<int, bool>>
{
};

TEST_P(DiagoElpaNativeUpperTest, PreservesInputsAndIgnoresLowerTriangle)
{
    DiagoPrepare<std::complex<double>> dp(
        0,
        0,
        std::get<0>(GetParam()),
        0,
        "genelpa",
        "H-KPoints-Si2.dat",
        "S-KPoints-Si2.dat");
    ASSERT_TRUE(dp.produce_HS());
    if (std::get<1>(GetParam()))
    {
        drop_imaginary_parts(dp);
    }
#ifdef _OPENMP
    const int caller_threads = omp_get_max_threads();
#endif
    dp.diago_native_with_poisoned_lower(false);
#ifdef _OPENMP
    EXPECT_EQ(omp_get_max_threads(), caller_threads);
#endif
    if (dp.myrank == 0)
    {
        dp.diago_lapack();
        std::stringstream out_info;
        EXPECT_TRUE(dp.compare_eigen(out_info)) << out_info.str();
    }
}

INSTANTIATE_TEST_SUITE_P(BlockSizes, DiagoElpaNativeUpperTest,
                         ::testing::Combine(::testing::Values(1, 2, 3), ::testing::Bool()));

// Observe the actual solve handle through test-target-only linker wrappers.
#if defined(__ELPA) && defined(__ROCM) && defined(__linux__)
namespace
{
bool observe_elpa_gpu = false;
int elpa_gpu_option_calls = 0;
int elpa_gpu_device_calls = 0;
int elpa_gpu_setup_calls = 0;
} // namespace

extern "C" void __real_elpa_set_integer(elpa_t handle, const char* name, int value, int* error);

extern "C" void __wrap_elpa_set_integer(elpa_t handle, const char* name, int value, int* error)
{
    __real_elpa_set_integer(handle, name, value, error);
    if (observe_elpa_gpu)
    {
        const bool gpu_option = std::strcmp(name, "amd-gpu") == 0;
        const bool gpu_device = std::strcmp(name, "use_gpu_id") == 0;
        if (gpu_option || gpu_device)
        {
            EXPECT_EQ(*error, ELPA_OK) << "ELPA rejected " << name;
        }
        if (gpu_option)
        {
            ++elpa_gpu_option_calls;
            EXPECT_EQ(value, 1);
        }
        if (gpu_device)
        {
            ++elpa_gpu_device_calls;
            const int device_id = base_device::DeviceContext::instance().get_device_id();
            EXPECT_EQ(value, device_id);
        }
    }
}

#if ELPA_WITH_NVIDIA_GPU_VERSION || (ELPA_WITH_AMD_GPU_VERSION && ELPA_API_VERSION >= 20241103)
extern "C" int __real_elpa_setup_gpu(elpa_t handle);

extern "C" int __wrap_elpa_setup_gpu(elpa_t handle)
{
    if (observe_elpa_gpu)
    {
        ++elpa_gpu_setup_calls;
        int gpu_enabled = 0;
        int gpu_error = ELPA_OK;
        elpa_get_integer(handle, "amd-gpu", &gpu_enabled, &gpu_error);
        EXPECT_EQ(gpu_error, ELPA_OK) << "ELPA GPU option readback failed";
        EXPECT_EQ(gpu_enabled, 1) << "ELPA AMD GPU acceleration is disabled";
        int selected_device = -1;
        int device_error = ELPA_OK;
        elpa_get_integer(handle, "use_gpu_id", &selected_device, &device_error);
        const int device_id = base_device::DeviceContext::instance().get_device_id();
        EXPECT_EQ(device_error, ELPA_OK) << "ELPA GPU device readback failed";
        EXPECT_EQ(selected_device, device_id) << "ELPA GPU device differs from the ABACUS assignment";
    }
    const int status = __real_elpa_setup_gpu(handle);
    if (observe_elpa_gpu)
    {
        EXPECT_EQ(status, ELPA_OK) << "ELPA GPU setup failed";
    }
    return status;
}
#endif
#endif

#ifdef __ROCM
class DiagoElpaNativeAmdGpuTest : public ::testing::Test
{
  protected:
    void SetUp() override
    {
        if (std::getenv("ABACUS_TEST_ELPA_AMD_GPU") == nullptr)
        {
            GTEST_SKIP() << "Set ABACUS_TEST_ELPA_AMD_GPU on a node with AMD GPUs and an AMD GPU ELPA build.";
        }
#if !defined(__linux__) || ELPA_WITH_NVIDIA_GPU_VERSION || !ELPA_WITH_AMD_GPU_VERSION \
    || ELPA_API_VERSION < 20241103
        GTEST_SKIP() << "Native AMD GPU ELPA coverage requires Linux, AMD GPU ELPA and API >= 20241103.";
#else
        base_device::DeviceContext::instance().init();
        // The counters cover all tests: a layout of an earlier test needs no new setup.
        observe_elpa_gpu = true;
#endif
    }

    void TearDown() override
    {
#if defined(__linux__) && ELPA_API_VERSION >= 20241103 && ELPA_WITH_AMD_GPU_VERSION \
    && !ELPA_WITH_NVIDIA_GPU_VERSION
        if (observe_elpa_gpu)
        {
            observe_elpa_gpu = false;
            EXPECT_GT(elpa_gpu_option_calls, 0) << "The solve did not request AMD GPU ELPA";
            EXPECT_GT(elpa_gpu_device_calls, 0) << "The solve did not select an ELPA GPU device";
            EXPECT_GT(elpa_gpu_setup_calls, 0) << "The solve did not call ELPA GPU setup";
        }
#endif
    }
};

TEST_F(DiagoElpaNativeAmdGpuTest, MatchesLapack)
{
    for (const bool real: {false, true})
    {
        DiagoPrepare<std::complex<double>> dp(0, 0, 2, 0, "genelpa", "H-KPoints-Si2.dat", "S-KPoints-Si2.dat");
        ASSERT_TRUE(dp.produce_HS());
        if (real)
        {
            drop_imaginary_parts(dp);
        }
        dp.diago_native_with_poisoned_lower(true);
        if (dp.myrank == 0)
        {
            dp.diago_lapack();
            std::stringstream out_info;
            EXPECT_TRUE(dp.compare_eigen(out_info)) << out_info.str();
        }
    }
}

#if defined(__linux__) && ELPA_API_VERSION >= 20241103 && ELPA_WITH_AMD_GPU_VERSION && !ELPA_WITH_NVIDIA_GPU_VERSION
// ELPA does not return the device memory of its GPU communicators, so solves
// with the same layout must share one setup.
TEST_F(DiagoElpaNativeAmdGpuTest, SetsUpOncePerLayout)
{
    DiagoPrepare<std::complex<double>> dp(0, 0, 2, 0, "genelpa", "H-KPoints-Si2.dat", "S-KPoints-Si2.dat");
    ASSERT_TRUE(dp.produce_HS());
    dp.diago_native_with_poisoned_lower(true);
    const int setup_calls = elpa_gpu_setup_calls;

    // A k-point pool has a new communicator and a new BLACS grid in every SCF step.
    for (int step = 0; step < 3; ++step)
    {
        MPI_Comm pool;
        MPI_Comm_dup(MPI_COMM_WORLD, &pool);
        dp.pb2d();
        dp.distribute_data();
        dp.hmtest.h_local = dp.h_local;
        dp.hmtest.s_local = dp.s_local;
        ModuleBase::MatrixBlock<std::complex<double>> h_mat;
        ModuleBase::MatrixBlock<std::complex<double>> s_mat;
        dp.hmtest.matrix(h_mat, s_mat);
        std::fill(dp.e_solver.begin(), dp.e_solver.end(), 0.0);
        hsolver::DiagoElpaNative<std::complex<double>> solver(dp.nlocal, dp.nbands, true);
        solver.diag_pool(h_mat, s_mat, dp.psi, dp.e_solver.data(), pool);
        MPI_Comm_free(&pool);
    }
    EXPECT_EQ(elpa_gpu_setup_calls, setup_calls);
    if (dp.myrank == 0)
    {
        dp.diago_lapack();
        std::stringstream out_info;
        EXPECT_TRUE(dp.compare_eigen(out_info)) << out_info.str();
    }

    // Another block size is another layout.
    DiagoPrepare<std::complex<double>> other(0, 0, 3, 0, "genelpa", "H-KPoints-Si2.dat", "S-KPoints-Si2.dat");
    ASSERT_TRUE(other.produce_HS());
    other.diago_native_with_poisoned_lower(true);
    EXPECT_EQ(elpa_gpu_setup_calls, setup_calls + 1);
}
#endif

TEST_F(DiagoElpaNativeAmdGpuTest, RealMatchesLapack)
{
    DiagoPrepare<double> dp(0, 0, 2, 0, "genelpa", "H-GammaOnly-Si2.dat", "S-GammaOnly-Si2.dat");
    ASSERT_TRUE(dp.produce_HS());
    dp.pb2d();
    dp.distribute_data();
    dp.hmtest.h_local = dp.h_local;
    dp.hmtest.s_local = dp.s_local;
    ModuleBase::MatrixBlock<double> h_mat;
    ModuleBase::MatrixBlock<double> s_mat;
    dp.hmtest.matrix(h_mat, s_mat);
    int overlap_factor = 0;
    hsolver::DiagoElpaNative<double> solver(dp.nlocal, dp.nbands, true, overlap_factor);
    solver.diag(h_mat, s_mat, dp.psi, dp.e_solver.data());
    if (dp.myrank == 0)
    {
        dp.diago_lapack();
        std::stringstream out_info;
        EXPECT_TRUE(dp.compare_eigen(out_info)) << out_info.str();
    }
}
#endif
