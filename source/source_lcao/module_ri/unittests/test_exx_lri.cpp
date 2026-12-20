#include "../exx_lri.h"
#include "../module_exx_symmetry/unittests/symm_test_mpi_main.h"
#include <gtest/gtest.h>

namespace
{
using Cell = std::array<int, 3>;
using Complex = std::complex<double>;
using Blocks = std::map<int, std::map<std::pair<int, Cell>, RI::Tensor<Complex>>>;

TEST(ExchangeEnergy, RectangularDistributedSpinBlock)
{
    // Only the up-down block is present. The down-up partner is not local.
    int rank = 0;
    int size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    const Cell period{{5, 4, 1}};
    Blocks density;
    Blocks hamiltonian;
    RI::Tensor<Complex>& d = density[2][{7, Cell{{-1, -2, 0}}}];
    RI::Tensor<Complex>& h = hamiltonian[2][{7, Cell{{4, 2, 0}}}];
    d = RI::Tensor<Complex>({2, 3});
    h = RI::Tensor<Complex>({2, 3});
    Complex expected = 0.0;
    for (int i = 0; i < 6; ++i)
    {
        const Complex element(i + 1.0, 0.5 - i);
        d.ptr()[i] = (i % size == rank) ? element : Complex(0.0);
        h.ptr()[i] = Complex(1 - i, 0.25 * i);
        expected += std::conj(element) * h.ptr()[i];
    }
    const Complex result = ExxLriDetail::split_energy(density, hamiltonian, period, MPI_COMM_WORLD);
    EXPECT_NEAR(std::abs(result - expected), 0.0, 1e-12);
}
} // namespace

int main(int argc, char** argv)
{
    return ModuleSymmetryTest::run_all_tests(argc, argv);
}
