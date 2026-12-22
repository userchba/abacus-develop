#include "../residual_davidson.h"
#include "source_base/parallel_comm.h"

#include <cmath>
#include <functional>
#include <gtest/gtest.h>
#include <stdexcept>

namespace
{
class ResidualDavidson : public testing::Test
{
  protected:
#ifdef __MPI
    MPICommGroup world{MPI_COMM_WORLD};
    hsolver::diag_comm_info pool{MPI_COMM_WORLD, world.grank, world.gsize};
    void SetUp() override { POOL_WORLD = MPI_COMM_WORLD; }
    void TearDown() override { POOL_WORLD = MPI_COMM_NULL; }
#else
    hsolver::diag_comm_info pool{0, 1};
#endif
};
} // namespace

TEST_F(ResidualDavidson, SpinPartnersAndEmptyOwners)
{
    // Two identical spin doublets with one owner and potentially empty peers.
    // The same-sign guesses alone span only the higher eigenspace.
    const int n = pool.rank == 0 ? 4 : 0;
    std::vector<double> x{1, 0, 1, 0, 0, 1, 0, 1};
    std::vector<double> gaps(n, 0.4);
    double e[2] = {};
    const std::function<void(const double*, double*, int)> apply = [n](const double* v, double* w, int count) {
        EXPECT_EQ(count, 1);
        for (int i = 0; i < n; ++i)
        {
            w[i] = 0.4 * v[i] + 0.1 * v[(i + 2) % 4];
        }
    };
    LR::residual_davidson(x.data(), e, 2, n / 2, gaps, 3, 20, 1e-5, pool, apply);
    EXPECT_NEAR(e[0], 0.3, 1e-12);
    EXPECT_NEAR(e[1], 0.3, 1e-12);
}

TEST_F(ResidualDavidson, RejectsFalseConvergence)
{
    double x = 1.0;
    double e = 0.0;
    int calls = 0;
    const int n = pool.rank == 0 ? 1 : 0;
    const std::vector<double> gaps(n, 0.5);
    const std::function<void(const double*, double*, int)> changed = [&calls](const double* v, double* w, int) {
        ++calls;
        w[0] = calls == 1 ? 0.5 * v[0] : 0.4 * v[0];
    };
    EXPECT_THROW(LR::residual_davidson(&x, &e, 1, 0, gaps, 2, 10, 1e-5, pool, changed), std::runtime_error);
    EXPECT_EQ(calls, 2);
}

TEST_F(ResidualDavidson, ChecksResidualEvenForSmallEnergyChanges)
{
    const int n = pool.rank == 0 ? 2 : 0;
    std::vector<double> x{1, 0};
    const std::vector<double> gaps{0.1, 0.3};
    const std::vector<double> local(gaps.begin(), gaps.begin() + n);
    double e = 0.0;
    const std::function<void(const double*, double*, int)> apply = [n](const double* v, double* w, int) {
        if (n)
        {
            w[0] = 0.1 * v[0] + 1e-4 * v[1];
            w[1] = 1e-4 * v[0] + 0.3 * v[1];
        }
    };
    EXPECT_THROW(LR::residual_davidson(x.data(), &e, 1, 0, local, 2, 1, 1e-5, pool, apply), std::runtime_error);
    LR::residual_davidson(x.data(), &e, 1, 0, local, 2, 10, 1e-5, pool, apply);
    EXPECT_NEAR(e, 0.2 - std::sqrt(0.01 + 1e-8), 1e-12);
}
