#include "../exx_lri.h"
#include "source_base/parallel_global.h"
#include <gtest/gtest.h>

// The signature reads the grid directly and never performs symmetry reduction.
void ModuleCell::ReciprocalGrid::renew(const int&) { FAIL(); }
void K_Vectors::renew(const int&) { FAIL(); }
void K_Vectors::reduce_by_symmetry(const UnitCell&, const ModuleSymmetry::Symmetry&, bool,
                                   std::string&, bool&, int, std::ofstream&) { FAIL(); }

namespace
{
int rebuilds = 0;
}

// Count entries to the expensive rebuild, leaving the public cache path intact.
template <>
void Exx_LRI<double>::initialize_ions(const UnitCell&, bool, bool)
{
    ++rebuilds;
}

LCAO_Orbitals::LCAO_Orbitals() = default;
LCAO_Orbitals::~LCAO_Orbitals() = default;

template <>
void Exx_LRI<double>::rebuild_coulomb(const UnitCell&, const LCAO_Orbitals&,
                                       const CoulombSettings&, bool)
{
}

class IonCacheTest : public testing::Test
{
  protected:
    void SetUp() override
    {
        rebuilds = 0;
        cell.lat0 = 1;
        cell.omega = 1;
        cell.nat = 1;
        cell.iat2it = {0};
        cell.iat2ia = {0};
        atom.tau.resize(1);
        cell.atoms = &atom;
        cell.set_atom_flag = false;
        kv.nmp[0] = kv.nmp[1] = kv.nmp[2] = 1;
        engine.p_kv = &kv;
        engine.mpi_comm = MPI_COMM_WORLD;
        engine.exx_lri.set_parallel(MPI_COMM_WORLD, {{0, {0., 0., 0.}}},
                                    {{{1., 0., 0.}, {0., 1., 0.}, {0., 0., 1.}}}, {1, 1, 1});
    }

    void check(int expected)
    {
        engine.cal_exx_ions(cell, input, false);
        EXPECT_EQ(expected, rebuilds);
        engine.cal_exx_ions(cell, input, false);
        EXPECT_EQ(expected, rebuilds);
    }

    Input_para input{};
    Atom atom;
    UnitCell cell;
    K_Vectors kv;
    Exx_LRI<double> engine{Exx_Info_RI{}};
};

TEST_F(IonCacheTest, DisplacementAndReturn)
{
    check(1);
    atom.tau[0].x += 0.01;
    check(2);
    atom.tau[0].x -= 0.01;
    check(3);
}

TEST_F(IonCacheTest, UnfoldedImages)
{
    EXPECT_NE(ExxLriDetail::IonCache::signature(cell, kv, 1, false, false, false),
              ExxLriDetail::IonCache::signature(cell, kv, 1, false, false, true));
}

TEST_F(IonCacheTest, CoulombRefresh)
{
    check(1);
    LCAO_Orbitals orbitals;
    Exx_LRI<double>::CoulombSettings settings;
    settings[Conv_Coulomb_Pot_K::Coulomb_Method::Center2].first = true;
    engine.refresh_coulomb(cell, orbitals, settings, false);
    check(2);
}

TEST_F(IonCacheTest, ReplacingPacks)
{
    check(1);
    RI::Tensor<double> c({1, 1, 1});
    c.ptr()[0] = 1.;
    engine.reset_Cs({{0, {{{0, {0, 0, 0}}, c}}}});
    check(2);
    RI::Tensor<double> v({1, 1});
    v.ptr()[0] = 1.;
    engine.reset_Vs({{0, {{{0, {0, 0, 0}}, v}}}});
    check(3);
}

TEST_F(IonCacheTest, WritableAccessOnOneRank)
{
    check(1);
    if (RI::MPI_Wrapper::mpi_get_rank(MPI_COMM_WORLD) == 0)
    {
        engine.get();
    }
    engine.cal_exx_ions(cell, input, false);
    EXPECT_EQ(2, rebuilds);
    engine.cal_exx_ions(cell, input, false);
    EXPECT_EQ(3, rebuilds);
}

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

TEST(AfmSpinFlip, FindsHalfTranslationAndShiftsBlocks)
{
    using RealBlocks = std::map<int, std::map<std::pair<int, Cell>, RI::Tensor<double>>>;
    const std::vector<std::array<double, 3>> frac = {
        {{0.25, 0.25, 0.25}},
        {{0.75, 0.75, 0.75}},
        {{0.0, 0.0, 0.0}},
        {{0.5, 0.5, 0.5}},
    };
    const std::vector<int> species = {0, 0, 1, 1};
    const std::vector<ExxLriDetail::AfmShift> shifts =
        ExxLriDetail::find_afm_translations(frac, species, 1e-6);
    ASSERT_EQ(shifts.size(), 1u);
    EXPECT_EQ(shifts[0].perm, (std::vector<int>{1, 0, 3, 2}));
    const Cell period{{6, 6, 6}};
    RealBlocks up;
    RI::Tensor<double> t({2, 2});
    t.ptr()[0] = 1.25;
    t.ptr()[1] = -0.5;
    t.ptr()[2] = 0.75;
    t.ptr()[3] = 2.0;
    up[2][{3, Cell{{2, 2, 2}}}] = t;
    RealBlocks shifted;
    ASSERT_TRUE(ExxLriDetail::shift_blocks_translation(up, shifts[0], period, shifted));
    // (Ni1, Ni2, (2,2,2)) -> (Ni2, Ni1, (2,2,2)+(1,1,1)) folded onto [-3,3) -> (-3,-3,-3).
    ASSERT_TRUE(shifted.count(3));
    ASSERT_TRUE(shifted.at(3).count({2, Cell{{-3, -3, -3}}}));
    double scale = 0.0;
    EXPECT_DOUBLE_EQ(ExxLriDetail::compare_block_maps(shifted, shifted, &scale), 0.0);
    EXPECT_DOUBLE_EQ(scale, 2.0);
    RealBlocks modified = shifted;
    RI::Tensor<double> t2({2, 2});
    t2.ptr()[0] = 1.30;
    t2.ptr()[1] = -0.5;
    t2.ptr()[2] = 0.75;
    t2.ptr()[3] = 2.0;
    modified[3][{2, Cell{{-3, -3, -3}}}] = t2;
    EXPECT_NEAR(ExxLriDetail::compare_block_maps(shifted, modified, &scale), 0.05, 1e-12);

    // Even MP mesh: k0 * P = (2.5, 2.5, 2.5) flips sign when a cell index wraps by P=6.
    RealBlocks mp_up;
    mp_up[1][{2, Cell{{0, 0, -3}}}] = t;
    RealBlocks mp_shifted;
    ASSERT_TRUE(ExxLriDetail::shift_blocks_translation(
        mp_up, shifts[0], period, mp_shifted, std::array<double, 3>{{2.5, 2.5, 2.5}}));
    // (O2, Ni1, (0,0,-3)) -> (O1, Ni2, (-1,-1,-4)) wrapped onto (-1,-1,2), wrap=(0,0,-1), phase=-1.
    ASSERT_TRUE(mp_shifted.count(0));
    ASSERT_TRUE(mp_shifted.at(0).count({3, Cell{{-1, -1, 2}}}));
    EXPECT_DOUBLE_EQ(mp_shifted.at(0).at({3, Cell{{-1, -1, 2}}}).ptr()[0], -1.25);
    EXPECT_DOUBLE_EQ(mp_shifted.at(0).at({3, Cell{{-1, -1, 2}}}).ptr()[3], -2.0);
    // Original tensor must remain unmodified.
    EXPECT_DOUBLE_EQ(mp_up.at(1).at({2, Cell{{0, 0, -3}}}).ptr()[0], 1.25);
}
} // namespace

int main(int argc, char** argv)
{
    int processes = 1;
    int threads = 1;
    int rank = 0;
    Parallel_Global::read_pal_param(argc, argv, processes, threads, rank);
    POOL_WORLD = MPI_COMM_NULL;
    KP_WORLD = MPI_COMM_NULL;
    INT_BGROUP = MPI_COMM_NULL;
    BP_WORLD = MPI_COMM_NULL;
    GRID_WORLD = MPI_COMM_NULL;
    DIAG_WORLD = MPI_COMM_NULL;
    ::testing::InitGoogleTest(&argc, argv);
    const int result = RUN_ALL_TESTS();
    Parallel_Global::finalize_mpi();
    return result;
}
