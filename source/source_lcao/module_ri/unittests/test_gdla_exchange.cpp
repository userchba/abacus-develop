#include "../gdla_exchange.h"
#include "source_lcao/module_ri/gamma_coulomb.h"
#include "source_lcao/module_lr/gamma_pair_projection.h"
#include "source_base/parallel_global.h"
#include "source_base/parallel_reduce.h"
#include <cmath>
#include <complex>
#include <iostream>
#include <stdexcept>

namespace
{
template <typename T>
void check(T value)
{
    using Exchange = GdlaExchange<T>;
    using Cell = typename Exchange::Cell;
    using Blocks = typename Exchange::Blocks;
    const typename Exchange::Basis basis{{0, 1}};
    const std::map<int, typename Exchange::Position> positions{{0, {0., 0., 0.}}};
    const std::array<typename Exchange::Position, 3> lattice{{{1., 0., 0.}, {0., 1., 0.}, {0., 0., 1.}}};
    Exchange engine(basis, basis, false, MPI_COMM_SELF, positions, lattice, Cell{3, 1, 1}, false, false);
    const auto site = std::make_pair(0, Cell{});
    Blocks c;
    Blocks v;
    Blocks d;
    c[0][site] = RI::Tensor<T>({1, 1, 1});
    c[0][site].ptr()[0] = 0.5;
    v[0][site] = RI::Tensor<T>({1, 1});
    v[0][site].ptr()[0] = 2.;
    d[0][site] = RI::Tensor<T>({1, 1});
    engine.set_Cs(c, 0.);
    engine.set_Vs(v, 0.);
    typename Exchange::Sectors sectors;
    sectors[{0, 0}].insert(Cell{});
    for (int step = 0; step < 6; ++step)
    {
        engine.set_sectors(step == 0 || step == 5 ? nullptr : &sectors);
        const T density = (step + 1.) * value;
        d[0][site].ptr()[0] = density;
        const auto h = engine.contract(d, 0.);
        // The four contractions coincide for a single on-site orbital.
        const auto error = std::abs(h.at(0).at(site).ptr()[0] - 4. * 0.5 * 0.5 * 2. * density);
        if (!(error < 1e-13))
        {
            throw std::runtime_error("incorrect raw HSE exchange or stale density");
        }
    }
}

void check_periodic_derivatives()
{
    using Scalar = std::complex<double>;
    using Exchange = GdlaExchange<Scalar>;
    using Cell = Exchange::Cell;
    const Exchange::Basis basis{{0, 1}, {1, 1}};
    const std::map<int, Exchange::Position> positions{{0, {}}, {1, {0.5, 0., 0.}}};
    const std::array<Exchange::Position, 3> lattice{{{1., 0., 0.}, {0., 1., 0.}, {0., 0., 1.}}};
    const Cell period{3, 1, 1};
    Exchange ex(basis, basis, false, MPI_COMM_SELF, positions, lattice, period, false, true);
    Exchange::Blocks c;
    Exchange::Blocks v;
    Exchange::Gradient dc;
    Exchange::Gradient dv;
    Exchange::Strain dcr;
    Exchange::Strain dvr;
    for (int i = 0; i < 2; ++i)
    {
        const int sign = 1 - 2 * i;
        const std::pair<int, Cell> neighbor{1 - i, {sign, 0, 0}};
        RI::Tensor<Scalar> coefficient({1, 1, 1});
        coefficient.ptr()[0] = 0.5;
        c[i][{i, Cell{}}] = coefficient;
        RI::Tensor<Scalar> potential({1, 1});
        potential.ptr()[0] = 2.;
        v[i][neighbor] = potential;
        dv[1][i][neighbor] = potential * Scalar(1.5 * sign);
        dvr[1][0][i][neighbor] = potential * Scalar(2.25);
    }
    ex.set_Cs(c, 0.);
    ex.set_Vs(v, 0.);
    ex.set_derivatives(dc, false, 0.);
    ex.set_derivatives(dv, true, 0.);
    ex.set_strain(dcr, false, 0.);
    ex.set_strain(dvr, true, 0.);
    for (int spin = 0; spin < 2; ++spin)
    {
        Exchange::Blocks density;
        for (int i = 0; i < 2; ++i)
        {
            const int sign = 1 - 2 * i;
            RI::Tensor<Scalar> tile({1, 1});
            tile.ptr()[0] = Scalar(spin + 1., sign);
            density[i][{1 - i, {sign, 0, 0}}] = tile;
        }
        const std::string channel = std::to_string(spin);
        ex.save_density(channel, density);
    }
    // Identity pair expansion. Each end contributes half the derivative
    // of the raw trace. The strain uses the unwrapped distance 1 + 0.5.
    for (int spin = 0; spin < 2; ++spin)
    {
        const double weight = (spin + 1.) * (spin + 1.) + 1.;
        const Exchange::Forces f = ex.periodic_force(spin, 0.);
        const RI::Tensor<Scalar> s = ex.periodic_stress(spin, 0.);
        if (!(std::abs(f[1].at(0) - 3. * weight) < 1.e-11
              && std::abs(f[1].at(1) + 3. * weight) < 1.e-11
              && std::abs(s(1, 0) - 4.5 * weight) < 1.e-11 && std::abs(s(0, 1)) < 1.e-11))
        {
            throw std::runtime_error("Incorrect periodic exchange endpoints, spin channel or strain");
        }
    }
}

void check_gamma_images()
{
    using Blocks = GdlaExchange<double>::Blocks;
    RI::Tensor<double> original({1, 1});
    original.ptr()[0] = 3.;
    Blocks images, folded;
    images[1][{0, {-1, 0, 0}}] = original;
    images[1][{0, {0, 0, 0}}] = original;
    images[1][{0, {1, 0, 0}}] = original;
    ExxLriDetail::fold_gamma_rows(images, folded);
    if (folded.at(1).size() != 1 || folded.at(1).at({0, {}}).ptr()[0] != 9. || original.ptr()[0] != 3.)
    {
        throw std::runtime_error("Gamma image sum changed the original tensor");
    }
    std::array<RI::Tensor<double>, 3> gradient{{original, original, original}};
    ExxLriDetail::add_gamma_image(gradient, gradient);
    for (const RI::Tensor<double>& item : gradient)
    {
        if (item.ptr()[0] != 6.) throw std::runtime_error("Gamma gradient lost an image");
    }
}

void check_pair_projection()
{
    // A directed 2 x 1 block with nonconsecutive atoms on this rank.
    using Blocks = GdlaExchange<double>::Blocks;
    const int first[] = {0, 1, 2};
    const double left[] = {1, 2, 3, 4, 5, 6, 7, 8};
    const double right[] = {2, 4, 6, 8};
    Blocks blocks;
    RI::Tensor<double>& h = blocks[2][{0, {}}];
    h = RI::Tensor<double>({2, 1});
    h(0, 0) = 2.;
    h(1, 0) = -1.;
    double result[2] = {};
    LR::GammaProjection::project(blocks, first, 3, 4, left, 2, right, 1, 0.5, result);
    if (result[0] != 2. || result[1] != 10.) throw std::runtime_error("Incorrect local projection");
    double empty[2] = {};
    LR::GammaProjection::project(Blocks{}, first, 3, 4, left, 2, right, 1, 0.5, empty);
    if (empty[0] != 0. || empty[1] != 0.) throw std::runtime_error("Nonzero empty owner");
}

void check_projection_holes()
{
    // Exercise a rectangular rank-local H, including a missing block,
    // non-unit scaling, two sets of columns and overwrite semantics.
    using Blocks = GdlaExchange<double>::Blocks;
    const int first[] = {0, 1, 3, 4};
    const double left[] = {1, 2, 3, 4, 5, -1, -2, -3, 1, -5};
    const double right[] = {5, 1, 3, 4, -2, 1, -1, 2, 2, 1, 3, 4, 1, 5, 0};
    Blocks blocks;
    blocks[1][{0, {}}] = RI::Tensor<double>({2, 1});
    blocks[1][{0, {}}](0, 0) = -2;
    blocks[1][{0, {}}](1, 0) = 3;
    blocks[3][{2, {}}] = RI::Tensor<double>({1, 1});
    blocks[3][{2, {}}](0, 0) = -1;
    double result[6] = {1, 2, 3, 4, 5, 6};
    LR::GammaProjection::project(blocks, first, 4, 5, left, 2, right, 3, -0.25, result);
    for (int j = 0; j < 2; ++j)
    {
        for (int i = 0; i < 3; ++i)
        {
            const double* r = right + 5 * i;
            const double expected = -0.25 * ((-2 * r[1] + 3 * r[2]) * left[5 * j] - r[4] * left[5 * j + 3]);
            if (result[i + 3 * j] != expected) throw std::runtime_error("Incorrect sparse pair projection");
        }
    }
}

// K_ij = 4 C_iii V_ij C_jjj D_ij for diagonal, one-orbital coefficients.
// In particular a nonsymmetric transition density must not be symmetrized,
// retained from the previous call or screened at the ground-state threshold.
void check_gamma_derivative(int rank)
{
    using Exchange = GdlaExchange<double>;
    using Cell = Exchange::Cell;
    using Blocks = Exchange::Blocks;
    if (!Exchange::request_derivatives("gdla_gpu", true, 2, false, rank))
    {
        return;
    }
    const Exchange::Basis basis{{0, 1}, {1, 1}};
    const std::map<int, Exchange::Position> positions{{0, {0., 0., 0.}}, {1, {0.5, 0., 0.}}};
    const std::array<Exchange::Position, 3> lattice{{{1., 0., 0.}, {0., 1., 0.}, {0., 0., 1.}}};
    Exchange engine(basis, basis, true, MPI_COMM_WORLD, positions, lattice, Cell{1, 1, 1}, true, false);
    Blocks c;
    Blocks v;
    Blocks density;
    std::array<Blocks, 3> dc;
    std::array<Blocks, 3> dv;
    if (rank == 0)
    {
        for (int i = 0; i < 2; ++i)
        {
            c[i][{i, Cell{}}] = RI::Tensor<double>({1, 1, 1});
            c[i][{i, Cell{}}].ptr()[0] = 0.5;
            const int j = 1 - i;
            v[i][{j, Cell{}}] = RI::Tensor<double>({1, 1});
            v[i][{j, Cell{}}].ptr()[0] = 2.;
            density[i][{j, Cell{}}] = RI::Tensor<double>({1, 1});
            density[i][{j, Cell{}}].ptr()[0] = i + 1.;
            dv[1][i][{j, Cell{}}] = RI::Tensor<double>({1, 1});
            dv[1][i][{j, Cell{}}].ptr()[0] = i == 0 ? 3. : -3.;
        }
    }
    engine.set_Cs(c, 0.);
    engine.set_Vs(v, 0.);
    // Warm the optional C panel cache, change only W, then replace C.
    // Rebuild C through its setter so all panel orientations are invalidated.
    for (int step = 0; step < 3; ++step)
    {
        if (step == 1)
        {
            if (rank == 0)
            {
                for (int i = 0; i < 2; ++i) v[i][{1 - i, Cell{}}].ptr()[0] = 3.;
            }
            engine.set_Vs(v, 0.);
        }
        if (step == 2)
        {
            if (rank == 0)
            {
                for (int i = 0; i < 2; ++i) c[i][{i, Cell{}}].ptr()[0] = 1.;
            }
            engine.set_Cs(c, 0.);
        }
        const Blocks h = engine.contract(density, 0.);
        double actual[2] = {};
        for (int i = 0; i < 2; ++i)
        {
            if (h.count(i) && h.at(i).count({1 - i, Cell{}}))
            {
                actual[i] = h.at(i).at({1 - i, Cell{}}).ptr()[0];
            }
        }
        Parallel_Reduce::reduce_all(actual, 2);
        const double scale[3] = {2., 3., 12.};
        for (int i = 0; i < 2; ++i)
        {
            if (!(std::abs(actual[i] - (i + 1) * scale[step]) < 1.e-11))
            {
                throw std::runtime_error("Stale Gamma coefficients or weights");
            }
        }
    }
    if (rank == 0)
    {
        for (int i = 0; i < 2; ++i)
        {
            c[i][{i, Cell{}}].ptr()[0] = 0.5;
            v[i][{1 - i, Cell{}}].ptr()[0] = 2.;
        }
    }
    engine.set_Cs(c, 0.);
    engine.set_Vs(v, 0.);
    engine.set_derivatives(dc, false, 0.);
    engine.set_derivatives(dv, true, 0.);
    double result[6] = {};
    engine.add_derivative(density, density, result, 2);
    // C_ii = 1/2 gives the identity pair expansion. dV_01/dy_0 = 3
    // contributes 3 * (D_01^2 + D_10^2) on the first atom in the
    // full derivative. add_derivative assigns only the two exterior
    // endpoints. For identical densities, the interior term is equal.
    const double expected[6] = {0, 15, 0, 0, -15, 0};
    for (int i = 0; i < 6; ++i)
    {
        if (!(std::abs(2. * result[i] - expected[i]) < 1.e-11))
        {
            throw std::runtime_error("Wrong endpoint or Cartesian component in Gamma exchange derivative");
        }
    }
}

void check_gamma_response()
{
    using Exchange = GdlaExchange<double>;
    using Cell = Exchange::Cell;
    using Blocks = Exchange::Blocks;
    const Exchange::Basis basis{{0, 1}, {1, 1}};
    const std::map<int, Exchange::Position> positions{{0, {0., 0., 0.}}, {1, {0.5, 0., 0.}}};
    const std::array<Exchange::Position, 3> lattice{{{1., 0., 0.}, {0., 1., 0.}, {0., 0., 1.}}};
    Exchange engine(basis, basis, false, MPI_COMM_SELF, positions, lattice, Cell{1, 1, 1}, true, false);
    Blocks c;
    Blocks v;
    Blocks d;
    for (int i = 0; i < 2; ++i)
    {
        c[i][{i, Cell{}}] = RI::Tensor<double>({1, 1, 1});
        c[i][{i, Cell{}}].ptr()[0] = 0.5;
        for (int j = 0; j < 2; ++j)
        {
            v[i][{j, Cell{}}] = RI::Tensor<double>({1, 1});
            v[i][{j, Cell{}}].ptr()[0] = 2.;
            d[i][{j, Cell{}}] = RI::Tensor<double>({1, 1});
            d[i][{j, Cell{}}].ptr()[0] = 1. + 2 * i - j * 0.25;
        }
    }
    engine.set_Cs(c, 0.);
    engine.set_Vs(v, 0.);
    engine.contract(d, 1.e-4);
    for (double scale : {1.e-10, -1.e-2})
    {
        for (int i = 0; i < 2; ++i)
        {
            for (int j = 0; j < 2; ++j)
            {
                d[i][{j, Cell{}}].ptr()[0] = scale * (1. + 2 * i - j * 0.25);
            }
        }
        const Blocks h = engine.contract(d, 0.);
        for (int i = 0; i < 2; ++i)
        {
            for (int j = 0; j < 2; ++j)
            {
                const double expected = 2. * d.at(i).at({j, Cell{}}).ptr()[0];
                if (!(std::abs(h.at(i).at({j, Cell{}}).ptr()[0] - expected) < 1.e-12 * std::abs(expected)))
                {
                    throw std::runtime_error("Gamma exchange lost a directed density element");
                }
            }
        }
    }
}
}

int main(int argc, char** argv)
{
    int size = 0;
    int threads = 0;
    int rank = 0;
    Parallel_Global::read_pal_param(argc, argv, size, threads, rank);
    POOL_WORLD = MPI_COMM_NULL;
    KP_WORLD = MPI_COMM_NULL;
    INT_BGROUP = MPI_COMM_NULL;
    BP_WORLD = MPI_COMM_NULL;
    GRID_WORLD = MPI_COMM_NULL;
    DIAG_WORLD = MPI_COMM_NULL;
    check_periodic_derivatives();
    check_gamma_images();
    check_pair_projection();
    check_projection_holes();
    check_gamma_response();
    check_gamma_derivative(rank);
    check(0.2);
    check(std::complex<double>(0.2, -0.3));
    std::cout << "GDLA Gamma response, image folding, projection and HSE channels passed" << std::endl;
    Parallel_Global::finalize_mpi();
}
