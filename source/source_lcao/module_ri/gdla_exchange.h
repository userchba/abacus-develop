#ifndef ABACUS_GDLA_EXCHANGE_H
#define ABACUS_GDLA_EXCHANGE_H

#include <RI/global/Tensor.h>
#include <array>
#include <map>
#include <memory>
#include <mpi.h>
#include <set>
#include <string>

namespace gdla
{
namespace contractions
{
template <class T> class PeriodicGW;
template <class T> class PeriodicEXX;
}
}

// Exchange has the four C-W-C-G contractions with W=V and G=D.
// Keep the engine across SCF iterations. ABACUS owns spin, signs and energy.
template <typename T>
class GdlaExchange
{
  public:
    using Basis = std::map<int, std::size_t>;
    using Cell = std::array<int, 3>;
    using Position = std::array<double, 3>;
    using Blocks = std::map<int, std::map<std::pair<int, Cell>, RI::Tensor<T>>>;
    using Gradient = std::array<Blocks, 3>;
    using Strain = std::array<Gradient, 3>;
    using Forces = std::array<std::map<int, T>, 3>;
    using Sectors = std::map<std::pair<int, int>, std::set<Cell>>;

    GdlaExchange(const Basis& ao, const Basis& aux, bool gpu, MPI_Comm comm,
                 const std::map<int, Position>& positions,
                 const std::array<Position, 3>& lattice, Cell period, bool gamma_pairs, bool hse_derivatives);
    ~GdlaExchange();
    bool compact() const;
    static bool request_hse_derivatives(bool needed, bool gamma_pairs);
    bool periodic_derivatives() const { return bool(periodic_) || bool(gradient_); }
    // Real fields on a device: one contraction per spin gives the force and the stress.
    // dC and dV stay on the host, and no strain fields are needed.
    bool energy_gradient() const { return bool(gradient_); }
    void set_gradients(const Gradient& data, bool coulomb, bool print);
    void set_strain(const Strain& data, bool coulomb, double threshold);
    void save_density(const std::string& spin, const Blocks& density);
    Forces periodic_force(int spin, double threshold);
    RI::Tensor<T> periodic_stress(int spin, double threshold, bool symmetric = false);
    bool gamma_pairs() const { return bool(gamma_); }
    void set_Vs(const Blocks& v, double threshold);
    void set_Cs(const Blocks& c, double threshold);
    void set_sectors(const Sectors* sectors);
    static bool request_derivatives(const std::string& backend, bool gamma_pairs, int spins, bool stress, int rank);
    bool has_derivatives() const;
    void set_derivatives(const std::array<Blocks, 3>& data, bool coulomb, double threshold);
    void add_derivative(const Blocks& inner, const Blocks& outer, double* f, int atoms);
    Blocks contract(const Blocks& d, double threshold);

  private:
    struct Gamma;
    struct EnergyGradient;
    const EnergyGradient& energy_gradient(int spin, double threshold);
    std::unique_ptr<Gamma> gamma_;
    std::unique_ptr<EnergyGradient> gradient_;
    std::unique_ptr<gdla::contractions::PeriodicGW<T>> engine_;
    std::unique_ptr<gdla::contractions::PeriodicEXX<T>> periodic_;
    std::map<std::string, Blocks> densities_;
    bool reduced_ = false;
    double admit_ = 1.0; // scales the G screening threshold
    Sectors sectors_;
};

#endif
