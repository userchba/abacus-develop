#include "gdla_exchange.h"
#include "source_base/parallel_reduce.h"
#include "source_base/timer.h"

#include <gdla/contractions.hpp>
#include <gdla/gdla_config.h>
#if __has_include(<gdla/contractions/periodic_exx_gradient.hpp>) && GDLA_HAS_CHI0_KERNELS
#include <gdla/contractions/periodic_exx_gradient.hpp>
#define ABACUS_GDLA_ENERGY_GRADIENT
#endif
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace
{
class GammaDerivatives : public gdla::contractions::GW
{
  public:
    bool has_dc = false;
    bool has_dv = false;
#if GDLA_HAS_GAMMA_EXCHANGE_DERIVATIVE
    void add(const Native& inner, const Native& outer, double* result, int atoms)
    {
        const Tiles g = screened_tiles("Gs_", inner, 0., 2);
        const Tiles ext = screened_tiles("Gs_", outer, 0., 2);
        const Tiles& c = field("Cs_");
        const Tiles& w = field("Ws_");
        std::vector<double> local(3 * atoms);
        std::array<std::map<int, double>, 3> force;
#if defined(GDLA_HAS_GAMMA_EXCHANGE_GRADIENT) && GDLA_HAS_GAMMA_EXCHANGE_GRADIENT
        std::array<const Tiles*, 3> dc;
        std::array<const Tiles*, 3> dw;
        for (int k = 0; k < 3; ++k)
        {
            dc[k] = &field("Cs_d" + std::to_string(k));
            dw[k] = &field("Ws_d" + std::to_string(k));
        }
        gdla::contractions::detail::Pair2D::exchange_gradient_device(*grid_, ao_, aux_, c, w, dc, dw, g, ext, force);
#else
        for (int k = 0; k < 3; ++k)
        {
            const Tiles& dc = field("Cs_d" + std::to_string(k));
            const Tiles& dw = field("Ws_d" + std::to_string(k));
            gdla::contractions::detail::Pair2D::exchange_derivative_device(
                *grid_, ao_, aux_, c, w, dc, dw, g, ext, force[k]);
        }
#endif
        for (int k = 0; k < 3; ++k)
        {
            for (const std::pair<const int, double>& f : force[k])
            {
                local.at(3 * f.first + k) = f.second;
            }
        }
        Parallel_Reduce::reduce_all(local.data(), 3 * atoms);
        for (int j = 0; j < 3 * atoms; ++j) result[j] += local[j];
    }
#endif
};

// The spin blocks of one SCF step (uu and ud with SOC) are screened differently, and
// blocks cross the threshold as the density converges. Each change of the G directory
// makes the engine rebuild its execution plan (about 10 s per call for Mo2C SOC on a 9^3
// mesh). With retained screening the directory only grows; admitting blocks from a lower
// threshold makes it settle within the first step, after which every call reuses the plan.
// Keeping more blocks only adds accuracy. ABACUS_GDLA_RETAIN_G=0 restores plain screening;
// ABACUS_GDLA_G_ADMIT (default 0.1) scales the admission threshold. LibGDLA builds without
// retain_screened_Gs keep plain screening.
bool retain_requested()
{
    const char* env = std::getenv("ABACUS_GDLA_RETAIN_G");
    return !(env && std::strcmp(env, "0") == 0);
}
template <class Engine>
auto retain_screened(Engine& engine, int) -> decltype(engine.retain_screened_Gs(true), bool())
{
    const bool on = retain_requested();
    engine.retain_screened_Gs(on);
    return on;
}
template <class Engine>
bool retain_screened(Engine&, long)
{
    return false;
}
double admission(bool retained)
{
    if (!retained)
    {
        return 1.0;
    }
    const char* env = std::getenv("ABACUS_GDLA_G_ADMIT");
    const double f = env ? std::atof(env) : 0.1;
    return f > 0.0 && f <= 1.0 ? f : 0.1;
}
} // namespace

template <typename T>
struct GdlaExchange<T>::Gamma
{
    GammaDerivatives solver;
};

template <typename T>
struct GdlaExchange<T>::EnergyGradient
{
#ifdef ABACUS_GDLA_ENERGY_GRADIENT
    EnergyGradient(const Basis& ao, const Basis& aux) : solver(ao, aux) {}
    gdla::contractions::PeriodicEXXGradient<double> solver;
#endif
    // C and V share their tiles with the caller. The exchange engine gives up its device
    // copies during a gradient run and loads them again for the next Hamiltonian.
    Blocks c;
    Blocks v;
    double c_threshold = 0.0;
    double v_threshold = 0.0;
    bool engine_loaded = true;
    std::map<int, Forces> force;
    std::map<int, RI::Tensor<T>> stress;
    bool print = false;
};

template <typename T>
GdlaExchange<T>::GdlaExchange(const Basis& ao, const Basis& aux, bool gpu, MPI_Comm comm,
                              const std::map<int, Position>& positions,
                              const std::array<Position, 3>& lattice, Cell period, bool gamma_pairs, bool hse_derivatives)
{
    if (gamma_pairs)
    {
        if (!std::is_same<T, double>::value || period != Cell{1, 1, 1})
        {
            throw std::invalid_argument("Gamma atom-pair exchange requires a real one-cell mesh");
        }
        gamma_.reset(new Gamma);
        gamma_->solver.use_atom_pairs(ao, aux);
        gamma_->solver.use_gpu(gpu);
        gamma_->solver.set_parallel(comm, positions, lattice, period);
        return;
    }
    engine_.reset(new gdla::contractions::PeriodicGW<T>(ao, aux));
    engine_->use_gpu(gpu);
    engine_->prefer_compact_gpu(gpu);
    engine_->set_parallel(comm, positions, lattice, period);
    // Keep the derivative sums unrestricted, even when H uses irreducible sectors.
#ifdef ABACUS_GDLA_ENERGY_GRADIENT
    if constexpr (std::is_same<T, double>::value)
    {
        const char* env = std::getenv("ABACUS_GDLA_ENERGY_GRADIENT");
        if (hse_derivatives && gpu && !(env && std::strcmp(env, "0") == 0))
        {
            gradient_.reset(new EnergyGradient(ao, aux));
            gradient_->solver.use_gpu(true);
            gradient_->solver.set_parallel(comm, positions, lattice, period);
        }
    }
#endif
    if (hse_derivatives && !gradient_)
    {
        periodic_.reset(new gdla::contractions::PeriodicEXX<T>(ao, aux));
        periodic_->use_gpu(gpu);
        periodic_->set_parallel(comm, positions, lattice, period);
    }
    admit_ = admission(retain_screened(*engine_, 0));
}

template <typename T>
GdlaExchange<T>::~GdlaExchange() = default;

template <typename T>
bool GdlaExchange<T>::compact() const
{
    return engine_ && engine_->uses_compact_gpu();
}

template <typename T>
void GdlaExchange<T>::set_Vs(const Blocks& v, double threshold)
{
    if constexpr (std::is_same<T, double>::value)
    {
        if (gamma_) return gamma_->solver.set_Ws(v, threshold);
    }
    engine_->set_Ws(v, threshold);
    if (periodic_) periodic_->set_Vs(v, threshold);
#ifdef ABACUS_GDLA_ENERGY_GRADIENT
    if constexpr (std::is_same<T, double>::value)
    {
        if (gradient_)
        {
            gradient_->v = v;
            gradient_->v_threshold = threshold;
            gradient_->solver.set_Vs(v, threshold);
        }
    }
#endif
}

template <typename T>
void GdlaExchange<T>::set_Cs(const Blocks& c, double threshold)
{
    if constexpr (std::is_same<T, double>::value)
    {
        if (gamma_) return gamma_->solver.set_Cs(c, threshold);
    }
    engine_->set_Cs(c, threshold);
    if (periodic_) periodic_->set_Cs(c, threshold);
#ifdef ABACUS_GDLA_ENERGY_GRADIENT
    if constexpr (std::is_same<T, double>::value)
    {
        if (gradient_)
        {
            gradient_->c = c;
            gradient_->c_threshold = threshold;
            gradient_->solver.set_Cs(c, threshold);
        }
    }
#endif
}

template <typename T>
void GdlaExchange<T>::set_sectors(const Sectors* sectors)
{
    if (gamma_)
    {
        if (sectors) throw std::invalid_argument("Gamma atom pairs require unrestricted output sectors");
        return;
    }
    // Changing sectors invalidates the periodic execution plan.
    const bool reduced = sectors != nullptr;
    if (reduced == reduced_ && (!reduced || *sectors == sectors_))
    {
        return;
    }
    sectors_ = reduced ? *sectors : Sectors{};
    engine_->set_symmetry(reduced, sectors_);
    reduced_ = reduced;
}

template <typename T>
typename GdlaExchange<T>::Blocks GdlaExchange<T>::contract(const Blocks& d, double threshold)
{
    if constexpr (std::is_same<T, double>::value)
    {
        if (gamma_)
        {
            gamma_->solver.set_Gs(d, threshold);
            gamma_->solver.cal_Sigmas();
            return std::move(gamma_->solver.Sigmas);
        }
    }
#ifdef ABACUS_GDLA_ENERGY_GRADIENT
    if (gradient_ && !gradient_->engine_loaded)
    {
        gradient_->solver.release();
        engine_->set_Ws(gradient_->v, gradient_->v_threshold);
        engine_->set_Cs(gradient_->c, gradient_->c_threshold);
        gradient_->engine_loaded = true;
    }
#endif
    // Consume each spin channel before reusing the same device storage.
    engine_->set_Gs(d, threshold * admit_);
    engine_->cal_Sigmas();
    return std::move(engine_->Sigmas);
}

template <typename T>
bool GdlaExchange<T>::request_derivatives(const std::string& backend, bool gamma_pairs, int spins, bool stress, int rank)
{
    const char* request = std::getenv("ABACUS_LR_GDLA_FORCE");
    if (!request || std::strcmp(request, "1") != 0)
    {
        return false;
    }
#if GDLA_HAS_GAMMA_EXCHANGE_DERIVATIVE
    if (!std::is_same<T, double>::value || backend != "gdla_gpu" || !gamma_pairs || spins != 2 || stress)
    {
        throw std::invalid_argument("Device LR derivatives require two spins at real Gamma with gdla_gpu and no stress");
    }
    if (rank == 0)
    {
        std::cout << "LR Gamma 2D analytic exchange derivatives gdla_gpu" << std::endl;
    }
    return true;
#else
    throw std::invalid_argument("ABACUS_LR_GDLA_FORCE requires LibGDLA with Gamma exchange derivatives");
#endif
}

template <typename T>
bool GdlaExchange<T>::has_derivatives() const
{
    return gamma_ && gamma_->solver.has_dc && gamma_->solver.has_dv;
}

template <typename T>
void GdlaExchange<T>::set_derivatives(const std::array<Blocks, 3>& data, bool coulomb, double threshold)
{
    if (periodic_)
    {
        if (coulomb) periodic_->set_dVs(data, threshold);
        else periodic_->set_dCs(data, threshold);
        return;
    }
    if constexpr (std::is_same<T, double>::value)
    {
        if (!gamma_) throw std::invalid_argument("Gamma derivatives need a Gamma 2D backend");
        for (int k = 0; k < 3; ++k)
        {
            const std::string suffix = "d" + std::to_string(k);
            if (coulomb) gamma_->solver.set_Ws(data[k], threshold, suffix);
            else gamma_->solver.set_Cs(data[k], threshold, suffix);
        }
        if (coulomb) gamma_->solver.has_dv = true;
        else gamma_->solver.has_dc = true;
    }
    else throw std::invalid_argument("Gamma derivatives need a real density");
}

template <typename T>
void GdlaExchange<T>::add_derivative(const Blocks& inner, const Blocks& outer, double* f, int atoms)
{
#if GDLA_HAS_GAMMA_EXCHANGE_DERIVATIVE
    ModuleBase::timer::Scope timer("GdlaExchange", "add_derivative");
    if constexpr (std::is_same<T, double>::value)
    {
        if (!has_derivatives()) throw std::logic_error("Gamma exchange derivatives were not initialized");
        gamma_->solver.add(inner, outer, f, atoms);
    }
    else throw std::invalid_argument("Gamma derivatives need a real density");
#else
    throw std::logic_error("LibGDLA Gamma exchange derivatives unavailable");
#endif
}

template <typename T>
bool GdlaExchange<T>::request_hse_derivatives(bool needed, bool gamma_pairs)
{
    const char* request = std::getenv("ABACUS_GDLA_HSE_DERIVATIVES");
    return needed && !gamma_pairs && request && std::strcmp(request, "1") == 0;
}

template <typename T>
void GdlaExchange<T>::set_strain(const Strain& data, bool coulomb, double threshold)
{
    if (coulomb) periodic_->set_dVRs(data, threshold);
    else periodic_->set_dCRs(data, threshold);
}

template <typename T>
void GdlaExchange<T>::save_density(const std::string& spin, const Blocks& density)
{
    // RI tensors share their buffers. Keep the last unscreened D from each
    // channel until both derivatives have used it, without a second SCF redistribution.
    densities_[spin] = density;
    if (gradient_)
    {
        gradient_->force.clear();
        gradient_->stress.clear();
    }
}

template <typename T>
void GdlaExchange<T>::set_gradients(const Gradient& data, bool coulomb, bool print)
{
    gradient_->print = print;
#ifdef ABACUS_GDLA_ENERGY_GRADIENT
    if constexpr (std::is_same<T, double>::value)
    {
        if (coulomb) gradient_->solver.set_dVs(data);
        else gradient_->solver.set_dCs(data);
    }
#endif
}

template <typename T>
const typename GdlaExchange<T>::EnergyGradient& GdlaExchange<T>::energy_gradient(int spin, double threshold)
{
#ifdef ABACUS_GDLA_ENERGY_GRADIENT
    if constexpr (std::is_same<T, double>::value)
    {
        if (gradient_->force.count(spin) == 0)
        {
            ModuleBase::timer::Scope timer("GdlaExchange", "energy_gradient");
            if (gradient_->engine_loaded)
            {
                engine_->free_Gs();
                engine_->free_Cs();
                engine_->free_Ws();
                gradient_->engine_loaded = false;
            }
            gradient_->solver.run(densities_.at(std::to_string(spin)), threshold * admit_);
            if (gradient_->print)
            {
                std::cout << " EXX energy gradient: " << gradient_->solver.description() << std::endl;
            }
            gradient_->force[spin] = gradient_->solver.force;
            gradient_->stress[spin] = gradient_->solver.stress;
        }
    }
#endif
    return *gradient_;
}

template <typename T>
typename GdlaExchange<T>::Forces GdlaExchange<T>::periodic_force(int spin, double threshold)
{
    ModuleBase::timer::Scope timer("GdlaExchange", "periodic_force");
    if (gradient_) return this->energy_gradient(spin, threshold).force.at(spin);
    const Blocks& density = densities_.at(std::to_string(spin));
    periodic_->set_Ds(density, threshold);
    periodic_->cal_force();
    return std::move(periodic_->force);
}

template <typename T>
RI::Tensor<T> GdlaExchange<T>::periodic_stress(int spin, double threshold, bool symmetric)
{
    ModuleBase::timer::Scope timer("GdlaExchange", "periodic_stress");
    if (gradient_) return this->energy_gradient(spin, threshold).stress.at(spin);
    const Blocks& density = densities_.at(std::to_string(spin));
    periodic_->set_Ds(density, threshold);
    periodic_->cal_stress(false, symmetric);
    return std::move(periodic_->stress);
}

template class GdlaExchange<double>;
template class GdlaExchange<std::complex<double>>;
