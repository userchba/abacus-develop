#include "zeq_solver.h"
#include "source_base/opt_cg.h"
#include "source_base/parallel_reduce.h"
#include <algorithm>
#include <cmath>
#include <sstream>
namespace LR
{
    void solve_Z_PCG(double* z, const double* rhs, int ld, int nstates, const double* gaps,
                     const std::function<void(const double*, double*)>& apply)
    {
        ModuleBase::timer::start("Z_vector", "solve_Z_PCG");
        const double tol = 1e-6;
        const double floor_ry = 1e-8;
        const int maxiter = 100;
        const std::size_t n = static_cast<std::size_t>(ld) * nstates;
        const std::size_t storage = std::max<std::size_t>(1, n);
        std::vector<double> residual(storage);
        std::vector<double> p(storage);
        std::vector<double> ap(storage);
        std::vector<double> inverse(ld);
        for (int j = 0; j < ld; ++j)
        {
            inverse[j] = 1.0 / std::max(gaps[j], floor_ry);
        }
        for (std::size_t i = 0; i < n; ++i)
        {
            z[i] = 0.0;
            residual[i] = rhs[i];
        }
        // Solve all states in the direct sum of their distributed spaces.
        // The preconditioner changes the direction, never the stopping norm.
        double previous = 0.0;
        int iterations = 0;
        for (; iterations < maxiter; ++iterations)
        {
            double norms[2] = {};
            for (int state = 0; state < nstates; ++state)
            {
                const std::size_t offset = static_cast<std::size_t>(state) * ld;
                for (int j = 0; j < ld; ++j)
                {
                    const std::size_t i = offset + j;
                    ap[i] = residual[i] * inverse[j];
                    norms[0] += residual[i] * residual[i];
                    norms[1] += residual[i] * ap[i];
                }
            }
            Parallel_Reduce::reduce_all(norms, 2);
            if (norms[0] < tol * tol)
            {
                break;
            }
            if (!(norms[1] > 0) || !std::isfinite(norms[1]))
            {
                ModuleBase::timer::end("Z_vector", "solve_Z_PCG");
                throw std::runtime_error("Invalid preconditioned Z-vector residual");
            }
            const double beta = iterations == 0 ? 0.0 : norms[1] / previous;
            for (std::size_t i = 0; i < n; ++i)
            {
                p[i] = ap[i] + beta * p[i];
                ap[i] = 0.0;
            }
            apply(p.data(), ap.data());
            double curvature = 0.0;
            for (std::size_t i = 0; i < n; ++i)
            {
                curvature += p[i] * ap[i];
            }
            Parallel_Reduce::reduce_all(curvature);
            if (!(curvature > 0) || !std::isfinite(curvature))
            {
                ModuleBase::timer::end("Z_vector", "solve_Z_PCG");
                throw std::runtime_error("Z-vector PCG requires a positive definite orbital Hessian");
            }
            const double step = norms[1] / curvature;
            for (std::size_t i = 0; i < n; ++i)
            {
                z[i] += step * p[i];
                residual[i] -= step * ap[i];
            }
            previous = norms[1];
            std::cout << "Z-vector PCG iter=" << iterations << " residual=" << std::sqrt(norms[0]) << std::endl;
        }
        std::fill(ap.begin(), ap.end(), 0.0);
        apply(z, ap.data());
        double error = 0.0;
        for (std::size_t i = 0; i < n; ++i)
        {
            const double diff = ap[i] - rhs[i];
            error += diff * diff;
        }
        Parallel_Reduce::reduce_all(error);
        const double norm = std::sqrt(error);
        std::cout << "Z-vector PCG iterations=" << iterations << " true residual=" << norm
                  << " tolerance=" << tol << std::endl;
        ModuleBase::timer::end("Z_vector", "solve_Z_PCG");
        if (!(norm < tol))
        {
            throw std::runtime_error("Z-vector PCG failed the true residual check. Excited-state forces are invalid.");
        }
    }

    void solve_Z_CG(double* const Z, double* R, const int& ld, const int& nstates,
        std::function<void(const double* const, double* const)> f_LZ, const bool test_force)
    {
        ModuleBase::TITLE("Z_vector", "solve_Z_CG");
        ModuleBase::timer::start("Z_vector", "solve_Z_CG");
        const int maxiter = 100;
        double tol = 1e-6;
        double residual_squared = 0.0;
        for (int i = 0; i < nstates * ld; ++i)
        {
            residual_squared += R[i] * R[i];
        }
        Parallel_Reduce::reduce_all(residual_squared);
        double residual = std::sqrt(residual_squared);
        const int size = nstates * ld;
        container::Tensor P = LR_Util::newTensor<double>({ nstates, ld });   // step length
        container::Tensor LP = LR_Util::newTensor<double>({ nstates, ld }); //f_LZ(P)
        std::fill_n(Z, size, 0.0);

        ModuleBase::Opt_CG cg;
        cg.allocate(size);
        cg.init_b(R);
        std::cout << "Start solving Z-vector equaiton with CG method ..." << std::endl;
        int iterations = 0;
        for (; iterations < maxiter; ++iterations)
        {
            if (residual < tol)
            {
                break;
            }
            cg.next_direct(LP.data<double>(), 0, P.data<double>());
            residual = cg.get_residual();
            std::cout << "iter=" << iterations << " residual=" << residual << std::endl;
            // std::cout << "Z=" << std::endl;
            // LR_Util::print_value(P.data<double>(), nstates, ld);
            // std::cout << "LZ before=" << std::endl;
            // LR_Util::print_value(LP.data<double>(), nstates, ld);
            f_LZ(P.data<double>(), LP.data<double>());  // L: act each operators on P
            // std::cout << "LZ=" << std::endl;
            // LR_Util::print_value(LP.data<double>(), nstates, ld);
            int ifPD = 0;   //???
            double step = cg.step_length(LP.data<double>(), P.data<double>(), ifPD);
            const double* direction = P.data<double>();
            for (int i = 0; i < size; ++i)
            {
                Z[i] += step * direction[i];
            }
            residual = cg.get_residual();
        }
        // Recursive convergence is insufficient: certify the vector actually returned.
        f_LZ(Z, LP.data<double>());
        residual_squared = 0.0;
        for (int i = 0; i < size; ++i)
        {
            const double difference = LP.data<double>()[i] - R[i];
            residual_squared += difference * difference;
        }
        Parallel_Reduce::reduce_all(residual_squared);
        residual = std::sqrt(residual_squared);
        std::cout << "Z-vector CG true residual=" << residual << " tolerance=" << tol << std::endl;
        if (!(residual < tol))
        {
            std::ostringstream message;
            message << "Z-vector CG did not converge after " << iterations
                    << " iterations (true residual=" << residual << ", tolerance=" << tol
                    << "). Excited-state forces are not valid.";
            ModuleBase::timer::end("Z_vector", "solve_Z_CG");
            throw std::runtime_error(message.str());
        }
        if (test_force)
        {
            std::cout << "Final Z-vector:" << std::endl;
            LR_Util::print_value(Z, nstates, ld);
        }
        ModuleBase::timer::end("Z_vector", "solve_Z_CG");
    }

    void solve_Z_CG(std::complex<double>* const Z, std::complex<double>* R, const int& ld, const int& nstates,
        std::function<void(const std::complex<double>* const, std::complex<double>* const)> f_LZ, const bool test_force)
    {
        throw std::runtime_error("complex Z-vector solver is not implemented yet");
    }

}
