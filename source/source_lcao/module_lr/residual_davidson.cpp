#include "residual_davidson.h"

#include "source_base/parallel_device.h"
#include "source_base/parallel_reduce.h"
#include "source_base/timer.h"
#include "source_base/module_container/base/third_party/lapack.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <utility>
#include <stdexcept>

namespace LR
{
namespace
{
using Column = std::vector<double>;
using Basis = std::vector<Column>;

double dot_local(const Column& a, const Column& b)
{
    double value = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i)
    {
        value += a[i] * b[i];
    }
    return value;
}

double norm(const Column& v)
{
    double sq = dot_local(v, v);
    Parallel_Reduce::reduce_pool(sq);
    if (!std::isfinite(sq))
    {
        throw std::runtime_error("Nonfinite LR Davidson norm");
    }
    return std::sqrt(sq);
}

void add_scaled(Column& x, double scale, const Column& v)
{
    for (std::size_t i = 0; i < x.size(); ++i)
    {
        x[i] += scale * v[i];
    }
}

bool append(Basis& basis, Column trial)
{
    const double initial = norm(trial);
    if (initial == 0.0)
    {
        return false;
    }
    // Two global orthogonalizations, also on ranks owning no transitions.
    const int count = basis.size();
    Column overlap(count);
    for (int pass = 0; pass < 2 && count; ++pass)
    {
        for (int i = 0; i < count; ++i)
        {
            overlap[i] = dot_local(basis[i], trial);
        }
        Parallel_Reduce::reduce_pool(overlap.data(), count);
        for (int i = 0; i < count; ++i)
        {
            add_scaled(trial, -overlap[i], basis[i]);
        }
    }
    const double length = norm(trial);
    if (length <= initial * 1e-10)
    {
        return false;
    }
    for (double& value : trial)
    {
        value /= length;
    }
    basis.push_back(std::move(trial));
    return true;
}

Basis rotate(const Basis& basis, const Column& coeff, int keep)
{
    const int size = basis.size();
    Basis result(keep, Column(basis.front().size()));
    for (int j = 0; j < keep; ++j)
    {
        for (int i = 0; i < size; ++i)
        {
            add_scaled(result[j], coeff[j * size + i], basis[i]);
        }
    }
    return result;
}

void project(const Basis& q, const Basis& hq, const hsolver::diag_comm_info& pool, Column& matrix, Column& eig)
{
    const int size = q.size();
    matrix.resize(size * size);
    eig.resize(size);
    for (int j = 0; j < size; ++j)
    {
        for (int i = 0; i <= j; ++i)
        {
            matrix[j * size + i] = dot_local(q[i], hq[j]);
        }
    }
    Parallel_Reduce::reduce_pool(matrix.data(), size * size);
    int info = 0;
    if (pool.rank == 0)
    {
        const int lwork = 64 * size;
        Column work(lwork);
        container::lapackConnector::heev('V', 'U', size, matrix.data(), size,
                                          eig.data(), work.data(), lwork, info);
    }
#ifdef __MPI
    Parallel_Common::bcast_data(&info, 1, pool.comm, 0);
#endif
    if (info != 0)
    {
        throw std::runtime_error("LR Davidson projected eigensolve failed");
    }
#ifdef __MPI
    Parallel_Common::bcast_data(matrix.data(), size * size, pool.comm, 0);
    Parallel_Common::bcast_data(eig.data(), size, pool.comm, 0);
#endif
}
} // namespace

int residual_davidson(double* x, double* eigenvalues, int roots, int up_size,
                      const std::vector<double>& gaps, int expansion, int maxiter, double tolerance,
                      const hsolver::diag_comm_info& pool,
                      const std::function<void(const double*, double*, int)>& apply)
{
    ModuleBase::timer::Scope timer("HSolverLR", "residual_davidson");
    const std::size_t n = gaps.size();
    const std::size_t length = std::max<std::size_t>(1, n);
    if (roots < 1 || expansion < 2 || roots > 46340 / expansion || up_size < 0
        || static_cast<std::size_t>(up_size) > n || !(tolerance > 0))
    {
        throw std::invalid_argument("Invalid LR Davidson problem dimensions or tolerance");
    }
    const int capacity = roots * expansion;
    const int retain = std::min(roots + 2, capacity - roots);
    const double threshold = std::min(1e-8, tolerance);
    Basis q;
    Basis hq;
    for (int k = 0; k < roots; ++k)
    {
        Column guess(length);
        if (n)
        {
            std::copy_n(x + k * n, n, guess.begin());
        }
        if (!append(q, std::move(guess)))
        {
            throw std::runtime_error("Dependent LR Davidson guesses");
        }
    }
    // The default open-shell guesses pair up and down transitions. Also
    // resolve their independent spin combinations in the starting space.
    for (int k = 0; k < roots && static_cast<int>(q.size()) < retain; ++k)
    {
        Column guess(length);
        if (up_size)
        {
            std::copy_n(x + k * n, up_size, guess.begin());
        }
        append(q, std::move(guess));
    }
    int applied = 0;
    int restarts = 0;
    for (int iter = 1; iter <= maxiter; ++iter)
    {
        // The open-shell operator acts one column at a time. Cache Hq across
        // Rayleigh-Ritz solves and rotate it with q on every restart.
        while (hq.size() < q.size())
        {
            const std::size_t next = hq.size();
            hq.emplace_back(length);
            apply(q[next].data(), hq[next].data(), 1);
            ++applied;
        }
        Column coeff;
        Column eig;
        project(q, hq, pool, coeff, eig);
        const int size = q.size();
        const bool restart = size + roots > capacity;
        const int keep = restart ? retain : roots;
        Basis ritz = rotate(q, coeff, keep);
        Basis images = rotate(hq, coeff, keep);
        Basis residual(roots);
        Column errors(roots);
        bool converged = true;
        for (int k = 0; k < roots; ++k)
        {
            residual[k] = images[k];
            add_scaled(residual[k], -eig[k], ritz[k]);
            errors[k] = norm(residual[k]);
            converged = converged && errors[k] < threshold;
        }
        if (pool.rank == 0)
        {
            std::cout << "LR Davidson iteration=" << iter << " vectors=" << applied << " restarts=" << restarts;
            for (int k = 0; k < roots; ++k)
            {
                std::cout << " eig_Ry=" << eig[k] << " residual=" << errors[k];
            }
            std::cout << std::endl;
        }
        if (converged)
        {
            for (int k = 0; k < roots; ++k)
            {
                Column check(length);
                apply(ritz[k].data(), check.data(), 1);
                add_scaled(check, -eig[k], ritz[k]);
                const double error = norm(check);
                if (pool.rank == 0)
                {
                    std::cout << "LR Davidson root " << k << " true residual=" << error << " Ry" << std::endl;
                }
                if (!(error < threshold))
                {
                    throw std::runtime_error("LR Davidson failed the true residual test");
                }
                if (n)
                {
                    std::copy_n(ritz[k].data(), n, x + k * n);
                }
                eigenvalues[k] = eig[k];
            }
            return iter;
        }
        if (restart)
        {
            q.swap(ritz);
            hq.swap(images);
            ++restarts;
        }
        for (int k = 0; k < roots; ++k)
        {
            if (errors[k] < threshold)
            {
                continue;
            }
            Column correction = residual[k];
            for (std::size_t i = 0; i < n; ++i)
            {
                correction[i] /= std::max(1e-4, gaps[i] - eig[k]);
            }
            if (!append(q, std::move(correction)))
            {
                append(q, std::move(residual[k]));
            }
        }
        if (q.size() == hq.size())
        {
            throw std::runtime_error("LR Davidson correction space is exhausted");
        }
    }
    throw std::runtime_error("LR Davidson exceeded pw_diag_nmax without convergence");
}
} // namespace LR
