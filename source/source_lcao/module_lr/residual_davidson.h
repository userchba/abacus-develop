#ifndef ABACUS_LR_RESIDUAL_DAVIDSON_H
#define ABACUS_LR_RESIDUAL_DAVIDSON_H

#include <functional>
#include <vector>

#include "source_hsolver/diag_comm_info.h"

namespace LR
{
// Distributed, real, identity-metric LR problem. Input guesses and the
// returned eigenvectors are contiguous columns, with both spins per column.
int residual_davidson(double* x, double* eigenvalues, int roots, int up_size,
                      const std::vector<double>& gaps, int expansion, int maxiter, double tolerance,
                      const hsolver::diag_comm_info& pool,
                      const std::function<void(const double*, double*, int)>& apply);
}
#endif
