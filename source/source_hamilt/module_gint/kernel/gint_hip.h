#ifndef MODULE_GINT_KERNEL_GINT_HIP_H
#define MODULE_GINT_KERNEL_GINT_HIP_H

#include <cstddef>
#include <memory>
#include <vector>

namespace ModuleGint
{
namespace HipGrid
{
// get_R() is the actual cell of the AO image. Match PhiOperator's H and
// density lookups for every image, including off-cell pairs of one atom.
template <class Shape, class Atom>
int pair_offset(const Shape& shape, const Atom& row, const Atom& col)
{
    return shape.find_matrix_offset(row.get_iat(), col.get_iat(), col.get_R() - row.get_R());
}

// One translated pair, with offsets into a padded grid row and a serial HContainer.
struct Pair
{
    int grid;
    int i;
    int j;
    int ni;
    int nj;
    int offset;
    int upper;
};

struct Plan;
std::shared_ptr<Plan> allocate(int grids, int rows, int pitch, int points, int nnr, int max_pairs);
void upload(Plan& plan, int start, int count, const double* phi, const int* points,
            const std::vector<Pair>& pairs);
int batch_size(const Plan& plan);
void potential(Plan& plan, const double* v, double volume, double* hr);
// A nonsymmetric transition density needs all directed image pairs.
void density(Plan& plan, const double* dm, double* rho, bool symmetric);
bool reserve_force(Plan& plan, int& pitch);
void upload_force(Plan& plan, int first, int grids, const double* values, const int* owners);
void force(Plan& plan, const double* dm, const double* v, double volume, double* result, int atoms);
} // namespace HipGrid
} // namespace ModuleGint
#endif
