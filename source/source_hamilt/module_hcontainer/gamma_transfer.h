#ifndef ABACUS_SOURCE_HAMILT_MODULE_HCONTAINER_GAMMA_TRANSFER_H
#define ABACUS_SOURCE_HAMILT_MODULE_HCONTAINER_GAMMA_TRANSFER_H

#ifdef __MPI
#include "hcontainer.h"
#include "source_base/module_parallel/para_world.h"
#include <vector>

namespace hamilt
{
// One plan per grid and transfer direction. Matrices may be recreated on every
// application. Retain offsets and scratch only, never pointers into a matrix.
class GammaTransfer
{
  public:
    bool gather(const HContainer<double>& distributed, HContainer<double>& grid);
    bool scatter_add(const HContainer<double>& grid, HContainer<double>& distributed);

  private:
    struct Buffer
    {
        std::vector<int> counts;
        std::vector<int> displs;
        std::vector<double> data;
    };
    struct Span
    {
        int offset;
        int length;
    };
    struct Layout
    {
        std::vector<int> pairs;
        std::vector<int> orbitals;
        std::vector<int> local;
    };
    bool prepare(const HContainer<double>& grid, const HContainer<double>& distributed);
    static bool describe(const HContainer<double>& matrix, std::vector<int>& pairs);
    bool build(const Parallel::ParaWorld& world);
    static void exchange(const Buffer& from, Buffer& to);

    Layout layout_;
    Buffer serial_;
    Buffer parallel_;
    std::vector<int> serial_index_;
    std::vector<std::vector<Span>> spans_;
    bool ready_ = false;
};
} // namespace hamilt
#endif
#endif
