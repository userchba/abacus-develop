#include "gamma_transfer.h"

#ifdef __MPI
#include "source_base/module_parallel/para_mpi_func.h"
#include "source_base/parallel_device.h"
#include "source_base/timer.h"
#include "source_basis/module_ao/parallel_orbitals.h"
#include <algorithm>
#include <utility>

namespace hamilt
{
namespace
{
// Keep MPI counts in range and bound retained staging space per direction.
constexpr int max_values = 64 * 1024 * 1024;

void broadcast(std::vector<int>& data, int root, const Parallel::ParaWorld& world)
{
    int n = data.size();
    Parallel::bcast_int(n, world, root);
    data.resize(n);
    if (n > 0) Parallel::bcast_int(data.data(), n, world, root);
}

void append(std::vector<int>& packed, const std::vector<int>& indices)
{
    packed.push_back(indices.size());
    packed.insert(packed.end(), indices.begin(), indices.end());
}
} // namespace

bool GammaTransfer::describe(const HContainer<double>& matrix, std::vector<int>& pairs)
{
    const size_t n = matrix.size_atom_pairs();
    if (n > 1024 * 1024 || (n && !matrix.get_wrapper())) return false;
    pairs.reserve(5 * n);
    size_t offset = 0;
    for (size_t k = 0; k < n; ++k)
    {
        const AtomPair<double>& block = matrix.get_atom_pair(k);
        if (block.get_R_size() != 1 || block.get_pointer(0) != matrix.get_wrapper() + offset) return false;
        const ModuleBase::Vector3<int> r = block.get_R_index(0);
        if (r.x || r.y || r.z || block.get_row_size() <= 0 || block.get_col_size() <= 0) return false;
        pairs.insert(pairs.end(), {block.get_atom_i(), block.get_atom_j(), block.get_row_size(),
                                   block.get_col_size(), static_cast<int>(offset)});
        offset += static_cast<size_t>(block.get_row_size()) * block.get_col_size();
        if (offset > max_values) return false;
    }
    return offset == matrix.get_nnr();
}

bool GammaTransfer::prepare(const HContainer<double>& grid, const HContainer<double>& distributed)
{
    const Parallel::ParaWorld world = Parallel::ParaWorld::make_mpi("GammaTransfer", MPI_COMM_WORLD);
    const Parallel_Orbitals* pv = distributed.get_paraV();
    Layout current;
    int status = 0;
    if (pv && pv->iat2iwt_ && pv->atom_begin_row.size() > 1 && pv->atom_begin_row.size() <= 4097
        && pv->atom_begin_row.size() == pv->atom_begin_col.size() && describe(grid, current.pairs)
        && describe(distributed, current.local))
    {
        const int nat = pv->atom_begin_row.size() - 1;
        current.orbitals.push_back(nat);
        for (int i = 0; i < nat; ++i)
        {
            append(current.orbitals, pv->get_indexes_row(i));
            append(current.orbitals, pv->get_indexes_col(i));
        }
        status = ready_ && layout_.pairs == current.pairs && layout_.local == current.local
                     && layout_.orbitals == current.orbitals ? 2 : 1;
    }
    // An empty grid rank still owns distributed matrix blocks. Every rank
    // participates in the same rebuild or fallback decision.
    Parallel::reduce_min(status, world);
    if (status == 2) return true;
    *this = GammaTransfer();
    if (status == 0) return false;
    layout_ = std::move(current);
    ModuleBase::timer::Scope timer("Gint", "build_gamma_transfer");
    ready_ = build(world);
    return ready_;
}

bool GammaTransfer::build(const Parallel::ParaWorld& world)
{
    const int nat = layout_.orbitals.front();
    int valid = 1;
    std::vector<Span> local(size_t(nat) * nat, Span{-1, 0});
    for (size_t k = 0; k < layout_.local.size(); k += 5)
    {
        const int* block = layout_.local.data() + k;
        if (block[0] < 0 || block[0] >= nat || block[1] < 0 || block[1] >= nat) valid = 0;
        else local[block[0] * nat + block[1]] = Span{block[4], block[2] * block[3]};
    }
    spans_.resize(world.size());
    int total = 0;
    for (int peer = 0; peer < world.size(); ++peer)
    {
        std::vector<int> orbitals;
        std::vector<int> pairs;
        if (world.rank() == peer)
        {
            orbitals = layout_.orbitals;
            pairs = layout_.pairs;
        }
        broadcast(orbitals, peer, world);
        broadcast(pairs, peer, world);
        if (orbitals.front() != nat) valid = 0;
        if (!valid) continue;
        std::vector<const int*> rows(nat);
        std::vector<const int*> cols(nat);
        const int* cursor = orbitals.data() + 1;
        for (int i = 0; i < nat; ++i)
        {
            rows[i] = cursor;
            cursor += 1 + *cursor;
            cols[i] = cursor;
            cursor += 1 + *cursor;
        }

        // Select this peer's orbitals from the local grid in block order.
        const int start = serial_index_.size();
        serial_.displs.push_back(start);
        for (size_t k = 0; k < layout_.pairs.size(); k += 5)
        {
            const int* block = layout_.pairs.data() + k;
            if (block[0] < 0 || block[0] >= nat || block[1] < 0 || block[1] >= nat)
            {
                valid = 0;
                break;
            }
            const int* row = rows[block[0]];
            const int* col = cols[block[1]];
            if (!*row || !*col) continue;
            if (row[1] < 0 || col[1] < 0 || row[*row] >= block[2] || col[*col] >= block[3]
                || serial_index_.size() + size_t(*row) * *col > max_values)
            {
                valid = 0;
                break;
            }
            for (int i = 1; i <= *row; ++i)
            {
                const int base = block[4] + row[i] * block[3];
                for (int j = 1; j <= *col; ++j) serial_index_.push_back(base + col[j]);
            }
        }
        serial_.counts.push_back(serial_index_.size() - start);

        // Each requested local parallel block is already contiguous.
        parallel_.displs.push_back(total);
        for (size_t k = 0; k < pairs.size(); k += 5)
        {
            const int i = pairs[k];
            const int j = pairs[k + 1];
            if (i < 0 || i >= nat || j < 0 || j >= nat)
            {
                valid = 0;
                break;
            }
            const Span span = local[i * nat + j];
            if (span.offset < 0) continue;
            if (span.length > max_values - total)
            {
                valid = 0;
                break;
            }
            spans_[peer].push_back(span);
            total += span.length;
        }
        parallel_.counts.push_back(total - parallel_.displs.back());
    }
    Parallel::reduce_min(valid, world);
    if (!valid) return false;
    for (int peer = 0; peer < world.size(); ++peer)
    {
        std::vector<int> counts = parallel_.counts;
        Parallel::bcast_int(counts.data(), world.size(), world, peer);
        if (counts[world.rank()] != serial_.counts[peer]) valid = 0;
    }
    Parallel::reduce_min(valid, world);
    if (!valid) return false;
    const size_t words = layout_.pairs.empty() ? 0 : layout_.pairs.back()
        + layout_.pairs[layout_.pairs.size() - 2] * layout_.pairs[layout_.pairs.size() - 3];
    std::vector<unsigned char> used(words);
    if (serial_index_.size() != words) valid = 0;
    for (int index : serial_index_)
    {
        if (used[index]) valid = 0;
        used[index] = 1;
    }
    Parallel::reduce_min(valid, world);
    if (!valid) return false;
    serial_.data.resize(std::max<size_t>(1, serial_index_.size()));
    parallel_.data.resize(std::max(1, total));
    return true;
}

void GammaTransfer::exchange(const Buffer& from, Buffer& to)
{
    Parallel_Common::alltoallv_data(from.data.data(), from.counts.data(), from.displs.data(),
                                    to.data.data(), to.counts.data(), to.displs.data(), MPI_COMM_WORLD);
}

bool GammaTransfer::gather(const HContainer<double>& distributed, HContainer<double>& grid)
{
    if (!prepare(grid, distributed)) return false;
    ModuleBase::timer::Scope timer("Gint", "gamma_gather");
#pragma omp parallel for schedule(static)
    for (size_t p = 0; p < spans_.size(); ++p)
    {
        double* target = parallel_.data.data() + parallel_.displs[p];
        for (const Span& span : spans_[p])
        {
            std::copy_n(distributed.get_wrapper() + span.offset, span.length, target);
            target += span.length;
        }
    }
    exchange(parallel_, serial_);
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < serial_index_.size(); ++i)
    {
        grid.get_wrapper()[serial_index_[i]] = serial_.data[i];
    }
    return true;
}

bool GammaTransfer::scatter_add(const HContainer<double>& grid, HContainer<double>& distributed)
{
    if (!prepare(grid, distributed)) return false;
    ModuleBase::timer::Scope timer("Gint", "gamma_scatter_add");
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < serial_index_.size(); ++i)
    {
        serial_.data[i] = grid.get_wrapper()[serial_index_[i]];
    }
    exchange(serial_, parallel_);
    // Different peers may contribute to the same element. Retain the
    // original rank order and any pre-existing Hamiltonian contribution.
    for (size_t p = 0; p < spans_.size(); ++p)
    {
        const double* source = parallel_.data.data() + parallel_.displs[p];
        for (const Span& span : spans_[p])
        {
            double* target = distributed.get_wrapper() + span.offset;
            for (int j = 0; j < span.length; ++j) target[j] += source[j];
            source += span.length;
        }
    }
    return true;
}
} // namespace hamilt
#endif
