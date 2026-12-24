#include "lat_r_csr.h"
#include "source_base/parallel_blkcyc.h"
#include "source_base/global_variable.h"
#include "source_base/module_out/parallel_text.h"
#include "source_base/module_out/sparse_matrix.h"
#include "source_base/tool_quit.h"

#include <algorithm>
#include <complex>
#include <iostream>
#include <numeric>
#include <vector>
#ifdef __MPI
#include <mpi.h>
#endif

namespace
{
// The elements above the threshold, ordered by row and column. With
// options.reduce each rank passes its local elements and rank 0 receives all.
template <typename T>
std::vector<ModuleIO::SparseElement<T>> collect_elements(const ModuleIO::SparseRBlock<T>& XR,
                                                         const Parallel_Blkcyclic& layout,
                                                         const ModuleIO::SparseWriteOptions& options)
{
    const std::size_t nlocal = layout.nrglb();
    std::vector<ModuleIO::SparseElement<T>> elements;
    for (const typename ModuleIO::SparseRBlock<T>::value_type& row: XR)
    {
        if (row.first >= nlocal || (options.reduce && layout.irloc(row.first) < 0))
        {
            continue;
        }
        for (const std::pair<const std::size_t, T>& element: row.second)
        {
            if (element.first >= nlocal)
            {
                std::cerr << "Sparse column index out of range." << std::endl;
                ModuleBase::WARNING_QUIT("ModuleIO::save_lat_r", "Sparse column index out of range.");
            }
            if (std::abs(element.second) > options.threshold)
            {
                elements.push_back({static_cast<int>(row.first), static_cast<int>(element.first), element.second});
            }
        }
    }
#ifdef __MPI
    if (options.reduce)
    {
        int rank = 0;
        int size = 1;
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        MPI_Comm_size(MPI_COMM_WORLD, &size);
        const int count = static_cast<int>(elements.size());
        std::vector<int> counts(size);
        std::vector<int> starts(size + 1, 0);
        MPI_Gather(&count, 1, MPI_INT, counts.data(), 1, MPI_INT, 0, MPI_COMM_WORLD);
        std::partial_sum(counts.begin(), counts.end(), starts.begin() + 1);
        std::vector<ModuleIO::SparseElement<T>> gathered(rank == 0 ? starts[size] : 0);
        MPI_Datatype element_type;
        MPI_Type_contiguous(sizeof(ModuleIO::SparseElement<T>), MPI_BYTE, &element_type);
        MPI_Type_commit(&element_type);
        MPI_Gatherv(elements.data(),
                    count,
                    element_type,
                    gathered.data(),
                    counts.data(),
                    starts.data(),
                    element_type,
                    0,
                    MPI_COMM_WORLD);
        MPI_Type_free(&element_type);
        elements.swap(gathered);
        std::sort(elements.begin(),
                  elements.end(),
                  [](const ModuleIO::SparseElement<T>& a, const ModuleIO::SparseElement<T>& b) {
                      return a.row != b.row ? a.row < b.row : a.col < b.col;
                  });
    }
#endif
    return elements;
}
} // namespace

template<typename T>
void ModuleIO::save_lat_r(std::ofstream& ofs,
    const SparseRBlock<T>& XR,
    const Parallel_Blkcyclic& layout,
    const SparseWriteOptions& options)
{
    const int nlocal = layout.nrglb();
    if (nlocal <= 0)
    {
        ModuleBase::WARNING_QUIT("ModuleIO::save_lat_r",
                                 "Block-cyclic global row size must be positive.");
    }

    const std::vector<SparseElement<T>> elements = collect_elements(XR, layout, options);
    if (options.reduce && GlobalV::DRANK != 0)
    {
        return;
    }

    std::vector<long long> indptr(nlocal + 1, 0);
    for (const SparseElement<T>& element: elements)
    {
        ++indptr[element.row + 1];
    }
    std::partial_sum(indptr.begin(), indptr.end(), indptr.begin());

    if (options.binary)
    {
        for (const SparseElement<T>& element: elements)
        {
            ofs.write(reinterpret_cast<const char*>(&element.value), sizeof(T));
        }
        for (const SparseElement<T>& element: elements)
        {
            ofs.write(reinterpret_cast<const char*>(&element.col), sizeof(int));
        }
        ofs.write(reinterpret_cast<const char*>(indptr.data()), indptr.size() * sizeof(long long));
    }
    else
    {
        write_text(ofs, elements.size(), [&elements, &options](const std::size_t i, std::string& text) {
            text += ' ';
            append_number(text, elements[i].value, options.precision);
        });
        ofs << '\n';
        write_text(ofs, elements.size(), [&elements](const std::size_t i, std::string& text) {
            text += ' ';
            text += std::to_string(elements[i].col);
        });
        ofs << '\n';
        write_text(ofs, indptr.size(), [&indptr](const std::size_t i, std::string& text) {
            text += ' ';
            text += std::to_string(indptr[i]);
        });
        ofs << std::endl;
    }
}

template void ModuleIO::save_lat_r<double>(std::ofstream& ofs,
    const SparseRBlock<double>& XR,
    const Parallel_Blkcyclic& layout,
    const SparseWriteOptions& options);

template void ModuleIO::save_lat_r<std::complex<double>>(std::ofstream& ofs,
    const SparseRBlock<std::complex<double>>& XR,
    const Parallel_Blkcyclic& layout,
    const SparseWriteOptions& options);

template <typename T>
void ModuleIO::save_lat_r_csr(std::ofstream& ofs,
    const SparseRBlock<T>& XR,
    const Parallel_Blkcyclic& layout,
    const SparseWriteOptions& options)
{
    const int nlocal = layout.nrglb();
    if (nlocal <= 0)
    {
        ModuleBase::WARNING_QUIT("ModuleIO::save_lat_r_csr",
                                 "Block-cyclic global row size must be positive.");
    }

    const std::vector<SparseElement<T>> elements = collect_elements(XR, layout, options);
    if (!options.reduce || ofs.is_open())
    {
        print_csr(ofs, nlocal, elements, options.precision);
    }
}

template void ModuleIO::save_lat_r_csr<double>(std::ofstream& ofs,
    const SparseRBlock<double>& XR,
    const Parallel_Blkcyclic& layout,
    const SparseWriteOptions& options);

template void ModuleIO::save_lat_r_csr<std::complex<double>>(std::ofstream& ofs,
    const SparseRBlock<std::complex<double>>& XR,
    const Parallel_Blkcyclic& layout,
    const SparseWriteOptions& options);

template <typename T>
void ModuleIO::save_lat_r_empty_csr(std::ofstream& ofs,
    const int nlocal,
    const SparseWriteOptions& options)
{
    if (nlocal <= 0)
    {
        ModuleBase::WARNING_QUIT("ModuleIO::save_lat_r_empty_csr",
                                 "Block-cyclic global row size must be positive.");
    }

    if (!options.reduce || ofs.is_open())
    {
        print_csr(ofs, nlocal, std::vector<SparseElement<T>>(), options.precision);
    }
}

template void ModuleIO::save_lat_r_empty_csr<double>(std::ofstream& ofs,
    int nlocal,
    const SparseWriteOptions& options);

template void ModuleIO::save_lat_r_empty_csr<std::complex<double>>(std::ofstream& ofs,
    int nlocal,
    const SparseWriteOptions& options);
