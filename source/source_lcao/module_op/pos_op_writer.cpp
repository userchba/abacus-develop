#include "pos_op_writer.h"

#include "source_base/parallel_blkcyc.h"
#include "source_base/global_variable.h"
#include "source_base/parallel_reduce.h"
#include "source_base/timer.h"
#include "source_io/module_hs/hs_sparse_io_detail.h"
#include "source_io/module_hs/lat_r_csr.h"
#include "source_lcao/module_op/pos_op_csr.h"
#include "source_io/module_output/write_notice.h"
#include "source_cell/module_neighbor/sltk_grid_driver.h"

#include <cstdio>
#include <functional>
#include <sstream>
#include <vector>

PosOpWriter::PosOpWriter(const PosOpBasis& basis,
                         const PosOpCalc& calc,
                         const Parallel_Blkcyclic& layout)
    : basis_(basis), calc_(calc), layout_(layout)
{
}

void PosOpWriter::out_lat_r(const UnitCell& ucell,
                             const Grid_Driver& gd,
                             int istep,
                             int precision,
                             const std::string& global_out_dir,
                             const std::string& global_matrix_dir,
                             const std::string& calculation,
                             int out_app_flag,
                             int nlocal,
                             int npol,
                             double sparse_threshold,
                             bool binary,
                             std::ofstream& ofs_running)
{
    ModuleBase::TITLE("PosOpWriter", "out_lat_r");
    ModuleBase::timer::start("PosOpWriter", "out_lat_r");

    int step = istep;
    // set R coor range
    int R_minX = int(-gd.getGlayerX_minus());
    int R_minY = int(-gd.getGlayerY_minus());
    int R_minZ = int(-gd.getGlayerZ_minus());

    int R_x = gd.getGlayerX() + gd.getGlayerX_minus();
    int R_y = gd.getGlayerY() + gd.getGlayerY_minus();
    int R_z = gd.getGlayerZ() + gd.getGlayerZ_minus();

    std::set<Abfs::Vector3_Order<int>> all_R_coor;
    for (int ix = 0; ix < R_x; ix++)
    {
        for (int iy = 0; iy < R_y; iy++)
        {
            for (int iz = 0; iz < R_z; iz++)
            {
                Abfs::Vector3_Order<int> temp_R(ix + R_minX, iy + R_minY, iz + R_minZ);
                all_R_coor.insert(temp_R);
            }
        }
    }

    // Radial functions with the local rows or columns of their orbitals.
    struct Shell
    {
        int it, ia, iL, iN;
        int first; // orbital with m = 0, without spin
        std::vector<int> local;
    };
    const auto local_shells = [this, npol](const int count, const std::function<int(int)>& global) {
        std::vector<Shell> shells;
        for (int i = 0; i < count; ++i)
        {
            const int iw = global(i);
            const int orbital = iw / npol;
            const int first = orbital - basis_.get_iw2im(orbital);
            if (shells.empty() || shells.back().first != first)
            {
                shells.push_back({basis_.get_iw2it(orbital), basis_.get_iw2ia(orbital), basis_.get_iw2iL(orbital),
                                  basis_.get_iw2iN(orbital), first, {}});
            }
            shells.back().local.push_back(iw);
        }
        return shells;
    };
    const std::vector<Shell> row_shells
        = local_shells(layout_.nrloc(), [this](const int i) { return layout_.irglb(i); });
    const std::vector<Shell> col_shells
        = local_shells(layout_.ncloc(), [this](const int i) { return layout_.icglb(i); });

    // calculate rR matrix
    int output_R_number = 0;
    ModuleIO::SparseWriteOptions lat_r_options;
    lat_r_options.threshold = sparse_threshold;
    lat_r_options.binary = binary;
    lat_r_options.precision = precision;
    lat_r_options.reduce = true;

    // One temporary payload per Cartesian component; the final files are
    // assembled after the R loop, once the total block count is known.
    const char axis_label[3] = {'x', 'y', 'z'};
    std::stringstream tem[3];
    std::ofstream ofs_tem[3];

    if (GlobalV::DRANK == 0)
    {
        for (int direction = 0; direction < 3; ++direction)
        {
            tem[direction] << global_out_dir << "tmp-rr" << axis_label[direction] << "_nao.txt";
            std::ios_base::openmode mode = std::ios::out;
            if (binary)
            {
                mode |= std::ios::binary;
            }
            const std::string temp_name = tem[direction].str();
            ofs_tem[direction].open(temp_name.c_str(), mode);
            if (!ofs_tem[direction].is_open())
            {
                const std::string message = "Cannot open temporary sparse matrix file: " + temp_name;
                ModuleBase::WARNING_QUIT("PosOpWriter::out_lat_r", message);
            }
        }
    }

    for (const Abfs::Vector3_Order<int>& R_coor: all_R_coor)
    {
        std::map<size_t, std::map<size_t, double>> psi_r_psi_sparse[3];

        int dRx = R_coor.x;
        int dRy = R_coor.y;
        int dRz = R_coor.z;

        ModuleBase::Vector3<double> R_car = ModuleBase::Vector3<double>(dRx, dRy, dRz) * ucell.latvec;

        for (int direction = 0; direction < 3; ++direction)
        {
            for (int irow = 0; irow < layout_.nrloc(); ++irow)
            {
                psi_r_psi_sparse[direction][layout_.irglb(irow)];
            }
        }
#ifdef _OPENMP
#pragma omp parallel
#endif
        {
            Center2_Orb::Orb11::Displacement displacement;
            std::vector<ModuleBase::Vector3<double>> values;
#ifdef _OPENMP
#pragma omp for schedule(dynamic)
#endif
            for (int ishell1 = 0; ishell1 < static_cast<int>(row_shells.size()); ++ishell1)
            {
                const Shell& shell1 = row_shells[ishell1];
                const ModuleBase::Vector3<double> tau1 = ucell.atoms[shell1.it].tau[shell1.ia] * ucell.lat0;
                for (std::size_t ishell2 = 0; ishell2 < col_shells.size(); ++ishell2)
                {
                    const Shell& shell2 = col_shells[ishell2];
                    if (ishell2 == 0 || shell2.it != col_shells[ishell2 - 1].it
                        || shell2.ia != col_shells[ishell2 - 1].ia)
                    {
                        // The second center is atom ia2 translated by the lattice vector R.
                        displacement.set(tau1, (ucell.atoms[shell2.it].tau[shell2.ia] + R_car) * ucell.lat0);
                    }
                    calc_.pos_matrix(tau1, shell1.it, shell1.iL, shell1.iN,
                                     displacement, shell2.it, shell2.iL, shell2.iN, values);
                    for (const int iw1: shell1.local)
                    {
                        for (const int iw2: shell2.local)
                        {
                            // The spin-off-diagonal terms are zero and the two diagonal ones are equal.
                            if (iw1 % npol != iw2 % npol)
                            {
                                continue;
                            }
                            const ModuleBase::Vector3<double>& value
                                = values[(iw1 / npol - shell1.first) * (2 * shell2.iL + 1) + iw2 / npol - shell2.first];
                            for (int direction = 0; direction < 3; ++direction)
                            {
                                if (std::abs(value[direction]) > sparse_threshold)
                                {
                                    psi_r_psi_sparse[direction].at(iw1)[iw2] = value[direction];
                                }
                            }
                        }
                    }
                }
            }
        }

        int rR_nonzero_num[3] = {0, 0, 0};
        for (int direction = 0; direction < 3; ++direction)
        {
            for (std::pair<const std::size_t, std::map<std::size_t, double>>& row_loop: psi_r_psi_sparse[direction])
            {
                rR_nonzero_num[direction] += row_loop.second.size();
            }
        }

        Parallel_Reduce::reduce_all(rR_nonzero_num, 3);

        if (ModuleIO::detail::lat_r_nonempty(rR_nonzero_num))
        {
            output_R_number++;

            for (int direction = 0; direction < 3; ++direction)
            {
                const int nnz = rR_nonzero_num[direction];
                if (GlobalV::DRANK == 0)
                {
                    if (binary)
                    {
                        ofs_tem[direction].write(reinterpret_cast<char*>(&dRx), sizeof(int));
                        ofs_tem[direction].write(reinterpret_cast<char*>(&dRy), sizeof(int));
                        ofs_tem[direction].write(reinterpret_cast<char*>(&dRz), sizeof(int));
                        ofs_tem[direction].write(reinterpret_cast<char*>(&rR_nonzero_num[direction]),
                                                 sizeof(int));
                    }
                    else
                    {
                        ofs_tem[direction] << dRx << " " << dRy << " " << dRz << " " << nnz << std::endl;
                    }
                }

                if (binary)
                {
                    if (nnz > 0)
                    {
                        ModuleIO::save_lat_r(ofs_tem[direction],
                                             psi_r_psi_sparse[direction],
                                             layout_,
                                             lat_r_options);
                    }
                }
                else if (nnz == 0)
                {
                    // A globally empty component still needs its zero block to
                    // match the shared R count, but it needs no row-wise
                    // reductions: print the empty CSR block directly.
                    ModuleIO::save_lat_r_empty_csr<double>(ofs_tem[direction],
                                                           layout_.nrglb(),
                                                           lat_r_options);
                }
                else
                {
                    // Text output always emits the three CSR sections so that
                    // a non-empty block carries its values, column indices and
                    // row pointers in the shared CSR layout.
                    ModuleIO::save_lat_r_csr(ofs_tem[direction],
                                             psi_r_psi_sparse[direction],
                                             layout_,
                                             lat_r_options);
                }
            }
        }
    }

    // Append from the second ionic step onward in append mode; the first
    // step (step == 0) truncates so a rerun does not retain prior frames.
    // Single-point SCF passes step = -1 and also starts a fresh file.
    const bool open_in_append = (out_app_flag == 1) && (step > 0);
    // ionic step printed one-based per governance rule 22
    const int header_step = std::max(step, 0) + 1;

    if (GlobalV::DRANK == 0)
    {
        for (int direction = 0; direction < 3; ++direction)
        {
            // Modes 0 and 1 keep the fixed filename (mode 0 overwrites, mode 1
            // appends all ionic steps); only mode 2 embeds the one-based step.
            const std::string axis(1, axis_label[direction]);
            const std::string prefix = "rr" + axis;
            const bool numbered = (step >= 0) && (out_app_flag == 2);
            const std::string name = ModuleIO::detail::make_sparse_R_filename(prefix,
                                                                             "",
                                                                             numbered,
                                                                             step,
                                                                             ".csr");
            const std::string output_name = global_matrix_dir + name;
            const std::string payload_name = tem[direction].str();

            ofs_tem[direction].close();
            ModuleIO::detail::assemble_csr(output_name,
                                           payload_name,
                                           header_step,
                                           nlocal,
                                           output_R_number,
                                           binary,
                                           open_in_append,
                                           axis,
                                           &ucell,
                                           "PosOpWriter::out_lat_r");
            ModuleIO::write_matrix_notice(ofs_running, "r(R)", output_name);

            std::remove(payload_name.c_str());
        }
    }

    ModuleBase::timer::end("PosOpWriter", "out_lat_r");
    return;
}
