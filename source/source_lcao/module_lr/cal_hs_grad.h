#ifndef ABACUS_SOURCE_LCAO_MODULE_LR_CAL_HS_GRAD_H
#define ABACUS_SOURCE_LCAO_MODULE_LR_CAL_HS_GRAD_H
#include <array>
#include <stdexcept>
#include "source_cell/module_neighbor/sltk_grid_driver.h"
#include "source_cell/unitcell.h"
#include "source_basis/module_ao/parallel_orbitals.h"
#include "source_basis/module_nao/two_center_bundle.h"
#include "source_hamilt/module_hcontainer/hcontainer.h"

inline void filter_adjs_by_rcut(const UnitCell& ucell,
    const int iat0,
    AdjacentAtomInfo& adjs)
{
    std::vector<bool> is_adj(adjs.adj_num + 1, false);
    for (int ad = 0;ad < adjs.adj_num + 1;++ad)
    {
        const int it0 = ucell.iat2it[iat0];
        const int it1 = adjs.ntype[ad];
        const int ia1 = adjs.natom[ad];
        const int iat1 = ucell.itia2iat(it1,ia1);
        const ModuleBase::Vector3<int>& R_index1 = adjs.box[ad];
        if(ucell.cal_dtau(iat0, iat1, R_index1).norm() * ucell.lat0 < ucell.atoms[it0].Rcut + ucell.atoms[it1].Rcut - 1e-15)
        {
            is_adj[ad] = true;
        }
    }
    filter_adjs(is_adj, adjs);
}

/// @brief Return a local Hamiltonian operator in type HContainer.
/// It can replace OverlapNew::initialize_SR() and EkineticNew::initialize_HR().
template<typename TR>
hamilt::HContainer<TR> build_hcontainer_local_op(const UnitCell& ucell, const Grid_Driver& gd, const Parallel_Orbitals& pv)
{
    hamilt::HContainer<TR> hcontainer(&pv);
    for (int iat0 = 0;iat0 < ucell.nat; ++iat0)
    {
        const int it0 = ucell.iat2it[iat0];
        const int ia0 = ucell.iat2ia[iat0];
        AdjacentAtomInfo adjs;
        gd.Find_atom(ucell, ucell.get_tau(iat0), it0, ia0, &adjs);
        filter_adjs_by_rcut(ucell, iat0, adjs);

        for (int ad = 0;ad < adjs.adj_num + 1;++ad)
        {
            const int it1 = adjs.ntype[ad];
            const int ia1 = adjs.natom[ad];
            const int iat1 = ucell.itia2iat(it1, ia1);
            if (pv.get_nrow_atom(iat0) * pv.get_ncol_atom(iat1))
            {
                hamilt::AtomPair<TR> ap(iat0, iat1, adjs.box[ad], &pv);
                hcontainer.insert_pair(ap);
            }
        }
    }
    hcontainer.allocate(nullptr, true);
    return hcontainer;
}

/// @brief  Calculate <dPhi|phi> or <dPhi|T|phi> by 2-center integration
inline std::vector<hamilt::HContainer<double>> cal_hs_grad(const char job,
    const UnitCell& ucell,
    const Parallel_Orbitals& pv,
    const Grid_Driver& gd,
    const TwoCenterBundle& two_center_bundle)
{
    if(job != 'S' && job != 'T')
    {
        throw std::invalid_argument("job must be 'S' or 'T'");
    }
    // All three copies have identical atom pairs and image order. Each
    // integrator call returns the entire gradient for one orbital pair.
    std::vector<hamilt::HContainer<double>> dHS(3, build_hcontainer_local_op<double>(ucell, gd, pv));
    const TwoCenterIntegrator& integrator = job == 'S' ? *two_center_bundle.overlap_orb
                                                       : *two_center_bundle.kinetic_orb;
    const int npol = ucell.get_npol();
    const int pairs = dHS[0].size_atom_pairs();
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 16)
#endif
    for (int p = 0; p < pairs; ++p)
    {
        const hamilt::AtomPair<double>& pair = dHS[0].get_atom_pair(p);
        const int i = pair.get_atom_i();
        const int j = pair.get_atom_j();
        const int it = ucell.iat2it[i];
        const int jt = ucell.iat2it[j];
        const Atom& a = ucell.atoms[it];
        const Atom& b = ucell.atoms[jt];
        const ModuleBase::Vector3<double> dtau = ucell.get_tau(j) - ucell.get_tau(i);
        const std::vector<int> rows = pv.get_indexes_row(i);
        const std::vector<int> cols = pv.get_indexes_col(j);
        const int images = pair.get_R_size();
        for (int ir = 0; ir < images; ++ir)
        {
            const ModuleBase::Vector3<int> cell = pair.get_R_index(ir);
            const ModuleBase::Vector3<double> r(cell.x, cell.y, cell.z);
            const ModuleBase::Vector3<double> displacement = (dtau + r * ucell.latvec) * ucell.lat0;
            std::array<hamilt::BaseMatrix<double>*, 3> blocks;
            for (int axis = 0; axis < 3; ++axis)
            {
                blocks[axis] = &dHS[axis].get_atom_pair(p).get_HR_values(ir);
            }
            for (int row = 0; row < rows.size(); row += npol)
            {
                const int u = rows[row] / npol;
                const int m = a.iw2m[u];
                const int m0 = m % 2 == 0 ? -m / 2 : (m + 1) / 2;
                for (int col = 0; col < cols.size(); col += npol)
                {
                    const int v = cols[col] / npol;
                    const int n = b.iw2m[v];
                    const int m1 = n % 2 == 0 ? -n / 2 : (n + 1) / 2;
                    std::array<double, 3> grad;
                    integrator.calculate(it, a.iw2l[u], a.iw2n[u], m0, jt, b.iw2l[v], b.iw2n[v], m1,
                                         displacement, nullptr, grad.data());
                    for (int axis = 0; axis < 3; ++axis)
                    {
                        blocks[axis]->get_value(row, col) = grad[axis];
                    }
                }
            }
        }
    }
    return dHS;
}
#endif // ABACUS_SOURCE_LCAO_MODULE_LR_CAL_HS_GRAD_H
