//=======================
// AUTHOR : Peize Lin
// DATE :   2022-08-17
//=======================

#include "source_io/module_parameter/parameter.h"
#include "ri_2d_comm.h"
#include "exx_k2r.h"
#include "source_cell/klist.h"
#include "source_io/module_parameter/parameter.h"

#include <string>
#include <stdexcept>

// judge[is] = {s0, s1}
auto RI_2D_Comm::get_2D_judge(const UnitCell& ucell, const Parallel_Blkcyclic& pv)
-> std::vector<std::tuple<std::set<TA>, std::set<TA>>>
{
    ModuleBase::TITLE("RI_2D_Comm","get_2D_judge");

    const std::map<int,int> nspin_b = {{1,1}, {2,1}, {4,2}};

    std::vector<std::set<TA>> iat0_list(nspin_b.at(PARAM.inp.nspin));
    for (int iwt0_2D = 0; iwt0_2D < pv.nrloc(); ++iwt0_2D)
    {
        const int iwt0 = pv.irglb(iwt0_2D);
        int iat0=0;int iw0_b=0;int is0_b=0;
        std::tie(iat0,iw0_b,is0_b) = RI_2D_Comm::get_iat_iw_is_block(ucell,iwt0);
        iat0_list[is0_b].insert(iat0);
    }

    std::vector<std::set<TA>> iat1_list(nspin_b.at(PARAM.inp.nspin));
    for (int iwt1_2D = 0; iwt1_2D < pv.ncloc(); ++iwt1_2D)
    {
        const int iwt1 = pv.icglb(iwt1_2D);
        int iat1=0;int iw1_b=0;int is1_b=0;
        std::tie(iat1,iw1_b,is1_b) = RI_2D_Comm::get_iat_iw_is_block(ucell,iwt1);
        iat1_list[is1_b].insert(iat1);
    }

    std::vector<std::tuple<std::set<TA>, std::set<TA>>> judge(PARAM.inp.nspin);
    switch(PARAM.inp.nspin)
    {
        case 1:
            judge[0] = std::make_tuple( std::move(iat0_list[0]), std::move(iat1_list[0]) );
            break;
        case 2:
            judge[0] = judge[1] = std::make_tuple( std::move(iat0_list[0]), std::move(iat1_list[0]) );
            break;
        case 4:
            for(int is0_b=0; is0_b<2; ++is0_b)
                for(int is1_b=0; is1_b<2; ++is1_b)
                {
                    const int is_b = RI_2D_Comm::get_is_block(-1, is0_b, is1_b);
                    judge[is_b] = std::make_tuple( iat0_list[is0_b], iat1_list[is1_b] );
                }
            break;
        default:
            throw std::invalid_argument(std::string(__FILE__)+" line "+std::to_string(__LINE__));
    }
    return judge;
}


std::vector<int>
RI_2D_Comm::get_ik_list(const K_Vectors &kv, const int is_k)
{
    std::vector<int> ik_list;
    for(int ik=0; ik<kv.get_nks(); ++ik)
        if(kv.isk[ik]==is_k)
            ik_list.push_back(ik);
    return ik_list;
}


std::tuple<int,int,int>
RI_2D_Comm::get_iat_iw_is_block(const UnitCell& ucell,const int& iwt)
{
    const int iat = ucell.iwt2iat[iwt];
    const int iw = ucell.iwt2iw[iwt];
    switch(PARAM.inp.nspin)
    {
        case 1: case 2:
            return std::make_tuple(iat, iw, 0);
        case 4:
            return std::make_tuple(iat, iw/2, iw%2);
        default:
            throw std::invalid_argument(std::string(__FILE__)+" line "+std::to_string(__LINE__));
    }
}

int RI_2D_Comm::get_is_block(const int is_k, const int is_row_b, const int is_col_b)
{
    switch(PARAM.inp.nspin)
    {
        case 1:		return 0;
        case 2:		return is_k;
        case 4:		return is_row_b*2+is_col_b;
        default:	throw std::invalid_argument(std::string(__FILE__)+" line "+std::to_string(__LINE__));
    }
}

std::tuple<int,int>
RI_2D_Comm::split_is_block(const int is_b)
{
    switch(PARAM.inp.nspin)
    {
        case 1:	case 2:
            return std::make_tuple(0, 0);
        case 4:
            return std::make_tuple(is_b/2, is_b%2);
        default:
            throw std::invalid_argument(std::string(__FILE__)+" line "+std::to_string(__LINE__));
    }
}



int RI_2D_Comm::get_iwt(const UnitCell& ucell,
                        const int iat,
                        const int iw_b,
                        const int is_b)
{
    const int it = ucell.iat2it[iat];
    const int ia = ucell.iat2ia[iat];
    int iw=-1;
    switch(PARAM.inp.nspin)
    {
        case 1: case 2:
            iw = iw_b;			break;
        case 4:
            iw = iw_b*2+is_b;	break;
        default:
            throw std::invalid_argument(std::string(__FILE__)+" line "+std::to_string(__LINE__));
    }
    const int iwt = ucell.itiaiw2iwt(it,ia,iw);
    return iwt;
}

namespace RI_2D_Comm
{
template <typename Tdata>
static bool exx_k2r_fft(const UnitCell& ucell, const ExxK2R::Mesh& mesh,
                        const std::vector<std::size_t>& order,
                        const std::vector<const std::vector<ExxK2R::Complex>*>& matrices,
                        const Parallel_Blkcyclic& pv, int nspin, int is_k,
                        std::vector<std::map<TA, std::map<TAC, RI::Tensor<Tdata>>>>& result)
{
    ModuleBase::timer::start("RI_2D_Comm", "exx_k2r_fft");
    const auto cells = RI_Util::get_Born_von_Karmen_cells(mesh);
    using Group = std::tuple<int, int, int>;
    std::map<Group, std::vector<Tdata*>> groups;
    std::vector<ExxK2R::Output<Tdata>> targets;
    targets.reserve(pv.size());
    result.resize(nspin);
    for (int col = 0; col < pv.ncloc(); ++col)
    {
        // DMK = C W C^H. Visit the column-major buffer in storage order,
        // but key each RI tensor by row atom first, just as the direct sum does.
        int b;
        int j;
        int t;
        std::tie(b, j, t) = get_iat_iw_is_block(ucell, pv.icglb(col));
        for (int row = 0; row < pv.nrloc(); ++row)
        {
            int a;
            int i;
            int s;
            std::tie(a, i, s) = get_iat_iw_is_block(ucell, pv.irglb(row));
            const int spin = get_is_block(is_k, s, t);
            const std::size_t na = ucell.atoms[ucell.iat2it[a]].nw;
            const std::size_t nb = ucell.atoms[ucell.iat2it[b]].nw;
            auto& images = groups[{spin, a, b}];
            if (images.empty())
            {
                images.reserve(cells.size());
                for (const auto& cell : cells)
                {
                    auto& block = result[spin][a][{b, cell}];
                    block = RI::Tensor<Tdata>({na, nb});
                    images.push_back(block.ptr());
                }
            }
            targets.push_back({&images, i * nb + j});
        }
    }
    const double spin_factor = nspin == 1 ? 0.5 : 1.0;
    const bool ok = ExxK2R::transform(mesh, order, matrices, spin_factor, targets);
    ModuleBase::timer::end("RI_2D_Comm", "exx_k2r_fft");
    return ok;
}
}

template <typename Tdata>
bool RI_2D_Comm::try_exx_fft(const UnitCell& ucell, const K_Vectors& kv,
                             const std::vector<const std::vector<std::complex<double>>*>& matrices,
                             const Parallel_Blkcyclic& pv, int nspin, bool spgsym, bool column_major,
                             std::vector<std::map<TA, std::map<TAC, RI::Tensor<Tdata>>>>& result)
{
    if (!column_major || matrices.size() < 2)
    {
        return false;
    }
    const auto mesh = RI_Util::get_Born_vonKarmen_period(kv);
    std::vector<ExxK2R::Point> points;
    // Match restore_dm's star traversal exactly. A time-reversal pair
    // represented by one weighted matrix requires the direct-sum code.
    for (const int ik : get_ik_list(kv, 0))
    {
        if (spgsym)
        {
            if (ik < 0 || static_cast<std::size_t>(ik) >= kv.kstars.size())
            {
                return false;
            }
            for (const auto& member : kv.kstars[ik])
            {
                const auto& k = member.second;
                points.push_back({k.x, k.y, k.z});
            }
        }
        else
        {
            const double spin = nspin == 1 ? 0.5 : 1.0;
            if (std::lround(spin * kv.wk[ik] * kv.get_nkstot_nospin()) == 2)
            {
                return false;
            }
            const auto& k = kv.kvec_d[ik];
            points.push_back({k.x, k.y, k.z});
        }
    }
    const auto order = ExxK2R::permutation(mesh, points);
    // For nspin 2, all D(k) of spin up are followed by those of spin down on the same mesh.
    const std::size_t nspin_k = nspin == 2 ? 2 : 1;
    if (order.empty() || order.size() * nspin_k != matrices.size())
    {
        return false;
    }
    for (std::size_t is_k = 0; is_k < nspin_k; ++is_k)
    {
        const std::size_t start = is_k * order.size();
        const std::vector<const std::vector<std::complex<double>>*> spin_matrices(
            matrices.begin() + start, matrices.begin() + start + order.size());
        if (!exx_k2r_fft(ucell, mesh, order, spin_matrices, pv, nspin, static_cast<int>(is_k), result))
        {
            return false;
        }
    }
    return true;
}

template bool RI_2D_Comm::try_exx_fft<double>(
    const UnitCell&, const K_Vectors&, const std::vector<const std::vector<std::complex<double>>*>&,
    const Parallel_Blkcyclic&, int, bool, bool,
    std::vector<std::map<TA, std::map<TAC, RI::Tensor<double>>>>&);
template bool RI_2D_Comm::try_exx_fft<std::complex<double>>(
    const UnitCell&, const K_Vectors&, const std::vector<const std::vector<std::complex<double>>*>&,
    const Parallel_Blkcyclic&, int, bool, bool,
    std::vector<std::map<TA, std::map<TAC, RI::Tensor<std::complex<double>>>>>&);
