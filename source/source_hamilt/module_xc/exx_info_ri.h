#ifndef EXX_INFO_RI_H
#define EXX_INFO_RI_H

#include "coulomb_config.h"

#include <map>
#include <string>
#include <vector>

struct Exx_Info_RI
{
    std::map<Conv_Coulomb_Pot_K::Coulomb_Type, std::vector<std::map<std::string, std::string>>> coulomb_param;

    bool real_number = false;
    bool unfold_hybrid_images = false;
    bool coul_moment = false;
    bool rotate_abfs = false;

    std::string abfs_mode = "pca";
    double otf_eps_cut = 1.0e-5;
    double otf_eta = 3.0e-3;
    double otf_w0 = 4.0;
    int otf_lcap = 0;
    int otf_nbessel = 0;
    int otf_min_s = 12;
    double otf_bin_tol = 0.20;
    int otf_max_shells = 6;
    bool otf_out_abfs = false;
    double V_threshold_long = 0;
    double V_cd_threshold = -1;
    bool V_cd_stats_only = false;
    bool V_cd_short_only = true;
    double ewald_lambda = 1.0;
    std::string ewald_tail_check = "warn";
    double ewald_tail_abs_tol = 1e-12;
    double ewald_tail_rel_tol = 1e-10;
    double ewald_tail_sum_rel_tol = 1e-8;
    int ewald_tail_guard_cells = 1;
    int ewald_tail_max_expansions = 3;
    int ewald_dimension = 3;
    std::string exx_backend = "libri";
    bool gdla_gamma_pairs = false;
    bool exx_k2r_fft = false;
    double pca_threshold = 0;
    std::vector<std::string> files_abfs;
    std::vector<std::string> files_shrink_abfs;
    double C_threshold = 0;
    double V_threshold = 0;
    double dm_threshold = 0;
    double C_grad_threshold = 0;
    double V_grad_threshold = 0;
    double C_grad_R_threshold = 0;
    double V_grad_R_threshold = 0;
    double ccp_rmesh_times = 10;
    bool exx_symmetry_realspace = true;
    double kmesh_times = 4;
    double Cs_inv_thr = -1;

    double shrink_abfs_pca_thr = -1;
    double shrink_LU_inv_thr = 1e-6;
    double multip_moments_threshold = 1e-10;
    double exx_cs_inv_thr = -1;

    int abfs_Lmax = 0;
};

#endif
