abacus_disable_feature_definitions(__MLALGO)
abacus_disable_feature_definitions(__CUDA)
abacus_disable_feature_definitions(__ROCM)
addtest(TARGET MODULE_RI_smooth_cut_coulomb SOURCES test_smooth_cut_coulomb.cpp
                                                    ../smooth_cut_coulomb.cpp)
if(ENABLE_LCAO)
  # CMake 4.3 rejects imported targets that are linked directly to an
  # executable here, so forward the LibRI usage requirements through a local
  # interface target instead.
  add_library(module_ri_libri_usage INTERFACE)
  target_link_libraries(module_ri_libri_usage INTERFACE LibRI::LibRI)
  addtest(
    TARGET MODULE_RI_lri_cv
    LIBS base parameter device module_ri_libri_usage
    SOURCES test_lri_cv.cpp ../lri_cv.cpp
            ../../../source_basis/module_ao/orb_atomic_lm.cpp)
  # This ownership test uses the CV lifecycle, not integral assembly.
  target_compile_options(MODULE_RI_lri_cv PRIVATE -ffunction-sections
                                                  -fdata-sections)
  target_link_options(MODULE_RI_lri_cv PRIVATE -Wl,--gc-sections)
  addtest(
    TARGET MODULE_RI_exx_workspace
    LIBS base parameter device module_ri_libri_usage ${math_libs}
    SOURCES test_exx_workspace.cpp ../exx_workspace.cpp ../lri_cv.cpp
            ../../../source_basis/module_ao/orb_atomic_lm.cpp)
  # Link the compiled LRI lifecycle while keeping unrelated integral assembly out
  # of this focused geometry-sharing test.
  target_compile_options(MODULE_RI_exx_workspace PRIVATE -ffunction-sections
                                                         -fdata-sections)
  target_link_options(MODULE_RI_exx_workspace PRIVATE -Wl,--gc-sections)
  addtest(
    TARGET MODULE_RI_exx_lri
    LIBS base parameter device module_ri_libri_usage
    SOURCES test_exx_lri.cpp ../exx_lri_detail.cpp ../lri_cv.cpp
            ../../../source_basis/module_ao/orb_atomic_lm.cpp
            ../../../source_cell/test/support/mock_unitcell.cpp
            ../../../source_cell/magnetism.cpp ../../../source_cell/atom_spec.cpp
            ../../../source_cell/atom_pseudo.cpp ../../../source_cell/pseudo.cpp)
  target_compile_options(MODULE_RI_exx_lri PRIVATE -ffunction-sections
                                                    -fdata-sections)
  target_link_options(MODULE_RI_exx_lri PRIVATE -Wl,--gc-sections)
  add_test(
    NAME MODULE_RI_exx_lri_mpi
    COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
            $<TARGET_FILE:MODULE_RI_exx_lri> ${MPIEXEC_POSTFLAGS})
  set_tests_properties(MODULE_RI_exx_lri_mpi PROPERTIES PROCESSORS 2 TIMEOUT 60)
endif()
addtest(
  TARGET MODULE_RI_dm_mixing_test
  LIBS parameter base device
  SOURCES test_mix_dmk_2d.cpp ../mix_dmk_2d.cpp)
addtest(
  TARGET MODULE_RI_ri_cv_io_test
  LIBS base device parameter
  SOURCES test_write_ri_cv.cpp)
addtest(
  TARGET MODULE_RI_abfs_vector3_order
  LIBS parameter
  SOURCES test_abfs_vector3_order.cpp)
addtest(TARGET MODULE_RI_ewald_gamma_g0 SOURCES test_ewald_gamma_g0.cpp)
abacus_copy_test_files(support)

addtest(
  TARGET MODULE_RI_invmat_ri
  LIBS parameter base device ${math_libs}
  SOURCES test_invmat_ri.cpp ../invmat_ri.cpp ../lri_cv_tools.cpp
          ../abfs_construct_pca.cpp
          ../../../source_basis/module_ao/orb_atomic_lm.cpp)
# Keep only the tensor eigensolver from the PCA translation unit in this focused test.
target_compile_options(MODULE_RI_invmat_ri PRIVATE -ffunction-sections
                                                   -fdata-sections)
target_link_options(MODULE_RI_invmat_ri PRIVATE -Wl,--gc-sections)

addtest(
  TARGET MODULE_RI_hybrid_gauge_phase_test
  LIBS parameter base device
  SOURCES test_hybrid_gauge_phase.cpp ../hybrid_gauge_phase.cpp
          ../mix_dmk_2d.cpp)

addtest(
  TARGET MODULE_RI_hybrid_image_domain_test
  LIBS parameter base device
  SOURCES test_hybrid_image_domain.cpp ../hybrid_image_domain.cpp
          ../hybrid_gauge_phase.cpp ../mix_dmk_2d.cpp)

addtest(
  TARGET MODULE_RI_exx_info_test
  LIBS parameter base device
  SOURCES test_exx_info.cpp ../../../source_hamilt/module_xc/exx_info.cpp)

if(ENABLE_LCAO)
  add_executable(MODULE_RI_ewald_tail_utils_test test_ewald_tail_utils.cpp)

  add_test(
    NAME MODULE_RI_ewald_tail_utils_test
    COMMAND ./MODULE_RI_ewald_tail_utils_test
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
  add_executable(MODULE_RI_gaussian_abfs_cutoff_test
                 test_gaussian_abfs_cutoff.cpp)

  add_test(
    NAME MODULE_RI_gaussian_abfs_cutoff_test
    COMMAND ./MODULE_RI_gaussian_abfs_cutoff_test
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
  add_executable(MODULE_RI_gaussian_abfs_2d_integrals_test
                 test_gaussian_abfs_2d_integrals.cpp)

  add_test(
    NAME MODULE_RI_gaussian_abfs_2d_integrals_test
    COMMAND ./MODULE_RI_gaussian_abfs_2d_integrals_test
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
  add_executable(MODULE_RI_ewald_gaussian_cutoff_test
                 test_ewald_gaussian_cutoff.cpp)

  add_test(
    NAME MODULE_RI_ewald_gaussian_cutoff_test
    COMMAND ./MODULE_RI_ewald_gaussian_cutoff_test
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
  add_executable(MODULE_RI_direct_2d_coulomb_test test_direct_2d_coulomb.cpp
                                                  ../direct_2d_coulomb.cpp)
  target_include_directories(MODULE_RI_direct_2d_coulomb_test
                             PRIVATE ${CMAKE_SOURCE_DIR}/source)
  target_link_libraries(MODULE_RI_direct_2d_coulomb_test
                        PRIVATE base abacus::linalg_libs device parameter)

  add_test(
    NAME MODULE_RI_direct_2d_coulomb_test
    COMMAND ./MODULE_RI_direct_2d_coulomb_test
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
  add_executable(MODULE_RI_direct_3d_coulomb_test test_direct_3d_coulomb.cpp
                                                  ../direct_2d_coulomb.cpp)
  target_include_directories(MODULE_RI_direct_3d_coulomb_test
                             PRIVATE ${CMAKE_SOURCE_DIR}/source)
  target_link_libraries(MODULE_RI_direct_3d_coulomb_test
                        PRIVATE base abacus::linalg_libs device parameter)

  add_test(
    NAME MODULE_RI_direct_3d_coulomb_test
    COMMAND ./MODULE_RI_direct_3d_coulomb_test
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
  if(ENABLE_MPI)
    add_executable(MODULE_RI_ewald_mpi_distribution_test
                   test_ewald_mpi_distribution.cpp)
    target_link_libraries(MODULE_RI_ewald_mpi_distribution_test
                          PRIVATE MPI::MPI_CXX module_ri_libri_usage)

    add_test(
      NAME MODULE_RI_ewald_mpi_distribution_test_parallel
      COMMAND mpirun -np 4 ./MODULE_RI_ewald_mpi_distribution_test
      WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})

    add_executable(MODULE_RI_direct_coulomb_mpi_test test_direct_coulomb_mpi.cpp
                                                     ../direct_2d_coulomb.cpp)
    target_include_directories(MODULE_RI_direct_coulomb_mpi_test
                               PRIVATE ${CMAKE_SOURCE_DIR}/source)
    target_link_libraries(MODULE_RI_direct_coulomb_mpi_test
                          PRIVATE base abacus::linalg_libs device parameter)

    add_test(
      NAME MODULE_RI_direct_coulomb_mpi_test_np1
      COMMAND mpirun -np 1 ./MODULE_RI_direct_coulomb_mpi_test
      WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
    add_test(
      NAME MODULE_RI_direct_coulomb_mpi_test_np2
      COMMAND mpirun -np 2 ./MODULE_RI_direct_coulomb_mpi_test
      WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
    add_test(
      NAME MODULE_RI_direct_coulomb_mpi_test_np4
      COMMAND mpirun -np 4 ./MODULE_RI_direct_coulomb_mpi_test
      WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
  endif()

  addtest(TARGET MODULE_RI_exx_abfs_ctor_orbs_test
          SOURCES test_exx_abfs_ctor_orbs.cpp)
  add_executable(MODULE_RI_exx_k2r_test test_exx_k2r.cpp ../exx_k2r.cpp)
  target_link_libraries(MODULE_RI_exx_k2r_test PRIVATE abacus::linalg_libs)
  add_test(NAME MODULE_RI_exx_k2r_test COMMAND MODULE_RI_exx_k2r_test)

  if(ENABLE_GDLA)
    add_executable(MODULE_RI_gdla_exchange_test test_gdla_exchange.cpp
                                                ../gdla_exchange.cpp)
    target_link_libraries(MODULE_RI_gdla_exchange_test
                          PRIVATE base device gdla::gdla abacus::link_libs)
    add_test(NAME MODULE_RI_gdla_exchange_test
             COMMAND MODULE_RI_gdla_exchange_test)
  endif()

  add_executable(test_ri_radial_batch test_ri_radial_batch.cpp)
  add_test(NAME MODULE_RI_radial_batch COMMAND test_ri_radial_batch)

endif()
