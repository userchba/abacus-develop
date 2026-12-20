abacus_disable_feature_definitions(__MLALGO)
abacus_disable_feature_definitions(__CUDA)
abacus_disable_feature_definitions(__ROCM)

set(STERNHEIMER_RPA_TEST_LIBS abacus::linalg_libs)
set(STERNHEIMER_RPA_TEST_SOURCES
    test_sternheimer_rpa.cpp test_sternheimer_projector_locality.cpp
    ../sternheimer_rpa.cpp)
if(ENABLE_GREENX_MINIMAX)
  list(APPEND STERNHEIMER_RPA_TEST_LIBS GreenX::MiniMax)
  list(APPEND STERNHEIMER_RPA_TEST_SOURCES ../greenx_minimax_adapter.f90)
endif()
addtest(
  TARGET MODULE_RPA_sternheimer_runtime_options_test
  LIBS parameter base abacus::linalg_libs device
  SOURCES test_sternheimer_runtime_options.cpp
          ../sternheimer_runtime_options.cpp)
addtest(
  TARGET MODULE_RPA_sternheimer_rpa_test
  LIBS ${STERNHEIMER_RPA_TEST_LIBS}
  SOURCES ${STERNHEIMER_RPA_TEST_SOURCES})
if(ENABLE_GREENX_MINIMAX)
  target_compile_definitions(MODULE_RPA_sternheimer_rpa_test
                             PRIVATE __GREENX_MINIMAX)
endif()
addtest(
  TARGET MODULE_RPA_sternheimer_wavefunction_diagnostic_test
  LIBS abacus::linalg_libs
  SOURCES test_sternheimer_wavefunction_diagnostic.cpp
          ../sternheimer_wavefunction_diagnostic.cpp)
addtest(
  TARGET MODULE_RPA_sternheimer_supercell_perturbation_test
  LIBS abacus::linalg_libs
  SOURCES test_sternheimer_supercell_perturbation.cpp
          ../sternheimer_supercell_perturbation.cpp)
addtest(
  TARGET MODULE_RPA_sternheimer_supercell_sector_test
  LIBS abacus::linalg_libs
  SOURCES test_sternheimer_supercell_sector.cpp
          ../sternheimer_supercell_sector.cpp)
addtest(
  TARGET MODULE_RPA_sternheimer_fd_hamiltonian_test
  LIBS abacus::linalg_libs
  SOURCES test_sternheimer_fd_hamiltonian.cpp ../sternheimer_fd_hamiltonian.cpp
          ../sternheimer_fd_nonlocal_projector.cpp ../sternheimer_kq.cpp)
addtest(
  TARGET MODULE_RPA_sternheimer_fd_preconditioner_test
  LIBS abacus::linalg_libs
  SOURCES test_sternheimer_fd_preconditioner.cpp
          ../sternheimer_fd_preconditioner.cpp
          ../sternheimer_fd_hamiltonian.cpp
          ../sternheimer_fd_nonlocal_projector.cpp
          ../sternheimer_kq.cpp)
addtest(
  TARGET MODULE_RPA_sternheimer_fd_solver_test
  LIBS ${STERNHEIMER_RPA_TEST_LIBS}
  SOURCES test_sternheimer_fd_solver.cpp
          ../sternheimer_fd_solver.cpp
          ../sternheimer_fd_hamiltonian.cpp
          ../sternheimer_fd_preconditioner.cpp
          ../sternheimer_fd_nonlocal_projector.cpp
          ../sternheimer_kq.cpp
          ../sternheimer_rpa.cpp)
addtest(
  TARGET MODULE_RPA_sternheimer_grid_transfer_test
  LIBS abacus::linalg_libs
  SOURCES test_sternheimer_grid_transfer.cpp ../sternheimer_grid_transfer.cpp
          ../sternheimer_fd_hamiltonian.cpp
          ../sternheimer_fd_nonlocal_projector.cpp ../sternheimer_kq.cpp)
addtest(
  TARGET MODULE_RPA_sternheimer_galerkin_operator_test
  LIBS abacus::linalg_libs
  SOURCES test_sternheimer_galerkin_operator.cpp
          ../sternheimer_galerkin_operator.cpp
          ../sternheimer_grid_transfer.cpp
          ../sternheimer_fd_hamiltonian.cpp
          ../sternheimer_fd_nonlocal_projector.cpp
          ../sternheimer_kq.cpp)
addtest(
  TARGET MODULE_RPA_sternheimer_delta_test
  LIBS ${STERNHEIMER_RPA_TEST_LIBS}
  SOURCES test_sternheimer_delta.cpp
          ../sternheimer_delta.cpp
          ../sternheimer_kq.cpp
          ../sternheimer_fd_solver.cpp
          ../sternheimer_fd_hamiltonian.cpp
          ../sternheimer_fd_preconditioner.cpp
          ../sternheimer_fd_nonlocal_projector.cpp
          ../sternheimer_rpa.cpp
          ../../../../source_base/module_external/blas_connector_matrix.cpp)
addtest(
  TARGET MODULE_RPA_sternheimer_galerkin_audit_test
  LIBS abacus::linalg_libs
  SOURCES test_sternheimer_galerkin_audit.cpp
          ../sternheimer_galerkin_audit.cpp
          ../sternheimer_galerkin_operator.cpp
          ../sternheimer_grid_transfer.cpp
          ../sternheimer_fd_hamiltonian.cpp
          ../sternheimer_fd_nonlocal_projector.cpp
          ../sternheimer_kq.cpp
          ../../../../source_base/module_external/blas_connector_matrix.cpp)
addtest(
  TARGET MODULE_RPA_sternheimer_weak_grid_test
  LIBS ${STERNHEIMER_RPA_TEST_LIBS}
  SOURCES test_sternheimer_weak_grid.cpp
          ../sternheimer_weak_grid.cpp
          ../sternheimer_grid_transfer.cpp
          ../sternheimer_delta.cpp
          ../sternheimer_kq.cpp
          ../sternheimer_fd_solver.cpp
          ../sternheimer_fd_hamiltonian.cpp
          ../sternheimer_fd_preconditioner.cpp
          ../sternheimer_fd_nonlocal_projector.cpp
          ../sternheimer_rpa.cpp
          ../../../../source_base/module_external/blas_connector_matrix.cpp)
addtest(
  TARGET MODULE_RPA_sternheimer_weak_matrix_audit_test
  LIBS parameter base abacus::linalg_libs device container
  SOURCES test_sternheimer_weak_matrix_audit.cpp
          ../sternheimer_abfs_perturbation.cpp
          ../sternheimer_kq.cpp
          ../sternheimer_fd_hamiltonian.cpp
          ../sternheimer_fd_nonlocal_projector.cpp)
addtest(
  TARGET MODULE_RPA_sternheimer_weak_augmented_test
  LIBS ${STERNHEIMER_RPA_TEST_LIBS}
  SOURCES test_sternheimer_weak_augmented.cpp ../sternheimer_weak_augmented.cpp
          ../sternheimer_rpa.cpp
          ../../../../source_base/module_external/blas_connector_matrix.cpp)
addtest(
  TARGET MODULE_RPA_sternheimer_weak_preconditioner_test
  LIBS ${STERNHEIMER_RPA_TEST_LIBS}
  SOURCES test_sternheimer_weak_preconditioner.cpp
          ../sternheimer_weak_preconditioner.cpp
          ../sternheimer_fd_hamiltonian.cpp
          ../sternheimer_fd_nonlocal_projector.cpp
          ../sternheimer_kq.cpp)
addtest(
  TARGET MODULE_RPA_sternheimer_weak_q_unit_test
  LIBS ${STERNHEIMER_RPA_TEST_LIBS}
  SOURCES test_sternheimer_weak_q_unit.cpp
          ../sternheimer_kq.cpp
          ../sternheimer_fd_hamiltonian.cpp
          ../sternheimer_fd_nonlocal_projector.cpp
          ../sternheimer_weak_augmented.cpp
          ../sternheimer_rpa.cpp
          ../../../../source_base/module_external/blas_connector_matrix.cpp)
addtest(
  TARGET MODULE_RPA_sternheimer_weak_q_dispatch_test
  LIBS ${STERNHEIMER_RPA_TEST_LIBS}
  SOURCES test_sternheimer_weak_q_dispatch.cpp)
addtest(
  TARGET MODULE_RPA_sternheimer_weak_q_reference_test
  LIBS ${STERNHEIMER_RPA_TEST_LIBS}
  SOURCES test_sternheimer_weak_q_reference.cpp
          ../sternheimer_weak_q_reference.cpp
          ../sternheimer_siab_provenance.cpp)
addtest(
  TARGET MODULE_RPA_sternheimer_abfs_strict2d_test
  LIBS parameter base abacus::linalg_libs device container
  SOURCES test_sternheimer_abfs_strict2d.cpp ../sternheimer_abfs_strict2d.cpp
          ../sternheimer_kq.cpp ../sternheimer_fd_hamiltonian.cpp
          ../sternheimer_fd_nonlocal_projector.cpp)
addtest(
  TARGET MODULE_RPA_sternheimer_grid_diagnostics_test
  LIBS ${STERNHEIMER_RPA_TEST_LIBS}
  SOURCES test_sternheimer_grid_diagnostics.cpp
          ../sternheimer_grid_diagnostics.cpp
          ../sternheimer_delta.cpp
          ../sternheimer_kq.cpp
          ../sternheimer_fd_solver.cpp
          ../sternheimer_fd_hamiltonian.cpp
          ../sternheimer_fd_preconditioner.cpp
          ../sternheimer_fd_nonlocal_projector.cpp
          ../sternheimer_rpa.cpp
          ../../../../source_base/module_external/blas_connector_matrix.cpp)
addtest(
  TARGET MODULE_RPA_sternheimer_dft_zero_order_test
  LIBS ${STERNHEIMER_RPA_TEST_LIBS}
  SOURCES test_sternheimer_dft_zero_order.cpp
          ../sternheimer_dft_zero_order.cpp
          ../sternheimer_fd_solver.cpp
          ../sternheimer_fd_hamiltonian.cpp
          ../sternheimer_fd_preconditioner.cpp
          ../sternheimer_fd_nonlocal_projector.cpp
          ../sternheimer_kq.cpp
          ../sternheimer_rpa.cpp)
addtest(
  TARGET MODULE_RPA_sternheimer_fd_nonlocal_projector_test
  LIBS abacus::linalg_libs
  SOURCES test_sternheimer_fd_nonlocal_projector.cpp
          ../sternheimer_fd_nonlocal_projector.cpp)
addtest(
  TARGET MODULE_RPA_sternheimer_fd_projector_sampler_test
  LIBS parameter base abacus::linalg_libs device container
  SOURCES test_sternheimer_fd_projector_sampler.cpp
          ../sternheimer_fd_projector_sampler.cpp
          ../sternheimer_fd_nonlocal_projector.cpp ../sternheimer_kq.cpp)
addtest(
  TARGET MODULE_RPA_sternheimer_abacus_fd_adapter_test
  LIBS parameter base abacus::linalg_libs device container
  SOURCES test_sternheimer_abacus_fd_adapter.cpp
          ../sternheimer_abacus_fd_adapter.cpp
          ../sternheimer_fd_hamiltonian.cpp
          ../sternheimer_fd_nonlocal_projector.cpp
          ../sternheimer_kq.cpp)
addtest(
  TARGET MODULE_RPA_sternheimer_response_grid_test
  LIBS parameter base abacus::linalg_libs device container planewave
  SOURCES test_sternheimer_response_grid.cpp ../sternheimer_response_grid.cpp)
addtest(
  TARGET MODULE_RPA_sternheimer_abacus_fd_nonlocal_test
  LIBS parameter base abacus::linalg_libs device container
  SOURCES test_sternheimer_abacus_fd_nonlocal.cpp
          ../sternheimer_abacus_fd_nonlocal.cpp
          ../sternheimer_fd_projector_sampler.cpp
          ../sternheimer_fd_nonlocal_projector.cpp
          ../sternheimer_kq.cpp
          ../../../../source_cell/atom_spec.cpp
          ../../../../source_cell/atom_pseudo.cpp
          ../../../../source_cell/pseudo.cpp
          ../../../../source_cell/test/support/mock_unitcell.cpp)
addtest(
  TARGET MODULE_RPA_sternheimer_abacus_fd_smoke_test
  LIBS abacus::linalg_libs
  SOURCES test_sternheimer_abacus_fd_smoke.cpp)
addtest(
  TARGET MODULE_RPA_sternheimer_abfs_perturbation_test
  LIBS parameter base abacus::linalg_libs device container
  SOURCES test_sternheimer_abfs_perturbation.cpp
          ../sternheimer_abfs_perturbation.cpp
          ../sternheimer_kq.cpp
          ../sternheimer_fd_hamiltonian.cpp
          ../sternheimer_fd_nonlocal_projector.cpp)
addtest(
  TARGET MODULE_RPA_sternheimer_coulomb_tail_test
  LIBS parameter base abacus::linalg_libs device container
  SOURCES test_sternheimer_coulomb_tail.cpp
          ../sternheimer_abfs_perturbation.cpp
          ../sternheimer_kq.cpp
          ../sternheimer_fd_hamiltonian.cpp
          ../sternheimer_fd_nonlocal_projector.cpp
          ../../../module_ri/conv_coulomb_pot_k.cpp
          ../../../module_ri/smooth_cut_coulomb.cpp
          ../../../../source_basis/module_ao/orb_atomic_lm.cpp)
addtest(
  TARGET MODULE_RPA_sternheimer_abacus_st_smoke_test
  LIBS abacus::linalg_libs
  SOURCES test_sternheimer_abacus_st_smoke.cpp
          test_sternheimer_representative_ownership.cpp ../sternheimer_kq.cpp)
addtest(
  TARGET MODULE_RPA_sternheimer_channel_resources_test
  LIBS abacus::linalg_libs
  SOURCES test_sternheimer_channel_resources.cpp
          ../sternheimer_channel_resources.cpp)
add_executable(
  MODULE_RPA_sternheimer_owned_channel_workers_test
  test_sternheimer_owned_channel_workers.cpp
  ../sternheimer_channel_resources.cpp)
if(ENABLE_MPI)
  target_link_libraries(MODULE_RPA_sternheimer_owned_channel_workers_test
                        PRIVATE MPI::MPI_CXX)
endif()

add_test(
  NAME MODULE_RPA_sternheimer_owned_channel_workers_test
  COMMAND ./MODULE_RPA_sternheimer_owned_channel_workers_test
  WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
addtest(
  TARGET MODULE_RPA_sternheimer_periodic_solver_test
  LIBS ${STERNHEIMER_RPA_TEST_LIBS}
  SOURCES test_sternheimer_periodic_solver.cpp
          ../sternheimer_periodic_solver.cpp
          ../sternheimer_fd_solver.cpp
          ../sternheimer_fd_hamiltonian.cpp
          ../sternheimer_fd_preconditioner.cpp
          ../sternheimer_fd_nonlocal_projector.cpp
          ../sternheimer_delta.cpp
          ../sternheimer_kq.cpp
          ../sternheimer_rpa.cpp
          ../../../../source_base/module_external/blas_connector_matrix.cpp)
addtest(
  TARGET MODULE_RPA_sternheimer_siab_overlap_test
  LIBS abacus::linalg_libs
  SOURCES test_sternheimer_siab_overlap.cpp ../sternheimer_siab_overlap.cpp
          ../../../../source_base/module_external/blas_connector_matrix.cpp)
addtest(
  TARGET MODULE_RPA_sternheimer_siab_writer_test
  LIBS parameter abacus::linalg_libs base device io_input
  SOURCES test_sternheimer_siab_writer.cpp ../sternheimer_siab_writer.cpp
          ../../../../source_cell/stru_frame_io.cpp)
addtest(
  TARGET MODULE_RPA_sternheimer_siab_provenance_test
  LIBS abacus::linalg_libs
  SOURCES test_sternheimer_siab_provenance.cpp
          ../sternheimer_siab_provenance.cpp)
if(ENABLE_MPI)
  add_executable(
    MODULE_RPA_sternheimer_siab_mpi_test
    test_sternheimer_siab_mpi.cpp
    ../../../../source_cell/stru_frame_io.cpp
    ../sternheimer_chi0_mpi.cpp
    ../sternheimer_grid_diagnostics.cpp
    ../sternheimer_rpa.cpp
    ../sternheimer_siab_mpi.cpp
    ../sternheimer_siab_overlap.cpp
    ../sternheimer_siab_writer.cpp)
  target_link_libraries(
    MODULE_RPA_sternheimer_siab_mpi_test
    PRIVATE parameter
            base
            device
            io_input
            ${STERNHEIMER_RPA_TEST_LIBS}
            Threads::Threads
            GTest::gtest)
  if(USE_OPENMP)
    target_link_libraries(MODULE_RPA_sternheimer_siab_mpi_test
                          PRIVATE OpenMP::OpenMP_CXX)
  endif()
  if(ENABLE_COVERAGE)
    add_coverage(MODULE_RPA_sternheimer_siab_mpi_test)
  endif()

  add_test(
    NAME MODULE_RPA_sternheimer_siab_mpi_test
    COMMAND $<TARGET_FILE:MODULE_RPA_sternheimer_siab_mpi_test>
    WORKING_DIRECTORY $<TARGET_FILE_DIR:MODULE_RPA_sternheimer_siab_mpi_test>)
  add_test(
    NAME MODULE_RPA_sternheimer_siab_mpi_test_mpi2
    COMMAND mpirun -np 2 $<TARGET_FILE:MODULE_RPA_sternheimer_siab_mpi_test>
    WORKING_DIRECTORY $<TARGET_FILE_DIR:MODULE_RPA_sternheimer_siab_mpi_test>)
endif()
addtest(
  TARGET MODULE_RPA_sternheimer_siab_primitives_test
  LIBS parameter
       base
       abacus::linalg_libs
       device
       planewave
       container
       psi
  SOURCES test_sternheimer_siab_primitives.cpp
          ../../../../source_io/module_bessel/numerical_basis.cpp
          ../../../../source_io/module_bessel/bessel_basis.cpp
          ../../../../source_cell/parallel_kpoints.cpp)
target_compile_options(MODULE_RPA_sternheimer_siab_primitives_test
                       PRIVATE -U__LCAO)
add_test(
  NAME MODULE_RPA_sternheimer_siab_primitives_test_mpi2
  COMMAND mpirun -np 2 ./MODULE_RPA_sternheimer_siab_primitives_test
  WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
