abacus_disable_feature_definitions(__FFT_TWO_CENTER)

if(ENABLE_LIBRI)
  addtest(
    TARGET MODULE_LCAO_operator_exx_nscf_cell_nearest_test
    LIBS parameter psi base device container hcontainer
    SOURCES ../../../source_io/module_hs/restart_exx_csr.cpp
            test_op_exx_nscf_cell_nearest.cpp
            ../op_exx_lcao.cpp
            ../../../source_basis/module_ao/parallel_orbitals.cpp
            ../test/tmp_mocks.cpp
            ../../../source_hamilt/operator.cpp)
  if(APPLE)
    target_link_options(MODULE_LCAO_operator_exx_nscf_cell_nearest_test PRIVATE
                        -Wl,-dead_strip)
  elseif(UNIX)
    target_compile_options(MODULE_LCAO_operator_exx_nscf_cell_nearest_test
                           PRIVATE -ffunction-sections -fdata-sections)
    target_link_options(MODULE_LCAO_operator_exx_nscf_cell_nearest_test PRIVATE
                        -Wl,--gc-sections)
  endif()
endif()
