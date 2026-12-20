addtest(
  TARGET MODULE_RPA_librpa_stru_symmetry_test
  LIBS base device symmetry
  SOURCES test_librpa_stru_symmetry.cpp)

abacus_disable_feature_definitions(__MLALGO)
abacus_disable_feature_definitions(__CUDA)
abacus_disable_feature_definitions(__ROCM)

add_executable(MODULE_RPA_librpa_stru_units_test test_librpa_stru_units.cpp)

add_test(
  NAME MODULE_RPA_librpa_stru_units_test
  COMMAND ./MODULE_RPA_librpa_stru_units_test
  WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})

add_executable(
  MODULE_RPA_librpa_stru_symmetry_export_test
  test_librpa_stru_symmetry_export.cpp
  ${ABACUS_SOURCE_DIR}/source_cell/module_symmetry/symm_rot_spin.cpp)
target_link_libraries(MODULE_RPA_librpa_stru_symmetry_export_test
                      PRIVATE base device abacus::linalg_libs)

add_test(
  NAME MODULE_RPA_librpa_stru_symmetry_export_test
  COMMAND ./MODULE_RPA_librpa_stru_symmetry_export_test
  WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})

add_executable(MODULE_RPA_librpa_bz_sampling_test test_librpa_bz_sampling.cpp)

add_test(
  NAME MODULE_RPA_librpa_bz_sampling_test
  COMMAND ./MODULE_RPA_librpa_bz_sampling_test
  WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})

add_executable(MODULE_RPA_librpa_2d_coulomb_head_test
               test_librpa_2d_coulomb_head.cpp)

add_test(
  NAME MODULE_RPA_librpa_2d_coulomb_head_test
  COMMAND ./MODULE_RPA_librpa_2d_coulomb_head_test
  WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
