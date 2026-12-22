enable_testing()

find_program(BASH bash)
if(ENABLE_ASAN)
  add_test(
    NAME tests_basic_nao_gamma_test_with_asan
    COMMAND ${BASH} ../integrate/Autotest.sh -a ${ABACUS_BIN_PATH} -n 2 -s true
    WORKING_DIRECTORY ${ABACUS_TEST_DIR}/tests_basic_nao_gamma)
else()
  add_test(
    NAME tests_basic_nao_gamma
    COMMAND ${BASH} ../integrate/Autotest.sh -a ${ABACUS_BIN_PATH} -n 4 -j auto
    WORKING_DIRECTORY ${ABACUS_TEST_DIR}/tests_basic_nao_gamma)
endif()

if(ENABLE_DDLA)
  add_test(
    NAME tests_basic_nao_gamma_ddla
    COMMAND ${BASH} ../integrate/Autotest.sh -a ${ABACUS_BIN_PATH} -n 2 -o 1 -j
            1 -f CASES_DDLA.txt
    WORKING_DIRECTORY ${ABACUS_TEST_DIR}/tests_basic_nao_gamma)
  set_tests_properties(
    tests_basic_nao_gamma_ddla
    PROPERTIES PROCESSORS 2 ENVIRONMENT
               "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1")
endif()
