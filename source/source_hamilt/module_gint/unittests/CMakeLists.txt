addtest(
  TARGET MODULE_LCAO_gint_grid_partition
  LIBS base device
  SOURCES test_grid_partition.cpp ../grid_partition.cpp)

if(ENABLE_MPI)
  addtest(
    TARGET MODULE_LCAO_gint_grid_redistribution
    LIBS parameter base device MPI::MPI_CXX
    SOURCES test_grid_redistribution.cpp ../grid_redistribution.cpp
            ../grid_partition.cpp)
  add_test(
    NAME MODULE_LCAO_gint_grid_redistribution_np4
    COMMAND mpirun -np 4
            "$<TARGET_FILE:MODULE_LCAO_gint_grid_redistribution>")

  addtest(
    TARGET MODULE_LCAO_gint_divide_info
    LIBS parameter base device MPI::MPI_CXX
    SOURCES test_divide_info.cpp
            ../divide_info.cpp
            ../grid_redistribution.cpp
            ../grid_partition.cpp
            ../localcell_info.cpp
            ../unitcell_info.cpp
            ../biggrid_info.cpp)
  add_test(NAME MODULE_LCAO_gint_divide_info_np4
           COMMAND mpirun -np 4 "$<TARGET_FILE:MODULE_LCAO_gint_divide_info>")
endif()

if(USE_ROCM)
  add_executable(test_gint_hip test_gint_hip.cpp)
  target_link_libraries(test_gint_hip PRIVATE device_rocm hip::host
                                              roc::hipblas)
  add_test(NAME MODULE_LCAO_gint_hip COMMAND test_gint_hip)
endif()
