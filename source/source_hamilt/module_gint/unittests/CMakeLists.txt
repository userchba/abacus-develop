if(USE_ROCM)
  add_executable(test_gint_hip test_gint_hip.cpp)
  target_link_libraries(test_gint_hip PRIVATE device_rocm hip::host
                                              roc::hipblas)
  add_test(NAME MODULE_LCAO_gint_hip COMMAND test_gint_hip)
endif()
