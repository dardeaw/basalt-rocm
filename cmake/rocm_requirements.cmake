# cmake/rocm_requirements.cmake - the BASALT_ROCM counterpart of requirements.cmake, checked before project().
# basalt_check_rocm_build_tools() verifies the generator/build tool and the AMD HIP toolchain (hipcc/amdclang++,
# hipify-perl). The CUDA/nvcc checks in requirements.cmake are skipped when BASALT_ROCM=ON.

function(basalt_check_rocm_build_tools)
  # The generator and its build tool: the same rules as the CUDA path (the shared _basalt_requirement_failed comes
  # from requirements.cmake, which is always included first).
  if(CMAKE_GENERATOR MATCHES "^Visual Studio ([0-9]+)")
    if(CMAKE_MATCH_1 LESS 17)
      _basalt_requirement_failed("${CMAKE_GENERATOR} is too old: basalt-ROCm builds with Visual Studio 2022 or newer")
    endif()
  elseif(CMAKE_GENERATOR MATCHES "^Ninja")
    if(NOT CMAKE_MAKE_PROGRAM)
      find_program(BASALT_NINJA NAMES ninja ninja-build)
      if(NOT BASALT_NINJA)
        _basalt_requirement_failed("the ${CMAKE_GENERATOR} generator needs ninja, which is not on PATH")
      endif()
    endif()
  elseif(NOT CMAKE_GENERATOR STREQUAL "Unix Makefiles")
    _basalt_requirement_failed("the ${CMAKE_GENERATOR} generator is not supported: use Ninja (-G Ninja)")
  endif()

  # The HIP compiler: hipcc (the AMD GPU compiler driver) is the default; amdclang++ is accepted.
  if(NOT CMAKE_HIP_COMPILER)
    find_program(BASALT_HIPCC NAMES hipcc amdclang++ PATHS /opt/rocm/bin ENV ROCM_PATH)
    if(BASALT_HIPCC)
      set(CMAKE_HIP_COMPILER "${BASALT_HIPCC}" CACHE FILEPATH "The HIP compiler")
    endif()
  endif()
  if(NOT CMAKE_HIP_COMPILER)
    _basalt_requirement_failed("no HIP compiler: install ROCm (/opt/rocm) and put hipcc on PATH, or pass "
                               "-DCMAKE_HIP_COMPILER=/opt/rocm/bin/hipcc")
  endif()
  find_program(BASALT_HIPCC "${CMAKE_HIP_COMPILER}" NAMES hipcc amdclang++ PATHS /opt/rocm/bin)
  if(NOT BASALT_HIPCC)
    find_program(BASALT_HIPCC "${CMAKE_HIP_COMPILER}" NO_CACHE)
  endif()
  execute_process(COMMAND "${CMAKE_HIP_COMPILER}" --version OUTPUT_VARIABLE _out ERROR_VARIABLE _out RESULT_VARIABLE _rc)
  if(NOT _rc EQUAL 0)
    _basalt_requirement_failed("${CMAKE_HIP_COMPILER} does not run (`--version` failed): reinstall ROCm")
  endif()
  message(STATUS "basalt-ROCm: HIP compiler ${CMAKE_HIP_COMPILER}")

  # hipify-perl converts the CUDA sources to HIP; it ships with ROCm.
  find_program(BASALT_HIFIPLY_PERL NAMES hipify-perl PATHS /opt/rocm/bin)
  if(NOT BASALT_HIFIPLY_PERL)
    find_program(BASALT_HIFIPLY_PERL hipify-perl)
  endif()
  if(NOT BASALT_HIFIPLY_PERL)
    _basalt_requirement_failed("hipify-perl is not on PATH or in /opt/rocm/bin: it converts the CUDA sources to HIP "
                               "(ships with ROCm)")
  endif()
  set(BASALT_HIFIPLY_PERL "${BASALT_HIFIPLY_PERL}" CACHE FILEPATH "hipify-perl")
  message(STATUS "basalt-ROCm: hipify-perl ${BASALT_HIFIPLY_PERL}")
endfunction()
