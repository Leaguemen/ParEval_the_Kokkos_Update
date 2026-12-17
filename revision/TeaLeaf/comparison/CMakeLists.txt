add_library(cg_candidate STATIC candidate.cpp)
target_compile_definitions(cg_candidate PRIVATE TEALEAF_CANDIDATE_FILE="${TEALEAF_CG_CANDIDATE}")
target_link_libraries(cg_candidate PUBLIC Kokkos::kokkos)

add_executable(compare_kernel compare_kernel.cpp)
target_link_libraries(compare_kernel PRIVATE cg_candidate)
