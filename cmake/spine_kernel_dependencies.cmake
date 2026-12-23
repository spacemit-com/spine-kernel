# SPDX-License-Identifier: MIT

set(SPINE_KERNEL_DEPS_SOURCE
    "AUTO"
    CACHE STRING "Dependency download source")
set_property(CACHE SPINE_KERNEL_DEPS_SOURCE PROPERTY STRINGS AUTO NEXUS
                                                     UPSTREAM)

# Keep URL selection private to this directory's FetchContent declarations.
function(spine_kernel_load_dependencies)
  string(TOUPPER "${SPINE_KERNEL_DEPS_SOURCE}" source)
  if(NOT source MATCHES "^(AUTO|NEXUS|UPSTREAM)$")
    message(
      FATAL_ERROR
        "Invalid SPINE_KERNEL_DEPS_SOURCE='${SPINE_KERNEL_DEPS_SOURCE}'. "
        "Expected AUTO, NEXUS or UPSTREAM.")
  endif()

  file(STRINGS "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/deps.txt" entries)
  foreach(entry IN LISTS entries)
    if(entry STREQUAL "" OR entry MATCHES "^#")
      continue()
    endif()

    list(LENGTH entry columns)
    if(NOT columns EQUAL 3)
      message(FATAL_ERROR "Malformed entry in cmake/deps.txt: ${entry}")
    endif()
    list(GET entry 0 name)
    list(GET entry 1 mirrors)
    list(GET entry 2 sha256)
    # AUTO keeps the file order. A local archive works in every mode.
    string(REPLACE "|" ";" mirrors "${mirrors}")
    set(urls)
    foreach(mirror IN LISTS mirrors)
      if(mirror MATCHES "^https?://nexus[.]bianbu[.]xyz(/|$)")
        if(source STREQUAL "UPSTREAM")
          continue()
        endif()
      elseif(mirror MATCHES "^https?://")
        if(source STREQUAL "NEXUS")
          continue()
        endif()
      endif()
      list(APPEND urls "${mirror}")
    endforeach()
    if(NOT urls)
      message(FATAL_ERROR "No ${source} source for '${name}' in cmake/deps.txt")
    endif()

    set(SPINE_KERNEL_DEP_${name}
        URL ${urls} URL_HASH SHA256=${sha256} INACTIVITY_TIMEOUT 20
        PARENT_SCOPE)
  endforeach()
endfunction()
spine_kernel_load_dependencies()
