# Copyright 2026 Google LLC
# Modifications Copyright 2026 CoreIntuition
#
# Licensed under the Apache License, Version 2.0 (the "License"); you may not
# use this file except in compliance with the License. You may obtain a copy of
# the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
# WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
# License for the specific language governing permissions and limitations under
# the License.

iree_add_all_subdirs()

if(TARGET coreintnpu_runtime::driver::registration)
  iree_register_external_hal_driver(
    NAME
      coreintnpu
    DRIVER_TARGET
      coreintnpu_runtime::driver::registration
    REGISTER_FN
      iree_hal_coreintnpu_driver_module_register
  )
endif()

iree_cc_library(
  NAME
    coreintnpu
  HDRS
    "coreintnpu_command_buffer.h"
    "coreintnpu_device.h"
    "coreintnpu_driver.h"
    "coreintnpu_exec_backend.h"
    "coreintnpu_executable.h"
    "coreintnpu_executable_cache.h"
  SRCS
    "coreintnpu_command_buffer.c"
    "coreintnpu_device.c"
    "coreintnpu_driver.c"
    "coreintnpu_executable.c"
    "coreintnpu_executable_cache.c"
  DEPS
    ::dispatch_observer
    ::run_hooks
    iree::async
    iree::async::util::proactor_pool
    iree::base
    iree::base::internal::arena
    iree::hal
    iree::hal::drivers::local_sync::sync_driver
    iree::hal::local::elf::elf_module
    iree::hal::local::executable_library
    iree::hal::utils::deferred_command_buffer
    iree::hal::utils::file_transfer
    iree::hal::utils::files
    iree::hal::utils::queue_emulation
  INCLUDES
    "${CMAKE_SOURCE_DIR}"
  PUBLIC
)

# The hooks an execution backend calls while it runs a dispatch, through which
# code outside the driver (e.g. coreintnpu_metrics_runtime) observes the run.
iree_cc_library(
  NAME
    run_hooks
  HDRS
    "coreintnpu_run_hooks.h"
  INCLUDES
    "${CMAKE_SOURCE_DIR}"
  PUBLIC
)

# The interface between a device and the observer of its dispatches (e.g. the
# statistics writer in coreintnpu_metrics_runtime).
iree_cc_library(
  NAME
    dispatch_observer
  HDRS
    "coreintnpu_dispatch_observer.h"
  INCLUDES
    "${CMAKE_SOURCE_DIR}"
  DEPS
    ::run_hooks
    iree::base
  PUBLIC
)
