/*
 * Copyright 2026 Google LLC
 * Modifications Copyright 2026 CoreIntuition
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "runtime/driver/registration/driver_module.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#include "iree/base/api.h"
#include "iree/base/tooling/flags.h"
#include "metrics/runtime/stats_flags.h"
#include "runtime/driver/coreintnpu_driver.h"
#include "runtime/sim/simulator_backend.h"

#if !defined(COREINTNPU_STATIC_FPGA)
#include "iree/base/internal/dynamic_library.h"
#endif  // !defined(COREINTNPU_STATIC_FPGA)

IREE_FLAG(string, simulator, "mpact",
          "Execution backend to run CoreIntNPU dispatches on (mpact, spike, "
          "verilator, fpga, hw). Overridden by COREINTNPU_SIMULATOR unless set "
          "to another backend.");

IREE_FLAG(string, coreintnpu_staging_region, "ddr",
          "External backing memory region for CoreIntNPU dispatch bindings "
          "(ddr, sram).");

// Returns |flag|, or the environment variable |env_name| if it is set and
// |flag| has its default value |default_value|. The --coreintnpu_stats_* flags
// follow the same rule (metrics/runtime/stats_flags.c).
static const char* iree_hal_coreintnpu_flag_or_env(const char* flag,
                                                 const char* default_value,
                                                 const char* env_name) {
  const char* value = getenv(env_name);
  return value && *value && strcmp(flag, default_value) == 0 ? value : flag;
}

// Parses --coreintnpu_staging_region ("ddr" or "sram").
static iree_status_t iree_hal_coreintnpu_parse_staging_region(
    iree_string_view_t value, iree_hal_coreintnpu_staging_region_t* out_region) {
  if (iree_string_view_equal(value, IREE_SV("ddr"))) {
    *out_region = IREE_HAL_COREINTNPU_STAGING_REGION_DDR;
    return iree_ok_status();
  }
  if (iree_string_view_equal(value, IREE_SV("sram"))) {
    *out_region = IREE_HAL_COREINTNPU_STAGING_REGION_SRAM;
    return iree_ok_status();
  }
  return iree_make_status(
      IREE_STATUS_INVALID_ARGUMENT,
      "unknown CoreIntNPU staging region '%.*s' (expected 'ddr' or 'sram')",
      (int)value.size, value.data);
}

// Declarative catalog entry for a CoreIntNPU execution backend.
typedef struct iree_hal_coreintnpu_simulator_spec_t {
  iree_string_view_t name;
  // MPACT and FPGA reuse one simulator across dispatches; Spike and Verilator
  // create a fresh instance per dispatch.
  bool reuse_sim;
  // Whether this backend backs the 4 MiB on-chip System SRAM staging window.
  bool supports_sram;
  coreintnpu_simulator_create_fn_t static_factory;
#if !defined(COREINTNPU_STATIC_FPGA)
  const char* library_name;
  const char* symbol_name;
#endif  // !defined(COREINTNPU_STATIC_FPGA)
} iree_hal_coreintnpu_simulator_spec_t;

#if !defined(COREINTNPU_STATIC_FPGA)
// Loads the simulator library described by |spec| and sets |out_exec_backend|
// using |staging_region|.
static iree_status_t iree_hal_coreintnpu_simulator_load_dylib(
    const iree_hal_coreintnpu_simulator_spec_t* spec,
    iree_hal_coreintnpu_staging_region_t staging_region,
    iree_hal_coreintnpu_exec_backend_t* out_exec_backend) {
  // Kept loaded on success: the code must outlive the driver.
  iree_dynamic_library_t* library = NULL;
  IREE_RETURN_IF_ERROR(iree_dynamic_library_load_from_file(
                           spec->library_name, IREE_DYNAMIC_LIBRARY_FLAG_NONE,
                           iree_allocator_system(), &library),
                       "loading %s; ensure it is in LD_LIBRARY_PATH",
                       spec->library_name);

  coreintnpu_simulator_create_fn_t factory = NULL;
  iree_status_t status = iree_dynamic_library_lookup_symbol(
      library, spec->symbol_name, (void**)&factory);
  if (!iree_status_is_ok(status)) {
    iree_dynamic_library_release(library);
    return status;
  }
  *out_exec_backend = iree_hal_coreintnpu_simulator_backend_make(
      factory, spec->name, spec->reuse_sim, staging_region);
  return iree_ok_status();
}
#endif  // !defined(COREINTNPU_STATIC_FPGA)

// Sets |out_exec_backend| to the execution backend |name| with
// |staging_region|. MPACT is always linked in; when COREINTNPU_STATIC_FPGA is
// defined, the FPGA backend is also linked in and shared-library simulators
// (Spike, Verilator) are unavailable.
static iree_status_t iree_hal_coreintnpu_simulator_load(
    iree_string_view_t name, iree_hal_coreintnpu_staging_region_t staging_region,
    iree_hal_coreintnpu_exec_backend_t* out_exec_backend) {
  static const iree_hal_coreintnpu_simulator_spec_t kSimulators[] = {
      {
          .name = IREE_SVL("mpact"),
          .reuse_sim = true,
          .supports_sram = true,
          .static_factory = coreintnpu_simulator_mpact_create,
      },
      {
          .name = IREE_SVL("fpga"),
          .reuse_sim = true,
          .supports_sram = true,
#if defined(COREINTNPU_STATIC_FPGA)
          .static_factory = coreintnpu_simulator_fpga_create,
#else
          .library_name = "libcoreintnpu_simulator_fpga.so",
          .symbol_name = "coreintnpu_simulator_fpga_create",
#endif  // defined(COREINTNPU_STATIC_FPGA)
      },
      {
          .name = IREE_SVL("spike"),
          .reuse_sim = false,
          .supports_sram = false,
#if !defined(COREINTNPU_STATIC_FPGA)
          .library_name = "libcoreintnpu_simulator_spike.so",
          .symbol_name = "coreintnpu_simulator_spike_create",
#endif  // !defined(COREINTNPU_STATIC_FPGA)
      },
      {
          .name = IREE_SVL("verilator"),
          .reuse_sim = false,
          .supports_sram = false,
#if !defined(COREINTNPU_STATIC_FPGA)
          .library_name = "libcoreintnpu_simulator_vme.so",
          .symbol_name = "coreintnpu_simulator_verilator_create",
#endif  // !defined(COREINTNPU_STATIC_FPGA)
      },
  };

  const iree_string_view_t canonical_name =
      iree_string_view_equal(name, IREE_SV("hw")) ? IREE_SV("fpga") : name;

  const iree_hal_coreintnpu_simulator_spec_t* spec = NULL;
  for (size_t i = 0; i < IREE_ARRAYSIZE(kSimulators); ++i) {
    if (iree_string_view_equal(canonical_name, kSimulators[i].name)) {
      spec = &kSimulators[i];
      break;
    }
  }
  if (!spec) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "unknown simulator '%.*s' (expected 'mpact', 'spike', 'verilator', "
        "'fpga', or 'hw')",
        (int)name.size, name.data);
  }

#if defined(COREINTNPU_STATIC_FPGA)
  if (!spec->static_factory) {
    return iree_make_status(
        IREE_STATUS_UNAVAILABLE,
        "simulator '%.*s' is not available in the static FPGA build (only "
        "'mpact', 'fpga', and 'hw' are linked in)",
        (int)name.size, name.data);
  }
#endif  // defined(COREINTNPU_STATIC_FPGA)

  // Validate backend staging support before any dlopen so unsupported pairs
  // fail closed without requiring LD_LIBRARY_PATH.
  if (staging_region == IREE_HAL_COREINTNPU_STAGING_REGION_SRAM &&
      !spec->supports_sram) {
    return iree_make_status(
        IREE_STATUS_UNIMPLEMENTED,
        "CoreIntNPU execution backend '%.*s' does not support 'sram' staging "
        "region",
        (int)spec->name.size, spec->name.data);
  }

#if !defined(COREINTNPU_STATIC_FPGA)
  if (!spec->static_factory) {
    return iree_hal_coreintnpu_simulator_load_dylib(spec, staging_region,
                                                  out_exec_backend);
  }
#endif  // !defined(COREINTNPU_STATIC_FPGA)
  *out_exec_backend = iree_hal_coreintnpu_simulator_backend_make(
      spec->static_factory, spec->name, spec->reuse_sim, staging_region);
  return iree_ok_status();
}

static iree_status_t iree_hal_coreintnpu_driver_factory_enumerate(
    void* self, iree_host_size_t* out_driver_info_count,
    const iree_hal_driver_info_t** out_driver_infos) {
  static const iree_hal_driver_info_t driver_infos[] = {
      {
          .driver_name = IREE_SVL("coreintnpu"),
          .full_name = IREE_SVL("CoreInt NPU (RISC-V 32)"),
      },
  };
  *out_driver_info_count = IREE_ARRAYSIZE(driver_infos);
  *out_driver_infos = driver_infos;
  return iree_ok_status();
}

// Creates the "coreintnpu" driver, configured by the flags.
static iree_status_t iree_hal_coreintnpu_driver_factory_try_create(
    void* self, iree_string_view_t driver_name, iree_allocator_t host_allocator,
    iree_hal_driver_t** out_driver) {
  if (!iree_string_view_equal(driver_name, IREE_SV("coreintnpu"))) {
    return iree_make_status(IREE_STATUS_UNAVAILABLE,
                            "no driver '%.*s' is provided by this factory",
                            (int)driver_name.size, driver_name.data);
  }

  // Loading the simulator is deferred until here: driver registration happens
  // in every process linking the HAL and must never fail.
  const char* name = iree_hal_coreintnpu_flag_or_env(FLAG_simulator, "mpact",
                                                   "COREINTNPU_SIMULATOR");
  iree_hal_coreintnpu_staging_region_t staging_region =
      IREE_HAL_COREINTNPU_STAGING_REGION_DDR;
  IREE_RETURN_IF_ERROR(iree_hal_coreintnpu_parse_staging_region(
      iree_make_cstring_view(FLAG_coreintnpu_staging_region), &staging_region));

  iree_hal_coreintnpu_exec_backend_t exec_backend;
  IREE_RETURN_IF_ERROR(iree_hal_coreintnpu_simulator_load(
      iree_make_cstring_view(name), staging_region, &exec_backend));

  iree_hal_coreintnpu_device_params_t default_params;
  iree_hal_coreintnpu_device_params_initialize(&default_params);
  IREE_RETURN_IF_ERROR(iree_hal_coreintnpu_stats_writer_from_flags(
      &default_params.dispatch_observer));

  iree_hal_allocator_t* device_allocator = NULL;
  iree_status_t status = iree_hal_allocator_create_heap(
      iree_make_cstring_view("local"), host_allocator, host_allocator,
      &device_allocator);

  if (iree_status_is_ok(status)) {
    status = iree_hal_coreintnpu_driver_create(driver_name, &default_params,
                                             &exec_backend, device_allocator,
                                             host_allocator, out_driver);
  }

  iree_hal_allocator_release(device_allocator);
  return status;
}

iree_status_t iree_hal_coreintnpu_driver_module_register(
    iree_hal_driver_registry_t* registry) {
  static const iree_hal_driver_factory_t factory = {
      .self = NULL,
      .enumerate = iree_hal_coreintnpu_driver_factory_enumerate,
      .try_create = iree_hal_coreintnpu_driver_factory_try_create,
  };
  return iree_hal_driver_registry_register_factory(registry, &factory);
}
