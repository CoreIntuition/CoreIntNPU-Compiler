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

#include "runtime/sim/simulator_api.h"

// CoreIntNPU hardware simulator:
#include "hw_sim/coreintnpu_simulator.h"

// Standard library:
#include <string>

void coreintnpu_simulator_destroy(coreintnpu_simulator_t* sim) { delete sim; }

void coreintnpu_simulator_write_mem(coreintnpu_simulator_t* sim, uint32_t addr,
                                  const void* data, size_t size) {
  sim->WriteMem(addr, size, static_cast<const char*>(data));
}

void coreintnpu_simulator_read_mem(coreintnpu_simulator_t* sim, uint32_t addr,
                                 void* data, size_t size) {
  sim->ReadMem(addr, size, static_cast<char*>(data));
}

namespace {

// Cycle budget per dispatch for backends that honor WaitForTermination's step
// limit (Verilator); large model dispatches exceed 1M RTL cycles.
constexpr int kMaxDispatchCycles = 100000000;

}  // namespace

bool coreintnpu_simulator_run(coreintnpu_simulator_t* sim, uint32_t start_pc) {
  sim->Run(start_pc);
  return sim->WaitForTermination(kMaxDispatchCycles);
}

uint64_t coreintnpu_simulator_get_cycle_count(coreintnpu_simulator_t* sim) {
  return sim->GetCycleCount();
}

bool coreintnpu_simulator_read_core_state(coreintnpu_simulator_t* sim,
                                        coreintnpu_core_state_t* out_state) {
  if (!sim || !out_state) return false;

  CoreIntNPUCoreState state{};
  if (!sim->ReadCoreState(&state)) return false;

  out_state->halted = state.halted;
  out_state->fault = state.fault;
  out_state->pc = state.pc;
  out_state->mepc = state.mepc;
  out_state->mtval = state.mtval;
  out_state->mcause = state.mcause;
  out_state->minstret = state.minstret;
  return true;
}

bool coreintnpu_simulator_set_trace_callback(
    coreintnpu_simulator_t* sim, coreintnpu_simulator_trace_fn_t callback,
    void* user_data) {
  if (!callback) {
    return sim->SetTraceCallback(nullptr, /*disasm=*/false);
  }
  return sim->SetTraceCallback(
      [callback, user_data](uint32_t pc, uint32_t instruction,
                            std::string& /*disassembly*/) {
        callback(user_data, pc, instruction);
      },
      /*disasm=*/false);
}

bool coreintnpu_simulator_set_memory_access_callback(
    coreintnpu_simulator_t* sim, coreintnpu_simulator_mem_access_fn_t callback,
    void* user_data) {
  if (!callback) {
    return sim->SetMemoryAccessCallback(nullptr);
  }
  return sim->SetMemoryAccessCallback(
      [callback, user_data](uint32_t address, uint32_t size, bool is_store) {
        callback(user_data, address, size, is_store);
      });
}
