#include "nvk_nir_ser_queue.h"
#include "nvk_ser.h"
#include "nir_builder.h"

static nir_def *
ser_load(nir_builder *b, nir_def *address, unsigned offset, unsigned bits)
{
   return nir_load_global(b, 1, bits, nir_iadd_imm(b, address, offset),
      .align_mul = bits / 8, .access = ACCESS_COHERENT);
}

static void
ser_fence(nir_builder *b)
{
   nir_barrier(b, SCOPE_NONE, SCOPE_DEVICE, NIR_MEMORY_ACQ_REL,
      nir_var_mem_global);
}

static void
ser_exit(nir_builder *b, nir_def *queue, nir_def *owner, nir_def *suspended,
         void *data)
{
   (void)data;
   nir_push_if(b, nir_inot(b, suspended));
   nir_def *packets = ser_load(b, queue, offsetof(struct nvk_ser_queue, packets), 64);
   nir_def *packet = nir_iadd(b, packets,
      nir_imul_imm(b, nir_u2u64(b, owner), sizeof(struct nvk_ser_packet)));
   nir_store_global(b, nir_imm_int(b, NVK_SER_INVALID_OWNER), packet,
      .align_mul = 4, .access = ACCESS_COHERENT);
   nir_pop_if(b, NULL);

   nir_def *active = nir_bit_count(b, nir_ballot(b, 1, 32, nir_imm_true(b)));
   nir_def *waiting = nir_bit_count(b, nir_ballot(b, 1, 32, suspended));
   nir_barrier(b, SCOPE_SUBGROUP, SCOPE_DEVICE, NIR_MEMORY_ACQ_REL,
               nir_var_mem_global);
   nir_push_if(b, nir_elect(b, 1));
   nir_def *counters = ser_load(b, queue, offsetof(struct nvk_ser_queue, counters), 64);
   nir_def *delta = nir_isub(b, nir_pack_64_2x32_split(b, nir_imm_int(b, 0), waiting),
                              nir_u2u64(b, active));
   nir_def *prior = nir_global_atomic(b, 64, nir_iadd_imm(b, counters,
      offsetof(struct nvk_ser_counters, epoch_counts)), delta,
      .atomic_op = nir_atomic_op_iadd, .access = ACCESS_COHERENT);
   nir_push_if(b, nir_ieq(b, nir_unpack_64_2x32_split_x(b, prior), active));
   nir_def *alive = nir_iadd(b, nir_unpack_64_2x32_split_y(b, prior), waiting);
   nir_def *sort = ser_load(b, queue,
      offsetof(struct nvk_ser_queue, native.sort_qmd), 32);
   nir_def *tail = ser_load(b, queue,
      offsetof(struct nvk_ser_queue, native.tail_qmd), 32);
   nir_def *qmd = nir_bcsel(b, nir_ieq_imm(b, alive, 0), tail, sort);
   nir_def *sked = ser_load(b, queue,
      offsetof(struct nvk_ser_queue, native.reflected_sked), 64);
   nir_def *flags = ser_load(b, queue, offsetof(struct nvk_ser_queue, flags), 32);
   qmd = nir_bcsel(b, nir_ine_imm(b,
      nir_iand_imm(b, flags, NVK_SER_DEBUG_PCAS_TAIL), 0), tail, qmd);
   nir_push_if(b, nir_iand(b, nir_ine_imm(b,
      nir_iand_imm(b, flags, NVK_SER_DEBUG_STOP_BEFORE_PCAS), 0),
      nir_ine_imm(b, alive, 0)));
   nir_store_global(b, nir_imm_int(b, 1), nir_iadd_imm(b, counters,
      offsetof(struct nvk_ser_counters, completed)), .align_mul = 4,
      .access = ACCESS_COHERENT);
   nir_push_else(b, NULL);
   nir_def *doorbell = nir_pack_64_2x32_split(b, qmd, nir_imm_int(b, 3));
   ser_fence(b);
   nir_global_atomic(b, 64, sked, doorbell,
      .atomic_op = nir_atomic_op_iadd, .access = ACCESS_COHERENT);
   nir_pop_if(b, NULL);
   nir_pop_if(b, NULL);
   nir_pop_if(b, NULL);
}

const struct nvk_nir_rt_ser_options nvk_nir_ser_queue_options = {
   .emit_exit = ser_exit,
};
