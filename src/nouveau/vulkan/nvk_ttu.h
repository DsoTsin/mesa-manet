/* SPDX-License-Identifier: MIT */
#ifndef NVK_TTU_H
#define NVK_TTU_H

#include <stdint.h>

/*
 * Request and result layout of the NVIDIA tree traversal unit (TTU), as far
 * as NVK uses it.
 *
 * NVIDIA does not publish this layout.  The values are the ones written by
 * the ray tracing runtime inside the NVIDIA driver (nv_rtcore_trace, driver
 * 616.92) and by the code that driver generates for a ray query.  The names
 * are ours: a field is named after the Vulkan ray flag that sets it or after
 * what NVK uses it for.  US patent 11189075 describes the per-node test and
 * the pass and fail modes that the ray flags configure.
 */

/*
 * Request slots: the address of a TTUST.  A slot holds four dwords.
 *
 * A dual request traverses two levels.  The primary ray flags and stack
 * belong to the top level, the secondary ones to the level below an
 * instance.
 */
#define NVK_TTU_REQ_PRIMARY_RAY_FLAGS          0
#define NVK_TTU_REQ_ORIGIN_TMIN                64
#define NVK_TTU_REQ_DIRECTION_TMAX             80
#define NVK_TTU_REQ_SECONDARY_RAY_FLAGS        128
/* The stacks read back from an earlier request, to continue it.  A slot
 * holds two stack entries.
 */
#define NVK_TTU_REQ_RESUME_PRIMARY_STACK       256
#define NVK_TTU_REQ_RESUME_SECONDARY_STACK0    384
#define NVK_TTU_REQ_RESUME_SECONDARY_STACK1    400
/* The node a new traversal starts at. */
#define NVK_TTU_REQ_INITIAL_STACK              512
/* The triangle whose vertices a fetch request returns. */
#define NVK_TTU_REQ_TRIANGLE_POINTER           640

/* Result slots: the address of a TTULD. */
#define NVK_TTU_RES_HIT                        768
#define NVK_TTU_RES_TRIANGLE_POINTER           784
#define NVK_TTU_RES_INSTANCE                   800
#define NVK_TTU_RES_VERTICES0                  832
#define NVK_TTU_RES_VERTICES1                  848
#define NVK_TTU_RES_VERTICES2                  864
#define NVK_TTU_RES_PRIMARY_STACK              896
#define NVK_TTU_RES_SECONDARY_STACK0           960
#define NVK_TTU_RES_SECONDARY_STACK1           976

/* Ray flags, dword 0. */

/* Bits 2:0, the kind of ray: one that traverses two levels, where the unit
 * enters the instances itself.
 */
#define NVK_TTU_RAY_FLAGS0_TWO_LEVEL                   0x00000007u
/* Bits 5:4 are one field.  With both bits set the unit does not cull. */
#define NVK_TTU_RAY_FLAGS0_CULL_BACK_FACING            0x00000010u
#define NVK_TTU_RAY_FLAGS0_CULL_FRONT_FACING           0x00000020u
#define NVK_TTU_RAY_FLAGS0_TERMINATE_ON_FIRST_HIT      0x00000080u
/* Bits 10:8: how many stack entries of the level the shader reads back. */
#define NVK_TTU_RAY_FLAGS0_STACK_ENTRIES(n)            ((uint32_t)(n) << 8)
/* NVIDIA sets this for a ray with both TerminateOnFirstHit and
 * SkipClosestHitShader.  On an opaque hit the unit then reports only that
 * the ray hit something.  NVK does not set it.
 */
#define NVK_TTU_RAY_FLAGS0_TERMINATE_SKIP_CLOSEST_HIT  0x00000800u
/* Bits 19:16 select the test that each node and instance goes through.
 * This one is the Vulkan cull mask test: it passes when the mask stored
 * with the node shares a bit with the mask in dword 2.
 */
#define NVK_TTU_RAY_FLAGS0_CULL_MASK_TEST              0x00030000u
/* A second copy of the cull mask. */
#define NVK_TTU_RAY_FLAGS0_CULL_MASK_SHIFT             24
#define NVK_TTU_RAY_FLAGS0_CULL_MASK                   0xff000000u

/* The bits of the primary dword 0 that NVIDIA repeats in the secondary one.
 */
#define NVK_TTU_RAY_FLAGS0_SECONDARY_KEEP \
   (NVK_TTU_RAY_FLAGS0_TWO_LEVEL | \
    NVK_TTU_RAY_FLAGS0_CULL_BACK_FACING | \
    NVK_TTU_RAY_FLAGS0_CULL_FRONT_FACING | \
    NVK_TTU_RAY_FLAGS0_TERMINATE_ON_FIRST_HIT | \
    NVK_TTU_RAY_FLAGS0_TERMINATE_SKIP_CLOSEST_HIT | \
    NVK_TTU_RAY_FLAGS0_CULL_MASK_TEST | \
    NVK_TTU_RAY_FLAGS0_CULL_MASK)

/*
 * Ray flags, dword 1: 2-bit modes.  Each kind of hit or node has a mode for
 * when the test of dword 0 passed (the lower field) and one for when it
 * failed (the upper field).  Mode 0 is the normal processing and mode 1
 * culls.
 */
/* Bits 1:0, opaque triangle hit; mode 2 reports it as non-opaque. */
#define NVK_TTU_RAY_FLAGS1_CULL_OPAQUE                 0x00000001u
#define NVK_TTU_RAY_FLAGS1_OPAQUE_AS_NON_OPAQUE        0x00000002u
/* Bits 3:2, the same for an opaque triangle that failed the test.  NVIDIA's
 * TraceRay runtime sets this value and the code it generates for a ray query
 * does not.  NVK leaves it clear.
 */
#define NVK_TTU_RAY_FLAGS1_FAILED_OPAQUE_AS_NON_OPAQUE 0x00000008u
/* Bits 5:4, non-opaque triangle hit; mode 2 reports it as opaque. */
#define NVK_TTU_RAY_FLAGS1_CULL_NON_OPAQUE             0x00000010u
#define NVK_TTU_RAY_FLAGS1_NON_OPAQUE_AS_OPAQUE        0x00000020u
/* Bits 11:10: cull a child node that failed the test. */
#define NVK_TTU_RAY_FLAGS1_CULL_FAILED_NODE            0x00000400u
/* Bits 15:12: cull triangles, whether the test passed or failed. */
#define NVK_TTU_RAY_FLAGS1_SKIP_TRIANGLES              0x00005000u
/* Bits 19:16: the same for AABBs. */
#define NVK_TTU_RAY_FLAGS1_SKIP_AABBS                  0x00050000u
/* Bits 23:22: cull an instance that failed the test. */
#define NVK_TTU_RAY_FLAGS1_CULL_FAILED_INSTANCE        0x00400000u
/* Bits 27:24, opacity micromap, the same on pass and on fail: mode 0 reports
 * the two unknown states as non-opaque, mode 1 forces two states and mode 2
 * ignores the micromap.
 */
#define NVK_TTU_RAY_FLAGS1_OMM_FORCE_2_STATE           0x05000000u
#define NVK_TTU_RAY_FLAGS1_OMM_DISABLED                0x0a000000u
/* Bits 31:28: a pair of modes that NVIDIA's runtime sets to cull for every
 * ray.  What they apply to on this hardware is not confirmed.
 */
#define NVK_TTU_RAY_FLAGS1_FIXED                       0x50000000u

/* Ray flags, dword 2: the two 16-bit operands of the test.  The lower one
 * stays zero and the upper one is the cull mask.  Dword 3 is zero.
 */
#define NVK_TTU_RAY_FLAGS2_CULL_MASK_SHIFT             16

#endif
