// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#ifndef DWCONV2D_NC_ASM_RVV
#define DWCONV2D_NC_ASM_RVV
#define DWCONV3X3S1_F16_PRELOAD                               \
    "vle16.v                v15, (a1)                   \n\t" \
    "add                    a1, a1, %[ls1]              \n\t" \
    "vle16.v                v16, (a2)                   \n\t" \
    "add                    a2, a2, %[ls1]              \n\t" \
    "vle16.v                v17, (a3)                   \n\t" \
    "add                    a3, a3, %[ls1]              \n\t" \
                                                              \
    "vle16.v                v18, (a1)                   \n\t" \
    "add                    a1, a1, %[ls1]              \n\t" \
    "vle16.v                v19, (a2)                   \n\t" \
    "add                    a2, a2, %[ls1]              \n\t" \
    "vle16.v                v20, (a3)                   \n\t" \
    "add                    a3, a3, %[ls1]              \n\t" \
                                                              \
    "vle16.v                v21, (a1)                   \n\t" \
    "add                    a1, a1, %[ls1]              \n\t" \
    "vle16.v                v22, (a2)                   \n\t" \
    "add                    a2, a2, %[ls1]              \n\t" \
    "vle16.v                v23, (a3)                   \n\t" \
    "add                    a3, a3, %[ls1]              \n\t"

#define DWCONV3X3S1_F16_M5_MF2                                \
    "vfwmul.vv              v27, v0, v9                 \n\t" \
    "vfwmul.vv              v28, v0, v12                \n\t" \
    "vfwmul.vv              v29, v0, v15                \n\t" \
    "vfwmul.vv              v30, v0, v18                \n\t" \
    "vfwmul.vv              v31, v0, v21                \n\t" \
                                                              \
    "vle16.v                v9, (a1)                    \n\t" \
    "add                    a1, a1, %[ls1]              \n\t" \
                                                              \
    "vfwmacc.vv             v27, v1, v10                \n\t" \
    "vfwmacc.vv             v28, v1, v13                \n\t" \
    "vfwmacc.vv             v29, v1, v16                \n\t" \
    "vfwmacc.vv             v30, v1, v19                \n\t" \
    "vfwmacc.vv             v31, v1, v22                \n\t" \
    "vle16.v                v10, (a2)                   \n\t" \
    "add                    a2, a2, %[ls1]              \n\t" \
                                                              \
    "vfwmacc.vv             v27, v2, v11                \n\t" \
    "vfwmacc.vv             v28, v2, v14                \n\t" \
    "vfwmacc.vv             v29, v2, v17                \n\t" \
    "vfwmacc.vv             v30, v2, v20                \n\t" \
    "vfwmacc.vv             v31, v2, v23                \n\t" \
                                                              \
    "vle16.v                v11, (a3)                   \n\t" \
    "add                    a3, a3, %[ls1]              \n\t" \
                                                              \
    "vfwmacc.vv             v27, v3, v12                \n\t" \
    "vfwmacc.vv             v28, v3, v15                \n\t" \
    "vfwmacc.vv             v29, v3, v18                \n\t" \
    "vfwmacc.vv             v30, v3, v21                \n\t" \
    "vfwmacc.vv             v31, v3, v9                 \n\t" \
                                                              \
    "vle16.v                v12, (a1)                   \n\t" \
    "add                    a1, a1, %[ls1]              \n\t" \
                                                              \
    "vfwmacc.vv             v27, v4, v13                \n\t" \
    "vfwmacc.vv             v28, v4, v16                \n\t" \
    "vfwmacc.vv             v29, v4, v19                \n\t" \
    "vfwmacc.vv             v30, v4, v22                \n\t" \
    "vfwmacc.vv             v31, v4, v10                \n\t" \
                                                              \
    "vle16.v                v13, (a2)                   \n\t" \
    "add                    a2, a2, %[ls1]              \n\t" \
                                                              \
    "vfwmacc.vv             v27, v5, v14                \n\t" \
    "vfwmacc.vv             v28, v5, v17                \n\t" \
    "vfwmacc.vv             v29, v5, v20                \n\t" \
    "vfwmacc.vv             v30, v5, v23                \n\t" \
    "vfwmacc.vv             v31, v5, v11                \n\t" \
    "vle16.v                v14, (a3)                   \n\t" \
    "add                    a3, a3, %[ls1]              \n\t" \
                                                              \
    "vfwmacc.vv             v27, v6, v15                \n\t" \
    "vfwmacc.vv             v28, v6, v18                \n\t" \
    "vfwmacc.vv             v29, v6, v21                \n\t" \
    "vfwmacc.vv             v30, v6, v9                 \n\t" \
    "vfwmacc.vv             v31, v6, v12                \n\t" \
                                                              \
    "vfwmacc.vv             v27, v7, v16                \n\t" \
    "vfwmacc.vv             v28, v7, v19                \n\t" \
    "vfwmacc.vv             v29, v7, v22                \n\t" \
    "vfwmacc.vv             v30, v7, v10                \n\t" \
    "vfwmacc.vv             v31, v7, v13                \n\t" \
                                                              \
    "vfwmacc.vv             v27, v8, v17                \n\t" \
    "vfwmacc.vv             v28, v8, v20                \n\t" \
    "vfwmacc.vv             v29, v8, v23                \n\t" \
    "vfwmacc.vv             v30, v8, v11                \n\t" \
    "vfwmacc.vv             v31, v8, v14                \n\t"

#define DWCONV3X3_F16_VFNCVT_M5                               \
    "vfncvt.f.f.w           v27, v27                    \n\t" \
    "vfncvt.f.f.w           v28, v28                    \n\t" \
    "vfncvt.f.f.w           v29, v29                    \n\t" \
    "vfncvt.f.f.w           v30, v30                    \n\t" \
    "vfncvt.f.f.w           v31, v31                    \n\t"

#define DWCONV3X3_F16_ADD_BIAS_M5                             \
    "vsetvli                x0, %[c], e32, m1           \n\t" \
    "vfadd.vv               v27, v27, v26               \n\t" \
    "vfadd.vv               v28, v28, v26               \n\t" \
    "vfadd.vv               v29, v29, v26               \n\t" \
    "vfadd.vv               v30, v30, v26               \n\t" \
    "vfadd.vv               v31, v31, v26               \n\t" \
    "vfmin.vf               v27, v27, %[max_f]          \n\t" \
    "vfmin.vf               v28, v28, %[max_f]          \n\t" \
    "vfmin.vf               v29, v29, %[max_f]          \n\t" \
    "vfmin.vf               v30, v30, %[max_f]          \n\t" \
    "vfmin.vf               v31, v31, %[max_f]          \n\t" \
    "vfmax.vf               v27, v27, %[min_f]          \n\t" \
    "vfmax.vf               v28, v28, %[min_f]          \n\t" \
    "vfmax.vf               v29, v29, %[min_f]          \n\t" \
    "vfmax.vf               v30, v30, %[min_f]          \n\t" \
    "vfmax.vf               v31, v31, %[min_f]          \n\t" \
    "vsetvli                x0, %[c], e16, mf2          \n\t"

#define DWCONV3X3_F16_STORE_H1W5                              \
    "vsse16.v               v27, (a0), %[rto]           \n\t" \
    "add                    a0, a0, %[os1]              \n\t" \
    "vsse16.v               v28, (a0), %[rto]           \n\t" \
    "add                    a0, a0, %[os1]              \n\t" \
    "vsse16.v               v29, (a0), %[rto]           \n\t" \
    "add                    a0, a0, %[os1]              \n\t" \
    "vsse16.v               v30, (a0), %[rto]           \n\t" \
    "add                    a0, a0, %[os1]              \n\t" \
    "vsse16.v               v31, (a0), %[rto]           \n\t" \
    "add                    a0, a0, %[os1]              \n\t"

#endif
