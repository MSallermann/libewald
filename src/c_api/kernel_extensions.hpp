#pragma once

#include <libewald/c/api.h>

ew_status cpu_cartesian_kernel(double, unsigned, unsigned, ew_scalar_type, unsigned, ew_kernel**);
ew_status cpu_symmetric_kernel(double, unsigned, unsigned, ew_scalar_type, unsigned, ew_kernel**);
ew_status cpu_tesseral_kernel(double, unsigned, unsigned, ew_scalar_type, unsigned, ew_kernel**);
ew_status cpu_scalar_kernel(unsigned, double, double, ew_scalar_type, unsigned, ew_kernel**);

#ifdef LIBEWALD_C_API_CUDA
ew_status cuda_cartesian_kernel(double, unsigned, unsigned, ew_scalar_type, unsigned, ew_kernel**);
ew_status cuda_symmetric_kernel(double, unsigned, unsigned, ew_scalar_type, unsigned, ew_kernel**);
ew_status cuda_tesseral_kernel(double, unsigned, unsigned, ew_scalar_type, unsigned, ew_kernel**);
ew_status cuda_scalar_kernel(unsigned, double, double, ew_scalar_type, unsigned, ew_kernel**);
#endif
