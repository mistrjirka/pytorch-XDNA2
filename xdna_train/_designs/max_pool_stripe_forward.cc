// The row compute loop is latency-sensitive; compile only forward at -O2.
#define MAX_POOL_STRIPE_FORWARD_ONLY
#include "max_pool_stripe_kernel_impl.h"
