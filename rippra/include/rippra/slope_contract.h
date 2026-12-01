#ifndef RIPPRA_SLOPE_CONTRACT_H
#define RIPPRA_SLOPE_CONTRACT_H
/* Single source of truth, also read by ml/slope_contract.py. */
#define SLOPE_HISTORY 10
#define SLOPE_ROWS (SLOPE_HISTORY + 1)
#define SLOPE_LAYOUT "dx*m,dy*m,mask_x,mask_y"
#define SLOPE_CONTRACT_VERSION "1"
#endif
