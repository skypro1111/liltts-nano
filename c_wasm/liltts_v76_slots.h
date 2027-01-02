#pragma once
#define NUM_WEIGHTS 249

#define W_TOK_EMB_WEIGHT 0 /* numel=10240 kind=1 */
#define W_ENC_BLOCKS_0_QKV_WEIGHT 1 /* numel=49152 kind=1 */
#define W_ENC_BLOCKS_0_ATT_O_WEIGHT 2 /* numel=16384 kind=1 */
#define W_ENC_BLOCKS_0_UP_WEIGHT 3 /* numel=32768 kind=1 */
#define W_ENC_BLOCKS_0_UP_BIAS 4 /* numel=256 kind=0 */
#define W_ENC_BLOCKS_0_DN_WEIGHT 5 /* numel=32768 kind=1 */
#define W_ENC_BLOCKS_0_CFILM_WEIGHT 6 /* numel=16384 kind=1 */
#define W_ENC_BLOCKS_1_QKV_WEIGHT 7 /* numel=49152 kind=1 */
#define W_ENC_BLOCKS_1_ATT_O_WEIGHT 8 /* numel=16384 kind=1 */
#define W_ENC_BLOCKS_1_UP_WEIGHT 9 /* numel=32768 kind=1 */
#define W_ENC_BLOCKS_1_UP_BIAS 10 /* numel=256 kind=0 */
#define W_ENC_BLOCKS_1_DN_WEIGHT 11 /* numel=32768 kind=1 */
#define W_ENC_BLOCKS_1_CFILM_WEIGHT 12 /* numel=16384 kind=1 */
#define W_ENC_BLOCKS_2_QKV_WEIGHT 13 /* numel=49152 kind=1 */
#define W_ENC_BLOCKS_2_ATT_O_WEIGHT 14 /* numel=16384 kind=1 */
#define W_ENC_BLOCKS_2_UP_WEIGHT 15 /* numel=32768 kind=1 */
#define W_ENC_BLOCKS_2_UP_BIAS 16 /* numel=256 kind=0 */
#define W_ENC_BLOCKS_2_DN_WEIGHT 17 /* numel=32768 kind=1 */
#define W_ENC_BLOCKS_2_CFILM_WEIGHT 18 /* numel=16384 kind=1 */
#define W_ENC_BLOCKS_3_QKV_WEIGHT 19 /* numel=49152 kind=1 */
#define W_ENC_BLOCKS_3_ATT_O_WEIGHT 20 /* numel=16384 kind=1 */
#define W_ENC_BLOCKS_3_UP_WEIGHT 21 /* numel=32768 kind=1 */
#define W_ENC_BLOCKS_3_UP_BIAS 22 /* numel=256 kind=0 */
#define W_ENC_BLOCKS_3_DN_WEIGHT 23 /* numel=32768 kind=1 */
#define W_ENC_BLOCKS_3_CFILM_WEIGHT 24 /* numel=16384 kind=1 */
#define W_DUR_FC1_WEIGHT 25 /* numel=8192 kind=1 */
#define W_DUR_FC1_BIAS 26 /* numel=64 kind=0 */
#define W_DUR_FILM_WEIGHT 27 /* numel=8192 kind=1 */
#define W_PFLOW_IN_PROJ_WEIGHT 28 /* numel=17152 kind=1 */
#define W_PFLOW_IN_PROJ_BIAS 29 /* numel=128 kind=0 */
#define W_PFLOW_T_PROJ_WEIGHT 30 /* numel=2048 kind=3 */
#define W_PFLOW_T_PROJ_BIAS 31 /* numel=128 kind=0 */
#define W_PFLOW_BLOCKS_0_PW1_WEIGHT 32 /* numel=16384 kind=1 */
#define W_PFLOW_BLOCKS_0_PW1_BIAS 33 /* numel=256 kind=0 */
#define W_PFLOW_BLOCKS_0_PW2_WEIGHT 34 /* numel=16384 kind=1 */
#define W_PFLOW_BLOCKS_0_CFILM_WEIGHT 35 /* numel=16384 kind=1 */
#define W_PFLOW_BLOCKS_1_PW1_WEIGHT 36 /* numel=16384 kind=1 */
#define W_PFLOW_BLOCKS_1_PW1_BIAS 37 /* numel=256 kind=0 */
#define W_PFLOW_BLOCKS_1_PW2_WEIGHT 38 /* numel=16384 kind=1 */
#define W_PFLOW_BLOCKS_1_CFILM_WEIGHT 39 /* numel=16384 kind=1 */
#define W_PFLOW_BLOCKS_2_PW1_WEIGHT 40 /* numel=16384 kind=1 */
#define W_PFLOW_BLOCKS_2_PW1_BIAS 41 /* numel=256 kind=0 */
#define W_PFLOW_BLOCKS_2_PW2_WEIGHT 42 /* numel=16384 kind=1 */
#define W_PFLOW_BLOCKS_2_CFILM_WEIGHT 43 /* numel=16384 kind=1 */
#define W_PFLOW_OUT_HEAD_WEIGHT 44 /* numel=256 kind=3 */
#define W_PFLOW_OUT_HEAD_BIAS 45 /* numel=2 kind=0 */
#define W_ACO_IN_PROJ_WEIGHT 46 /* numel=25728 kind=1 */
#define W_ACO_IN_PROJ_BIAS 47 /* numel=192 kind=0 */
#define W_ACO_BLOCKS_0_PW1_WEIGHT 48 /* numel=36864 kind=1 */
#define W_ACO_BLOCKS_0_PW1_BIAS 49 /* numel=384 kind=0 */
#define W_ACO_BLOCKS_0_PW2_WEIGHT 50 /* numel=36864 kind=1 */
#define W_ACO_BLOCKS_0_CFILM_WEIGHT 51 /* numel=24576 kind=1 */
#define W_ACO_BLOCKS_1_PW1_WEIGHT 52 /* numel=36864 kind=1 */
#define W_ACO_BLOCKS_1_PW1_BIAS 53 /* numel=384 kind=0 */
#define W_ACO_BLOCKS_1_PW2_WEIGHT 54 /* numel=36864 kind=1 */
#define W_ACO_BLOCKS_1_CFILM_WEIGHT 55 /* numel=24576 kind=1 */
#define W_ACO_BLOCKS_2_PW1_WEIGHT 56 /* numel=36864 kind=1 */
#define W_ACO_BLOCKS_2_PW1_BIAS 57 /* numel=384 kind=0 */
#define W_ACO_BLOCKS_2_PW2_WEIGHT 58 /* numel=36864 kind=1 */
#define W_ACO_BLOCKS_2_CFILM_WEIGHT 59 /* numel=24576 kind=1 */
#define W_ACO_BLOCKS_3_PW1_WEIGHT 60 /* numel=36864 kind=1 */
#define W_ACO_BLOCKS_3_PW1_BIAS 61 /* numel=384 kind=0 */
#define W_ACO_BLOCKS_3_PW2_WEIGHT 62 /* numel=36864 kind=1 */
#define W_ACO_BLOCKS_3_CFILM_WEIGHT 63 /* numel=24576 kind=1 */
#define W_ACO_BLOCKS_4_PW1_WEIGHT 64 /* numel=36864 kind=1 */
#define W_ACO_BLOCKS_4_PW1_BIAS 65 /* numel=384 kind=0 */
#define W_ACO_BLOCKS_4_PW2_WEIGHT 66 /* numel=36864 kind=1 */
#define W_ACO_BLOCKS_4_CFILM_WEIGHT 67 /* numel=24576 kind=1 */
#define W_ACO_BLOCKS_5_PW1_WEIGHT 68 /* numel=36864 kind=1 */
#define W_ACO_BLOCKS_5_PW1_BIAS 69 /* numel=384 kind=0 */
#define W_ACO_BLOCKS_5_PW2_WEIGHT 70 /* numel=36864 kind=1 */
#define W_ACO_BLOCKS_5_CFILM_WEIGHT 71 /* numel=24576 kind=1 */
#define W_ACO_OUT_HEAD_WEIGHT 72 /* numel=15360 kind=3 */
#define W_ACO_OUT_HEAD_BIAS 73 /* numel=80 kind=0 */
#define W_VOC_IN_PROJ_WEIGHT 74 /* numel=12800 kind=3 */
#define W_VOC_IN_PROJ_BIAS 75 /* numel=160 kind=0 */
#define W_VOC_PRE_BLOCKS_0_PW1_WEIGHT 76 /* numel=25600 kind=1 */
#define W_VOC_PRE_BLOCKS_0_PW1_BIAS 77 /* numel=320 kind=0 */
#define W_VOC_PRE_BLOCKS_0_PW2_WEIGHT 78 /* numel=25600 kind=1 */
#define W_VOC_PRE_BLOCKS_1_PW1_WEIGHT 79 /* numel=25600 kind=1 */
#define W_VOC_PRE_BLOCKS_1_PW1_BIAS 80 /* numel=320 kind=0 */
#define W_VOC_PRE_BLOCKS_1_PW2_WEIGHT 81 /* numel=25600 kind=1 */
#define W_VOC_UP_CONVS_0_WEIGHT 82 /* numel=184320 kind=1 */
#define W_VOC_UP_CONVS_0_BIAS 83 /* numel=128 kind=0 */
#define W_VOC_UP_CONVS_1_WEIGHT 84 /* numel=73728 kind=1 */
#define W_VOC_UP_CONVS_1_BIAS 85 /* numel=64 kind=0 */
#define W_VOC_UP_CONVS_2_WEIGHT 86 /* numel=27648 kind=1 */
#define W_VOC_UP_CONVS_2_BIAS 87 /* numel=48 kind=0 */
#define W_VOC_UP_CONVS_3_WEIGHT 88 /* numel=10368 kind=1 */
#define W_VOC_UP_CONVS_3_BIAS 89 /* numel=24 kind=0 */
#define W_VOC_RES_BLOCKS_0_0_PWS_0_WEIGHT 90 /* numel=16384 kind=1 */
#define W_VOC_RES_BLOCKS_0_0_PWS_0_BIAS 91 /* numel=128 kind=0 */
#define W_VOC_RES_BLOCKS_0_0_PWS_1_WEIGHT 92 /* numel=16384 kind=1 */
#define W_VOC_RES_BLOCKS_0_0_PWS_1_BIAS 93 /* numel=128 kind=0 */
#define W_VOC_RES_BLOCKS_0_1_PWS_0_WEIGHT 94 /* numel=16384 kind=1 */
#define W_VOC_RES_BLOCKS_0_1_PWS_0_BIAS 95 /* numel=128 kind=0 */
#define W_VOC_RES_BLOCKS_0_1_PWS_1_WEIGHT 96 /* numel=16384 kind=1 */
#define W_VOC_RES_BLOCKS_0_1_PWS_1_BIAS 97 /* numel=128 kind=0 */
#define W_VOC_RES_BLOCKS_1_0_PWS_0_WEIGHT 98 /* numel=4096 kind=1 */
#define W_VOC_RES_BLOCKS_1_0_PWS_0_BIAS 99 /* numel=64 kind=0 */
#define W_VOC_RES_BLOCKS_1_0_PWS_1_WEIGHT 100 /* numel=4096 kind=1 */
#define W_VOC_RES_BLOCKS_1_0_PWS_1_BIAS 101 /* numel=64 kind=0 */
#define W_VOC_RES_BLOCKS_1_1_PWS_0_WEIGHT 102 /* numel=4096 kind=1 */
#define W_VOC_RES_BLOCKS_1_1_PWS_0_BIAS 103 /* numel=64 kind=0 */
#define W_VOC_RES_BLOCKS_1_1_PWS_1_WEIGHT 104 /* numel=4096 kind=1 */
#define W_VOC_RES_BLOCKS_1_1_PWS_1_BIAS 105 /* numel=64 kind=0 */
#define W_VOC_RES_BLOCKS_2_0_PWS_0_WEIGHT 106 /* numel=2304 kind=1 */
#define W_VOC_RES_BLOCKS_2_0_PWS_0_BIAS 107 /* numel=48 kind=0 */
#define W_VOC_RES_BLOCKS_2_0_PWS_1_WEIGHT 108 /* numel=2304 kind=1 */
#define W_VOC_RES_BLOCKS_2_0_PWS_1_BIAS 109 /* numel=48 kind=0 */
#define W_VOC_RES_BLOCKS_2_1_PWS_0_WEIGHT 110 /* numel=2304 kind=1 */
#define W_VOC_RES_BLOCKS_2_1_PWS_0_BIAS 111 /* numel=48 kind=0 */
#define W_VOC_RES_BLOCKS_2_1_PWS_1_WEIGHT 112 /* numel=2304 kind=1 */
#define W_VOC_RES_BLOCKS_2_1_PWS_1_BIAS 113 /* numel=48 kind=0 */
#define W_VOC_RES_BLOCKS_3_0_PWS_0_WEIGHT 114 /* numel=576 kind=1 */
#define W_VOC_RES_BLOCKS_3_0_PWS_0_BIAS 115 /* numel=24 kind=0 */
#define W_VOC_RES_BLOCKS_3_0_PWS_1_WEIGHT 116 /* numel=576 kind=1 */
#define W_VOC_RES_BLOCKS_3_0_PWS_1_BIAS 117 /* numel=24 kind=0 */
#define W_VOC_RES_BLOCKS_3_1_PWS_0_WEIGHT 118 /* numel=576 kind=1 */
#define W_VOC_RES_BLOCKS_3_1_PWS_0_BIAS 119 /* numel=24 kind=0 */
#define W_VOC_RES_BLOCKS_3_1_PWS_1_WEIGHT 120 /* numel=576 kind=1 */
#define W_VOC_RES_BLOCKS_3_1_PWS_1_BIAS 121 /* numel=24 kind=0 */
#define W_VOC_MID_SHAPER_ENV_HEAD_WEIGHT 122 /* numel=7680 kind=3 */
#define W_VOC_MID_SHAPER_ENV_HEAD_BIAS 123 /* numel=48 kind=0 */
#define W_VOC_HIGH_SHAPER_ENV_HEAD_WEIGHT 124 /* numel=5120 kind=3 */
#define W_VOC_HIGH_SHAPER_ENV_HEAD_BIAS 125 /* numel=32 kind=0 */
#define W_EMO_PROJ_WEIGHT 126 /* numel=768 kind=3 */
#define W_Q_EMB_WEIGHT 127 /* numel=128 kind=0 */
#define W_E_EMB_WEIGHT 128 /* numel=128 kind=0 */
#define W_STRESS_EMB_WEIGHT 129 /* numel=256 kind=0 */
#define W_WPOS_PROJ_WEIGHT 130 /* numel=256 kind=0 */
#define W_ENC_BLOCKS_0_ATT_G 131 /* numel=128 kind=0 */
#define W_ENC_BLOCKS_0_FFN_G 132 /* numel=128 kind=0 */
#define W_ENC_BLOCKS_0_DW_WEIGHT 133 /* numel=640 kind=3 */
#define W_ENC_BLOCKS_0_DW_BIAS 134 /* numel=128 kind=0 */
#define W_ENC_BLOCKS_1_ATT_G 135 /* numel=128 kind=0 */
#define W_ENC_BLOCKS_1_FFN_G 136 /* numel=128 kind=0 */
#define W_ENC_BLOCKS_1_DW_WEIGHT 137 /* numel=640 kind=3 */
#define W_ENC_BLOCKS_1_DW_BIAS 138 /* numel=128 kind=0 */
#define W_ENC_BLOCKS_2_ATT_G 139 /* numel=128 kind=0 */
#define W_ENC_BLOCKS_2_FFN_G 140 /* numel=128 kind=0 */
#define W_ENC_BLOCKS_2_DW_WEIGHT 141 /* numel=640 kind=3 */
#define W_ENC_BLOCKS_2_DW_BIAS 142 /* numel=128 kind=0 */
#define W_ENC_BLOCKS_3_ATT_G 143 /* numel=128 kind=0 */
#define W_ENC_BLOCKS_3_FFN_G 144 /* numel=128 kind=0 */
#define W_ENC_BLOCKS_3_DW_WEIGHT 145 /* numel=640 kind=3 */
#define W_ENC_BLOCKS_3_DW_BIAS 146 /* numel=128 kind=0 */
#define W_AUTO_FOCUS_HEAD_WEIGHT 147 /* numel=128 kind=0 */
#define W_AUTO_FOCUS_HEAD_BIAS 148 /* numel=1 kind=0 */
#define W_FOCUS_REG_EMB_WEIGHT 149 /* numel=384 kind=0 */
#define W_DUR_DW_WEIGHT 150 /* numel=384 kind=0 */
#define W_DUR_DW_BIAS 151 /* numel=128 kind=0 */
#define W_DUR_FC2_WEIGHT 152 /* numel=64 kind=0 */
#define W_DUR_FC2_BIAS 153 /* numel=1 kind=0 */
#define W_PFLOW_BLOCKS_0_GAMMA 154 /* numel=128 kind=0 */
#define W_PFLOW_BLOCKS_0_DW_WEIGHT 155 /* numel=896 kind=3 */
#define W_PFLOW_BLOCKS_0_DW_BIAS 156 /* numel=128 kind=0 */
#define W_PFLOW_BLOCKS_1_GAMMA 157 /* numel=128 kind=0 */
#define W_PFLOW_BLOCKS_1_DW_WEIGHT 158 /* numel=896 kind=3 */
#define W_PFLOW_BLOCKS_1_DW_BIAS 159 /* numel=128 kind=0 */
#define W_PFLOW_BLOCKS_2_GAMMA 160 /* numel=128 kind=0 */
#define W_PFLOW_BLOCKS_2_DW_WEIGHT 161 /* numel=896 kind=3 */
#define W_PFLOW_BLOCKS_2_DW_BIAS 162 /* numel=128 kind=0 */
#define W_ACO_BLOCKS_0_GAMMA 163 /* numel=192 kind=0 */
#define W_ACO_BLOCKS_0_DW_WEIGHT 164 /* numel=1344 kind=3 */
#define W_ACO_BLOCKS_0_DW_BIAS 165 /* numel=192 kind=0 */
#define W_ACO_BLOCKS_1_GAMMA 166 /* numel=192 kind=0 */
#define W_ACO_BLOCKS_1_DW_WEIGHT 167 /* numel=1344 kind=3 */
#define W_ACO_BLOCKS_1_DW_BIAS 168 /* numel=192 kind=0 */
#define W_ACO_BLOCKS_2_GAMMA 169 /* numel=192 kind=0 */
#define W_ACO_BLOCKS_2_DW_WEIGHT 170 /* numel=1344 kind=3 */
#define W_ACO_BLOCKS_2_DW_BIAS 171 /* numel=192 kind=0 */
#define W_ACO_BLOCKS_3_GAMMA 172 /* numel=192 kind=0 */
#define W_ACO_BLOCKS_3_DW_WEIGHT 173 /* numel=1344 kind=3 */
#define W_ACO_BLOCKS_3_DW_BIAS 174 /* numel=192 kind=0 */
#define W_ACO_BLOCKS_4_GAMMA 175 /* numel=192 kind=0 */
#define W_ACO_BLOCKS_4_DW_WEIGHT 176 /* numel=1344 kind=3 */
#define W_ACO_BLOCKS_4_DW_BIAS 177 /* numel=192 kind=0 */
#define W_ACO_BLOCKS_5_GAMMA 178 /* numel=192 kind=0 */
#define W_ACO_BLOCKS_5_DW_WEIGHT 179 /* numel=1344 kind=3 */
#define W_ACO_BLOCKS_5_DW_BIAS 180 /* numel=192 kind=0 */
#define W_VOC_PRE_BLOCKS_0_GAMMA 181 /* numel=160 kind=0 */
#define W_VOC_PRE_BLOCKS_0_DW_WEIGHT 182 /* numel=1120 kind=3 */
#define W_VOC_PRE_BLOCKS_0_DW_BIAS 183 /* numel=160 kind=0 */
#define W_VOC_PRE_BLOCKS_1_GAMMA 184 /* numel=160 kind=0 */
#define W_VOC_PRE_BLOCKS_1_DW_WEIGHT 185 /* numel=1120 kind=3 */
#define W_VOC_PRE_BLOCKS_1_DW_BIAS 186 /* numel=160 kind=0 */
#define W_VOC_RES_BLOCKS_0_0_GAMMAS 187 /* numel=256 kind=0 */
#define W_VOC_RES_BLOCKS_0_0_DWS_0_WEIGHT 188 /* numel=384 kind=0 */
#define W_VOC_RES_BLOCKS_0_0_DWS_0_BIAS 189 /* numel=128 kind=0 */
#define W_VOC_RES_BLOCKS_0_0_DWS_1_WEIGHT 190 /* numel=384 kind=0 */
#define W_VOC_RES_BLOCKS_0_0_DWS_1_BIAS 191 /* numel=128 kind=0 */
#define W_VOC_RES_BLOCKS_0_1_GAMMAS 192 /* numel=256 kind=0 */
#define W_VOC_RES_BLOCKS_0_1_DWS_0_WEIGHT 193 /* numel=896 kind=3 */
#define W_VOC_RES_BLOCKS_0_1_DWS_0_BIAS 194 /* numel=128 kind=0 */
#define W_VOC_RES_BLOCKS_0_1_DWS_1_WEIGHT 195 /* numel=896 kind=3 */
#define W_VOC_RES_BLOCKS_0_1_DWS_1_BIAS 196 /* numel=128 kind=0 */
#define W_VOC_RES_BLOCKS_1_0_GAMMAS 197 /* numel=128 kind=0 */
#define W_VOC_RES_BLOCKS_1_0_DWS_0_WEIGHT 198 /* numel=192 kind=0 */
#define W_VOC_RES_BLOCKS_1_0_DWS_0_BIAS 199 /* numel=64 kind=0 */
#define W_VOC_RES_BLOCKS_1_0_DWS_1_WEIGHT 200 /* numel=192 kind=0 */
#define W_VOC_RES_BLOCKS_1_0_DWS_1_BIAS 201 /* numel=64 kind=0 */
#define W_VOC_RES_BLOCKS_1_1_GAMMAS 202 /* numel=128 kind=0 */
#define W_VOC_RES_BLOCKS_1_1_DWS_0_WEIGHT 203 /* numel=448 kind=0 */
#define W_VOC_RES_BLOCKS_1_1_DWS_0_BIAS 204 /* numel=64 kind=0 */
#define W_VOC_RES_BLOCKS_1_1_DWS_1_WEIGHT 205 /* numel=448 kind=0 */
#define W_VOC_RES_BLOCKS_1_1_DWS_1_BIAS 206 /* numel=64 kind=0 */
#define W_VOC_RES_BLOCKS_2_0_GAMMAS 207 /* numel=96 kind=0 */
#define W_VOC_RES_BLOCKS_2_0_DWS_0_WEIGHT 208 /* numel=144 kind=0 */
#define W_VOC_RES_BLOCKS_2_0_DWS_0_BIAS 209 /* numel=48 kind=0 */
#define W_VOC_RES_BLOCKS_2_0_DWS_1_WEIGHT 210 /* numel=144 kind=0 */
#define W_VOC_RES_BLOCKS_2_0_DWS_1_BIAS 211 /* numel=48 kind=0 */
#define W_VOC_RES_BLOCKS_2_1_GAMMAS 212 /* numel=96 kind=0 */
#define W_VOC_RES_BLOCKS_2_1_DWS_0_WEIGHT 213 /* numel=336 kind=0 */
#define W_VOC_RES_BLOCKS_2_1_DWS_0_BIAS 214 /* numel=48 kind=0 */
#define W_VOC_RES_BLOCKS_2_1_DWS_1_WEIGHT 215 /* numel=336 kind=0 */
#define W_VOC_RES_BLOCKS_2_1_DWS_1_BIAS 216 /* numel=48 kind=0 */
#define W_VOC_RES_BLOCKS_3_0_GAMMAS 217 /* numel=48 kind=0 */
#define W_VOC_RES_BLOCKS_3_0_DWS_0_WEIGHT 218 /* numel=120 kind=0 */
#define W_VOC_RES_BLOCKS_3_0_DWS_0_BIAS 219 /* numel=24 kind=0 */
#define W_VOC_RES_BLOCKS_3_0_DWS_1_WEIGHT 220 /* numel=120 kind=0 */
#define W_VOC_RES_BLOCKS_3_0_DWS_1_BIAS 221 /* numel=24 kind=0 */
#define W_VOC_RES_BLOCKS_3_1_GAMMAS 222 /* numel=48 kind=0 */
#define W_VOC_RES_BLOCKS_3_1_DWS_0_WEIGHT 223 /* numel=216 kind=0 */
#define W_VOC_RES_BLOCKS_3_1_DWS_0_BIAS 224 /* numel=24 kind=0 */
#define W_VOC_RES_BLOCKS_3_1_DWS_1_WEIGHT 225 /* numel=216 kind=0 */
#define W_VOC_RES_BLOCKS_3_1_DWS_1_BIAS 226 /* numel=24 kind=0 */
#define W_VOC_SRC_1500_WEIGHT 227 /* numel=3072 kind=3 */
#define W_VOC_SRC_1500_BIAS 228 /* numel=64 kind=0 */
#define W_VOC_SRC_6000_WEIGHT 229 /* numel=768 kind=3 */
#define W_VOC_SRC_6000_BIAS 230 /* numel=48 kind=0 */
#define W_VOC_SRC_24K_WEIGHT 231 /* numel=672 kind=3 */
#define W_VOC_SRC_24K_BIAS 232 /* numel=24 kind=0 */
#define W_VOC_LOW_OUT_WEIGHT 233 /* numel=168 kind=0 */
#define W_VOC_LOW_OUT_BIAS 234 /* numel=1 kind=0 */
#define W_VOC_MID_SHAPER_N_IN_WEIGHT 235 /* numel=360 kind=0 */
#define W_VOC_MID_SHAPER_N_DW1_WEIGHT 236 /* numel=360 kind=0 */
#define W_VOC_MID_SHAPER_N_DW2_WEIGHT 237 /* numel=360 kind=0 */
#define W_VOC_MID_SHAPER_N_PW_WEIGHT 238 /* numel=576 kind=3 */
#define W_VOC_MID_SHAPER_N_OUT_WEIGHT 239 /* numel=216 kind=0 */
#define W_VOC_HIGH_SHAPER_N_IN_WEIGHT 240 /* numel=112 kind=0 */
#define W_VOC_HIGH_SHAPER_N_IN_BIAS 241 /* numel=16 kind=0 */
#define W_VOC_HIGH_SHAPER_N_MID_WEIGHT 242 /* numel=1280 kind=3 */
#define W_VOC_HIGH_SHAPER_N_MID_BIAS 243 /* numel=16 kind=0 */
#define W_VOC_HIGH_SHAPER_N_OUT_WEIGHT 244 /* numel=80 kind=0 */
#define W_VOC_HIGH_SHAPER_N_OUT_BIAS 245 /* numel=1 kind=0 */
#define W_VOC_FIR_LP 246 /* numel=31 kind=0 */
#define W_VOC_FIR_BP 247 /* numel=31 kind=0 */
#define W_VOC_FIR_HP 248 /* numel=31 kind=0 */

typedef struct { int cfilm, qkv, att_o, att_g, dw_w, dw_b, up_w, up_b, dn_w, ffn_g; } RoPESlots;
static const RoPESlots ENC_SLOTS[4] = {
  {6, 1, 2, 131, 133, 134, 3, 4, 5, 132},
  {12, 7, 8, 135, 137, 138, 9, 10, 11, 136},
  {18, 13, 14, 139, 141, 142, 15, 16, 17, 140},
  {24, 19, 20, 143, 145, 146, 21, 22, 23, 144},
};
typedef struct { int cfilm, dw_w, dw_b, pw1_w, pw1_b, pw2_w, gamma; } FiLMShuffleSlots;
static const FiLMShuffleSlots PFLOW_SLOTS[3] = {
  {35, 155, 156, 32, 33, 34, 154},
  {39, 158, 159, 36, 37, 38, 157},
  {43, 161, 162, 40, 41, 42, 160},
};
static const FiLMShuffleSlots ACO_SLOTS[6] = {
  {51, 164, 165, 48, 49, 50, 163},
  {55, 167, 168, 52, 53, 54, 166},
  {59, 170, 171, 56, 57, 58, 169},
  {63, 173, 174, 60, 61, 62, 172},
  {67, 176, 177, 64, 65, 66, 175},
  {71, 179, 180, 68, 69, 70, 178},
};
typedef struct { int dw_w, dw_b, pw1_w, pw1_b, pw2_w, gamma; } ShuffleSlots;
static const ShuffleSlots VOC_PRE_SLOTS[2] = {
  {182, 183, 76, 77, 78, 181},
  {185, 186, 79, 80, 81, 184},
};
typedef struct { int dw0_w, dw0_b, pw0_w, pw0_b, dw1_w, dw1_b, pw1_w, pw1_b, gammas; } ResSlots;
static const ResSlots VOC_RES_SLOTS[4][2] = {
  {{188,189,90,91,190,191,92,93,187}, {193,194,94,95,195,196,96,97,192}},
  {{198,199,98,99,200,201,100,101,197}, {203,204,102,103,205,206,104,105,202}},
  {{208,209,106,107,210,211,108,109,207}, {213,214,110,111,215,216,112,113,212}},
  {{218,219,114,115,220,221,116,117,217}, {223,224,118,119,225,226,120,121,222}},
};
static const int VOC_UP_W[4] = {82, 84, 86, 88};
static const int VOC_UP_B[4] = {83, 85, 87, 89};
