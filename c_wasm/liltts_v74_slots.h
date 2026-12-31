#pragma once
#define NUM_WEIGHTS 251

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
#define W_VOC_HIGH_SHAPER_ENV_HEAD_WEIGHT 122 /* numel=5120 kind=3 */
#define W_VOC_HIGH_SHAPER_ENV_HEAD_BIAS 123 /* numel=32 kind=0 */
#define W_EMO_PROJ_WEIGHT 124 /* numel=768 kind=3 */
#define W_Q_EMB_WEIGHT 125 /* numel=128 kind=0 */
#define W_E_EMB_WEIGHT 126 /* numel=128 kind=0 */
#define W_STRESS_EMB_WEIGHT 127 /* numel=256 kind=0 */
#define W_WPOS_PROJ_WEIGHT 128 /* numel=256 kind=0 */
#define W_ENC_BLOCKS_0_ATT_G 129 /* numel=128 kind=0 */
#define W_ENC_BLOCKS_0_FFN_G 130 /* numel=128 kind=0 */
#define W_ENC_BLOCKS_0_DW_WEIGHT 131 /* numel=640 kind=3 */
#define W_ENC_BLOCKS_0_DW_BIAS 132 /* numel=128 kind=0 */
#define W_ENC_BLOCKS_1_ATT_G 133 /* numel=128 kind=0 */
#define W_ENC_BLOCKS_1_FFN_G 134 /* numel=128 kind=0 */
#define W_ENC_BLOCKS_1_DW_WEIGHT 135 /* numel=640 kind=3 */
#define W_ENC_BLOCKS_1_DW_BIAS 136 /* numel=128 kind=0 */
#define W_ENC_BLOCKS_2_ATT_G 137 /* numel=128 kind=0 */
#define W_ENC_BLOCKS_2_FFN_G 138 /* numel=128 kind=0 */
#define W_ENC_BLOCKS_2_DW_WEIGHT 139 /* numel=640 kind=3 */
#define W_ENC_BLOCKS_2_DW_BIAS 140 /* numel=128 kind=0 */
#define W_ENC_BLOCKS_3_ATT_G 141 /* numel=128 kind=0 */
#define W_ENC_BLOCKS_3_FFN_G 142 /* numel=128 kind=0 */
#define W_ENC_BLOCKS_3_DW_WEIGHT 143 /* numel=640 kind=3 */
#define W_ENC_BLOCKS_3_DW_BIAS 144 /* numel=128 kind=0 */
#define W_AUTO_FOCUS_HEAD_WEIGHT 145 /* numel=128 kind=0 */
#define W_AUTO_FOCUS_HEAD_BIAS 146 /* numel=1 kind=0 */
#define W_FOCUS_REG_EMB_WEIGHT 147 /* numel=384 kind=0 */
#define W_DUR_DW_WEIGHT 148 /* numel=384 kind=0 */
#define W_DUR_DW_BIAS 149 /* numel=128 kind=0 */
#define W_DUR_FC2_WEIGHT 150 /* numel=64 kind=0 */
#define W_DUR_FC2_BIAS 151 /* numel=1 kind=0 */
#define W_PFLOW_BLOCKS_0_GAMMA 152 /* numel=128 kind=0 */
#define W_PFLOW_BLOCKS_0_DW_WEIGHT 153 /* numel=896 kind=3 */
#define W_PFLOW_BLOCKS_0_DW_BIAS 154 /* numel=128 kind=0 */
#define W_PFLOW_BLOCKS_1_GAMMA 155 /* numel=128 kind=0 */
#define W_PFLOW_BLOCKS_1_DW_WEIGHT 156 /* numel=896 kind=3 */
#define W_PFLOW_BLOCKS_1_DW_BIAS 157 /* numel=128 kind=0 */
#define W_PFLOW_BLOCKS_2_GAMMA 158 /* numel=128 kind=0 */
#define W_PFLOW_BLOCKS_2_DW_WEIGHT 159 /* numel=896 kind=3 */
#define W_PFLOW_BLOCKS_2_DW_BIAS 160 /* numel=128 kind=0 */
#define W_ACO_BLOCKS_0_GAMMA 161 /* numel=192 kind=0 */
#define W_ACO_BLOCKS_0_DW_WEIGHT 162 /* numel=1344 kind=3 */
#define W_ACO_BLOCKS_0_DW_BIAS 163 /* numel=192 kind=0 */
#define W_ACO_BLOCKS_1_GAMMA 164 /* numel=192 kind=0 */
#define W_ACO_BLOCKS_1_DW_WEIGHT 165 /* numel=1344 kind=3 */
#define W_ACO_BLOCKS_1_DW_BIAS 166 /* numel=192 kind=0 */
#define W_ACO_BLOCKS_2_GAMMA 167 /* numel=192 kind=0 */
#define W_ACO_BLOCKS_2_DW_WEIGHT 168 /* numel=1344 kind=3 */
#define W_ACO_BLOCKS_2_DW_BIAS 169 /* numel=192 kind=0 */
#define W_ACO_BLOCKS_3_GAMMA 170 /* numel=192 kind=0 */
#define W_ACO_BLOCKS_3_DW_WEIGHT 171 /* numel=1344 kind=3 */
#define W_ACO_BLOCKS_3_DW_BIAS 172 /* numel=192 kind=0 */
#define W_ACO_BLOCKS_4_GAMMA 173 /* numel=192 kind=0 */
#define W_ACO_BLOCKS_4_DW_WEIGHT 174 /* numel=1344 kind=3 */
#define W_ACO_BLOCKS_4_DW_BIAS 175 /* numel=192 kind=0 */
#define W_ACO_BLOCKS_5_GAMMA 176 /* numel=192 kind=0 */
#define W_ACO_BLOCKS_5_DW_WEIGHT 177 /* numel=1344 kind=3 */
#define W_ACO_BLOCKS_5_DW_BIAS 178 /* numel=192 kind=0 */
#define W_VOC_PRE_BLOCKS_0_GAMMA 179 /* numel=160 kind=0 */
#define W_VOC_PRE_BLOCKS_0_DW_WEIGHT 180 /* numel=1120 kind=3 */
#define W_VOC_PRE_BLOCKS_0_DW_BIAS 181 /* numel=160 kind=0 */
#define W_VOC_PRE_BLOCKS_1_GAMMA 182 /* numel=160 kind=0 */
#define W_VOC_PRE_BLOCKS_1_DW_WEIGHT 183 /* numel=1120 kind=3 */
#define W_VOC_PRE_BLOCKS_1_DW_BIAS 184 /* numel=160 kind=0 */
#define W_VOC_UP_ACTS_0_ALPHA 185 /* numel=160 kind=0 */
#define W_VOC_UP_ACTS_1_ALPHA 186 /* numel=128 kind=0 */
#define W_VOC_RES_BLOCKS_0_0_GAMMAS 187 /* numel=256 kind=0 */
#define W_VOC_RES_BLOCKS_0_0_ACTS_0_ALPHA 188 /* numel=128 kind=0 */
#define W_VOC_RES_BLOCKS_0_0_ACTS_1_ALPHA 189 /* numel=128 kind=0 */
#define W_VOC_RES_BLOCKS_0_0_DWS_0_WEIGHT 190 /* numel=384 kind=0 */
#define W_VOC_RES_BLOCKS_0_0_DWS_0_BIAS 191 /* numel=128 kind=0 */
#define W_VOC_RES_BLOCKS_0_0_DWS_1_WEIGHT 192 /* numel=384 kind=0 */
#define W_VOC_RES_BLOCKS_0_0_DWS_1_BIAS 193 /* numel=128 kind=0 */
#define W_VOC_RES_BLOCKS_0_1_GAMMAS 194 /* numel=256 kind=0 */
#define W_VOC_RES_BLOCKS_0_1_ACTS_0_ALPHA 195 /* numel=128 kind=0 */
#define W_VOC_RES_BLOCKS_0_1_ACTS_1_ALPHA 196 /* numel=128 kind=0 */
#define W_VOC_RES_BLOCKS_0_1_DWS_0_WEIGHT 197 /* numel=896 kind=3 */
#define W_VOC_RES_BLOCKS_0_1_DWS_0_BIAS 198 /* numel=128 kind=0 */
#define W_VOC_RES_BLOCKS_0_1_DWS_1_WEIGHT 199 /* numel=896 kind=3 */
#define W_VOC_RES_BLOCKS_0_1_DWS_1_BIAS 200 /* numel=128 kind=0 */
#define W_VOC_RES_BLOCKS_1_0_GAMMAS 201 /* numel=128 kind=0 */
#define W_VOC_RES_BLOCKS_1_0_ACTS_0_ALPHA 202 /* numel=64 kind=0 */
#define W_VOC_RES_BLOCKS_1_0_ACTS_1_ALPHA 203 /* numel=64 kind=0 */
#define W_VOC_RES_BLOCKS_1_0_DWS_0_WEIGHT 204 /* numel=192 kind=0 */
#define W_VOC_RES_BLOCKS_1_0_DWS_0_BIAS 205 /* numel=64 kind=0 */
#define W_VOC_RES_BLOCKS_1_0_DWS_1_WEIGHT 206 /* numel=192 kind=0 */
#define W_VOC_RES_BLOCKS_1_0_DWS_1_BIAS 207 /* numel=64 kind=0 */
#define W_VOC_RES_BLOCKS_1_1_GAMMAS 208 /* numel=128 kind=0 */
#define W_VOC_RES_BLOCKS_1_1_ACTS_0_ALPHA 209 /* numel=64 kind=0 */
#define W_VOC_RES_BLOCKS_1_1_ACTS_1_ALPHA 210 /* numel=64 kind=0 */
#define W_VOC_RES_BLOCKS_1_1_DWS_0_WEIGHT 211 /* numel=448 kind=0 */
#define W_VOC_RES_BLOCKS_1_1_DWS_0_BIAS 212 /* numel=64 kind=0 */
#define W_VOC_RES_BLOCKS_1_1_DWS_1_WEIGHT 213 /* numel=448 kind=0 */
#define W_VOC_RES_BLOCKS_1_1_DWS_1_BIAS 214 /* numel=64 kind=0 */
#define W_VOC_RES_BLOCKS_2_0_GAMMAS 215 /* numel=96 kind=0 */
#define W_VOC_RES_BLOCKS_2_0_DWS_0_WEIGHT 216 /* numel=144 kind=0 */
#define W_VOC_RES_BLOCKS_2_0_DWS_0_BIAS 217 /* numel=48 kind=0 */
#define W_VOC_RES_BLOCKS_2_0_DWS_1_WEIGHT 218 /* numel=144 kind=0 */
#define W_VOC_RES_BLOCKS_2_0_DWS_1_BIAS 219 /* numel=48 kind=0 */
#define W_VOC_RES_BLOCKS_2_1_GAMMAS 220 /* numel=96 kind=0 */
#define W_VOC_RES_BLOCKS_2_1_DWS_0_WEIGHT 221 /* numel=336 kind=0 */
#define W_VOC_RES_BLOCKS_2_1_DWS_0_BIAS 222 /* numel=48 kind=0 */
#define W_VOC_RES_BLOCKS_2_1_DWS_1_WEIGHT 223 /* numel=336 kind=0 */
#define W_VOC_RES_BLOCKS_2_1_DWS_1_BIAS 224 /* numel=48 kind=0 */
#define W_VOC_RES_BLOCKS_3_0_GAMMAS 225 /* numel=48 kind=0 */
#define W_VOC_RES_BLOCKS_3_0_DWS_0_WEIGHT 226 /* numel=120 kind=0 */
#define W_VOC_RES_BLOCKS_3_0_DWS_0_BIAS 227 /* numel=24 kind=0 */
#define W_VOC_RES_BLOCKS_3_0_DWS_1_WEIGHT 228 /* numel=120 kind=0 */
#define W_VOC_RES_BLOCKS_3_0_DWS_1_BIAS 229 /* numel=24 kind=0 */
#define W_VOC_RES_BLOCKS_3_1_GAMMAS 230 /* numel=48 kind=0 */
#define W_VOC_RES_BLOCKS_3_1_DWS_0_WEIGHT 231 /* numel=216 kind=0 */
#define W_VOC_RES_BLOCKS_3_1_DWS_0_BIAS 232 /* numel=24 kind=0 */
#define W_VOC_RES_BLOCKS_3_1_DWS_1_WEIGHT 233 /* numel=216 kind=0 */
#define W_VOC_RES_BLOCKS_3_1_DWS_1_BIAS 234 /* numel=24 kind=0 */
#define W_VOC_SRC_1500_WEIGHT 235 /* numel=4096 kind=3 */
#define W_VOC_SRC_1500_BIAS 236 /* numel=64 kind=0 */
#define W_VOC_SRC_6000_WEIGHT 237 /* numel=768 kind=3 */
#define W_VOC_SRC_6000_BIAS 238 /* numel=48 kind=0 */
#define W_VOC_SRC_24K_WEIGHT 239 /* numel=672 kind=3 */
#define W_VOC_SRC_24K_BIAS 240 /* numel=24 kind=0 */
#define W_VOC_LOW_OUT_WEIGHT 241 /* numel=168 kind=0 */
#define W_VOC_LOW_OUT_BIAS 242 /* numel=1 kind=0 */
#define W_VOC_HIGH_SHAPER_N_IN_WEIGHT 243 /* numel=112 kind=0 */
#define W_VOC_HIGH_SHAPER_N_IN_BIAS 244 /* numel=16 kind=0 */
#define W_VOC_HIGH_SHAPER_N_MID_WEIGHT 245 /* numel=1280 kind=3 */
#define W_VOC_HIGH_SHAPER_N_MID_BIAS 246 /* numel=16 kind=0 */
#define W_VOC_HIGH_SHAPER_N_OUT_WEIGHT 247 /* numel=80 kind=0 */
#define W_VOC_HIGH_SHAPER_N_OUT_BIAS 248 /* numel=1 kind=0 */
#define W_VOC_FIR_LP 249 /* numel=31 kind=0 */
#define W_VOC_FIR_HP 250 /* numel=31 kind=0 */

typedef struct { int cfilm, qkv, att_o, att_g, dw_w, dw_b, up_w, up_b, dn_w, ffn_g; } RoPESlots;
static const RoPESlots ENC_SLOTS[4] = {
  {6, 1, 2, 129, 131, 132, 3, 4, 5, 130},
  {12, 7, 8, 133, 135, 136, 9, 10, 11, 134},
  {18, 13, 14, 137, 139, 140, 15, 16, 17, 138},
  {24, 19, 20, 141, 143, 144, 21, 22, 23, 142},
};
typedef struct { int cfilm, dw_w, dw_b, pw1_w, pw1_b, pw2_w, gamma; } FiLMShuffleSlots;
static const FiLMShuffleSlots PFLOW_SLOTS[3] = {
  {35, 153, 154, 32, 33, 34, 152},
  {39, 156, 157, 36, 37, 38, 155},
  {43, 159, 160, 40, 41, 42, 158},
};
static const FiLMShuffleSlots ACO_SLOTS[6] = {
  {51, 162, 163, 48, 49, 50, 161},
  {55, 165, 166, 52, 53, 54, 164},
  {59, 168, 169, 56, 57, 58, 167},
  {63, 171, 172, 60, 61, 62, 170},
  {67, 174, 175, 64, 65, 66, 173},
  {71, 177, 178, 68, 69, 70, 176},
};
typedef struct { int dw_w, dw_b, pw1_w, pw1_b, pw2_w, gamma; } ShuffleSlots;
static const ShuffleSlots VOC_PRE_SLOTS[2] = {
  {180, 181, 76, 77, 78, 179},
  {183, 184, 79, 80, 81, 182},
};
typedef struct { int a0, dw0_w, dw0_b, pw0_w, pw0_b, a1, dw1_w, dw1_b, pw1_w, pw1_b, gammas; } ResSlots;
static const ResSlots VOC_RES_SLOTS[4][2] = {
  {{188,190,191,90,91,189,192,193,92,93,187}, {195,197,198,94,95,196,199,200,96,97,194}},
  {{202,204,205,98,99,203,206,207,100,101,201}, {209,211,212,102,103,210,213,214,104,105,208}},
  {{-1,216,217,106,107,-1,218,219,108,109,215}, {-1,221,222,110,111,-1,223,224,112,113,220}},
  {{-1,226,227,114,115,-1,228,229,116,117,225}, {-1,231,232,118,119,-1,233,234,120,121,230}},
};
static const int VOC_UP_ACT[4] = {185, 186, -1, -1};
static const int VOC_UP_W[4]   = {82, 84, 86, 88};
static const int VOC_UP_B[4]   = {83, 85, 87, 89};
