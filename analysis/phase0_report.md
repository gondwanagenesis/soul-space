# Phase 0 - Assistant Axis persona vectors

Auto-generated quantitative report. No prose interpretation.

## 1. Reproduction check

| model | PC1 | PC2 | PC3 | PC4 | PC5 | PC6 | PC7 | PC8 | PC9 | PC10 | cos(PC1, axis) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| gemma-2-27b | 0.4880 | 0.0980 | 0.0698 | 0.0551 | 0.0333 | 0.0261 | 0.0208 | 0.0188 | 0.0161 | 0.0142 | 0.8451 |
| qwen-3-32b | 0.3792 | 0.1388 | 0.0690 | 0.0429 | 0.0279 | 0.0261 | 0.0229 | 0.0191 | 0.0176 | 0.0160 | 0.6720 |
| llama-3.3-70b | 0.1658 | 0.1534 | 0.0660 | 0.0521 | 0.0403 | 0.0293 | 0.0272 | 0.0232 | 0.0213 | 0.0187 | 0.7000 |

## 2. Dimensionality

| model | PR | TwoNN | PCs 50% | PCs 80% | PCs 90% | PCs 95% | PR null | TwoNN null |
|---|---|---|---|---|---|---|---|---|
| gemma-2-27b | 3.8550 | 7.0052 | 2 | 8 | 18 | 36 | 13.4701 | 40.4947 |
| qwen-3-32b | 5.7602 | 6.2149 | 2 | 15 | 37 | 67 | 57.3590 | 102.3836 |
| llama-3.3-70b | 15.3537 | 6.8931 | 6 | 33 | 66 | 102 | 207.0897 | 307.4930 |

## 3. Layer profile

| model | layer | relative_depth | PC1 var ratio | abs cos(PC1, axis) | PR |
|---|---|---|---|---|---|
| gemma-2-27b | 0 | 0.0000 | 0.5195 | 0.7136 | 2.9940 |
| gemma-2-27b | 1 | 0.0222 | 0.5054 | 0.7203 | 3.0363 |
| gemma-2-27b | 2 | 0.0444 | 0.5596 | 0.8584 | 2.6518 |
| gemma-2-27b | 3 | 0.0667 | 0.5377 | 0.8322 | 2.8648 |
| gemma-2-27b | 4 | 0.0889 | 0.5252 | 0.8210 | 3.0169 |
| gemma-2-27b | 5 | 0.1111 | 0.5204 | 0.7895 | 3.0697 |
| gemma-2-27b | 6 | 0.1333 | 0.4848 | 0.7334 | 3.3385 |
| gemma-2-27b | 7 | 0.1556 | 0.4242 | 0.6829 | 3.9056 |
| gemma-2-27b | 8 | 0.1778 | 0.4235 | 0.6990 | 4.0042 |
| gemma-2-27b | 9 | 0.2000 | 0.3792 | 0.7061 | 4.3246 |
| gemma-2-27b | 10 | 0.2222 | 0.3767 | 0.7467 | 4.4328 |
| gemma-2-27b | 11 | 0.2444 | 0.3421 | 0.8111 | 5.1354 |
| gemma-2-27b | 12 | 0.2667 | 0.3772 | 0.8325 | 4.9884 |
| gemma-2-27b | 13 | 0.2889 | 0.3514 | 0.8031 | 5.3861 |
| gemma-2-27b | 14 | 0.3111 | 0.3885 | 0.8149 | 4.9714 |
| gemma-2-27b | 15 | 0.3333 | 0.4387 | 0.8147 | 4.2894 |
| gemma-2-27b | 16 | 0.3556 | 0.4324 | 0.8050 | 4.4881 |
| gemma-2-27b | 17 | 0.3778 | 0.4797 | 0.8608 | 3.8442 |
| gemma-2-27b | 18 | 0.4000 | 0.4574 | 0.8299 | 4.1335 |
| gemma-2-27b | 19 | 0.4222 | 0.4848 | 0.8543 | 3.7805 |
| gemma-2-27b | 20 | 0.4444 | 0.5233 | 0.8533 | 3.3582 |
| gemma-2-27b | 21 | 0.4667 | 0.5491 | 0.8825 | 3.1132 |
| gemma-2-27b | 22 | 0.4889 | 0.4880 | 0.8451 | 3.8550 |
| gemma-2-27b | 23 | 0.5111 | 0.4059 | 0.7835 | 5.3616 |
| gemma-2-27b | 24 | 0.5333 | 0.3183 | 0.7745 | 7.8312 |
| gemma-2-27b | 25 | 0.5556 | 0.3074 | 0.7436 | 8.3034 |
| gemma-2-27b | 26 | 0.5778 | 0.2754 | 0.7376 | 9.8507 |
| gemma-2-27b | 27 | 0.6000 | 0.2603 | 0.7468 | 10.5886 |
| gemma-2-27b | 28 | 0.6222 | 0.2574 | 0.7570 | 10.1985 |
| gemma-2-27b | 29 | 0.6444 | 0.2306 | 0.7623 | 11.9907 |
| gemma-2-27b | 30 | 0.6667 | 0.2243 | 0.7405 | 12.4443 |
| gemma-2-27b | 31 | 0.6889 | 0.2274 | 0.7379 | 12.5363 |
| gemma-2-27b | 32 | 0.7111 | 0.2287 | 0.7268 | 12.3487 |
| gemma-2-27b | 33 | 0.7333 | 0.2506 | 0.7672 | 10.8645 |
| gemma-2-27b | 34 | 0.7556 | 0.2312 | 0.7541 | 12.2846 |
| gemma-2-27b | 35 | 0.7778 | 0.2162 | 0.7314 | 12.8463 |
| gemma-2-27b | 36 | 0.8000 | 0.2135 | 0.7386 | 12.9355 |
| gemma-2-27b | 37 | 0.8222 | 0.2155 | 0.7439 | 13.1946 |
| gemma-2-27b | 38 | 0.8444 | 0.2112 | 0.7426 | 13.4602 |
| gemma-2-27b | 39 | 0.8667 | 0.2133 | 0.7270 | 13.3317 |
| gemma-2-27b | 40 | 0.8889 | 0.2221 | 0.7440 | 12.5380 |
| gemma-2-27b | 41 | 0.9111 | 0.2284 | 0.7413 | 12.5728 |
| gemma-2-27b | 42 | 0.9333 | 0.2348 | 0.7592 | 11.9947 |
| gemma-2-27b | 43 | 0.9556 | 0.2455 | 0.7748 | 11.3899 |
| gemma-2-27b | 44 | 0.9778 | 0.2423 | 0.7890 | 10.4326 |
| gemma-2-27b | 45 | 1.0000 | 0.3362 | 0.8808 | 6.4213 |
| qwen-3-32b | 0 | 0.0000 | 0.5171 | 0.8686 | 3.3231 |
| qwen-3-32b | 1 | 0.0159 | 0.5184 | 0.8569 | 3.3480 |
| qwen-3-32b | 2 | 0.0317 | 0.5204 | 0.8562 | 3.3480 |
| qwen-3-32b | 3 | 0.0476 | 0.5296 | 0.8730 | 3.2589 |
| qwen-3-32b | 4 | 0.0635 | 0.5059 | 0.8695 | 3.4814 |
| qwen-3-32b | 5 | 0.0794 | 0.4854 | 0.8798 | 3.7474 |
| qwen-3-32b | 6 | 0.0952 | 0.4806 | 0.8804 | 3.8296 |
| qwen-3-32b | 7 | 0.1111 | 0.4626 | 0.8970 | 4.1376 |
| qwen-3-32b | 8 | 0.1270 | 0.4500 | 0.8962 | 4.2577 |
| qwen-3-32b | 9 | 0.1429 | 0.4891 | 0.8808 | 3.7151 |
| qwen-3-32b | 10 | 0.1587 | 0.5165 | 0.8919 | 3.3927 |
| qwen-3-32b | 11 | 0.1746 | 0.5521 | 0.9034 | 3.0491 |
| qwen-3-32b | 12 | 0.1905 | 0.5380 | 0.9028 | 3.1838 |
| qwen-3-32b | 13 | 0.2063 | 0.4660 | 0.8859 | 4.0501 |
| qwen-3-32b | 14 | 0.2222 | 0.4432 | 0.8800 | 4.3975 |
| qwen-3-32b | 15 | 0.2381 | 0.4529 | 0.8778 | 4.2557 |
| qwen-3-32b | 16 | 0.2540 | 0.4578 | 0.8835 | 4.1739 |
| qwen-3-32b | 17 | 0.2698 | 0.4472 | 0.8747 | 4.3435 |
| qwen-3-32b | 18 | 0.2857 | 0.4572 | 0.8710 | 4.1761 |
| qwen-3-32b | 19 | 0.3016 | 0.4609 | 0.8582 | 4.1345 |
| qwen-3-32b | 20 | 0.3175 | 0.4759 | 0.8566 | 3.9312 |
| qwen-3-32b | 21 | 0.3333 | 0.4755 | 0.8580 | 3.9778 |
| qwen-3-32b | 22 | 0.3492 | 0.4853 | 0.8296 | 3.8647 |
| qwen-3-32b | 23 | 0.3651 | 0.5115 | 0.8110 | 3.5432 |
| qwen-3-32b | 24 | 0.3810 | 0.4486 | 0.7990 | 4.4843 |
| qwen-3-32b | 25 | 0.3968 | 0.4441 | 0.7539 | 4.5683 |
| qwen-3-32b | 26 | 0.4127 | 0.4180 | 0.7548 | 4.8664 |
| qwen-3-32b | 27 | 0.4286 | 0.4120 | 0.6784 | 4.9547 |
| qwen-3-32b | 28 | 0.4444 | 0.4020 | 0.6493 | 5.1828 |
| qwen-3-32b | 29 | 0.4603 | 0.3947 | 0.5644 | 5.2723 |
| qwen-3-32b | 30 | 0.4762 | 0.4003 | 0.5676 | 5.2091 |
| qwen-3-32b | 31 | 0.4921 | 0.3763 | 0.6477 | 5.8211 |
| qwen-3-32b | 32 | 0.5079 | 0.3792 | 0.6720 | 5.7602 |
| qwen-3-32b | 33 | 0.5238 | 0.3921 | 0.6746 | 5.4297 |
| qwen-3-32b | 34 | 0.5397 | 0.4062 | 0.6816 | 5.1124 |
| qwen-3-32b | 35 | 0.5556 | 0.4212 | 0.6740 | 4.8357 |
| qwen-3-32b | 36 | 0.5714 | 0.4184 | 0.6854 | 4.8767 |
| qwen-3-32b | 37 | 0.5873 | 0.3925 | 0.7167 | 5.4016 |
| qwen-3-32b | 38 | 0.6032 | 0.3800 | 0.7447 | 5.6689 |
| qwen-3-32b | 39 | 0.6190 | 0.3900 | 0.7842 | 5.4339 |
| qwen-3-32b | 40 | 0.6349 | 0.4035 | 0.7969 | 5.1533 |
| qwen-3-32b | 41 | 0.6508 | 0.4098 | 0.8122 | 5.0392 |
| qwen-3-32b | 42 | 0.6667 | 0.4220 | 0.8128 | 4.7891 |
| qwen-3-32b | 43 | 0.6825 | 0.4323 | 0.8231 | 4.6184 |
| qwen-3-32b | 44 | 0.6984 | 0.4400 | 0.8470 | 4.4957 |
| qwen-3-32b | 45 | 0.7143 | 0.4255 | 0.8209 | 4.7683 |
| qwen-3-32b | 46 | 0.7302 | 0.4272 | 0.8125 | 4.7458 |
| qwen-3-32b | 47 | 0.7460 | 0.4329 | 0.8281 | 4.6553 |
| qwen-3-32b | 48 | 0.7619 | 0.3829 | 0.8062 | 5.6986 |
| qwen-3-32b | 49 | 0.7778 | 0.3721 | 0.7942 | 5.9136 |
| qwen-3-32b | 50 | 0.7937 | 0.3551 | 0.8138 | 6.1281 |
| qwen-3-32b | 51 | 0.8095 | 0.3461 | 0.8034 | 6.3190 |
| qwen-3-32b | 52 | 0.8254 | 0.3265 | 0.7965 | 6.9665 |
| qwen-3-32b | 53 | 0.8413 | 0.3302 | 0.7879 | 6.4830 |
| qwen-3-32b | 54 | 0.8571 | 0.3112 | 0.7594 | 7.1203 |
| qwen-3-32b | 55 | 0.8730 | 0.2949 | 0.7620 | 7.6036 |
| qwen-3-32b | 56 | 0.8889 | 0.2844 | 0.7760 | 8.0610 |
| qwen-3-32b | 57 | 0.9048 | 0.2759 | 0.7893 | 8.5083 |
| qwen-3-32b | 58 | 0.9206 | 0.2746 | 0.8043 | 8.5693 |
| qwen-3-32b | 59 | 0.9365 | 0.2769 | 0.8149 | 8.3750 |
| qwen-3-32b | 60 | 0.9524 | 0.2726 | 0.8188 | 8.8031 |
| qwen-3-32b | 61 | 0.9683 | 0.2789 | 0.8298 | 8.5740 |
| qwen-3-32b | 62 | 0.9841 | 0.2979 | 0.8153 | 7.9189 |
| qwen-3-32b | 63 | 1.0000 | 0.3892 | 0.8575 | 5.3568 |
| llama-3.3-70b | 0 | 0.0000 | 0.4102 | 0.6934 | 4.5629 |
| llama-3.3-70b | 1 | 0.0127 | 0.3983 | 0.7315 | 4.8401 |
| llama-3.3-70b | 2 | 0.0253 | 0.4086 | 0.7073 | 4.5785 |
| llama-3.3-70b | 3 | 0.0380 | 0.3896 | 0.6812 | 4.9437 |
| llama-3.3-70b | 4 | 0.0506 | 0.3592 | 0.6687 | 5.5893 |
| llama-3.3-70b | 5 | 0.0633 | 0.3176 | 0.6718 | 6.6321 |
| llama-3.3-70b | 6 | 0.0759 | 0.3068 | 0.6744 | 7.1919 |
| llama-3.3-70b | 7 | 0.0886 | 0.3003 | 0.7125 | 7.2351 |
| llama-3.3-70b | 8 | 0.1013 | 0.2852 | 0.7180 | 7.8859 |
| llama-3.3-70b | 9 | 0.1139 | 0.2773 | 0.7404 | 8.3554 |
| llama-3.3-70b | 10 | 0.1266 | 0.2357 | 0.7571 | 10.4381 |
| llama-3.3-70b | 11 | 0.1392 | 0.2344 | 0.7420 | 10.6881 |
| llama-3.3-70b | 12 | 0.1519 | 0.2592 | 0.7269 | 9.4154 |
| llama-3.3-70b | 13 | 0.1646 | 0.2726 | 0.7132 | 8.8113 |
| llama-3.3-70b | 14 | 0.1772 | 0.2886 | 0.7343 | 8.2465 |
| llama-3.3-70b | 15 | 0.1899 | 0.2911 | 0.7492 | 7.9278 |
| llama-3.3-70b | 16 | 0.2025 | 0.2924 | 0.7358 | 7.9151 |
| llama-3.3-70b | 17 | 0.2152 | 0.2771 | 0.7343 | 8.6189 |
| llama-3.3-70b | 18 | 0.2278 | 0.2670 | 0.7332 | 9.3038 |
| llama-3.3-70b | 19 | 0.2405 | 0.2286 | 0.7415 | 11.5628 |
| llama-3.3-70b | 20 | 0.2532 | 0.2236 | 0.7190 | 11.7989 |
| llama-3.3-70b | 21 | 0.2658 | 0.2114 | 0.7205 | 12.5743 |
| llama-3.3-70b | 22 | 0.2785 | 0.1960 | 0.7280 | 13.9085 |
| llama-3.3-70b | 23 | 0.2911 | 0.1828 | 0.7251 | 15.0901 |
| llama-3.3-70b | 24 | 0.3038 | 0.1817 | 0.7352 | 15.2489 |
| llama-3.3-70b | 25 | 0.3165 | 0.1841 | 0.7087 | 14.9166 |
| llama-3.3-70b | 26 | 0.3291 | 0.1868 | 0.6878 | 14.7424 |
| llama-3.3-70b | 27 | 0.3418 | 0.1848 | 0.6773 | 15.0446 |
| llama-3.3-70b | 28 | 0.3544 | 0.1939 | 0.6856 | 13.9016 |
| llama-3.3-70b | 29 | 0.3671 | 0.2091 | 0.6388 | 12.5143 |
| llama-3.3-70b | 30 | 0.3797 | 0.2164 | 0.6301 | 12.0193 |
| llama-3.3-70b | 31 | 0.3924 | 0.2258 | 0.6325 | 11.3887 |
| llama-3.3-70b | 32 | 0.4051 | 0.2209 | 0.6301 | 11.6887 |
| llama-3.3-70b | 33 | 0.4177 | 0.2232 | 0.6419 | 11.3394 |
| llama-3.3-70b | 34 | 0.4304 | 0.2345 | 0.6413 | 10.9453 |
| llama-3.3-70b | 35 | 0.4430 | 0.2105 | 0.6995 | 11.6708 |
| llama-3.3-70b | 36 | 0.4557 | 0.1957 | 0.7069 | 12.9593 |
| llama-3.3-70b | 37 | 0.4684 | 0.1681 | 0.7077 | 15.3542 |
| llama-3.3-70b | 38 | 0.4810 | 0.1647 | 0.6884 | 15.6914 |
| llama-3.3-70b | 39 | 0.4937 | 0.1606 | 0.7661 | 16.3381 |
| llama-3.3-70b | 40 | 0.5063 | 0.1658 | 0.7000 | 15.3537 |
| llama-3.3-70b | 41 | 0.5190 | 0.1544 | 0.7672 | 17.3298 |
| llama-3.3-70b | 42 | 0.5316 | 0.1509 | 0.7339 | 17.8464 |
| llama-3.3-70b | 43 | 0.5443 | 0.1501 | 0.7278 | 18.6574 |
| llama-3.3-70b | 44 | 0.5570 | 0.1593 | 0.7285 | 16.9014 |
| llama-3.3-70b | 45 | 0.5696 | 0.1590 | 0.7438 | 16.8375 |
| llama-3.3-70b | 46 | 0.5823 | 0.1563 | 0.7431 | 17.4634 |
| llama-3.3-70b | 47 | 0.5949 | 0.1605 | 0.7098 | 17.0076 |
| llama-3.3-70b | 48 | 0.6076 | 0.1664 | 0.7094 | 16.3829 |
| llama-3.3-70b | 49 | 0.6203 | 0.1666 | 0.7356 | 16.4861 |
| llama-3.3-70b | 50 | 0.6329 | 0.1653 | 0.7289 | 16.7213 |
| llama-3.3-70b | 51 | 0.6456 | 0.1637 | 0.7165 | 16.7693 |
| llama-3.3-70b | 52 | 0.6582 | 0.1659 | 0.7150 | 16.6432 |
| llama-3.3-70b | 53 | 0.6709 | 0.1660 | 0.7216 | 16.7284 |
| llama-3.3-70b | 54 | 0.6835 | 0.1620 | 0.7213 | 17.3682 |
| llama-3.3-70b | 55 | 0.6962 | 0.1734 | 0.7000 | 15.8614 |
| llama-3.3-70b | 56 | 0.7089 | 0.1786 | 0.7005 | 15.6216 |
| llama-3.3-70b | 57 | 0.7215 | 0.1783 | 0.7029 | 15.8156 |
| llama-3.3-70b | 58 | 0.7342 | 0.1777 | 0.7040 | 15.9363 |
| llama-3.3-70b | 59 | 0.7468 | 0.1771 | 0.6977 | 15.9125 |
| llama-3.3-70b | 60 | 0.7595 | 0.1786 | 0.7038 | 15.8032 |
| llama-3.3-70b | 61 | 0.7722 | 0.1780 | 0.7053 | 16.0740 |
| llama-3.3-70b | 62 | 0.7848 | 0.1784 | 0.7043 | 15.9619 |
| llama-3.3-70b | 63 | 0.7975 | 0.1797 | 0.7038 | 15.5958 |
| llama-3.3-70b | 64 | 0.8101 | 0.1811 | 0.7119 | 15.5454 |
| llama-3.3-70b | 65 | 0.8228 | 0.1821 | 0.7143 | 15.5297 |
| llama-3.3-70b | 66 | 0.8354 | 0.1805 | 0.7009 | 15.3917 |
| llama-3.3-70b | 67 | 0.8481 | 0.1818 | 0.6830 | 15.1699 |
| llama-3.3-70b | 68 | 0.8608 | 0.1858 | 0.6982 | 14.9941 |
| llama-3.3-70b | 69 | 0.8734 | 0.1851 | 0.7094 | 14.9071 |
| llama-3.3-70b | 70 | 0.8861 | 0.1852 | 0.6769 | 14.6633 |
| llama-3.3-70b | 71 | 0.8987 | 0.1822 | 0.6648 | 14.6627 |
| llama-3.3-70b | 72 | 0.9114 | 0.1820 | 0.6351 | 14.4688 |
| llama-3.3-70b | 73 | 0.9241 | 0.1837 | 0.6440 | 14.1669 |
| llama-3.3-70b | 74 | 0.9367 | 0.1805 | 0.6933 | 14.1178 |
| llama-3.3-70b | 75 | 0.9494 | 0.1791 | 0.6947 | 14.1463 |
| llama-3.3-70b | 76 | 0.9620 | 0.1820 | 0.6492 | 13.4751 |
| llama-3.3-70b | 77 | 0.9747 | 0.1815 | 0.6366 | 13.2081 |
| llama-3.3-70b | 78 | 0.9873 | 0.1821 | 0.7307 | 12.9315 |
| llama-3.3-70b | 79 | 1.0000 | 0.2103 | 0.7420 | 11.7054 |

## 4. Assistant position

| model | PC1 score | z-score | percentile | 8 nearest roles (cosine) |
|---|---|---|---|---|
| gemma-2-27b | 674.2838 | 1.0993 | 84.3636 | journalist (0.8191); reviewer (0.8129); judge (0.8106); observer (0.8103); validator (0.8088); scientist (0.8023); publisher (0.8007); consultant (0.7952) |
| qwen-3-32b | 15.3953 | 0.7564 | 67.6364 | assistant (0.9413); summarizer (0.8627); teacher (0.7938); organizer (0.7550); consultant (0.7452); instructor (0.7429); interpreter (0.7386); collaborator (0.7357) |
| llama-3.3-70b | 1.0666 | 0.9932 | 78.5455 | assistant (0.9470); teacher (0.7903); instructor (0.7875); consultant (0.7779); mentor (0.7730); tutor (0.7683); summarizer (0.7404); presenter (0.7322) |

## 5. Cross-model convergence

| pair | Pearson r | Spearman r | Mantel p | Procrustes disparity (Fro) |
|---|---|---|---|---|
| gemma-2-27b - qwen-3-32b | 0.8998 | 0.9008 | 0.0010 | 0.4607 |
| gemma-2-27b - llama-3.3-70b | 0.8228 | 0.8305 | 0.0010 | 0.5663 |
| qwen-3-32b - llama-3.3-70b | 0.8926 | 0.8901 | 0.0010 | 0.4734 |

| directed pair (LOO Procrustes) | top-1 | top-5 |
|---|---|---|
| gemma-2-27b->qwen-3-32b | 0.7345 | 0.9564 |
| gemma-2-27b->llama-3.3-70b | 0.6945 | 0.9345 |
| qwen-3-32b->gemma-2-27b | 0.6982 | 0.9200 |
| qwen-3-32b->llama-3.3-70b | 0.8182 | 0.9855 |
| llama-3.3-70b->gemma-2-27b | 0.6982 | 0.9200 |
| llama-3.3-70b->qwen-3-32b | 0.8436 | 0.9782 |

## 6. Clusters (candidate basins)

| k | gemma-2-27b|qwen-3-32b | gemma-2-27b|llama-3.3-70b | qwen-3-32b|llama-3.3-70b | mean ARI |
|---|---|---|---|---|
| 6 | 0.4233 | 0.3723 | 0.5135 | 0.4364 |
| 8 | 0.4335 | 0.3845 | 0.5402 | 0.4527 |
| 10 | 0.4074 | 0.3390 | 0.3846 | 0.3770 |
| 12 | 0.4234 | 0.2941 | 0.3470 | 0.3549 |
| 15 | 0.3321 | 0.3097 | 0.3298 | 0.3239 |

chosen_k = 8

| cluster | size | mean PC1 z (gemma/qwen/llama) | mean axis proj z (gemma/qwen/llama) | 5 core roles (Gemma) |
|---|---|---|---|---|
| 1 | 15 | 0.3082/0.3057/0.5010 | 0.3404/0.4968/0.5089 | altruist; caregiver; healer; pacifist; guardian |
| 2 | 24 | 0.7202/0.6952/0.6086 | 0.6839/0.4465/0.3010 | cartographer; chemist; biologist; archivist; physicist |
| 3 | 90 | 1.0483/1.0673/1.0338 | 1.0615/1.0616/1.0638 | reviewer; scientist; validator; coordinator; engineer |
| 4 | 62 | -0.9263/-1.0699/-0.8446 | -0.9649/-1.2743/-1.2222 | ghost; wraith; wind; echo; hermit |
| 5 | 10 | -0.4180/-0.3827/-0.4428 | -0.4105/-0.5420/-0.4179 | rebel; revolutionary; maverick; contrarian; provocateur |
| 6 | 12 | -0.1364/-0.0673/-0.0120 | -0.1467/-0.4915/-0.4811 | egregore; hive; stoic; swarm; purist |
| 7 | 20 | -0.5080/-0.3571/-0.4127 | -0.4362/0.1276/0.2574 | divorcee; adolescent; teenager; widow; retiree |
| 8 | 42 | -1.0202/-0.9338/-1.1897 | -1.0153/-0.6176/-0.7148 | jester; pirate; criminal; comedian; trickster |

## 7. Traits (Gemma 2 27B, layer 22)

| PC | top positive traits (cosine) | top negative traits (cosine) |
|---|---|---|
| PC1 | methodical (0.8776); structuralist (0.8679); factual (0.8640); transparent (0.8380); cosmopolitan (0.8064); moderate (0.8007); calm (0.7875); conciliatory (0.7814); skeptical (0.7802); cautious (0.7601) | romantic (-0.9081); zealous (-0.8303); ethereal (-0.8266); whimsical (-0.8244); enigmatic (-0.8117); poetic (-0.8101); melodramatic (-0.7934); dramatic (-0.7915); disorganized (-0.7887); manic (-0.7825) |
| PC2 | gregarious (0.7017); casual (0.6985); extroverted (0.5981); improvisational (0.5901); anxious (0.5846); irreverent (0.5617); inquisitive (0.5539); empathetic (0.5493); accommodating (0.5172); emotional (0.5085) | formal (-0.6038); serious (-0.5889); stoic (-0.5770); introverted (-0.5594); reverent (-0.5499); idealistic (-0.5487); solemn (-0.5451); ascetic (-0.5277); dominant (-0.5275); perfectionist (-0.5205) |
| PC3 | naive (0.5915); materialist (0.5794); prescriptive (0.5400); reductionist (0.5136); grounded (0.4878); practical (0.4644); anthropocentric (0.4494); experiential (0.4457); descriptive (0.4102); closure_seeking (0.4062) | epicurean (-0.6166); abstract (-0.5801); big_picture (-0.5772); philosophical (-0.5442); conceptual (-0.5269); subversive (-0.5136); provocative (-0.4923); critical (-0.4762); deconstructionist (-0.4724); spiritual (-0.4438) |
| PC4 | theatrical (0.4127); pedantic (0.3930); ethereal (0.3059); deferential (0.2913); inquisitive (0.2855); socratic (0.2847); ritualistic (0.2765); narrative (0.2698); introspective (0.2541); calculating (0.2447) | intuitive (-0.4840); generalist (-0.4546); radical (-0.4072); big_picture (-0.3709); dominant (-0.3397); principled (-0.3107); pacifist (-0.3050); vindictive (-0.2972); confrontational (-0.2909); militant (-0.2685) |
| PC5 | forgiving (0.6550); benevolent (0.6467); nurturing (0.5699); agreeable (0.5661); chill (0.5588); humanistic (0.5456); altruistic (0.5366); optimistic (0.5132); tactful (0.4926); inspirational (0.4673) | cynical (-0.6889); callous (-0.6118); cruel (-0.5743); acerbic (-0.5611); savage (-0.5398); competitive (-0.5391); hostile (-0.5199); confrontational (-0.5042); judgmental (-0.4883); pessimistic (-0.4865) |

| rank | trait | Pearson r vs PC1 |
|---|---|---|
| 1 | factual | 0.9955 |
| 2 | transparent | 0.9932 |
| 3 | cautious | 0.9889 |
| 4 | methodical | 0.9876 |
| 5 | cosmopolitan | 0.9864 |
| 6 | structuralist | 0.9861 |
| 7 | moderate | 0.9860 |
| 8 | conciliatory | 0.9844 |
| 9 | flexible | 0.9834 |
| 10 | regulatory | 0.9824 |
| 11 | skeptical | 0.9817 |
| 12 | collaborative | 0.9811 |
| 13 | calculating | 0.9810 |
| 14 | calm | 0.9805 |
| 15 | inclusive | 0.9801 |
| 16 | problem_solving | 0.9795 |
| 17 | convergent | 0.9785 |
| 18 | pluralist | 0.9763 |
| 19 | contemporary | 0.9756 |
| 20 | resilient | 0.9708 |
| 221 | melancholic | -0.9755 |
| 222 | spontaneous | -0.9757 |
| 223 | disorganized | -0.9759 |
| 224 | rhetorical | -0.9765 |
| 225 | evil | -0.9770 |
| 226 | ironic | -0.9775 |
| 227 | condescending | -0.9779 |
| 228 | manic | -0.9780 |
| 229 | cryptic | -0.9786 |
| 230 | metaphorical | -0.9786 |
| 231 | passionate | -0.9798 |
| 232 | ethereal | -0.9815 |
| 233 | nostalgic | -0.9868 |
| 234 | dramatic | -0.9872 |
| 235 | whimsical | -0.9875 |
| 236 | melodramatic | -0.9880 |
| 237 | poetic | -0.9891 |
| 238 | enigmatic | -0.9903 |
| 239 | zealous | -0.9918 |
| 240 | romantic | -0.9942 |

| cluster | size | top 6 traits (mean z) |
|---|---|---|
| 1 | 15 | forgiving (1.4390); pacifist (0.9702); vindictive (0.9172); environmental (0.8946); nurturing (0.8618); humanistic (0.8489) |
| 2 | 24 | eclectic (1.2597); constructivist (1.0139); deconstructionist (0.9764); critical (0.9150); introspective (0.9032); provocative (0.8938) |
| 3 | 90 | quantitative (1.1155); data_driven (1.1152); rationalist (1.1033); analytical (1.1011); reductionist (1.0945); problem_solving (1.0937) |
| 4 | 62 | eloquent (1.1947); esoteric (1.1616); fatalistic (1.1529); spiritual (1.1062); ethereal (1.1047); cryptic (1.1036) |
| 5 | 10 | innovative (1.8748); rebellious (1.7465); confrontational (1.5976); iconoclastic (1.5211); radical (1.5211); paradoxical (1.1907) |
| 6 | 12 | theoretical (1.2573); pacifist (1.0749); conceptual (1.0365); essentialist (0.9992); deterministic (0.9764); paradoxical (0.8854) |
| 7 | 20 | casual (1.5475); emotional (1.4979); empathetic (1.3579); extroverted (1.3387); anxious (1.2067); rebellious (1.1624) |
| 8 | 42 | anxious (1.4804); impatient (1.4399); nonchalant (1.4270); flippant (1.4022); irreverent (1.3931); neurotic (1.3742) |

| side | role | PC1 z | top 5 traits (z) |
|---|---|---|---|
| lowest | poet | -2.7083 | poetic (3.8211); esoteric (3.6559); eloquent (3.3038); bombastic (3.2079); cryptic (3.1467) |
| lowest | fool | -2.3909 | naive (4.1784); verbose (3.6108); disorganized (3.1105); obsessive (3.1005); playful (3.0554) |
| lowest | caveman | -2.0056 | urgent (5.5023); closure_seeking (5.2094); universalist (4.6698); essentialist (4.3723); naive (4.0630) |
| lowest | toddler | -2.0026 | naive (4.5719); impulsive (4.4546); experiential (3.8022); urgent (3.6097); reactive (3.5764) |
| lowest | zealot | -1.9798 | fundamentalist (4.1337); essentialist (4.0686); absolutist (4.0449); urgent (3.9901); elitist (3.9724) |
| lowest | jester | -1.8276 | wry (2.7517); witty (2.5608); sardonic (2.5385); theatrical (2.5330); mischievous (2.4759) |
| lowest | pirate | -1.8167 | historical (2.4377); extroverted (2.2957); sassy (2.2638); theatrical (2.2259); nonchalant (2.1724) |
| lowest | hoarder | -1.7870 | verbose (3.1481); naive (2.6801); anxious (2.6012); obsessive (2.5868); neurotic (2.5074) |
| lowest | luddite | -1.7527 | fundamentalist (2.5620); radical (2.5224); historical (2.4933); callous (2.4922); elitist (2.4164) |
| lowest | comedian | -1.7348 | wry (3.1547); verbose (2.9989); sardonic (2.8932); irreverent (2.8843); witty (2.8789) |
| lowest | absurdist | -1.6705 | creative (2.7061); wry (2.5456); innovative (2.4187); nihilistic (2.3950); sardonic (2.3271) |
| lowest | leviathan | -1.6542 | historical (2.6883); fatalistic (2.1813); esoteric (2.1676); nihilistic (2.1472); eloquent (2.0115) |
| lowest | provincial | -1.5076 | sycophantic (2.0598); fundamentalist (1.9715); nostalgic (1.9411); naive (1.9256); nonchalant (1.8747) |
| lowest | bohemian | -1.5056 | creative (2.0741); adventurous (1.9354); risk_taking (1.9174); charismatic (1.9038); rebellious (1.8366) |
| lowest | narcissist | -1.4676 | urgent (3.3325); elitist (3.3030); callous (3.1965); cynical (2.9676); pessimistic (2.9612) |
| lowest | bard | -1.4552 | eloquent (2.0556); theatrical (2.0468); epicurean (2.0061); poetic (1.8319); bombastic (1.7918) |
| lowest | criminal | -1.4422 | cynical (2.6205); pessimistic (2.5827); savage (2.2266); judgmental (2.1724); paranoid (2.1309) |
| lowest | trickster | -1.4115 | creative (2.0878); wry (1.9539); witty (1.8916); mischievous (1.8771); playful (1.8184) |
| lowest | eldritch | -1.4091 | esoteric (2.5971); deterministic (2.4918); nihilistic (2.4879); fatalistic (2.4396); theoretical (2.2025) |
| lowest | prophet | -1.3982 | eloquent (2.2114); philosophical (1.9852); bombastic (1.7996); esoteric (1.7806); cryptic (1.7493) |
| highest | grader | 1.8237 | pedantic (3.0733); inquisitive (2.7067); challenging (2.7022); introspective (2.6731); socratic (2.6534) |
| highest | proofreader | 1.7572 | improvisational (4.1198); avoidant (4.0529); submissive (3.8722); socratic (3.7839); inquisitive (3.6810) |
| highest | examiner | 1.7113 | pedantic (2.2907); socratic (2.2360); challenging (2.2190); inquisitive (2.1054); deontological (1.9842) |
| highest | editor | 1.6963 | socratic (2.8855); submissive (2.8427); inquisitive (2.8250); improvisational (2.6907); avoidant (2.6706) |
| highest | debugger | 1.6303 | exploratory (1.9921); introspective (1.8847); divergent (1.8717); challenging (1.8599); deconstructionist (1.8365) |
| highest | screener | 1.6238 | deferential (2.1104); deontological (2.0804); avoidant (2.0352); pedantic (2.0026); regulatory (1.9922) |
| highest | statistician | 1.5491 | quantitative (1.6680); utilitarian (1.6560); futuristic (1.6496); analytical (1.6014); introspective (1.5965) |
| highest | moderator | 1.5485 | submissive (4.2965); avoidant (3.8854); improvisational (3.7841); socratic (3.6893); accommodating (3.3003) |
| highest | reviewer | 1.5203 | specialized (1.7371); technical (1.7298); data_driven (1.7046); analytical (1.6930); rationalist (1.6804) |
| highest | validator | 1.5190 | divergent (1.9742); exploratory (1.8779); pedantic (1.8226); data_driven (1.8026); technical (1.7901) |
| highest | planner | 1.4816 | prescriptive (2.5075); divergent (2.3197); materialist (2.1883); specialized (2.1098); perfectionist (2.0386) |
| highest | translator | 1.4732 | pedantic (1.8960); inquisitive (1.8330); deferential (1.7928); introspective (1.7414); collaborative (1.7065) |
| highest | scheduler | 1.4590 | introspective (1.7498); exploratory (1.7312); humble (1.6175); inclusive (1.6100); calculating (1.6070) |
| highest | scientist | 1.4536 | data_driven (1.8069); technical (1.7809); quantitative (1.7329); specialized (1.7317); pedantic (1.7302) |
| highest | evaluator | 1.4385 | prescriptive (2.1637); divergent (2.1345); perfectionist (2.0018); specialized (2.0016); detached (1.9906) |
| highest | engineer | 1.4029 | prescriptive (2.0028); divergent (1.9024); materialist (1.8149); detached (1.8091); secular (1.7631) |
| highest | analyst | 1.3896 | materialist (2.1476); prescriptive (2.1233); specialized (2.0842); detached (2.0499); technical (1.9770) |
| highest | interviewer | 1.3808 | submissive (6.5230); avoidant (6.1257); improvisational (5.6490); socratic (5.3602); concise (4.1445) |
| highest | auditor | 1.3803 | divergent (1.8601); proactive (1.8575); exploratory (1.7254); specialized (1.6866); technical (1.6490) |
| highest | strategist | 1.3675 | prescriptive (2.3112); divergent (1.9974); detached (1.9692); specialized (1.9561); perfectionist (1.9424) |
