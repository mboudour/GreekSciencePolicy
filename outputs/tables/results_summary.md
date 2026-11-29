## Table 1. Sample by government (comments: all comments on verified bills)

| government   |   bills |   articles |   sci_articles |   comments |   comments_in_uptake |   uptake_rate |   placebo_rate |
|:-------------|--------:|-----------:|---------------:|-----------:|---------------------:|--------------:|---------------:|
| Samaras      |      14 |        967 |             57 |       8427 |                 7853 |        0.0192 |         0.0008 |
| Tsipras      |      23 |        871 |             90 |      16360 |                15545 |        0.0221 |         0.001  |
| Mitsotakis   |      49 |       1801 |            173 |      35892 |                10619 |        0.0339 |         0.0002 |

## Table 2. Comment uptake by commenter type (reference: individuals)

| model                           | term                |   estimate |   ci_low |   ci_high |      p |     n |
|:--------------------------------|:--------------------|-----------:|---------:|----------:|-------:|------:|
| LPM, bill FE                    | acad_org            |     0.0649 |   0.0223 |    0.1076 | 0.0029 | 34017 |
| LPM, bill FE                    | acad_ind            |     0.001  |  -0.0194 |    0.0214 | 0.921  | 34017 |
| LPM, bill FE                    | org_other           |    -0.0028 |  -0.0263 |    0.0206 | 0.8125 | 34017 |
| LPM, bill FE                    | student             |    -0.0015 |  -0.0125 |    0.0094 | 0.7853 | 34017 |
| LPM, article FE                 | acad_org            |     0.0486 |   0.0074 |    0.0899 | 0.0208 | 34017 |
| LPM, article FE                 | acad_ind            |     0.0021 |  -0.0156 |    0.0198 | 0.8178 | 34017 |
| LPM, article FE                 | org_other           |    -0.0005 |  -0.0198 |    0.0189 | 0.9623 | 34017 |
| LPM, article FE                 | student             |    -0.0062 |  -0.0131 |    0.0006 | 0.0748 | 34017 |
| Logit, government + ministry FE | acad_org            |     2.1205 |   1.3698 |    2.8712 | 0      | 33937 |
| Logit, government + ministry FE | acad_ind            |     0.4621 |  -0.1171 |    1.0413 | 0.1179 | 33937 |
| Logit, government + ministry FE | org_other           |     0.2132 |  -0.4066 |    0.8331 | 0.5001 | 33937 |
| Logit, government + ministry FE | student             |     0.2729 |  -0.3678 |    0.9135 | 0.4038 | 33937 |
| Logit, government + ministry FE | C(G)[T.Samaras]     |    -0.7028 |  -1.3912 |   -0.0144 | 0.0454 | 33937 |
| Logit, government + ministry FE | C(G)[T.Tsipras]     |    -0.7114 |  -1.6011 |    0.1784 | 0.1171 | 33937 |
| Logit, government + ministry FE | fidelity_low_change |     1.4844 |  -1.1489 |    4.1176 | 0.2692 | 33937 |

## Table A2. Academic bodies' uptake advantage across n-gram length and threshold

|   K |   threshold |   rate |   acad_org |   ci_low |   ci_high |      p |
|----:|------------:|-------:|-----------:|---------:|----------:|-------:|
|   4 |           1 | 0.0623 |     0.0465 |  -0.0014 |    0.0944 | 0.0571 |
|   4 |           2 | 0.0341 |     0.0587 |   0.0156 |    0.1017 | 0.0075 |
|   4 |           3 | 0.0218 |     0.0243 |  -0.0003 |    0.0488 | 0.0524 |
|   5 |           1 | 0.0415 |     0.0656 |   0.0246 |    0.1066 | 0.0017 |
|   5 |           2 | 0.0251 |     0.065  |   0.0224 |    0.1075 | 0.0028 |
|   5 |           3 | 0.017  |     0.0203 |   0.0029 |    0.0378 | 0.0225 |
|   6 |           1 | 0.0296 |     0.0519 |   0.0062 |    0.0976 | 0.026  |
|   6 |           2 | 0.0202 |     0.048  |   0.0172 |    0.0788 | 0.0022 |
|   6 |           3 | 0.0146 |     0.0265 |   0.008  |    0.0451 | 0.0051 |

## Table 3a. Legislative process of the verified bills (medians)

| government   |   bills |   cons_days |   share_under_14d |   gap_to_submission |   days_to_vote |   report_posted |
|:-------------|--------:|------------:|------------------:|--------------------:|---------------:|----------------:|
| Samaras      |      14 |          11 |            0.7143 |                  71 |             31 |          0      |
| Tsipras      |      23 |          10 |            0.7391 |                  80 |             14 |          0.1739 |
| Mitsotakis   |      49 |          14 |            0.449  |                   6 |             11 |          0.1429 |

## Table 3b. Process models

| model                      | term             |   estimate |   ci_low |   ci_high |      p |   n |
|:---------------------------|:-----------------|-----------:|---------:|----------:|-------:|----:|
| consultation days          | sci_share        |     5.4265 |  -2.2505 |   13.1036 | 0.1659 |  86 |
| consultation days          | G[T.Samaras]     |    -1.9051 |  -4.9845 |    1.1743 | 0.2253 |  86 |
| consultation days          | G[T.Tsipras]     |    -1.1868 |  -4.4031 |    2.0296 | 0.4696 |  86 |
| log gap to submission      | sci_share        |     1.8393 |   0.2873 |    3.3913 | 0.0202 |  86 |
| log gap to submission      | G[T.Samaras]     |     2.1049 |   0.9284 |    3.2813 | 0.0005 |  86 |
| log gap to submission      | G[T.Tsipras]     |     2.4047 |   1.7061 |    3.1032 | 0      |  86 |
| log days to vote           | sci_share        |    -0.1548 |  -1.0067 |    0.6971 | 0.7217 |  86 |
| log days to vote           | G[T.Samaras]     |     0.7936 |   0.4329 |    1.1542 | 0      |  86 |
| log days to vote           | G[T.Tsipras]     |     0.4095 |   0.1552 |    0.6638 | 0.0016 |  86 |
| all laws: log days to vote | G[T.Samaras]     |     0.7732 |   0.6075 |    0.9389 | 0      | 830 |
| all laws: log days to vote | G[T.Tsipras]     |     0.2046 |   0.052  |    0.3573 | 0.0086 | 830 |
| all laws: log days to vote | sci              |     0.0081 |  -0.1738 |    0.1899 | 0.9307 | 830 |
| all laws: log days to vote | sci:G[T.Samaras] |    -0.7628 |  -2.774  |    1.2484 | 0.4573 | 830 |
| all laws: log days to vote | sci:G[T.Tsipras] |    -0.0389 |  -0.4251 |    0.3472 | 0.8433 | 830 |

## Table 4. Ministers with an academic background (19 of 86 bills)

| model                                   | term              |   estimate |   ci_low |   ci_high |      p |     n |
|:----------------------------------------|:------------------|-----------:|---------:|----------:|-------:|------:|
| uptake, bill FE                         | acad_org          |     0.0386 |  -0.0111 |    0.0883 | 0.128  | 34017 |
| uptake, bill FE                         | acad_org:acad_min |     0.036  |  -0.0414 |    0.1134 | 0.362  | 34017 |
| uptake, logit, government + ministry FE | acad_min          |     0.3623 |  -0.4617 |    1.1863 | 0.3888 | 33937 |
| article change, bill FE                 | lc                |     0.031  |   0.0224 |    0.0396 | 0      |  3562 |
| article change, bill FE                 | lc:acad_min       |    -0.0111 |  -0.0352 |    0.013  | 0.3677 |  3562 |

## Table A1. Article change between draft and final law

| model                   | term             |   estimate |   ci_low |   ci_high |      p |    n |
|:------------------------|:-----------------|-----------:|---------:|----------:|-------:|-----:|
| article change, bill FE | lc               |     0.034  |   0.0234 |    0.0446 | 0      | 3562 |
| article change, bill FE | lc:G[T.Samaras]  |     0.0008 |  -0.0143 |    0.0158 | 0.918  | 3562 |
| article change, bill FE | lc:G[T.Tsipras]  |    -0.0227 |  -0.0456 |    0.0002 | 0.0523 | 3562 |
| article change, bill FE | sci              |    -0.0123 |  -0.0598 |    0.0351 | 0.6101 | 3562 |
| article change, bill FE | sci:G[T.Samaras] |    -0.0313 |  -0.1013 |    0.0388 | 0.3821 | 3562 |
| article change, bill FE | sci:G[T.Tsipras] |     0.0235 |  -0.0411 |    0.0882 | 0.4755 | 3562 |
| article change, bill FE | lenz             |    -0.0501 |  -0.0606 |   -0.0396 | 0      | 3562 |
