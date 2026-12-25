# Part I networks on measured tank frames (post hoc, descriptive)

area: predicted support / true cross-section

T1, no electrode detached: slot rods (N), both rounds

```
                   D_mask        D_half         pe_mm           area        
batch                   A      B      A      B      A      B       A       B
arm                                                                         
B2-geo nominal      0.397  0.405  0.573  0.600  0.463  0.820   4.038   3.981
B2-geo ridge        0.379  0.396  0.571  0.580  0.508  1.071   4.288   4.067
B2-geo stated       0.397  0.405  0.573  0.600  0.463  0.820   4.038   3.981
B2-geo-ref nominal  0.342  0.377  0.511  0.521  0.806  0.868   4.856   4.308
B2-geo-ref ridge    0.337  0.372  0.511  0.512  0.818  1.086   4.933   4.375
B2-geo-ref stated   0.342  0.377  0.511  0.521  0.806  0.868   4.856   4.308
B2-nom nominal      0.393  0.389  0.564  0.568  0.524  1.030   4.106   4.183
B2-nom-ref nominal  0.369  0.385  0.534  0.545  0.763  0.924   4.433   4.202
GN nominal          0.126  0.126  0.465  0.475  0.786  1.354  15.010  14.894
GN ridge            0.124  0.125  0.460  0.475  0.559  1.527  15.279  15.096
GN stated           0.126  0.126  0.465  0.475  0.786  1.354  15.010  14.894
MSF-nom nominal     0.396  0.376  0.535  0.531  1.742  1.787   4.067   4.394
ZF-ref none         0.361  0.358  0.505  0.520  1.606  1.428   4.548   4.587
```

T1, no electrode detached: displaced states, both rounds

```
                   D_mask        D_half         pe_mm           area            rel          corr       
batch                   A      B      A      B      A      B       A       B      A      B      A      B
arm                                                                                                     
B2-geo nominal      0.382  0.441  0.574  0.587  1.336  0.712   4.317   3.532  0.159  0.132  0.986  0.991
B2-geo ridge        0.395  0.430  0.582  0.573  1.126  0.808   4.106   3.651  0.131  0.141  0.991  0.990
B2-geo stated       0.398  0.429  0.580  0.573  0.984  0.768   4.064   3.667  0.130  0.151  0.991  0.988
B2-geo-ref nominal  0.343  0.384  0.508  0.515  1.922  0.633   4.885   4.218  0.162  0.097  0.987  0.995
B2-geo-ref ridge    0.360  0.381  0.521  0.514  1.552  1.044   4.577   4.247  0.123  0.115  0.993  0.993
B2-geo-ref stated   0.354  0.383  0.520  0.514  1.444  1.145   4.699   4.228  0.126  0.123  0.992  0.992
B2-nom nominal      0.396  0.416  0.546  0.556  1.626  0.973   4.074   3.814  0.159  0.130  0.985  0.991
B2-nom-ref nominal  0.378  0.390  0.511  0.543  1.842  0.700   4.298   4.144  0.150  0.098  0.987  0.995
GN nominal          0.120  0.136  0.457  0.465  2.510  1.000  16.045  13.920  0.308  0.238  0.946  0.967
GN ridge            0.127  0.146  0.457  0.456  1.339  1.072  14.917  12.837  0.265  0.244  0.959  0.965
GN stated           0.131  0.147  0.463  0.453  1.264  1.049  14.494  12.744  0.262  0.252  0.959  0.963
MSF-nom nominal     0.411  0.383  0.543  0.531  1.970  1.244   3.869   4.240  0.133  0.169  0.990  0.984
ZF-ref none         0.353  0.336  0.507  0.498  1.603  1.615   4.692   4.990  0.131  0.129  0.991  0.990
```

T1, no electrode detached: B2-geo-ref ridge minus B2-nom-ref nominal; better in 1 of 6 (D_mask), 3 of 6 (position)

```
              D_mask  D_half  pe_mm    rel
batch state                               
A     E2_E11  -0.008  -0.006 -0.071 -0.005
      E7      -0.036   0.010 -0.478 -0.032
      all4    -0.010   0.026 -0.322 -0.042
B     E2_E11  -0.019  -0.008  0.011  0.011
      E7      -0.027  -0.043  0.589  0.028
      all4     0.019  -0.035  0.430  0.013
```

T1, no electrode detached: B2-geo-ref ridge minus B2-geo-ref nominal; better in 3 of 6 (D_mask), 3 of 6 (position)

```
              D_mask  D_half  pe_mm    rel
batch state                               
A     E2_E11   0.013   0.005 -0.246 -0.003
      E7       0.042   0.016 -0.321 -0.059
      all4    -0.005   0.018 -0.545 -0.054
B     E2_E11  -0.003   0.003  0.149  0.014
      E7      -0.005  -0.006  0.247  0.018
      all4     0.002   0.000  0.835  0.022
```

T1, no electrode detached: B2-geo-ref stated minus B2-nom-ref nominal; better in 1 of 6 (D_mask), 2 of 6 (position)

```
              D_mask  D_half  pe_mm    rel
batch state                               
A     E2_E11  -0.006  -0.007  0.154  0.002
      E7      -0.037   0.014 -0.904 -0.024
      all4    -0.029   0.022 -0.445 -0.049
B     E2_E11  -0.018  -0.015  0.156  0.017
      E7      -0.029  -0.043  0.714  0.050
      all4     0.025  -0.028  0.465  0.010
```

T1, no electrode detached: B2-geo-ref ridge minus ZF-ref none; better in 5 of 6 (D_mask), 5 of 6 (position)

```
              D_mask  D_half  pe_mm    rel
batch state                               
A     E2_E11   0.030   0.006 -0.018  0.004
      E7      -0.013   0.015 -0.315 -0.008
      all4     0.003   0.022  0.178 -0.018
B     E2_E11   0.026   0.026 -0.504  0.012
      E7       0.031  -0.004 -0.435  0.005
      all4     0.079   0.026 -0.777 -0.059
```

T1, no electrode detached: B2-geo-ref ridge minus B2-geo ridge; better in 0 of 6 (D_mask), 1 of 6 (position)

```
              D_mask  D_half  pe_mm    rel
batch state                               
A     E2_E11  -0.043  -0.063  0.585 -0.006
      E7      -0.022  -0.056  0.220 -0.017
      all4    -0.040  -0.064  0.472  0.000
B     E2_E11  -0.043  -0.039 -0.018 -0.030
      E7      -0.057  -0.076  0.367 -0.030
      all4    -0.047  -0.061  0.359 -0.020
```

T1, no electrode detached: B2-geo-ref ridge minus MSF-nom nominal; better in 1 of 6 (D_mask), 4 of 6 (position)

```
              D_mask  D_half  pe_mm    rel
batch state                               
A     E2_E11  -0.040  -0.027 -0.441 -0.011
      E7      -0.065  -0.011 -1.001  0.007
      all4    -0.048  -0.028  0.186 -0.025
B     E2_E11  -0.014  -0.010 -0.734 -0.118
      E7      -0.020  -0.030  0.281 -0.052
      all4     0.028  -0.011 -0.147  0.007
```

T1, no electrode detached: B2-geo ridge minus B2-nom nominal; better in 4 of 6 (D_mask), 4 of 6 (position)

```
              D_mask  D_half  pe_mm    rel
batch state                               
A     E2_E11   0.013   0.035 -0.473 -0.011
      E7      -0.006   0.037 -0.001 -0.001
      all4    -0.009   0.036 -1.027 -0.071
B     E2_E11   0.007   0.001 -0.932  0.010
      E7       0.013   0.018  0.317  0.012
      all4     0.023   0.029  0.121  0.013
```

T1, no electrode detached: B2-geo ridge minus B2-geo nominal; better in 2 of 6 (D_mask), 3 of 6 (position)

```
              D_mask  D_half  pe_mm    rel
batch state                               
A     E2_E11   0.028   0.016 -0.309 -0.012
      E7       0.035   0.006  0.086 -0.028
      all4    -0.023  -0.000 -0.407 -0.043
B     E2_E11  -0.020  -0.024 -0.373  0.006
      E7      -0.005  -0.003  0.401  0.014
      all4    -0.009  -0.015  0.257  0.008
```

T1, one electrode detached (emulated, mean of 16): slot rods (N), both rounds

```
                   D_mask        D_half         pe_mm           area        
batch                   A      B      A      B      A      B       A       B
arm                                                                         
B2-geo nominal      0.357  0.375  0.544  0.558  1.543  1.706   4.680   4.395
B2-geo ridge        0.356  0.367  0.547  0.555  1.495  1.789   4.683   4.501
B2-geo stated       0.357  0.375  0.544  0.558  1.543  1.706   4.680   4.395
B2-geo-ref nominal  0.339  0.357  0.511  0.513  1.510  1.724   4.994   4.664
B2-geo-ref ridge    0.339  0.353  0.511  0.510  1.513  1.773   4.996   4.727
B2-geo-ref stated   0.339  0.357  0.511  0.513  1.510  1.724   4.994   4.664
B2-nom nominal      0.358  0.360  0.536  0.537  1.426  1.658   4.618   4.614
B2-nom-ref nominal  0.345  0.353  0.520  0.522  1.455  1.707   4.868   4.737
GN nominal          0.123  0.124  0.406  0.412  1.671  1.949  15.799  15.476
GN ridge            0.121  0.123  0.404  0.411  1.565  2.083  16.019  15.545
GN stated           0.123  0.124  0.406  0.412  1.671  1.949  15.799  15.476
MSF-nom nominal     0.350  0.360  0.511  0.518  1.889  2.157   4.812   4.631
ZF-ref none         0.344  0.350  0.505  0.517  1.887  2.126   4.906   4.767
```

T1, one electrode detached (emulated, mean of 16): displaced states, both rounds

```
                   D_mask        D_half         pe_mm           area            rel          corr       
batch                   A      B      A      B      A      B       A       B      A      B      A      B
arm                                                                                                     
B2-geo nominal      0.348  0.389  0.544  0.551  2.191  1.681   4.870   4.186  0.221  0.184  0.973  0.980
B2-geo ridge        0.360  0.385  0.553  0.543  1.807  1.740   4.646   4.236  0.188  0.199  0.980  0.977
B2-geo stated       0.359  0.381  0.551  0.540  1.758  1.860   4.658   4.293  0.182  0.211  0.981  0.974
B2-geo-ref nominal  0.331  0.361  0.502  0.511  2.164  1.492   5.157   4.585  0.199  0.163  0.978  0.983
B2-geo-ref ridge    0.345  0.362  0.515  0.509  1.856  1.633   4.876   4.551  0.163  0.172  0.986  0.982
B2-geo-ref stated   0.342  0.359  0.516  0.509  1.776  1.719   4.943   4.598  0.161  0.178  0.986  0.981
B2-nom nominal      0.355  0.371  0.518  0.523  2.196  1.556   4.710   4.437  0.203  0.175  0.977  0.983
B2-nom-ref nominal  0.352  0.364  0.506  0.520  2.129  1.455   4.744   4.532  0.179  0.164  0.982  0.984
GN nominal          0.117  0.129  0.401  0.402  2.996  1.908  16.451  14.780  0.321  0.260  0.940  0.960
GN ridge            0.124  0.135  0.405  0.397  1.887  1.935  15.497  14.083  0.286  0.266  0.950  0.957
GN stated           0.126  0.135  0.408  0.396  1.783  2.001  15.206  14.117  0.284  0.273  0.950  0.955
MSF-nom nominal     0.373  0.368  0.521  0.520  2.232  1.840   4.408   4.485  0.184  0.205  0.981  0.976
ZF-ref none         0.345  0.346  0.506  0.501  1.950  2.018   4.869   4.827  0.165  0.170  0.985  0.981
```

T1, one electrode detached (emulated, mean of 16): B2-geo-ref ridge minus B2-nom-ref nominal; better in 1 of 6 (D_mask), 4 of 6 (position)

```
              D_mask  D_half  pe_mm    rel
batch state                               
A     E2_E11  -0.004  -0.003 -0.169 -0.009
      E7      -0.009   0.011 -0.304 -0.012
      all4    -0.006   0.018 -0.345 -0.025
B     E2_E11  -0.006  -0.003 -0.021  0.010
      E7      -0.013  -0.016  0.378  0.010
      all4     0.012  -0.013  0.176  0.003
```

T1, one electrode detached (emulated, mean of 16): B2-geo-ref ridge minus B2-geo-ref nominal; better in 4 of 6 (D_mask), 4 of 6 (position)

```
              D_mask  D_half  pe_mm    rel
batch state                               
A     E2_E11   0.009   0.006 -0.195 -0.003
      E7       0.030   0.017 -0.243 -0.051
      all4     0.004   0.017 -0.487 -0.052
B     E2_E11  -0.003   0.000 -0.026  0.009
      E7      -0.003  -0.005  0.142  0.010
      all4     0.010   0.001  0.307  0.009
```

T1, one electrode detached (emulated, mean of 16): B2-geo-ref stated minus B2-nom-ref nominal; better in 1 of 6 (D_mask), 2 of 6 (position)

```
              D_mask  D_half  pe_mm    rel
batch state                               
A     E2_E11  -0.006  -0.002  0.000 -0.008
      E7      -0.008   0.014 -0.590 -0.011
      all4    -0.015   0.019 -0.468 -0.032
B     E2_E11  -0.007  -0.006  0.147  0.015
      E7      -0.014  -0.017  0.492  0.023
      all4     0.006  -0.011  0.153  0.003
```

T1, one electrode detached (emulated, mean of 16): B2-geo-ref ridge minus ZF-ref none; better in 4 of 6 (D_mask), 3 of 6 (position)

```
              D_mask  D_half  pe_mm    rel
batch state                               
A     E2_E11   0.010   0.006  0.026  0.002
      E7      -0.002   0.006 -0.329 -0.004
      all4    -0.007   0.016  0.021 -0.002
B     E2_E11   0.012   0.012 -0.607  0.014
      E7       0.007  -0.002  0.012  0.011
      all4     0.030   0.015 -0.560 -0.019
```

T1, one electrode detached (emulated, mean of 16): B2-geo-ref ridge minus B2-geo ridge; better in 0 of 6 (D_mask), 3 of 6 (position)

```
              D_mask  D_half  pe_mm    rel
batch state                               
A     E2_E11  -0.014  -0.035  0.113 -0.029
      E7      -0.006  -0.036 -0.164 -0.030
      all4    -0.025  -0.042  0.197 -0.015
B     E2_E11  -0.014  -0.021 -0.373 -0.019
      E7      -0.028  -0.040  0.296 -0.027
      all4    -0.025  -0.040 -0.242 -0.034
```

T1, one electrode detached (emulated, mean of 16): B2-geo-ref ridge minus MSF-nom nominal; better in 1 of 6 (D_mask), 4 of 6 (position)

```
              D_mask  D_half  pe_mm    rel
batch state                               
A     E2_E11  -0.012  -0.010 -0.471 -0.031
      E7      -0.031   0.003 -0.838 -0.007
      all4    -0.042  -0.011  0.182 -0.023
B     E2_E11  -0.019  -0.011 -0.980 -0.072
      E7      -0.010  -0.015  0.391 -0.040
      all4     0.010  -0.006 -0.033  0.013
```

T1, one electrode detached (emulated, mean of 16): B2-geo ridge minus B2-nom nominal; better in 6 of 6 (D_mask), 3 of 6 (position)

```
              D_mask  D_half  pe_mm    rel
batch state                               
A     E2_E11   0.010   0.025 -0.381  0.001
      E7       0.002   0.035  0.033 -0.009
      all4     0.003   0.043 -0.817 -0.037
B     E2_E11   0.005   0.014 -0.147  0.022
      E7       0.013   0.019  0.267  0.019
      all4     0.022   0.027  0.430  0.031
```

T1, one electrode detached (emulated, mean of 16): B2-geo ridge minus B2-geo nominal; better in 3 of 6 (D_mask), 4 of 6 (position)

```
              D_mask  D_half  pe_mm    rel
batch state                               
A     E2_E11   0.011   0.012 -0.406 -0.008
      E7       0.031   0.010 -0.211 -0.044
      all4    -0.005   0.005 -0.533 -0.047
B     E2_E11  -0.016  -0.014 -0.146  0.020
      E7      -0.003  -0.003  0.178  0.007
      all4     0.004  -0.008  0.145  0.016
```

T2, fixed slots

```
                     D_mask                        D_half                         pe_mm                          area                        
det                detached          full        detached          full        detached          full        detached            full        
batch                    P1     P3     P1     P3       P1     P3     P1     P3       P1     P3     P1     P3       P1      P3      P1      P3
arm                                                                                                                                          
B2-geo nominal        0.179  0.355  0.529  0.427    0.249  0.523  0.745  0.558   24.226  1.623  1.372  1.674    3.288   4.712   2.782   3.686
B2-geo ridge          0.183  0.359  0.529  0.426    0.253  0.523  0.746  0.567   24.077  1.392  1.000  1.261    3.301   4.641   2.782   3.699
B2-geo-ref nominal    0.287  0.365  0.489  0.387    0.236  0.508  0.686  0.529   24.842  1.267  1.512  1.781    3.776   4.500   3.096   4.173
B2-geo-ref ridge      0.313  0.363  0.490  0.386    0.267  0.503  0.695  0.529   24.364  1.116  1.543  1.543    3.808   4.526   3.083   4.186
B2-nom nominal        0.172  0.344  0.524  0.417    0.248  0.512  0.745  0.547   25.496  1.445  1.040  1.594    3.474   4.910   2.821   3.801
B2-nom-ref nominal    0.230  0.365  0.497  0.398    0.227  0.518  0.689  0.532   25.612  1.000  1.834  1.673    3.641   4.506   3.026   4.026
GN nominal            0.139  0.138  0.166  0.168    0.302  0.320  0.788  0.443   24.473  2.066  2.202  1.619   12.122  13.917  11.058  10.910
GN ridge              0.141  0.137  0.169  0.168    0.317  0.319  0.784  0.444   23.494  1.799  2.058  1.260   12.115  13.994  10.872  10.917
MSF-nom nominal       0.158  0.375  0.483  0.414    0.213  0.503  0.633  0.527   26.382  2.590  1.717  2.509    2.513   4.378   3.141   3.827
ZF-ref none           0.148  0.375  0.450  0.375    0.206  0.520  0.633  0.506   26.888  2.297  2.069  1.994    4.372   4.340   3.442   4.340
```

T1 by seed, displaced, no electrode detached

```
                   D_mask               D_half                pe_mm              
seed                   42     43     44     42     43     44     42     43     44
arm                                                                              
B2-geo nominal      0.403  0.413  0.406  0.574  0.584  0.590  1.059  1.117  0.970
B2-geo ridge        0.410  0.415  0.408  0.572  0.581  0.579  0.954  1.033  0.927
B2-geo stated       0.410  0.414  0.406  0.571  0.581  0.579  0.887  0.966  0.835
B2-geo-ref nominal  0.361  0.355  0.361  0.515  0.507  0.510  1.297  1.420  1.178
B2-geo-ref ridge    0.373  0.359  0.370  0.524  0.512  0.519  1.325  1.432  1.191
B2-geo-ref stated   0.372  0.352  0.365  0.524  0.514  0.519  1.311  1.393  1.180
B2-nom nominal      0.400  0.406  0.408  0.543  0.559  0.555  1.321  1.356  1.282
B2-nom-ref nominal  0.382  0.387  0.374  0.525  0.530  0.524  1.469  1.432  1.162
MSF-nom nominal     0.390  0.401  0.398  0.529  0.539  0.550  1.571  1.638  1.674
ZF-ref none         0.343  0.334  0.340  0.510  0.505  0.496  1.462  1.836  1.589
```
